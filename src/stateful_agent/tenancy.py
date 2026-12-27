"""Bearer API-key authentication, managed rotation, and auditable key lifecycle."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta

from fastapi import Header, HTTPException, Request

from .db_security import set_tenant_context, validate_tenant_id

_MIN_KEY_LEN = 24
_MAX_GRACE_SECONDS = 30 * 24 * 3600
_MIN_TTL_SECONDS = 60
_MAX_TTL_SECONDS = 365 * 24 * 3600
_KEY_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{8,64}")


class KeyNotFoundError(LookupError):
    """Raised when an API key does not exist for the tenant."""


class KeyStateError(RuntimeError):
    """Raised when a lifecycle transition is invalid for the key's current state."""


@dataclass(frozen=True)
class AuthenticatedKey:
    tenant_id: str
    key_id: str | None = None
    status: str = "active"


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def _generate_api_key() -> tuple[str, str, str, str]:
    key_id = f"key_{secrets.token_hex(8)}"
    raw_key = f"sa_{secrets.token_urlsafe(32)}"
    return key_id, raw_key, hash_api_key(raw_key), raw_key[:10]


def _validate_key_id(key_id: str) -> str:
    if not isinstance(key_id, str) or not _KEY_ID_PATTERN.fullmatch(key_id):
        raise ValueError("key_id must contain 8-64 letters, numbers, underscores or hyphens")
    return key_id


def _clean_text(value: str, *, field: str, max_len: int, allow_empty: bool = True) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    cleaned = value.strip()
    if not allow_empty and not cleaned:
        raise ValueError(f"{field} must not be empty")
    if len(cleaned) > max_len:
        raise ValueError(f"{field} must be at most {max_len} characters")
    return cleaned


def _validate_int_range(value: int, *, field: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    if not minimum <= value <= maximum:
        raise ValueError(f"{field} must be between {minimum} and {maximum}")
    return value


def _iso(value: datetime | str | None) -> str | None:
    if value is None:
        return None
    return value.isoformat() if isinstance(value, datetime) else str(value)


def _record_audit(
    cursor,
    *,
    tenant_id: str,
    key_id: str,
    event: str,
    actor: str,
    reason: str = "",
    metadata: dict | None = None,
) -> None:
    cursor.execute(
        """
        INSERT INTO api_key_audit (tenant_id, key_id, event, actor, reason, metadata)
        VALUES (%s, %s, %s, %s, %s, %s::jsonb)
        """,
        (
            tenant_id,
            key_id,
            event,
            actor,
            reason,
            json.dumps(metadata or {}, separators=(",", ":"), sort_keys=True),
        ),
    )


class APIKeyStore:
    """PostgreSQL-backed tenant API key store with rotation grace windows and audit trail."""

    def __init__(self, connection_factory: Callable):
        self.connection_factory = connection_factory

    def create_key(
        self,
        tenant_id: str,
        *,
        label: str = "",
        ttl_seconds: int | None = None,
        actor: str = "admin",
    ) -> dict:
        validate_tenant_id(tenant_id)
        clean_label = _clean_text(label, field="label", max_len=128)
        clean_actor = _clean_text(actor, field="actor", max_len=128, allow_empty=False)
        valid_ttl = (
            _validate_int_range(
                ttl_seconds, field="ttl_seconds", minimum=_MIN_TTL_SECONDS, maximum=_MAX_TTL_SECONDS
            )
            if ttl_seconds is not None
            else None
        )
        key_id, raw_key, key_hash, key_prefix = _generate_api_key()

        with self.connection_factory() as connection, connection.cursor() as cursor:
            set_tenant_context(cursor, tenant_id)
            cursor.execute(
                """
                INSERT INTO tenant_api_keys
                    (key_id, tenant_id, key_hash, key_prefix, label, status, expires_at, created_by)
                VALUES (
                    %s, %s, %s, %s, %s, 'active',
                    CASE WHEN %s::bigint IS NULL THEN NULL
                         ELSE NOW() + make_interval(secs => %s::double precision)
                    END,
                    %s
                )
                RETURNING created_at, expires_at
                """,
                (
                    key_id,
                    tenant_id,
                    key_hash,
                    key_prefix,
                    clean_label,
                    valid_ttl,
                    valid_ttl,
                    clean_actor,
                ),
            )
            created_at, expires_at = cursor.fetchone()
            _record_audit(
                cursor,
                tenant_id=tenant_id,
                key_id=key_id,
                event="created",
                actor=clean_actor,
                reason="initial_issue",
                metadata={"label": clean_label, "ttl_seconds": valid_ttl},
            )

        return {
            "key_id": key_id,
            "tenant_id": tenant_id,
            "api_key": raw_key,
            "key_prefix": key_prefix,
            "label": clean_label,
            "status": "active",
            "created_at": _iso(created_at),
            "expires_at": _iso(expires_at),
            "created_by": clean_actor,
        }

    def authenticate(self, raw_key: str) -> AuthenticatedKey:
        if not isinstance(raw_key, str) or len(raw_key) < _MIN_KEY_LEN:
            raise HTTPException(status_code=401, detail="Invalid API key")

        key_hash = hash_api_key(raw_key)
        authenticated: AuthenticatedKey | None = None

        with self.connection_factory() as connection, connection.cursor() as cursor:
            cursor.execute("SELECT set_config('app.key_hash', %s, true)", (key_hash,))
            cursor.execute(
                """
                SELECT
                    key_id,
                    tenant_id,
                    status,
                    (expires_at IS NOT NULL AND expires_at <= NOW()) AS is_expired,
                    (last_used_at IS NULL OR last_used_at < NOW() - INTERVAL '60 seconds')
                FROM tenant_api_keys
                WHERE key_hash = %s
                """,
                (key_hash,),
            )
            row = cursor.fetchone()
            if row is not None:
                key_id, tenant_id, status, is_expired, touch_last_used = row
                set_tenant_context(cursor, tenant_id)
                if status in ("active", "rotating") and is_expired:
                    cursor.execute(
                        """
                        UPDATE tenant_api_keys
                        SET status = 'expired'
                        WHERE tenant_id = %s
                          AND key_id = %s
                          AND status IN ('active', 'rotating')
                          AND expires_at IS NOT NULL
                          AND expires_at <= NOW()
                        RETURNING key_id
                        """,
                        (tenant_id, key_id),
                    )
                    if cursor.fetchone() is not None:
                        _record_audit(
                            cursor,
                            tenant_id=tenant_id,
                            key_id=key_id,
                            event="expired",
                            actor="system",
                            reason="ttl_elapsed",
                            metadata={"previous_status": status},
                        )
                elif status in ("active", "rotating"):
                    if touch_last_used:
                        cursor.execute(
                            """
                            UPDATE tenant_api_keys
                            SET last_used_at = NOW()
                            WHERE tenant_id = %s
                              AND key_id = %s
                              AND (
                                  last_used_at IS NULL
                                  OR last_used_at < NOW() - INTERVAL '60 seconds'
                              )
                            """,
                            (tenant_id, key_id),
                        )
                    authenticated = AuthenticatedKey(
                        tenant_id=tenant_id, key_id=key_id, status=status
                    )

        if authenticated is None:
            raise HTTPException(status_code=401, detail="Invalid API key")
        return authenticated

    def rotate_key(
        self,
        tenant_id: str,
        key_id: str,
        *,
        grace_seconds: int = 3600,
        ttl_seconds: int | None = None,
        label: str | None = None,
        reason: str = "",
        actor: str = "admin",
    ) -> dict:
        validate_tenant_id(tenant_id)
        _validate_key_id(key_id)
        valid_grace = _validate_int_range(
            grace_seconds, field="grace_seconds", minimum=0, maximum=_MAX_GRACE_SECONDS
        )
        valid_ttl = (
            _validate_int_range(
                ttl_seconds, field="ttl_seconds", minimum=_MIN_TTL_SECONDS, maximum=_MAX_TTL_SECONDS
            )
            if ttl_seconds is not None
            else None
        )
        clean_label = _clean_text(label, field="label", max_len=128) if label is not None else None
        clean_reason = _clean_text(reason, field="reason", max_len=500)
        clean_actor = _clean_text(actor, field="actor", max_len=128, allow_empty=False)

        expired_error = False
        result: dict | None = None

        with self.connection_factory() as connection, connection.cursor() as cursor:
            set_tenant_context(cursor, tenant_id)
            cursor.execute(
                """
                SELECT
                    status,
                    label,
                    expires_at,
                    NOW(),
                    (expires_at IS NOT NULL AND expires_at <= NOW()) AS is_expired
                FROM tenant_api_keys
                WHERE tenant_id = %s AND key_id = %s
                FOR UPDATE
                """,
                (tenant_id, key_id),
            )
            row = cursor.fetchone()
            if row is None:
                raise KeyNotFoundError("API key not found")

            status, current_label, existing_expires_at, db_now, is_expired = row
            if status in ("active", "rotating") and is_expired:
                cursor.execute(
                    """
                    UPDATE tenant_api_keys
                    SET status = 'expired'
                    WHERE tenant_id = %s AND key_id = %s
                    """,
                    (tenant_id, key_id),
                )
                _record_audit(
                    cursor,
                    tenant_id=tenant_id,
                    key_id=key_id,
                    event="expired",
                    actor="system",
                    reason="ttl_elapsed",
                    metadata={"previous_status": status},
                )
                expired_error = True
            elif status == "revoked":
                raise KeyStateError("Cannot rotate a revoked API key")
            elif status == "expired":
                raise KeyStateError("Cannot rotate an expired API key")
            elif status == "rotating":
                raise KeyStateError("Key is already rotating; rotate its replacement key instead")
            else:
                new_key_id, raw_key, key_hash, key_prefix = _generate_api_key()
                effective_label = clean_label if clean_label is not None else current_label
                new_expires_at = (
                    db_now + timedelta(seconds=valid_ttl) if valid_ttl is not None else None
                )
                cursor.execute(
                    """
                    INSERT INTO tenant_api_keys
                        (key_id, tenant_id, key_hash, key_prefix, label, status,
                         rotated_from_key_id, expires_at, created_by)
                    VALUES (%s, %s, %s, %s, %s, 'active', %s, %s, %s)
                    RETURNING created_at, expires_at
                    """,
                    (
                        new_key_id,
                        tenant_id,
                        key_hash,
                        key_prefix,
                        effective_label,
                        key_id,
                        new_expires_at,
                        clean_actor,
                    ),
                )
                new_created_at, stored_new_expires_at = cursor.fetchone()

                if valid_grace > 0:
                    grace_deadline = db_now + timedelta(seconds=valid_grace)
                    old_expires_at = (
                        min(existing_expires_at, grace_deadline)
                        if existing_expires_at is not None
                        else grace_deadline
                    )
                    cursor.execute(
                        """
                        UPDATE tenant_api_keys
                        SET status = 'rotating', expires_at = %s
                        WHERE tenant_id = %s AND key_id = %s
                        RETURNING status, expires_at, revoked_at
                        """,
                        (old_expires_at, tenant_id, key_id),
                    )
                else:
                    cursor.execute(
                        """
                        UPDATE tenant_api_keys
                        SET status = 'revoked', revoked_at = NOW(), revoked_by = %s
                        WHERE tenant_id = %s AND key_id = %s
                        RETURNING status, expires_at, revoked_at
                        """,
                        (clean_actor, tenant_id, key_id),
                    )
                old_status, stored_old_expires_at, old_revoked_at = cursor.fetchone()

                _record_audit(
                    cursor,
                    tenant_id=tenant_id,
                    key_id=key_id,
                    event="rotated",
                    actor=clean_actor,
                    reason=clean_reason or (
                        "grace_period" if valid_grace > 0 else "immediate_cutover"
                    ),
                    metadata={
                        "replaced_by_key_id": new_key_id,
                        "grace_seconds": valid_grace,
                        "old_key_status": old_status,
                        "old_key_expires_at": _iso(stored_old_expires_at),
                    },
                )
                _record_audit(
                    cursor,
                    tenant_id=tenant_id,
                    key_id=new_key_id,
                    event="created",
                    actor=clean_actor,
                    reason="rotation_replacement",
                    metadata={"rotated_from_key_id": key_id, "label": effective_label},
                )
                result = {
                    "new_key": {
                        "key_id": new_key_id,
                        "tenant_id": tenant_id,
                        "api_key": raw_key,
                        "key_prefix": key_prefix,
                        "label": effective_label,
                        "status": "active",
                        "rotated_from_key_id": key_id,
                        "created_at": _iso(new_created_at),
                        "expires_at": _iso(stored_new_expires_at),
                        "created_by": clean_actor,
                    },
                    "previous_key": {
                        "key_id": key_id,
                        "status": old_status,
                        "expires_at": _iso(stored_old_expires_at),
                        "revoked_at": _iso(old_revoked_at),
                    },
                }

        if expired_error:
            raise KeyStateError("Cannot rotate an expired API key")
        assert result is not None
        return result

    def revoke_key(
        self,
        tenant_id: str,
        key_id: str,
        *,
        reason: str = "",
        actor: str = "admin",
    ) -> dict:
        validate_tenant_id(tenant_id)
        _validate_key_id(key_id)
        clean_reason = _clean_text(reason, field="reason", max_len=500)
        clean_actor = _clean_text(actor, field="actor", max_len=128, allow_empty=False)

        with self.connection_factory() as connection, connection.cursor() as cursor:
            set_tenant_context(cursor, tenant_id)
            cursor.execute(
                """
                SELECT status, key_prefix, label, created_at, expires_at
                FROM tenant_api_keys
                WHERE tenant_id = %s AND key_id = %s
                FOR UPDATE
                """,
                (tenant_id, key_id),
            )
            row = cursor.fetchone()
            if row is None:
                raise KeyNotFoundError("API key not found")
            status, key_prefix, label, created_at, expires_at = row
            if status == "revoked":
                raise KeyStateError("API key is already revoked")

            cursor.execute(
                """
                UPDATE tenant_api_keys
                SET status = 'revoked', revoked_at = NOW(), revoked_by = %s
                WHERE tenant_id = %s AND key_id = %s
                RETURNING revoked_at
                """,
                (clean_actor, tenant_id, key_id),
            )
            revoked_at = cursor.fetchone()[0]
            _record_audit(
                cursor,
                tenant_id=tenant_id,
                key_id=key_id,
                event="revoked",
                actor=clean_actor,
                reason=clean_reason or "manual_revocation",
                metadata={"previous_status": status},
            )

        return {
            "key_id": key_id,
            "tenant_id": tenant_id,
            "key_prefix": key_prefix,
            "label": label,
            "status": "revoked",
            "created_at": _iso(created_at),
            "expires_at": _iso(expires_at),
            "revoked_at": _iso(revoked_at),
            "revoked_by": clean_actor,
        }

    def list_keys(self, tenant_id: str, *, include_inactive: bool = True) -> list[dict]:
        validate_tenant_id(tenant_id)
        with self.connection_factory() as connection, connection.cursor() as cursor:
            set_tenant_context(cursor, tenant_id)
            cursor.execute(
                """
                SELECT
                    key_id,
                    tenant_id,
                    key_prefix,
                    label,
                    CASE
                        WHEN status IN ('active', 'rotating')
                             AND expires_at IS NOT NULL
                             AND expires_at <= NOW()
                        THEN 'expired'
                        ELSE status
                    END AS effective_status,
                    rotated_from_key_id,
                    created_at,
                    expires_at,
                    revoked_at,
                    last_used_at,
                    created_by,
                    revoked_by
                FROM tenant_api_keys
                WHERE tenant_id = %s
                ORDER BY created_at DESC, key_id DESC
                """,
                (tenant_id,),
            )
            rows = cursor.fetchall()

        keys = [
            {
                "key_id": key_id,
                "tenant_id": row_tenant,
                "key_prefix": key_prefix,
                "label": label,
                "status": effective_status,
                "rotated_from_key_id": rotated_from_key_id,
                "created_at": _iso(created_at),
                "expires_at": _iso(expires_at),
                "revoked_at": _iso(revoked_at),
                "last_used_at": _iso(last_used_at),
                "created_by": created_by,
                "revoked_by": revoked_by,
            }
            for (
                key_id,
                row_tenant,
                key_prefix,
                label,
                effective_status,
                rotated_from_key_id,
                created_at,
                expires_at,
                revoked_at,
                last_used_at,
                created_by,
                revoked_by,
            ) in rows
            if include_inactive or effective_status in ("active", "rotating")
        ]
        return keys

    def list_audit_events(
        self,
        tenant_id: str,
        *,
        key_id: str | None = None,
        limit: int = 100,
    ) -> list[dict]:
        validate_tenant_id(tenant_id)
        if key_id is not None:
            _validate_key_id(key_id)
        valid_limit = _validate_int_range(limit, field="limit", minimum=1, maximum=500)

        with self.connection_factory() as connection, connection.cursor() as cursor:
            set_tenant_context(cursor, tenant_id)
            cursor.execute(
                """
                SELECT id, tenant_id, key_id, event, actor, reason, metadata, created_at
                FROM api_key_audit
                WHERE tenant_id = %s
                  AND (%s::text IS NULL OR key_id = %s::text)
                ORDER BY created_at DESC, id DESC
                LIMIT %s
                """,
                (tenant_id, key_id, key_id, valid_limit),
            )
            rows = cursor.fetchall()

        return [
            {
                "id": event_id,
                "tenant_id": row_tenant,
                "key_id": row_key_id,
                "event": event,
                "actor": actor,
                "reason": reason,
                "metadata": metadata if isinstance(metadata, dict) else json.loads(metadata),
                "created_at": _iso(created_at),
            }
            for (
                event_id,
                row_tenant,
                row_key_id,
                event,
                actor,
                reason,
                metadata,
                created_at,
            ) in rows
        ]


def load_tenant_keys():
    raw = os.getenv("TENANT_API_KEYS", "")
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError("TENANT_API_KEYS must be valid JSON") from exc
    if not isinstance(data, dict) or not data:
        raise RuntimeError("TENANT_API_KEYS must be a non-empty JSON object")
    for key, tenant in data.items():
        if not isinstance(key, str) or len(key) < _MIN_KEY_LEN:
            raise RuntimeError("Tenant API keys must be at least 24 characters")
        if not isinstance(tenant, str) or not tenant or len(tenant) > 128:
            raise RuntimeError("Tenant IDs must be 1-128 characters")
        if not all(c.isalnum() or c in "_-" for c in tenant):
            raise RuntimeError("Tenant IDs may contain only letters, numbers, '_' and '-'")
    return data


def resolve_tenant(authorization: str | None, key_store: APIKeyStore | None = None) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="A valid bearer API key is required")
    supplied = authorization[7:].strip()
    if len(supplied) < _MIN_KEY_LEN:
        raise HTTPException(status_code=401, detail="Invalid API key")
    matches = [
        tenant
        for key, tenant in load_tenant_keys().items()
        if hmac.compare_digest(key, supplied)
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise HTTPException(status_code=401, detail="Invalid API key")
    if key_store is not None:
        return key_store.authenticate(supplied).tenant_id
    raise HTTPException(status_code=401, detail="Invalid API key")


async def authenticated_tenant(
    request: Request,
    authorization: str | None = Header(default=None),
) -> str:
    key_store = getattr(request.app.state, "key_store", None)
    return resolve_tenant(authorization, key_store=key_store)


async def authenticated_admin(authorization: str | None = Header(default=None)) -> None:
    admin_key = os.getenv("ADMIN_API_KEY", "").strip()
    if not admin_key:
        raise HTTPException(status_code=503, detail="Key management admin API is not configured")
    if len(admin_key) < _MIN_KEY_LEN:
        raise HTTPException(status_code=503, detail="ADMIN_API_KEY must be at least 24 characters")
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="A valid admin bearer API key is required")
    supplied = authorization[7:].strip()
    if not hmac.compare_digest(admin_key, supplied):
        raise HTTPException(status_code=401, detail="Invalid admin API key")
