import json
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

import pytest
from fastapi import HTTPException

from stateful_agent.tenancy import (
    APIKeyStore,
    KeyNotFoundError,
    KeyStateError,
    hash_api_key,
    load_tenant_keys,
    resolve_tenant,
)


class FakeCursor:
    def __init__(self, db):
        self.db = db
        self.local_tenant = None
        self.local_key_hash = None
        self._rows = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, statement, params=()):
        sql = " ".join(statement.split())
        if sql.startswith("SELECT set_config('app.tenant_id'"):
            self.local_tenant = params[0]
            self._rows = [(params[0],)]
            return
        if sql.startswith("SELECT set_config('app.key_hash'"):
            self.local_key_hash = params[0]
            self._rows = [(params[0],)]
            return

        if sql.startswith("INSERT INTO tenant_api_keys"):
            if "VALUES ( %s, %s, %s, %s, %s, 'active', CASE" in sql:
                (
                    key_id,
                    tenant_id,
                    key_hash,
                    key_prefix,
                    label,
                    ttl_seconds,
                    _ttl_dup,
                    created_by,
                ) = params
                assert self.local_tenant == tenant_id
                created_at = self.db.now
                expires_at = (
                    created_at + timedelta(seconds=ttl_seconds)
                    if ttl_seconds is not None
                    else None
                )
                rotated_from = None
            else:
                (
                    key_id,
                    tenant_id,
                    key_hash,
                    key_prefix,
                    label,
                    rotated_from,
                    expires_at,
                    created_by,
                ) = params
                assert self.local_tenant == tenant_id
                created_at = self.db.now
            self.db.keys[key_id] = {
                "key_id": key_id,
                "tenant_id": tenant_id,
                "key_hash": key_hash,
                "key_prefix": key_prefix,
                "label": label,
                "status": "active",
                "rotated_from_key_id": rotated_from,
                "created_at": created_at,
                "expires_at": expires_at,
                "revoked_at": None,
                "last_used_at": None,
                "created_by": created_by,
                "revoked_by": None,
            }
            self._rows = [(created_at, expires_at)]
            return

        if sql.startswith("INSERT INTO api_key_audit"):
            tenant_id, key_id, event, actor, reason, metadata_json = params
            assert self.local_tenant == tenant_id
            self.db.next_audit_id += 1
            self.db.audit.append(
                {
                    "id": self.db.next_audit_id,
                    "tenant_id": tenant_id,
                    "key_id": key_id,
                    "event": event,
                    "actor": actor,
                    "reason": reason,
                    "metadata": json.loads(metadata_json),
                    "created_at": self.db.now,
                }
            )
            self._rows = []
            return

        if "FROM tenant_api_keys WHERE key_hash = %s" in sql:
            key_hash = params[0]
            assert self.local_key_hash == key_hash
            match = next((k for k in self.db.keys.values() if k["key_hash"] == key_hash), None)
            if match is None:
                self._rows = []
            else:
                is_expired = (
                    match["expires_at"] is not None and match["expires_at"] <= self.db.now
                )
                touch = (
                    match["last_used_at"] is None
                    or match["last_used_at"] < self.db.now - timedelta(seconds=60)
                )
                self._rows = [
                    (match["key_id"], match["tenant_id"], match["status"], is_expired, touch)
                ]
            return

        if sql.startswith("UPDATE tenant_api_keys SET status = 'expired'"):
            if "AND status IN ('active', 'rotating')" in sql:
                tenant_id, key_id = params
                assert self.local_tenant == tenant_id
                rec = self.db.keys.get(key_id)
                if (
                    rec
                    and rec["tenant_id"] == tenant_id
                    and rec["status"] in ("active", "rotating")
                    and rec["expires_at"] is not None
                    and rec["expires_at"] <= self.db.now
                ):
                    rec["status"] = "expired"
                    self._rows = [(key_id,)]
                else:
                    self._rows = []
            else:
                tenant_id, key_id = params
                assert self.local_tenant == tenant_id
                rec = self.db.keys[key_id]
                rec["status"] = "expired"
                self._rows = []
            return

        if sql.startswith("UPDATE tenant_api_keys SET last_used_at = NOW()"):
            tenant_id, key_id = params
            assert self.local_tenant == tenant_id
            rec = self.db.keys[key_id]
            rec["last_used_at"] = self.db.now
            self._rows = []
            return

        if "FROM tenant_api_keys WHERE tenant_id = %s AND key_id = %s FOR UPDATE" in sql:
            tenant_id, key_id = params
            assert self.local_tenant == tenant_id
            rec = self.db.keys.get(key_id)
            if rec is None or rec["tenant_id"] != tenant_id:
                self._rows = []
            elif "is_expired" in sql:
                is_expired = rec["expires_at"] is not None and rec["expires_at"] <= self.db.now
                self._rows = [
                    (rec["status"], rec["label"], rec["expires_at"], self.db.now, is_expired)
                ]
            else:
                self._rows = [
                    (
                        rec["status"],
                        rec["key_prefix"],
                        rec["label"],
                        rec["created_at"],
                        rec["expires_at"],
                    )
                ]
            return

        if sql.startswith("UPDATE tenant_api_keys SET status = 'rotating'"):
            old_expires_at, tenant_id, key_id = params
            assert self.local_tenant == tenant_id
            rec = self.db.keys[key_id]
            rec["status"] = "rotating"
            rec["expires_at"] = old_expires_at
            self._rows = [(rec["status"], rec["expires_at"], rec["revoked_at"])]
            return

        if sql.startswith("UPDATE tenant_api_keys SET status = 'revoked'"):
            actor, tenant_id, key_id = params
            assert self.local_tenant == tenant_id
            rec = self.db.keys[key_id]
            rec["status"] = "revoked"
            rec["revoked_at"] = self.db.now
            rec["revoked_by"] = actor
            if "RETURNING status" in sql:
                self._rows = [(rec["status"], rec["expires_at"], rec["revoked_at"])]
            else:
                self._rows = [(rec["revoked_at"],)]
            return

        if "FROM tenant_api_keys WHERE tenant_id = %s ORDER BY" in sql:
            tenant_id = params[0]
            assert self.local_tenant == tenant_id
            items = [k for k in self.db.keys.values() if k["tenant_id"] == tenant_id]
            items.sort(key=lambda item: (item["created_at"], item["key_id"]), reverse=True)
            rows = []
            for rec in items:
                eff = (
                    "expired"
                    if rec["status"] in ("active", "rotating")
                    and rec["expires_at"] is not None
                    and rec["expires_at"] <= self.db.now
                    else rec["status"]
                )
                rows.append(
                    (
                        rec["key_id"],
                        rec["tenant_id"],
                        rec["key_prefix"],
                        rec["label"],
                        eff,
                        rec["rotated_from_key_id"],
                        rec["created_at"],
                        rec["expires_at"],
                        rec["revoked_at"],
                        rec["last_used_at"],
                        rec["created_by"],
                        rec["revoked_by"],
                    )
                )
            self._rows = rows
            return

        if "FROM api_key_audit WHERE tenant_id = %s" in sql:
            tenant_id, key_id, _key_id_dup, limit = params
            assert self.local_tenant == tenant_id
            events = [
                e
                for e in self.db.audit
                if e["tenant_id"] == tenant_id and (key_id is None or e["key_id"] == key_id)
            ]
            events.sort(key=lambda item: (item["created_at"], item["id"]), reverse=True)
            self._rows = [
                (
                    e["id"],
                    e["tenant_id"],
                    e["key_id"],
                    e["event"],
                    e["actor"],
                    e["reason"],
                    e["metadata"],
                    e["created_at"],
                )
                for e in events[:limit]
            ]
            return

        raise AssertionError(f"Unexpected SQL: {sql}")

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)


class FakeKeyDB:
    def __init__(self):
        self.now = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)
        self.keys = {}
        self.audit = []
        self.next_audit_id = 0

    def advance(self, seconds: int):
        self.now += timedelta(seconds=seconds)

    @contextmanager
    def connection(self):
        cursor_obj = FakeCursor(self)

        class Conn:
            def cursor(self_inner):
                return cursor_obj

        yield Conn()


def test_valid_tenant_key_mapping(monkeypatch):
    expected = {"a" * 32: "tenant_a"}
    monkeypatch.setenv("TENANT_API_KEYS", json.dumps(expected))
    assert load_tenant_keys() == expected


@pytest.mark.parametrize(
    "raw", ["not-json", "[]", '{"short":"tenant"}', '{"' + "a" * 32 + '":""}']
)
def test_invalid_tenant_key_configuration(raw, monkeypatch):
    monkeypatch.setenv("TENANT_API_KEYS", raw)
    with pytest.raises(RuntimeError):
        load_tenant_keys()


def test_bearer_key_resolves_tenant(monkeypatch):
    monkeypatch.setenv("TENANT_API_KEYS", json.dumps({"a" * 32: "tenant_a"}))
    assert resolve_tenant("Bearer " + "a" * 32) == "tenant_a"
    with pytest.raises(HTTPException):
        resolve_tenant("Bearer " + "b" * 32)


def test_missing_bearer_is_rejected():
    with pytest.raises(HTTPException):
        resolve_tenant(None)


def test_key_store_create_authenticate_rotate_and_audit(monkeypatch):
    monkeypatch.delenv("TENANT_API_KEYS", raising=False)
    db = FakeKeyDB()
    store = APIKeyStore(db.connection)

    issued = store.create_key("tenant_a", label="primary", ttl_seconds=7200, actor="ops:alice")
    raw_first = issued["api_key"]
    assert raw_first.startswith("sa_")
    assert len(raw_first) >= 24
    assert db.keys[issued["key_id"]]["key_hash"] == hash_api_key(raw_first)
    assert resolve_tenant(f"Bearer {raw_first}", key_store=store) == "tenant_a"

    db.advance(100)
    rotated = store.rotate_key(
        "tenant_a",
        issued["key_id"],
        grace_seconds=600,
        reason="scheduled_rotation",
        actor="ops:bob",
    )
    raw_second = rotated["new_key"]["api_key"]
    assert rotated["previous_key"]["status"] == "rotating"
    assert rotated["new_key"]["rotated_from_key_id"] == issued["key_id"]

    # Both rotating and active replacement keys authenticate during the grace window.
    assert store.authenticate(raw_first).status == "rotating"
    assert store.authenticate(raw_second).status == "active"

    # Rotating an already-rotating key fails closed.
    with pytest.raises(KeyStateError):
        store.rotate_key("tenant_a", issued["key_id"])

    # Once grace expires, old key transitions to expired once and stays rejected.
    db.advance(601)
    with pytest.raises(HTTPException) as exc_info:
        store.authenticate(raw_first)
    assert exc_info.value.status_code == 401
    assert db.keys[issued["key_id"]]["status"] == "expired"

    # Repeated auth attempts with expired key do not append duplicate expired events.
    with pytest.raises(HTTPException):
        store.authenticate(raw_first)

    events = store.list_audit_events("tenant_a")
    assert [e["event"] for e in events] == ["expired", "created", "rotated", "created"]
    assert store.authenticate(raw_second).tenant_id == "tenant_a"


def test_key_store_immediate_rotation_revocation_and_ttl_cap():
    db = FakeKeyDB()
    store = APIKeyStore(db.connection)

    # Active key has 300s TTL; rotating with 3600s grace must not extend past 300s.
    short_ttl = store.create_key("tenant_a", ttl_seconds=300)
    rotated = store.rotate_key("tenant_a", short_ttl["key_id"], grace_seconds=3600)
    assert db.keys[short_ttl["key_id"]]["expires_at"] == db.now + timedelta(seconds=300)

    # Immediate rotation (grace_seconds=0) revokes the old key immediately.
    new_key = rotated["new_key"]
    immediate = store.rotate_key("tenant_a", new_key["key_id"], grace_seconds=0)
    assert immediate["previous_key"]["status"] == "revoked"
    with pytest.raises(HTTPException):
        store.authenticate(new_key["api_key"])

    # Explicit revocation works and rejects double revocation or cross-tenant key access.
    final_key = immediate["new_key"]
    revoked = store.revoke_key("tenant_a", final_key["key_id"], reason="incident", actor="sec")
    assert revoked["status"] == "revoked"
    with pytest.raises(HTTPException):
        store.authenticate(final_key["api_key"])
    with pytest.raises(KeyStateError):
        store.revoke_key("tenant_a", final_key["key_id"])
    with pytest.raises(KeyNotFoundError):
        store.revoke_key("tenant_b", final_key["key_id"])

    assert [k["key_id"] for k in store.list_keys("tenant_a", include_inactive=False)] == [
        short_ttl["key_id"]
    ]
    db.advance(301)
    assert store.list_keys("tenant_a", include_inactive=False) == []
    assert len(store.list_keys("tenant_a", include_inactive=True)) == 3
    assert [
        e["event"] for e in store.list_audit_events("tenant_a", key_id=final_key["key_id"])
    ] == ["revoked", "created"]
