"""Bearer API-key authentication mapped to trusted tenant identities."""
import hmac
import json
import os

from fastapi import Header, HTTPException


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
        if not isinstance(key, str) or len(key) < 24:
            raise RuntimeError("Tenant API keys must be at least 24 characters")
        if not isinstance(tenant, str) or not tenant or len(tenant) > 128:
            raise RuntimeError("Tenant IDs must be 1-128 characters")
        if not all(c.isalnum() or c in "_-" for c in tenant):
            raise RuntimeError("Tenant IDs may contain only letters, numbers, '_' and '-'")
    return data


def resolve_tenant(authorization: str | None) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="A valid bearer API key is required")
    supplied = authorization[7:].strip()
    matches = [tenant for key, tenant in load_tenant_keys().items()
               if hmac.compare_digest(key, supplied)]
    if len(matches) != 1:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return matches[0]


async def authenticated_tenant(authorization: str | None = Header(default=None)) -> str:
    return resolve_tenant(authorization)
