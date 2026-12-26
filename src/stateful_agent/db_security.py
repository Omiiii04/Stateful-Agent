"""Database tenant context helpers used by RLS-protected queries."""

import re
from typing import Any

_TENANT_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,128}")


def validate_tenant_id(tenant_id: str) -> str:
    if not isinstance(tenant_id, str) or not _TENANT_ID_PATTERN.fullmatch(tenant_id):
        raise ValueError("tenant_id must contain 1-128 letters, numbers, underscores or hyphens")
    return tenant_id


def set_tenant_context(cursor: Any, tenant_id: str) -> None:
    """Set the tenant context for the current transaction only."""
    validated_tenant_id = validate_tenant_id(tenant_id)
    cursor.execute(
        "SELECT set_config('app.tenant_id', %s, true)",
        (validated_tenant_id,),
    )
