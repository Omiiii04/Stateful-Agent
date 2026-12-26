"""Per-tenant document-index generations used for cache invalidation."""

from .db_security import set_tenant_context, validate_tenant_id


def bump_tenant_index_generation(cursor, tenant_id: str) -> None:
    set_tenant_context(cursor, tenant_id)
    cursor.execute(
        """
        INSERT INTO tenant_index_state (tenant_id, generation)
        VALUES (%s, 1)
        ON CONFLICT (tenant_id) DO UPDATE SET
            generation = tenant_index_state.generation + 1,
            updated_at = NOW()
        """,
        (tenant_id,),
    )


def get_tenant_index_generation(connection_factory, tenant_id: str) -> int:
    validate_tenant_id(tenant_id)
    with connection_factory() as connection, connection.cursor() as cursor:
        set_tenant_context(cursor, tenant_id)
        cursor.execute(
            "SELECT generation FROM tenant_index_state WHERE tenant_id = %s",
            (tenant_id,),
        )
        row = cursor.fetchone()
    return int(row[0]) if row else 0
