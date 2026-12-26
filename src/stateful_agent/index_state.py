"""Per-tenant document-index generations used for cache invalidation."""


def ensure_tenant_index_state_schema(connection) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS tenant_index_state (
                tenant_id TEXT PRIMARY KEY,
                generation BIGINT NOT NULL DEFAULT 0 CHECK (generation >= 0),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            """
        )


def bump_tenant_index_generation(cursor, tenant_id: str) -> None:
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
    with connection_factory() as connection, connection.cursor() as cursor:
        cursor.execute(
            "SELECT generation FROM tenant_index_state WHERE tenant_id = %s",
            (tenant_id,),
        )
        row = cursor.fetchone()
    return int(row[0]) if row else 0
