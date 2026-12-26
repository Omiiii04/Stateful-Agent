BEGIN;

CREATE TABLE IF NOT EXISTS tenant_index_state (
    tenant_id TEXT PRIMARY KEY,
    generation BIGINT NOT NULL DEFAULT 0 CHECK (generation >= 0),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE documents FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS documents_tenant_isolation ON documents;
CREATE POLICY documents_tenant_isolation ON documents
    USING (metadata ->> 'tenant_id' = current_setting('app.tenant_id', true))
    WITH CHECK (metadata ->> 'tenant_id' = current_setting('app.tenant_id', true));

ALTER TABLE ingestion_sources ENABLE ROW LEVEL SECURITY;
ALTER TABLE ingestion_sources FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS ingestion_sources_tenant_isolation ON ingestion_sources;
CREATE POLICY ingestion_sources_tenant_isolation ON ingestion_sources
    USING (
        split_part(source_path, '::', 1) = current_setting('app.tenant_id', true)
    )
    WITH CHECK (
        split_part(source_path, '::', 1) = current_setting('app.tenant_id', true)
    );

ALTER TABLE tenant_index_state ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenant_index_state FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_index_state_tenant_isolation ON tenant_index_state;
CREATE POLICY tenant_index_state_tenant_isolation ON tenant_index_state
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));

CREATE INDEX IF NOT EXISTS documents_tenant_id_idx
    ON documents ((metadata ->> 'tenant_id'));
CREATE INDEX IF NOT EXISTS ingestion_sources_tenant_prefix_idx
    ON ingestion_sources ((split_part(source_path, '::', 1)));

-- The existing LangGraph checkpoint tables predate the restricted app role.
-- Transfer them so PostgresSaver.setup() can apply its own schema migrations.
ALTER TABLE IF EXISTS public.checkpoints OWNER TO agent_app;
ALTER TABLE IF EXISTS public.checkpoint_blobs OWNER TO agent_app;
ALTER TABLE IF EXISTS public.checkpoint_writes OWNER TO agent_app;
ALTER TABLE IF EXISTS public.checkpoint_migrations OWNER TO agent_app;

GRANT USAGE, CREATE ON SCHEMA public TO agent_app;
GRANT SELECT, INSERT, UPDATE, DELETE
    ON TABLE documents, ingestion_sources, tenant_index_state TO agent_app;

COMMIT;
