BEGIN;

CREATE TABLE IF NOT EXISTS mcp_tool_audit (
    tenant_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL
        CHECK (length(idempotency_key) BETWEEN 16 AND 128),
    tool_name TEXT NOT NULL,
    arguments_hash TEXT NOT NULL CHECK (length(arguments_hash) = 64),
    status TEXT NOT NULL CHECK (status IN ('pending', 'succeeded', 'failed', 'denied')),
    CHECK (status <> 'succeeded' OR result IS NOT NULL),
    result JSONB,
    error_code TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ,
    PRIMARY KEY (tenant_id, idempotency_key)
);

CREATE INDEX IF NOT EXISTS mcp_tool_audit_tenant_created_idx
    ON mcp_tool_audit (tenant_id, created_at DESC);

ALTER TABLE mcp_tool_audit ENABLE ROW LEVEL SECURITY;
ALTER TABLE mcp_tool_audit FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS mcp_tool_audit_tenant_isolation ON mcp_tool_audit;
CREATE POLICY mcp_tool_audit_tenant_isolation ON mcp_tool_audit
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));

GRANT SELECT, INSERT, UPDATE ON TABLE mcp_tool_audit TO agent_app;

COMMIT;
