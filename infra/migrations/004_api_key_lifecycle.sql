BEGIN;

CREATE TABLE IF NOT EXISTS tenant_api_keys (
    key_id TEXT PRIMARY KEY
        CHECK (key_id ~ '^[A-Za-z0-9_-]{8,64}$'),
    tenant_id TEXT NOT NULL
        CHECK (tenant_id ~ '^[A-Za-z0-9_-]{1,128}$'),
    key_hash TEXT NOT NULL UNIQUE
        CHECK (key_hash ~ '^[0-9a-f]{64}$'),
    key_prefix TEXT NOT NULL
        CHECK (length(key_prefix) BETWEEN 6 AND 24),
    label TEXT NOT NULL DEFAULT ''
        CHECK (length(label) <= 128),
    status TEXT NOT NULL
        CHECK (status IN ('active', 'rotating', 'expired', 'revoked')),
    rotated_from_key_id TEXT REFERENCES tenant_api_keys(key_id),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at TIMESTAMPTZ,
    revoked_at TIMESTAMPTZ,
    last_used_at TIMESTAMPTZ,
    created_by TEXT NOT NULL DEFAULT 'system'
        CHECK (length(created_by) BETWEEN 1 AND 128),
    revoked_by TEXT
        CHECK (revoked_by IS NULL OR length(revoked_by) BETWEEN 1 AND 128),
    CHECK (status <> 'rotating' OR expires_at IS NOT NULL),
    CHECK (status <> 'revoked' OR revoked_at IS NOT NULL)
);

CREATE INDEX IF NOT EXISTS tenant_api_keys_tenant_created_idx
    ON tenant_api_keys (tenant_id, created_at DESC);

ALTER TABLE tenant_api_keys ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenant_api_keys FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_api_keys_tenant_isolation ON tenant_api_keys;
CREATE POLICY tenant_api_keys_tenant_isolation ON tenant_api_keys
    USING (
        tenant_id = current_setting('app.tenant_id', true)
        OR (
            current_setting('app.key_hash', true) ~ '^[0-9a-f]{64}$'
            AND key_hash = current_setting('app.key_hash', true)
        )
    )
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));

CREATE TABLE IF NOT EXISTS api_key_audit (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tenant_id TEXT NOT NULL
        CHECK (tenant_id ~ '^[A-Za-z0-9_-]{1,128}$'),
    key_id TEXT NOT NULL REFERENCES tenant_api_keys(key_id),
    event TEXT NOT NULL
        CHECK (event IN ('created', 'rotated', 'revoked', 'expired')),
    actor TEXT NOT NULL
        CHECK (length(actor) BETWEEN 1 AND 128),
    reason TEXT NOT NULL DEFAULT ''
        CHECK (length(reason) <= 500),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS api_key_audit_tenant_created_idx
    ON api_key_audit (tenant_id, created_at DESC, id DESC);

CREATE INDEX IF NOT EXISTS api_key_audit_key_created_idx
    ON api_key_audit (tenant_id, key_id, created_at DESC, id DESC);

ALTER TABLE api_key_audit ENABLE ROW LEVEL SECURITY;
ALTER TABLE api_key_audit FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS api_key_audit_tenant_isolation ON api_key_audit;
CREATE POLICY api_key_audit_tenant_isolation ON api_key_audit
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));

GRANT SELECT, INSERT, UPDATE ON TABLE tenant_api_keys TO agent_app;
GRANT SELECT, INSERT ON TABLE api_key_audit TO agent_app;
GRANT USAGE, SELECT ON SEQUENCE api_key_audit_id_seq TO agent_app;

COMMIT;
