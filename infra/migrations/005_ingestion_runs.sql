BEGIN;

CREATE TABLE IF NOT EXISTS ingestion_runs (
    run_id UUID PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    source_name TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('indexed', 'unchanged', 'failed')),
    pages_processed INTEGER NOT NULL DEFAULT 0 CHECK (pages_processed >= 0),
    ocr_pages INTEGER NOT NULL DEFAULT 0 CHECK (ocr_pages >= 0),
    chunks INTEGER NOT NULL DEFAULT 0 CHECK (chunks >= 0),
    bytes_processed BIGINT NOT NULL DEFAULT 0 CHECK (bytes_processed >= 0),
    duration_ms DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (duration_ms >= 0),
    error_code TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE ingestion_runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE ingestion_runs FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS ingestion_runs_tenant_isolation ON ingestion_runs;
CREATE POLICY ingestion_runs_tenant_isolation ON ingestion_runs
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));

CREATE INDEX IF NOT EXISTS ingestion_runs_tenant_created_idx
    ON ingestion_runs (tenant_id, created_at DESC);
GRANT SELECT, INSERT ON TABLE ingestion_runs TO agent_app;

COMMIT;
