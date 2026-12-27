BEGIN;

DO $$
DECLARE table_name TEXT;
BEGIN
    FOREACH table_name IN ARRAY ARRAY['checkpoints', 'checkpoint_blobs', 'checkpoint_writes']
    LOOP
        IF to_regclass(format('public.%I', table_name)) IS NULL THEN
            RAISE EXCEPTION 'LangGraph checkpoint table public.% does not exist; run PostgresSaver.setup() first', table_name;
        END IF;
    END LOOP;
END
$$;

ALTER TABLE public.checkpoints ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.checkpoints FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS checkpoints_tenant_isolation ON public.checkpoints;
CREATE POLICY checkpoints_tenant_isolation ON public.checkpoints
    USING (split_part(thread_id, ':', 1) = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (split_part(thread_id, ':', 1) = NULLIF(current_setting('app.tenant_id', true), ''));

ALTER TABLE public.checkpoint_blobs ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.checkpoint_blobs FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS checkpoint_blobs_tenant_isolation ON public.checkpoint_blobs;
CREATE POLICY checkpoint_blobs_tenant_isolation ON public.checkpoint_blobs
    USING (split_part(thread_id, ':', 1) = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (split_part(thread_id, ':', 1) = NULLIF(current_setting('app.tenant_id', true), ''));

ALTER TABLE public.checkpoint_writes ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.checkpoint_writes FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS checkpoint_writes_tenant_isolation ON public.checkpoint_writes;
CREATE POLICY checkpoint_writes_tenant_isolation ON public.checkpoint_writes
    USING (split_part(thread_id, ':', 1) = NULLIF(current_setting('app.tenant_id', true), ''))
    WITH CHECK (split_part(thread_id, ':', 1) = NULLIF(current_setting('app.tenant_id', true), ''));

CREATE INDEX IF NOT EXISTS checkpoints_tenant_thread_idx ON public.checkpoints ((split_part(thread_id, ':', 1)));
CREATE INDEX IF NOT EXISTS checkpoint_blobs_tenant_thread_idx ON public.checkpoint_blobs ((split_part(thread_id, ':', 1)));
CREATE INDEX IF NOT EXISTS checkpoint_writes_tenant_thread_idx ON public.checkpoint_writes ((split_part(thread_id, ':', 1)));

GRANT SELECT, INSERT, UPDATE, DELETE
    ON TABLE public.checkpoints, public.checkpoint_blobs, public.checkpoint_writes TO agent_app;

COMMIT;
