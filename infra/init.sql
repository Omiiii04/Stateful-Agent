CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS documents (
 id TEXT PRIMARY KEY, source TEXT NOT NULL, content TEXT NOT NULL,
 metadata JSONB NOT NULL DEFAULT '{}'::jsonb, embedding VECTOR(384),
 created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS documents_metadata_idx ON documents USING GIN(metadata);
