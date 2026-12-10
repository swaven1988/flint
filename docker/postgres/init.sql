-- Enable pgvector extension for Flint M2 Hybrid Schema RAG
CREATE EXTENSION IF NOT EXISTS vector;

-- Relational catalog table for exact SQL schema lookup (S2-09 writes, S2-04 reads)
CREATE TABLE IF NOT EXISTS catalog_tables (
    full_name         TEXT PRIMARY KEY,
    db_name           TEXT NOT NULL DEFAULT 'default',
    table_name        TEXT NOT NULL,
    dialect           TEXT NOT NULL DEFAULT 'spark',
    columns_json      JSONB NOT NULL DEFAULT '[]'::jsonb,
    partition_columns JSONB NOT NULL DEFAULT '[]'::jsonb,
    raw_ddl           TEXT NOT NULL DEFAULT '',
    description       TEXT NOT NULL DEFAULT '',
    source_file       TEXT NOT NULL DEFAULT '',
    content_hash      TEXT NOT NULL,
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_catalog_tables_table_name
    ON catalog_tables (table_name);

-- Relational catalog table for org policies (M2 RAG + M3 policy_gate reuse)
CREATE TABLE IF NOT EXISTS catalog_policies (
    policy_id     TEXT PRIMARY KEY,
    title         TEXT NOT NULL,
    category      TEXT NOT NULL,
    severity      TEXT NOT NULL DEFAULT 'WARN',
    body          TEXT NOT NULL,
    source_file   TEXT NOT NULL DEFAULT '',
    content_hash  TEXT NOT NULL,
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
