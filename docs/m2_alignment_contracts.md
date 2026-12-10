# Flint — Milestone 2 Alignment Contracts (Lakshmi & Venkatesh)

> **Purpose:** Finalized Day-1 alignment for Sprint 2 (`S2-02` Schema Contract, Catalog Storage Structure in Postgres + `pgvector`, and Retrieval Contract for `schema_context` & `policy_context`) so both tracks can build in parallel with zero rework.

---

## 1. M2 Schema Contract (`S2-02`) & Split

- **Owner:** Lakshmi implements **`S2-02` (`src/flint/schemas.py` + `tests/test_schemas.py`)**; Venkatesh reviews & approves PR.
- **Approved `PipelineSpec` & API Design:**
  - Replace single `source` / `target` with dynamic **`sources: list[SourceEndpoint]` (`min_length=1`)** and **`targets: list[TargetEndpoint]` (`min_length=1`)**.
  - Unique dataset `name` on every source and intermediate transformation output.
  - `TransformationStep` includes `inputs: list[str]` and `output: str | None` with cross-field validation (catches duplicate names, invalid dataset references, and broken dependency order).
  - Independent `TargetEndpoint` with per-target `input`, `write_mode`, and `partition_by`.
  - Replace `dict[str, str]` options with **`KeyValueOption(key: str, value: str)`** (enables OpenAI `strict=True` structured output and fixes Gemini fallback).
  - Introduce **`CodeArtifact`** (`artifact_type`, `code`, `validation`, `repair_attempts`, `used_template=False`).
  - Replace `target_language` with **`artifact_types: list[Literal["pyspark", "sql", "airflow_dag"]] = ["pyspark"]`** on `GeneratePipelineRequest`, plus optional `catalog_tables: list[str] = []` for explicit table hints.
  - On `GeneratePipelineResponse`, expose **`artifacts: dict[str, CodeArtifact]`** (keyed by `"pyspark"`, `"sql"`, `"airflow_dag"`).
  - **Airflow DAG preset style (M2):** Classic `DAG(...)` + `SparkSubmitOperator`.
- **Minimal / Schema-Free Support (Mandatory Rule):**
  - Only `sources` (`min_length=1`) and `targets` (`min_length=1`) are mandatory (no blank source or target).
  - All schema/column details (`transformations`, `columns`, `options`, `partition_by`, `pii_columns`, `schema_context`, `policy_context`) remain **optional** — minimal prompts (e.g., direct `source → target` copy with `transformations: []` and zero catalog DDLs ingested) must work cleanly.

---

## 2. Catalog Storage Structure (Postgres + `pgvector`)

- **Owner:** Venkatesh implements ingestion (**`S2-09`**: `docker/postgres/init.sql` + `src/flint/rag/ingest.py`); Lakshmi reads from these tables in **`S2-04` (`src/flint/rag/retriever.py`)**.

### A. Relational Table: `catalog_tables` (Exact SQL Lookup)
```sql
CREATE TABLE IF NOT EXISTS catalog_tables (
    full_name         TEXT PRIMARY KEY,              -- lowercase e.g. 'sales.orders'
    db_name           TEXT NOT NULL DEFAULT 'default',
    table_name        TEXT NOT NULL,                 -- indexed for short-name lookup
    dialect           TEXT NOT NULL DEFAULT 'spark', -- spark | hive | postgres | snowflake
    columns_json      JSONB NOT NULL DEFAULT '[]'::jsonb,
    -- columns_json items: {"name": str, "data_type": str|null, "nullable": bool, "is_pii": bool, "comment": str|null}
    partition_columns JSONB NOT NULL DEFAULT '[]'::jsonb,
    raw_ddl           TEXT NOT NULL DEFAULT '',
    description       TEXT NOT NULL DEFAULT '',
    source_file       TEXT NOT NULL DEFAULT '',
    content_hash      TEXT NOT NULL,                 -- SHA-256 for idempotent re-ingestion
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_catalog_tables_table_name ON catalog_tables (table_name);
```

### B. Relational Table: `catalog_policies` (Exact Policy Lookup + M3 Reuse)
```sql
CREATE TABLE IF NOT EXISTS catalog_policies (
    policy_id     TEXT PRIMARY KEY,                  -- e.g. 'POL-PII-001'
    title         TEXT NOT NULL,
    category      TEXT NOT NULL,                     -- pii | partitioning | naming | security
    severity      TEXT NOT NULL DEFAULT 'WARN',      -- INFO | WARN | BLOCK
    body          TEXT NOT NULL,
    source_file   TEXT NOT NULL DEFAULT '',
    content_hash  TEXT NOT NULL,                     -- SHA-256 for idempotent re-ingestion
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
```

### C. Vector Store (`langchain-postgres` `PGVector`, collection = `settings.vector_collection_name` = `"flint_catalog"`)
- **DDL document metadata:**
  ```json
  {
    "doc_type": "ddl",
    "full_name": "sales.orders",
    "db_name": "sales",
    "table_name": "orders",
    "dialect": "spark",
    "content_hash": "<sha256>"
  }
  ```
- **Policy document metadata:**
  ```json
  {
    "doc_type": "policy",
    "policy_id": "POL-PII-001",
    "title": "Mask PII columns before curated/gold write",
    "category": "pii",
    "severity": "BLOCK",
    "content_hash": "<sha256>"
  }
  ```
- Retriever filters `PGVector` cleanly via `filter={"doc_type": "ddl"}` vs. `filter={"doc_type": "policy"}` and runs exact SQL against `catalog_tables`.

---

## 3. Retrieval Contract (`schema_context` & `policy_context`)

- **Typed Pydantic Models** *(defined in `src/flint/schemas.py` or `src/flint/rag/models.py`)*:
  - `ColumnSchema(name: str, data_type: str | None = None, nullable: bool = True, is_pii: bool = False, comment: str | None = None)`
  - `TableSchema(full_name: str, dialect: str = "spark", columns: list[ColumnSchema] = [], partition_columns: list[str] = [], raw_ddl: str = "", match_type: Literal["exact", "vector"] = "exact")`
  - `PolicyRule(policy_id: str, title: str, category: str, severity: Literal["INFO", "WARN", "BLOCK"] = "WARN", body: str)`
- **In `PipelineState`:**
  - `schema_context: list[TableSchema] = []` *(exact SQL matches first, deduplicated with top-K vector hits)*
  - `policy_context: list[PolicyRule] = []` *(top-K relevant org policies)*
- **Graceful Minimal-Mode Behavior (`S2-04` & `S2-06`):**
  - If the catalog is empty or the prompt targets raw file paths / uncataloged tables, `retrieve_context` returns `schema_context=[]` and `policy_context=[]` without error.
  - `sqlglot` (`S2-06`) validates **SQL syntax only** when `schema_context` has no matching `TableSchema`, and enforces strict column-existence verification only when a matching `TableSchema` was retrieved.

---

## Next Parallel Steps Once Confirmed
- **Lakshmi:** Implement `S2-02` (`schemas.py` + `test_schemas.py`), then `S2-04`–`S2-08` (Hybrid Retriever, M2 prompts, `sqlglot`/Airflow validators, `Send()` parallel graph, M2 golden tests).
- **Venkatesh:** Implement `docker/postgres/init.sql` + `S2-09`–`S2-12` (`sqlglot` DDL/policy ingestion + sample `data/catalog/`, `typer` CLI & catalog APIs, `jinja2` preset templates, multi-artifact + SSE `/generate/stream` & `/history` routes).
