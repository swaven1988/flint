from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import psycopg
import sqlglot
import yaml
from langchain_core.documents import Document
from sqlglot import exp

from flint.config import settings

Dialect = Literal["spark", "hive", "postgres", "snowflake"]
PolicyCategory = Literal["pii", "partitioning", "naming", "security"]
PolicySeverity = Literal["INFO", "WARN", "BLOCK"]

_PII_NAME_PATTERNS = (
    re.compile(r"(^|_)(email|e_mail)(_|$)", re.IGNORECASE),
    re.compile(r"(^|_)(phone|mobile|tel)(_|$)", re.IGNORECASE),
    re.compile(r"(^|_)(ssn|social_security|tax_id|pan|aadhaar)(_|$)", re.IGNORECASE),
    re.compile(r"(^|_)(credit_card|card_number|iban|bank_account)(_|$)", re.IGNORECASE),
    re.compile(r"(^|_)(dob|date_of_birth|passport|address)(_|$)", re.IGNORECASE),
)

_ALLOWED_CATEGORIES = {"pii", "partitioning", "naming", "security"}
_ALLOWED_SEVERITIES = {"INFO", "WARN", "BLOCK"}

_INIT_SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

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
"""


@dataclass(frozen=True)
class ParsedColumn:
    name: str
    data_type: str | None = None
    nullable: bool = True
    is_pii: bool = False
    comment: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "data_type": self.data_type,
            "nullable": self.nullable,
            "is_pii": self.is_pii,
            "comment": self.comment,
        }


@dataclass(frozen=True)
class ParsedTable:
    full_name: str
    db_name: str
    table_name: str
    dialect: Dialect
    columns: list[ParsedColumn]
    partition_columns: list[str]
    raw_ddl: str
    description: str = ""
    source_file: str = ""
    content_hash: str = ""


@dataclass(frozen=True)
class ParsedPolicy:
    policy_id: str
    title: str
    category: PolicyCategory
    severity: PolicySeverity
    body: str
    source_file: str = ""
    content_hash: str = ""


@dataclass
class IngestSummary:
    tables_ingested: int = 0
    tables_skipped: int = 0
    policies_ingested: int = 0
    policies_skipped: int = 0
    errors: list[str] = field(default_factory=list)


class VectorStoreWriter(Protocol):
    def add_documents(
        self,
        documents: list[Document],
        *,
        ids: list[str] | None = None,
    ) -> Any: ...


def compute_content_hash(content: str) -> str:
    """Compute a deterministic SHA-256 hex digest for idempotent re-ingestion."""
    normalized = content.strip().replace("\r\n", "\n")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _detect_pii(column_name: str, comment: str | None) -> bool:
    if comment and re.search(r"\bpii\b", comment, re.IGNORECASE):
        return True
    return any(pattern.search(column_name) for pattern in _PII_NAME_PATTERNS)


def _extract_column_meta(col_def: exp.ColumnDef, dialect: str) -> ParsedColumn:
    name = col_def.name.strip()
    kind = col_def.args.get("kind")
    data_type = kind.sql(dialect=dialect) if kind is not None else None

    nullable = True
    comment: str | None = None
    for constraint in col_def.args.get("constraints") or []:
        c_kind = constraint.args.get("kind")
        if isinstance(c_kind, exp.NotNullColumnConstraint):
            nullable = False
        elif isinstance(c_kind, exp.CommentColumnConstraint):
            comment = c_kind.this.name if c_kind.this is not None else None

    is_pii = _detect_pii(name, comment)
    return ParsedColumn(
        name=name,
        data_type=data_type,
        nullable=nullable,
        is_pii=is_pii,
        comment=comment,
    )


def parse_ddl_text(
    ddl_text: str,
    *,
    dialect: Dialect = "spark",
    source_file: str = "",
) -> list[ParsedTable]:
    """Parse one or more CREATE TABLE statements using sqlglot into ParsedTable records."""
    statements = sqlglot.parse(ddl_text, read=dialect)
    tables: list[ParsedTable] = []

    for stmt in statements:
        if not isinstance(stmt, exp.Create):
            continue
        if (stmt.args.get("kind") or "").upper() != "TABLE":
            continue

        schema_expr = stmt.this
        table_expr = schema_expr.this if isinstance(schema_expr, exp.Schema) else schema_expr
        if not isinstance(table_expr, exp.Table):
            continue

        table_name = table_expr.name.strip().lower()
        db_name = (table_expr.db or "default").strip().lower()
        full_name = f"{db_name}.{table_name}"

        columns: list[ParsedColumn] = []
        if isinstance(schema_expr, exp.Schema):
            for col in schema_expr.expressions:
                if isinstance(col, exp.ColumnDef):
                    columns.append(_extract_column_meta(col, dialect=dialect))

        partition_columns: list[str] = []
        description = ""
        props = stmt.args.get("properties")
        if isinstance(props, exp.Properties):
            for prop in props.expressions:
                if isinstance(prop, exp.PartitionedByProperty):
                    part_schema = prop.this
                    part_items = (
                        part_schema.expressions
                        if isinstance(part_schema, exp.Schema)
                        else [part_schema]
                    )
                    for item in part_items:
                        if isinstance(item, exp.ColumnDef):
                            col_meta = _extract_column_meta(item, dialect=dialect)
                            partition_columns.append(col_meta.name)
                            if all(c.name != col_meta.name for c in columns):
                                columns.append(col_meta)
                        elif isinstance(item, (exp.Column, exp.Identifier)):
                            col_name = item.name.strip()
                            if col_name:
                                partition_columns.append(col_name)
                elif isinstance(prop, exp.SchemaCommentProperty) and prop.this is not None:
                    description = prop.this.name.strip()

        raw_stmt = stmt.sql(dialect=dialect, pretty=True)
        tables.append(
            ParsedTable(
                full_name=full_name,
                db_name=db_name,
                table_name=table_name,
                dialect=dialect,
                columns=columns,
                partition_columns=partition_columns,
                raw_ddl=raw_stmt,
                description=description,
                source_file=source_file,
                content_hash=compute_content_hash(raw_stmt),
            )
        )

    return tables


def parse_policy_markdown(markdown_text: str, *, source_file: str = "") -> ParsedPolicy:
    """Parse an organizational policy Markdown file with YAML frontmatter."""
    cleaned = markdown_text.lstrip()
    if not cleaned.startswith("---"):
        label = source_file or "<inline>"
        raise ValueError(f"Policy file {label} must start with YAML frontmatter")

    parts = cleaned.split("---", 2)
    if len(parts) < 3:
        raise ValueError(f"Malformed YAML frontmatter in {source_file or '<inline>'}")

    meta = yaml.safe_load(parts[1]) or {}
    body = parts[2].strip()
    if not body:
        raise ValueError(f"Policy body is empty in {source_file or '<inline>'}")

    policy_id = str(meta.get("policy_id", "")).strip()
    title = str(meta.get("title", "")).strip()
    category = str(meta.get("category", "")).strip().lower()
    severity = str(meta.get("severity", "WARN")).strip().upper()

    if not policy_id or not title:
        raise ValueError(f"Policy frontmatter requires policy_id and title in {source_file}")
    if category not in _ALLOWED_CATEGORIES:
        raise ValueError(f"Unsupported policy category {category!r} in {source_file}")
    if severity not in _ALLOWED_SEVERITIES:
        raise ValueError(f"Unsupported policy severity {severity!r} in {source_file}")

    return ParsedPolicy(
        policy_id=policy_id,
        title=title,
        category=category,  # type: ignore[arg-type]
        severity=severity,  # type: ignore[arg-type]
        body=body,
        source_file=source_file,
        content_hash=compute_content_hash(markdown_text),
    )


def table_to_document(table: ParsedTable) -> Document:
    """Build the PGVector Document matching the finalized M2 DDL metadata contract."""
    cols_summary = ", ".join(
        f"{c.name} ({c.data_type or 'UNKNOWN'}{', PII' if c.is_pii else ''})"
        for c in table.columns
    )
    parts_text = ", ".join(table.partition_columns) if table.partition_columns else "none"
    page_content = (
        f"Table: {table.full_name} (dialect: {table.dialect})\n"
        f"Description: {table.description or 'N/A'}\n"
        f"Columns: {cols_summary}\n"
        f"Partition columns: {parts_text}\n"
        f"DDL:\n{table.raw_ddl}"
    )
    return Document(
        page_content=page_content,
        metadata={
            "doc_type": "ddl",
            "full_name": table.full_name,
            "db_name": table.db_name,
            "table_name": table.table_name,
            "dialect": table.dialect,
            "content_hash": table.content_hash,
        },
    )


def policy_to_document(policy: ParsedPolicy) -> Document:
    """Build the PGVector Document matching the finalized M2 policy metadata contract."""
    page_content = (
        f"Policy {policy.policy_id}: {policy.title}\n"
        f"Category: {policy.category} | Severity: {policy.severity}\n"
        f"{policy.body}"
    )
    return Document(
        page_content=page_content,
        metadata={
            "doc_type": "policy",
            "policy_id": policy.policy_id,
            "title": policy.title,
            "category": policy.category,
            "severity": policy.severity,
            "content_hash": policy.content_hash,
        },
    )


def to_libpq_dsn(database_url: str) -> str:
    """Convert SQLAlchemy-style postgresql+psycopg:// URL to libpq DSN for psycopg.connect."""
    return database_url.replace("postgresql+psycopg://", "postgresql://", 1)


def ensure_catalog_schema(conn: psycopg.Connection[Any]) -> None:
    """Idempotently ensure pgvector extension and catalog tables exist."""
    with conn.cursor() as cur:
        cur.execute(_INIT_SCHEMA_SQL)
    conn.commit()


def create_default_vector_store() -> VectorStoreWriter:
    """Create the default PGVector store using configured embedding model and Postgres URL."""
    from langchain_openai import OpenAIEmbeddings
    from langchain_postgres import PGVector

    model_name = settings.embedding_model.split(":", 1)[-1]
    embeddings = OpenAIEmbeddings(model=model_name)
    return PGVector(
        embeddings=embeddings,
        collection_name=settings.vector_collection_name,
        connection=settings.database_url,
        use_jsonb=True,
    )


def ingest_tables(
    tables: list[ParsedTable],
    *,
    conn: psycopg.Connection[Any],
    vector_store: VectorStoreWriter | None = None,
    force: bool = False,
) -> tuple[int, int]:
    """Upsert parsed tables into catalog_tables and optionally index them in PGVector."""
    ingested = 0
    skipped = 0
    docs_to_index: list[Document] = []
    doc_ids: list[str] = []

    with conn.cursor() as cur:
        for table in tables:
            cur.execute(
                "SELECT content_hash FROM catalog_tables WHERE full_name = %s",
                (table.full_name,),
            )
            existing = cur.fetchone()
            if not force and existing and existing[0] == table.content_hash:
                skipped += 1
                continue

            cur.execute(
                """
                INSERT INTO catalog_tables (
                    full_name, db_name, table_name, dialect,
                    columns_json, partition_columns, raw_ddl,
                    description, source_file, content_hash, updated_at
                )
                VALUES (%s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s, %s, NOW())
                ON CONFLICT (full_name) DO UPDATE SET
                    db_name = EXCLUDED.db_name,
                    table_name = EXCLUDED.table_name,
                    dialect = EXCLUDED.dialect,
                    columns_json = EXCLUDED.columns_json,
                    partition_columns = EXCLUDED.partition_columns,
                    raw_ddl = EXCLUDED.raw_ddl,
                    description = EXCLUDED.description,
                    source_file = EXCLUDED.source_file,
                    content_hash = EXCLUDED.content_hash,
                    updated_at = NOW()
                """,
                (
                    table.full_name,
                    table.db_name,
                    table.table_name,
                    table.dialect,
                    json.dumps([c.to_dict() for c in table.columns]),
                    json.dumps(table.partition_columns),
                    table.raw_ddl,
                    table.description,
                    table.source_file,
                    table.content_hash,
                ),
            )
            docs_to_index.append(table_to_document(table))
            doc_ids.append(f"ddl:{table.full_name}")
            ingested += 1

    conn.commit()

    if vector_store is not None and docs_to_index:
        vector_store.add_documents(docs_to_index, ids=doc_ids)

    return ingested, skipped


def ingest_policies(
    policies: list[ParsedPolicy],
    *,
    conn: psycopg.Connection[Any],
    vector_store: VectorStoreWriter | None = None,
    force: bool = False,
) -> tuple[int, int]:
    """Upsert parsed policies into catalog_policies and optionally index them in PGVector."""
    ingested = 0
    skipped = 0
    docs_to_index: list[Document] = []
    doc_ids: list[str] = []

    with conn.cursor() as cur:
        for policy in policies:
            cur.execute(
                "SELECT content_hash FROM catalog_policies WHERE policy_id = %s",
                (policy.policy_id,),
            )
            existing = cur.fetchone()
            if not force and existing and existing[0] == policy.content_hash:
                skipped += 1
                continue

            cur.execute(
                """
                INSERT INTO catalog_policies (
                    policy_id, title, category, severity, body,
                    source_file, content_hash, updated_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, NOW())
                ON CONFLICT (policy_id) DO UPDATE SET
                    title = EXCLUDED.title,
                    category = EXCLUDED.category,
                    severity = EXCLUDED.severity,
                    body = EXCLUDED.body,
                    source_file = EXCLUDED.source_file,
                    content_hash = EXCLUDED.content_hash,
                    updated_at = NOW()
                """,
                (
                    policy.policy_id,
                    policy.title,
                    policy.category,
                    policy.severity,
                    policy.body,
                    policy.source_file,
                    policy.content_hash,
                ),
            )
            docs_to_index.append(policy_to_document(policy))
            doc_ids.append(f"policy:{policy.policy_id}")
            ingested += 1

    conn.commit()

    if vector_store is not None and docs_to_index:
        vector_store.add_documents(docs_to_index, ids=doc_ids)

    return ingested, skipped


def ingest_catalog_directory(
    catalog_dir: Path,
    *,
    dialect: Dialect = "spark",
    conn: psycopg.Connection[Any] | None = None,
    vector_store: VectorStoreWriter | None = None,
    index_vectors: bool = True,
    force: bool = False,
) -> IngestSummary:
    """Ingest all .sql DDLs and .md policy files under catalog_dir into Postgres + PGVector."""
    summary = IngestSummary()
    tables: list[ParsedTable] = []
    policies: list[ParsedPolicy] = []

    for sql_file in sorted(catalog_dir.rglob("*.sql")):
        try:
            parsed = parse_ddl_text(
                sql_file.read_text(encoding="utf-8"),
                dialect=dialect,
                source_file=str(sql_file.relative_to(catalog_dir).as_posix()),
            )
            tables.extend(parsed)
        except Exception as exc:
            summary.errors.append(f"{sql_file.name}: {exc}")

    for md_file in sorted(catalog_dir.rglob("*.md")):
        try:
            policy = parse_policy_markdown(
                md_file.read_text(encoding="utf-8"),
                source_file=str(md_file.relative_to(catalog_dir).as_posix()),
            )
            policies.append(policy)
        except Exception as exc:
            summary.errors.append(f"{md_file.name}: {exc}")

    owns_conn = conn is None
    active_conn = conn or psycopg.connect(to_libpq_dsn(settings.database_url))
    active_vs = vector_store
    if active_vs is None and index_vectors and (tables or policies):
        active_vs = create_default_vector_store()

    try:
        ensure_catalog_schema(active_conn)
        if tables:
            t_in, t_skip = ingest_tables(
                tables, conn=active_conn, vector_store=active_vs, force=force
            )
            summary.tables_ingested = t_in
            summary.tables_skipped = t_skip
        if policies:
            p_in, p_skip = ingest_policies(
                policies, conn=active_conn, vector_store=active_vs, force=force
            )
            summary.policies_ingested = p_in
            summary.policies_skipped = p_skip
    finally:
        if owns_conn:
            active_conn.close()

    return summary
