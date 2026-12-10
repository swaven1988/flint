from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.documents import Document

from flint.rag.ingest import (
    ingest_catalog_directory,
    parse_ddl_text,
    parse_policy_markdown,
    policy_to_document,
    table_to_document,
    to_libpq_dsn,
)


class _FakeCursor:
    def __init__(self, state: dict[str, dict[str, Any]]) -> None:
        self.state = state
        self._last_row: tuple[Any, ...] | None = None

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str, params: tuple[Any, ...] | None = None) -> None:
        sql_norm = " ".join(sql.split())
        if sql_norm.startswith("SELECT content_hash FROM catalog_tables"):
            assert params is not None
            row = self.state["tables"].get(params[0])
            self._last_row = (row["content_hash"],) if row else None
        elif sql_norm.startswith("INSERT INTO catalog_tables"):
            assert params is not None
            self.state["tables"][params[0]] = {
                "full_name": params[0],
                "db_name": params[1],
                "table_name": params[2],
                "dialect": params[3],
                "columns_json": json.loads(params[4]),
                "partition_columns": json.loads(params[5]),
                "raw_ddl": params[6],
                "description": params[7],
                "source_file": params[8],
                "content_hash": params[9],
            }
        elif sql_norm.startswith("SELECT content_hash FROM catalog_policies"):
            assert params is not None
            row = self.state["policies"].get(params[0])
            self._last_row = (row["content_hash"],) if row else None
        elif sql_norm.startswith("INSERT INTO catalog_policies"):
            assert params is not None
            self.state["policies"][params[0]] = {
                "policy_id": params[0],
                "title": params[1],
                "category": params[2],
                "severity": params[3],
                "body": params[4],
                "source_file": params[5],
                "content_hash": params[6],
            }

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._last_row


class _FakeConnection:
    def __init__(self) -> None:
        self.state: dict[str, dict[str, Any]] = {"tables": {}, "policies": {}}
        self.commits = 0

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self.state)

    def commit(self) -> None:
        self.commits += 1

    def close(self) -> None:
        return None


class _FakeVectorStore:
    def __init__(self) -> None:
        self.indexed: list[tuple[str | None, Document]] = []

    def add_documents(
        self,
        documents: list[Document],
        *,
        ids: list[str] | None = None,
    ) -> None:
        for idx, doc in enumerate(documents):
            doc_id = ids[idx] if ids else None
            self.indexed.append((doc_id, doc))


def test_parse_ddl_text_extracts_columns_partitions_comments_and_pii() -> None:
    ddl = """
    CREATE TABLE IF NOT EXISTS sales.customers (
        customer_id BIGINT NOT NULL COMMENT 'Unique ID',
        full_name STRING NOT NULL COMMENT 'Customer full name (PII)',
        email STRING COMMENT 'Contact email',
        country STRING
    )
    COMMENT 'Customer master table'
    PARTITIONED BY (signup_date DATE);
    """
    tables = parse_ddl_text(ddl, dialect="spark", source_file="ddls/sales_customers.sql")
    assert len(tables) == 1
    table = tables[0]

    assert table.full_name == "sales.customers"
    assert table.db_name == "sales"
    assert table.table_name == "customers"
    assert table.description == "Customer master table"
    assert table.partition_columns == ["signup_date"]
    assert len(table.content_hash) == 64

    by_name = {c.name: c for c in table.columns}
    assert by_name["customer_id"].nullable is False
    assert by_name["customer_id"].is_pii is False
    assert by_name["full_name"].is_pii is True  # flagged via comment
    assert by_name["email"].is_pii is True  # flagged via column name
    assert by_name["country"].is_pii is False
    assert "signup_date" in by_name


def test_parse_ddl_text_defaults_unqualified_db_to_default() -> None:
    tables = parse_ddl_text(
        "CREATE TABLE orders (order_id BIGINT, amount DOUBLE);",
        dialect="spark",
    )
    assert len(tables) == 1
    assert tables[0].full_name == "default.orders"
    assert tables[0].db_name == "default"
    assert tables[0].table_name == "orders"


def test_parse_policy_markdown_valid_and_invalid() -> None:
    md = """---
policy_id: POL-PII-001
title: Mask PII columns
category: pii
severity: BLOCK
---
Hash email and phone before curated writes.
"""
    policy = parse_policy_markdown(md, source_file="policies/pii_masking.md")
    assert policy.policy_id == "POL-PII-001"
    assert policy.category == "pii"
    assert policy.severity == "BLOCK"
    assert "Hash email" in policy.body
    assert len(policy.content_hash) == 64

    with pytest.raises(ValueError, match="YAML frontmatter"):
        parse_policy_markdown("# Missing frontmatter")

    with pytest.raises(ValueError, match="Unsupported policy category"):
        parse_policy_markdown(
            "---\npolicy_id: P1\ntitle: Bad\ncategory: unknown\nseverity: WARN\n---\nBody"
        )


def test_document_metadata_matches_m2_contract() -> None:
    table = parse_ddl_text(
        "CREATE TABLE sales.orders (order_id BIGINT, amount DECIMAL(12,2));",
        dialect="spark",
    )[0]
    ddl_doc = table_to_document(table)
    assert ddl_doc.metadata == {
        "doc_type": "ddl",
        "full_name": "sales.orders",
        "db_name": "sales",
        "table_name": "orders",
        "dialect": "spark",
        "content_hash": table.content_hash,
    }

    policy = parse_policy_markdown(
        "---\n"
        "policy_id: POL-PII-001\n"
        "title: Mask PII\n"
        "category: pii\n"
        "severity: BLOCK\n"
        "---\n"
        "Mask it."
    )
    pol_doc = policy_to_document(policy)
    assert pol_doc.metadata == {
        "doc_type": "policy",
        "policy_id": "POL-PII-001",
        "title": "Mask PII",
        "category": "pii",
        "severity": "BLOCK",
        "content_hash": policy.content_hash,
    }


def test_ingest_catalog_directory_is_idempotent_on_sample_fixtures() -> None:
    catalog_dir = Path("data/catalog")
    assert catalog_dir.is_dir()

    conn = _FakeConnection()
    vs = _FakeVectorStore()

    first = ingest_catalog_directory(catalog_dir, conn=conn, vector_store=vs)
    assert first.errors == []
    assert first.tables_ingested == 3
    assert first.tables_skipped == 0
    assert first.policies_ingested == 3
    assert first.policies_skipped == 0
    assert set(conn.state["tables"].keys()) == {
        "sales.orders",
        "sales.customers",
        "events.clickstream",
    }
    assert set(conn.state["policies"].keys()) == {
        "POL-PII-001",
        "POL-PART-001",
        "POL-NAME-001",
    }
    assert len(vs.indexed) == 6

    # Re-running without changes skips all unchanged tables & policies
    second = ingest_catalog_directory(catalog_dir, conn=conn, vector_store=vs)
    assert second.errors == []
    assert second.tables_ingested == 0
    assert second.tables_skipped == 3
    assert second.policies_ingested == 0
    assert second.policies_skipped == 3
    assert len(vs.indexed) == 6

    # Force re-ingestion re-indexes everything
    forced = ingest_catalog_directory(catalog_dir, conn=conn, vector_store=vs, force=True)
    assert forced.tables_ingested == 3
    assert forced.policies_ingested == 3
    assert len(vs.indexed) == 12


def test_to_libpq_dsn() -> None:
    assert (
        to_libpq_dsn("postgresql+psycopg://flint:flint@localhost:5432/flint")
        == "postgresql://flint:flint@localhost:5432/flint"
    )
