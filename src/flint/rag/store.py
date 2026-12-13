from __future__ import annotations

import json
from typing import Any

import psycopg

from flint.config import settings
from flint.rag.ingest import ensure_catalog_schema, to_libpq_dsn
from flint.schemas import ColumnSchema, PolicyRule, TableSchema


def list_catalog_tables(
    conn: psycopg.Connection[Any] | None = None,
    *,
    db_name: str | None = None,
) -> list[TableSchema]:
    """Return indexed catalog tables from PostgreSQL, optionally filtered by db_name."""
    owns_conn = conn is None
    active_conn = conn or psycopg.connect(to_libpq_dsn(settings.database_url))

    try:
        ensure_catalog_schema(active_conn)
        with active_conn.cursor() as cur:
            if db_name:
                cur.execute(
                    """
                    SELECT full_name, dialect, columns_json, partition_columns, raw_ddl
                    FROM catalog_tables
                    WHERE db_name = %s
                    ORDER BY full_name
                    """,
                    (db_name.strip().lower(),),
                )
            else:
                cur.execute(
                    """
                    SELECT full_name, dialect, columns_json, partition_columns, raw_ddl
                    FROM catalog_tables
                    ORDER BY full_name
                    """
                )
            rows = cur.fetchall()
    finally:
        if owns_conn:
            active_conn.close()

    tables: list[TableSchema] = []
    for full_name, dialect, columns_raw, partitions_raw, raw_ddl in rows:
        cols_data = json.loads(columns_raw) if isinstance(columns_raw, str) else (columns_raw or [])
        parts_data = (
            json.loads(partitions_raw)
            if isinstance(partitions_raw, str)
            else (partitions_raw or [])
        )
        tables.append(
            TableSchema(
                full_name=full_name,
                dialect=dialect,
                columns=[ColumnSchema(**c) for c in cols_data],
                partition_columns=list(parts_data),
                raw_ddl=raw_ddl or "",
                match_type="exact",
            )
        )
    return tables


def list_catalog_policies(
    conn: psycopg.Connection[Any] | None = None,
    *,
    category: str | None = None,
) -> list[PolicyRule]:
    """Return indexed organizational policies from PostgreSQL, optionally filtered by category."""
    owns_conn = conn is None
    active_conn = conn or psycopg.connect(to_libpq_dsn(settings.database_url))

    try:
        ensure_catalog_schema(active_conn)
        with active_conn.cursor() as cur:
            if category:
                cur.execute(
                    """
                    SELECT policy_id, title, category, severity, body
                    FROM catalog_policies
                    WHERE category = %s
                    ORDER BY policy_id
                    """,
                    (category.strip().lower(),),
                )
            else:
                cur.execute(
                    """
                    SELECT policy_id, title, category, severity, body
                    FROM catalog_policies
                    ORDER BY policy_id
                    """
                )
            rows = cur.fetchall()
    finally:
        if owns_conn:
            active_conn.close()

    return [
        PolicyRule(
            policy_id=policy_id,
            title=title,
            category=cat,
            severity=severity,
            body=body,
        )
        for policy_id, title, cat, severity, body in rows
    ]
