from __future__ import annotations

import json
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient

from flint.api.catalog_routes import (
    CatalogIngestRequest,
    PostgresCatalogService,
    get_catalog_service,
)
from flint.api.main import create_app
from flint.rag.ingest import IngestSummary
from flint.rag.store import list_catalog_policies, list_catalog_tables
from flint.schemas import ColumnSchema, PolicyRule, TableSchema


class _StubCatalogService:
    def __init__(
        self,
        *,
        summary: IngestSummary | None = None,
        tables: list[TableSchema] | None = None,
        policies: list[PolicyRule] | None = None,
        exc: Exception | None = None,
    ) -> None:
        self.summary = summary or IngestSummary()
        self.tables = tables or []
        self.policies = policies or []
        self.exc = exc
        self.last_ingest_req: CatalogIngestRequest | None = None
        self.last_db_name: str | None = None
        self.last_category: str | None = None

    def ingest(self, req: CatalogIngestRequest) -> IngestSummary:
        self.last_ingest_req = req
        if self.exc is not None:
            raise self.exc
        return self.summary

    def list_tables(self, db_name: str | None = None) -> list[TableSchema]:
        self.last_db_name = db_name
        if self.exc is not None:
            raise self.exc
        if db_name:
            prefix = f"{db_name.lower()}."
            return [t for t in self.tables if t.full_name.lower().startswith(prefix)]
        return self.tables

    def list_policies(self, category: str | None = None) -> list[PolicyRule]:
        self.last_category = category
        if self.exc is not None:
            raise self.exc
        if category:
            return [p for p in self.policies if p.category.lower() == category.lower()]
        return self.policies


def _make_client(service: _StubCatalogService) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_catalog_service] = lambda: service
    return TestClient(app)


def _sample_tables() -> list[TableSchema]:
    return [
        TableSchema(
            full_name="sales.orders",
            dialect="spark",
            columns=[
                ColumnSchema(name="order_id", data_type="BIGINT", nullable=False),
                ColumnSchema(name="customer_email", data_type="STRING", is_pii=True),
            ],
            partition_columns=["order_date"],
            raw_ddl="CREATE TABLE sales.orders (order_id BIGINT);",
        ),
        TableSchema(
            full_name="events.clickstream",
            dialect="spark",
            columns=[ColumnSchema(name="event_id", data_type="STRING")],
            partition_columns=["event_date"],
            raw_ddl="CREATE TABLE events.clickstream (event_id STRING);",
        ),
    ]


def _sample_policies() -> list[PolicyRule]:
    return [
        PolicyRule(
            policy_id="pii_masking",
            title="PII Masking Standard",
            category="pii",
            severity="BLOCK",
            body="Hash PII columns with SHA-256.",
        ),
        PolicyRule(
            policy_id="partitioning_standard",
            title="Partitioning Standard",
            category="partitioning",
            severity="WARN",
            body="Partition large tables by date.",
        ),
    ]


def test_ingest_inline_ddl_success() -> None:
    stub = _StubCatalogService(summary=IngestSummary(tables_ingested=1, tables_skipped=0))
    client = _make_client(stub)

    resp = client.post(
        "/api/v1/catalog/ingest",
        json={
            "ddl_text": "CREATE TABLE sales.orders (order_id BIGINT);",
            "dialect": "spark",
            "index_vectors": False,
        },
    )
    assert resp.status_code == 200
    assert resp.json() == {
        "tables_ingested": 1,
        "tables_skipped": 0,
        "policies_ingested": 0,
        "policies_skipped": 0,
        "errors": [],
    }
    assert stub.last_ingest_req is not None
    assert stub.last_ingest_req.index_vectors is False


def test_ingest_inline_policy_and_directory_success() -> None:
    stub = _StubCatalogService(
        summary=IngestSummary(
            tables_ingested=3,
            tables_skipped=0,
            policies_ingested=4,
            policies_skipped=1,
        )
    )
    client = _make_client(stub)

    resp = client.post(
        "/api/v1/catalog/ingest",
        json={
            "directory": "data/catalog",
            "policy_markdown": "---\npolicy_id: custom\ntitle: Custom\n---\nBody",
            "force": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["tables_ingested"] == 3
    assert body["policies_ingested"] == 4
    assert body["policies_skipped"] == 1
    assert stub.last_ingest_req is not None
    assert stub.last_ingest_req.force is True


def test_ingest_requires_at_least_one_source() -> None:
    stub = _StubCatalogService()
    client = _make_client(stub)

    resp = client.post("/api/v1/catalog/ingest", json={})
    assert resp.status_code == 422


def test_ingest_invalid_input_returns_422_envelope() -> None:
    stub = _StubCatalogService(exc=ValueError("Catalog directory not found: /missing"))
    client = _make_client(stub)

    resp = client.post("/api/v1/catalog/ingest", json={"directory": "/missing"})
    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert detail["error_code"] == "CATALOG_INGEST_INVALID"
    assert "Catalog directory not found" in detail["message"]
    assert detail["request_id"].startswith("req_")


def test_ingest_db_down_returns_503_envelope() -> None:
    stub = _StubCatalogService(exc=psycopg.OperationalError("connection refused"))
    client = _make_client(stub)

    resp = client.post(
        "/api/v1/catalog/ingest",
        json={"ddl_text": "CREATE TABLE sales.orders (order_id BIGINT);"},
    )
    assert resp.status_code == 503
    detail = resp.json()["detail"]
    assert detail["error_code"] == "CATALOG_UNAVAILABLE"
    assert "OperationalError" in detail["message"]


def test_list_tables_all_and_filtered() -> None:
    stub = _StubCatalogService(tables=_sample_tables())
    client = _make_client(stub)

    all_resp = client.get("/api/v1/catalog/tables")
    assert all_resp.status_code == 200
    assert all_resp.json()["count"] == 2
    assert stub.last_db_name is None

    filtered_resp = client.get("/api/v1/catalog/tables", params={"db_name": "sales"})
    assert filtered_resp.status_code == 200
    body = filtered_resp.json()
    assert body["count"] == 1
    assert body["tables"][0]["full_name"] == "sales.orders"
    assert stub.last_db_name == "sales"


def test_list_tables_db_down_returns_503() -> None:
    stub = _StubCatalogService(exc=psycopg.OperationalError("db down"))
    client = _make_client(stub)

    resp = client.get("/api/v1/catalog/tables")
    assert resp.status_code == 503
    assert resp.json()["detail"]["error_code"] == "CATALOG_UNAVAILABLE"


def test_list_policies_all_and_filtered() -> None:
    stub = _StubCatalogService(policies=_sample_policies())
    client = _make_client(stub)

    all_resp = client.get("/api/v1/catalog/policies")
    assert all_resp.status_code == 200
    assert all_resp.json()["count"] == 2
    assert stub.last_category is None

    filtered_resp = client.get("/api/v1/catalog/policies", params={"category": "pii"})
    assert filtered_resp.status_code == 200
    body = filtered_resp.json()
    assert body["count"] == 1
    assert body["policies"][0]["policy_id"] == "pii_masking"
    assert stub.last_category == "pii"


def test_list_policies_db_down_returns_503() -> None:
    stub = _StubCatalogService(exc=psycopg.OperationalError("db down"))
    client = _make_client(stub)

    resp = client.get("/api/v1/catalog/policies")
    assert resp.status_code == 503
    assert resp.json()["detail"]["error_code"] == "CATALOG_UNAVAILABLE"


def test_postgres_catalog_service_rejects_missing_directory() -> None:
    service = PostgresCatalogService()
    req = CatalogIngestRequest(directory="nonexistent_catalog_dir_xyz")
    with pytest.raises(ValueError, match="Catalog directory not found"):
        service.ingest(req)


class _FakeCursor:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self.rows = rows
        self.executed: list[tuple[str, tuple[Any, ...] | None]] = []

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str, params: tuple[Any, ...] | None = None) -> None:
        self.executed.append((sql, params))

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self.rows


class _FakeConn:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self.cursor_obj = _FakeCursor(rows)
        self.committed = False

    def cursor(self) -> _FakeCursor:
        return self.cursor_obj

    def commit(self) -> None:
        self.committed = True


def test_store_list_catalog_tables_parses_json_and_normalizes_db_filter() -> None:
    rows = [
        (
            "sales.orders",
            "spark",
            json.dumps([{"name": "order_id", "data_type": "BIGINT", "is_pii": False}]),
            json.dumps(["order_date"]),
            "CREATE TABLE sales.orders (order_id BIGINT);",
        ),
        (
            "sales.customers",
            "spark",
            [{"name": "email", "data_type": "STRING", "is_pii": True}],
            [],
            None,
        ),
    ]
    conn = _FakeConn(rows)

    tables = list_catalog_tables(conn=conn, db_name=" SALES ")  # type: ignore[arg-type]

    assert len(tables) == 2
    assert tables[0].full_name == "sales.orders"
    assert tables[0].partition_columns == ["order_date"]
    assert tables[1].columns[0].is_pii is True
    assert tables[1].raw_ddl == ""
    last_sql, last_params = conn.cursor_obj.executed[-1]
    assert "WHERE db_name = %s" in last_sql
    assert last_params == ("sales",)


def test_store_list_catalog_policies_normalizes_category_filter() -> None:
    rows = [
        ("pii_masking", "PII Masking", "pii", "BLOCK", "Mask emails."),
    ]
    conn = _FakeConn(rows)

    policies = list_catalog_policies(conn=conn, category=" PII ")  # type: ignore[arg-type]

    assert len(policies) == 1
    assert policies[0].policy_id == "pii_masking"
    assert policies[0].severity == "BLOCK"
    last_sql, last_params = conn.cursor_obj.executed[-1]
    assert "WHERE category = %s" in last_sql
    assert last_params == ("pii",)
