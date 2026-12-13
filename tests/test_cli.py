from __future__ import annotations

from pathlib import Path
from typing import Any

import psycopg
import pytest
from typer.testing import CliRunner

import flint.cli as cli_module
from flint.rag.ingest import IngestSummary
from flint.schemas import ColumnSchema, PolicyRule, TableSchema

runner = CliRunner()


def test_cli_help_commands() -> None:
    root = runner.invoke(cli_module.app, ["--help"])
    assert root.exit_code == 0
    assert "catalog" in root.output

    sub = runner.invoke(cli_module.app, ["catalog", "--help"])
    assert sub.exit_code == 0
    for cmd in ("ingest", "tables", "policies"):
        assert cmd in sub.output


def test_cli_catalog_ingest_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    def _fake_ingest(
        directory: Path,
        *,
        dialect: str = "spark",
        index_vectors: bool = True,
        force: bool = False,
    ) -> IngestSummary:
        captured["directory"] = directory
        captured["dialect"] = dialect
        captured["index_vectors"] = index_vectors
        captured["force"] = force
        return IngestSummary(
            tables_ingested=3,
            tables_skipped=1,
            policies_ingested=2,
            policies_skipped=0,
        )

    monkeypatch.setattr(cli_module, "ingest_catalog_directory", _fake_ingest)

    res = runner.invoke(
        cli_module.app,
        ["catalog", "ingest", str(tmp_path), "--dialect", "POSTGRES", "--no-vectors", "--force"],
    )
    assert res.exit_code == 0
    assert "Tables   : 3 ingested, 1 skipped" in res.output
    assert "Policies : 2 ingested, 0 skipped" in res.output
    assert captured == {
        "directory": tmp_path,
        "dialect": "postgres",
        "index_vectors": False,
        "force": True,
    }


def test_cli_catalog_ingest_missing_directory(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    res = runner.invoke(cli_module.app, ["catalog", "ingest", str(missing)])
    assert res.exit_code == 1
    assert "directory not found" in res.output


def test_cli_catalog_ingest_invalid_dialect(tmp_path: Path) -> None:
    res = runner.invoke(
        cli_module.app,
        ["catalog", "ingest", str(tmp_path), "--dialect", "oracle"],
    )
    assert res.exit_code == 1
    assert "unsupported dialect" in res.output


def test_cli_catalog_ingest_with_errors_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        cli_module,
        "ingest_catalog_directory",
        lambda *args, **kwargs: IngestSummary(errors=["bad.sql: parse error"]),
    )

    res = runner.invoke(cli_module.app, ["catalog", "ingest", str(tmp_path)])
    assert res.exit_code == 1
    assert "bad.sql: parse error" in res.output


def test_cli_catalog_ingest_db_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(*args: Any, **kwargs: Any) -> IngestSummary:
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(cli_module, "ingest_catalog_directory", _boom)

    res = runner.invoke(cli_module.app, ["catalog", "ingest", str(tmp_path)])
    assert res.exit_code == 1
    assert "docker compose up -d postgres" in res.output


def test_cli_catalog_tables_lists_and_handles_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = [
        TableSchema(
            full_name="sales.orders",
            dialect="spark",
            columns=[
                ColumnSchema(name="order_id", data_type="BIGINT"),
                ColumnSchema(name="customer_email", data_type="STRING", is_pii=True),
            ],
            partition_columns=["order_date"],
            raw_ddl="",
        )
    ]
    seen_db: list[str | None] = []

    def _fake_list(*, db_name: str | None = None) -> list[TableSchema]:
        seen_db.append(db_name)
        return sample

    monkeypatch.setattr(cli_module, "list_catalog_tables", _fake_list)

    res = runner.invoke(cli_module.app, ["catalog", "tables", "--db", "sales"])
    assert res.exit_code == 0
    assert "sales.orders [spark]" in res.output
    assert "partitions=order_date" in res.output
    assert "pii=customer_email" in res.output
    assert seen_db == ["sales"]

    monkeypatch.setattr(cli_module, "list_catalog_tables", lambda **kwargs: [])
    empty_res = runner.invoke(cli_module.app, ["catalog", "tables"])
    assert empty_res.exit_code == 0
    assert "No catalog tables found." in empty_res.output


def test_cli_catalog_tables_db_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(**kwargs: Any) -> list[TableSchema]:
        raise psycopg.OperationalError("db down")

    monkeypatch.setattr(cli_module, "list_catalog_tables", _boom)
    res = runner.invoke(cli_module.app, ["catalog", "tables"])
    assert res.exit_code == 1
    assert "could not connect to PostgreSQL" in res.output


def test_cli_catalog_policies_lists_and_handles_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = [
        PolicyRule(
            policy_id="pii_masking",
            title="PII Masking Standard",
            category="pii",
            severity="BLOCK",
            body="Hash PII columns.",
        )
    ]
    seen_cat: list[str | None] = []

    def _fake_list(*, category: str | None = None) -> list[PolicyRule]:
        seen_cat.append(category)
        return sample

    monkeypatch.setattr(cli_module, "list_catalog_policies", _fake_list)

    res = runner.invoke(cli_module.app, ["catalog", "policies", "--category", "pii"])
    assert res.exit_code == 0
    assert "pii_masking [BLOCK] (pii)" in res.output
    assert seen_cat == ["pii"]

    monkeypatch.setattr(cli_module, "list_catalog_policies", lambda **kwargs: [])
    empty_res = runner.invoke(cli_module.app, ["catalog", "policies"])
    assert empty_res.exit_code == 0
    assert "No catalog policies found." in empty_res.output


def test_cli_catalog_policies_db_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(**kwargs: Any) -> list[PolicyRule]:
        raise psycopg.OperationalError("db down")

    monkeypatch.setattr(cli_module, "list_catalog_policies", _boom)
    res = runner.invoke(cli_module.app, ["catalog", "policies"])
    assert res.exit_code == 1
    assert "could not connect to PostgreSQL" in res.output
