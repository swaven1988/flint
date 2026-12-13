from __future__ import annotations

from pathlib import Path
from typing import Annotated, cast

import psycopg
import typer

from flint.rag.ingest import Dialect, ingest_catalog_directory
from flint.rag.store import list_catalog_policies, list_catalog_tables

app = typer.Typer(
    name="flint",
    help="Flint CLI — manage catalog DDLs, org policies, and data pipeline workflows.",
    no_args_is_help=True,
)
catalog_app = typer.Typer(
    name="catalog",
    help="Ingest and inspect catalog table DDLs and organizational policies.",
    no_args_is_help=True,
)
app.add_typer(catalog_app, name="catalog")


@catalog_app.command("ingest")
def catalog_ingest(
    path: Annotated[
        Path,
        typer.Argument(help="Directory containing .sql DDL files and .md policy files."),
    ] = Path("data/catalog"),
    dialect: Annotated[
        str,
        typer.Option("--dialect", "-d", help="SQL dialect: spark, hive, postgres, snowflake."),
    ] = "spark",
    force: Annotated[
        bool,
        typer.Option("--force", "-f", help="Re-ingest even if content hashes are unchanged."),
    ] = False,
    no_vectors: Annotated[
        bool,
        typer.Option(
            "--no-vectors",
            help="Skip PGVector embedding generation (relational Postgres tables only).",
        ),
    ] = False,
) -> None:
    """Ingest DDL (.sql) and organizational policy (.md) files into Postgres + pgvector."""
    if not path.exists() or not path.is_dir():
        typer.secho(f"Error: directory not found: {path}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    allowed_dialects = {"spark", "hive", "postgres", "snowflake"}
    norm_dialect = dialect.strip().lower()
    if norm_dialect not in allowed_dialects:
        typer.secho(
            f"Error: unsupported dialect '{dialect}'. Choose from: {sorted(allowed_dialects)}",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        summary = ingest_catalog_directory(
            path,
            dialect=cast(Dialect, norm_dialect),
            index_vectors=not no_vectors,
            force=force,
        )
    except psycopg.OperationalError as exc:
        typer.secho(
            f"Error: could not connect to PostgreSQL ({exc}). "
            "Run `docker compose up -d postgres` first.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Tables   : {summary.tables_ingested} ingested, {summary.tables_skipped} skipped"
    )
    typer.echo(
        f"Policies : {summary.policies_ingested} ingested, {summary.policies_skipped} skipped"
    )
    if summary.errors:
        typer.secho("Errors:", fg=typer.colors.YELLOW, err=True)
        for err in summary.errors:
            typer.echo(f"  - {err}", err=True)
        raise typer.Exit(code=1)


@catalog_app.command("tables")
def catalog_tables(
    db_name: Annotated[
        str | None,
        typer.Option("--db", help="Optional database/schema name filter (e.g. sales)."),
    ] = None,
) -> None:
    """List indexed catalog tables stored in PostgreSQL."""
    try:
        tables = list_catalog_tables(db_name=db_name)
    except psycopg.OperationalError as exc:
        typer.secho(
            f"Error: could not connect to PostgreSQL ({exc}).",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1) from exc

    if not tables:
        typer.echo("No catalog tables found.")
        return

    for table in tables:
        pii_cols = [c.name for c in table.columns if c.is_pii]
        parts = ", ".join(table.partition_columns) if table.partition_columns else "-"
        pii_text = ", ".join(pii_cols) if pii_cols else "-"
        typer.echo(
            f"{table.full_name} [{table.dialect}] | cols={len(table.columns)} "
            f"| partitions={parts} | pii={pii_text}"
        )


@catalog_app.command("policies")
def catalog_policies(
    category: Annotated[
        str | None,
        typer.Option("--category", "-c", help="Optional category filter (pii, partitioning, ...)."),
    ] = None,
) -> None:
    """List indexed organizational policies stored in PostgreSQL."""
    try:
        policies = list_catalog_policies(category=category)
    except psycopg.OperationalError as exc:
        typer.secho(
            f"Error: could not connect to PostgreSQL ({exc}).",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1) from exc

    if not policies:
        typer.echo("No catalog policies found.")
        return

    for policy in policies:
        typer.echo(
            f"{policy.policy_id} [{policy.severity}] ({policy.category}) — {policy.title}"
        )


if __name__ == "__main__":  # pragma: no cover
    app()
