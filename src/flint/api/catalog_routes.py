from __future__ import annotations

import uuid
from pathlib import Path
from typing import Annotated, Protocol

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, model_validator

from flint.config import settings
from flint.rag.ingest import (
    Dialect,
    IngestSummary,
    create_default_vector_store,
    ensure_catalog_schema,
    ingest_catalog_directory,
    ingest_policies,
    ingest_tables,
    parse_ddl_text,
    parse_policy_markdown,
    to_libpq_dsn,
)
from flint.rag.store import list_catalog_policies, list_catalog_tables
from flint.schemas import ErrorResponse, PolicyRule, TableSchema

router = APIRouter(prefix="/api/v1/catalog", tags=["catalog"])


class CatalogIngestRequest(BaseModel):
    """Ingest DDLs and/or org policies from inline content or a local catalog directory."""

    model_config = ConfigDict(extra="forbid")

    directory: str | None = Field(
        default=None,
        description="Optional server-side directory path containing .sql DDLs and .md policies",
    )
    ddl_text: str | None = Field(
        default=None,
        description="Optional inline CREATE TABLE DDL text",
    )
    policy_markdown: str | None = Field(
        default=None,
        description="Optional inline YAML-frontmatter organizational policy Markdown",
    )
    dialect: Dialect = "spark"
    index_vectors: bool = True
    force: bool = False

    @model_validator(mode="after")
    def validate_at_least_one_source(self) -> CatalogIngestRequest:
        if not any([self.directory, self.ddl_text, self.policy_markdown]):
            raise ValueError("Provide at least one of: directory, ddl_text, or policy_markdown")
        return self


class CatalogIngestResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tables_ingested: int = 0
    tables_skipped: int = 0
    policies_ingested: int = 0
    policies_skipped: int = 0
    errors: list[str] = Field(default_factory=list)


class CatalogTablesResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    count: int
    tables: list[TableSchema]


class CatalogPoliciesResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    count: int
    policies: list[PolicyRule]


class CatalogService(Protocol):
    def ingest(self, req: CatalogIngestRequest) -> IngestSummary: ...
    def list_tables(self, db_name: str | None = None) -> list[TableSchema]: ...
    def list_policies(self, category: str | None = None) -> list[PolicyRule]: ...


class PostgresCatalogService:
    """Default CatalogService backed by PostgreSQL + PGVector."""

    def ingest(self, req: CatalogIngestRequest) -> IngestSummary:
        summary = IngestSummary()

        if req.directory:
            target_dir = Path(req.directory)
            if not target_dir.exists() or not target_dir.is_dir():
                raise ValueError(f"Catalog directory not found: {req.directory}")
            dir_summary = ingest_catalog_directory(
                target_dir,
                dialect=req.dialect,
                index_vectors=req.index_vectors,
                force=req.force,
            )
            summary.tables_ingested += dir_summary.tables_ingested
            summary.tables_skipped += dir_summary.tables_skipped
            summary.policies_ingested += dir_summary.policies_ingested
            summary.policies_skipped += dir_summary.policies_skipped
            summary.errors.extend(dir_summary.errors)

        if req.ddl_text or req.policy_markdown:
            parsed_tables = (
                parse_ddl_text(req.ddl_text, dialect=req.dialect, source_file="<api>")
                if req.ddl_text
                else []
            )
            parsed_policies = (
                [parse_policy_markdown(req.policy_markdown, source_file="<api>")]
                if req.policy_markdown
                else []
            )

            vector_store = (
                create_default_vector_store()
                if req.index_vectors and (parsed_tables or parsed_policies)
                else None
            )
            with psycopg.connect(to_libpq_dsn(settings.database_url)) as conn:
                ensure_catalog_schema(conn)
                if parsed_tables:
                    t_in, t_skip = ingest_tables(
                        parsed_tables, conn=conn, vector_store=vector_store, force=req.force
                    )
                    summary.tables_ingested += t_in
                    summary.tables_skipped += t_skip
                if parsed_policies:
                    p_in, p_skip = ingest_policies(
                        parsed_policies, conn=conn, vector_store=vector_store, force=req.force
                    )
                    summary.policies_ingested += p_in
                    summary.policies_skipped += p_skip

        return summary

    def list_tables(self, db_name: str | None = None) -> list[TableSchema]:
        return list_catalog_tables(db_name=db_name)

    def list_policies(self, category: str | None = None) -> list[PolicyRule]:
        return list_catalog_policies(category=category)


def get_catalog_service() -> CatalogService:
    """FastAPI dependency returning the CatalogService (overridable in tests)."""
    return PostgresCatalogService()


def _db_unavailable(exc: Exception) -> HTTPException:
    return HTTPException(
        status_code=503,
        detail=ErrorResponse(
            error_code="CATALOG_UNAVAILABLE",
            message=f"Catalog database is unavailable: {type(exc).__name__}",
            request_id=f"req_{uuid.uuid4().hex[:8]}",
        ).model_dump(),
    )


@router.post("/ingest", response_model=CatalogIngestResponse)
def ingest_catalog(
    req: CatalogIngestRequest,
    service: Annotated[CatalogService, Depends(get_catalog_service)],
) -> CatalogIngestResponse:
    try:
        summary = service.ingest(req)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=ErrorResponse(
                error_code="CATALOG_INGEST_INVALID",
                message=str(exc),
                request_id=f"req_{uuid.uuid4().hex[:8]}",
            ).model_dump(),
        ) from exc
    except psycopg.OperationalError as exc:
        raise _db_unavailable(exc) from exc

    return CatalogIngestResponse(
        tables_ingested=summary.tables_ingested,
        tables_skipped=summary.tables_skipped,
        policies_ingested=summary.policies_ingested,
        policies_skipped=summary.policies_skipped,
        errors=summary.errors,
    )


@router.get("/tables", response_model=CatalogTablesResponse)
def get_catalog_tables(
    service: Annotated[CatalogService, Depends(get_catalog_service)],
    db_name: Annotated[str | None, Query(description="Optional database name filter")] = None,
) -> CatalogTablesResponse:
    try:
        tables = service.list_tables(db_name=db_name)
    except psycopg.OperationalError as exc:
        raise _db_unavailable(exc) from exc

    return CatalogTablesResponse(count=len(tables), tables=tables)


@router.get("/policies", response_model=CatalogPoliciesResponse)
def get_catalog_policies(
    service: Annotated[CatalogService, Depends(get_catalog_service)],
    category: Annotated[str | None, Query(description="Optional policy category filter")] = None,
) -> CatalogPoliciesResponse:
    try:
        policies = service.list_policies(category=category)
    except psycopg.OperationalError as exc:
        raise _db_unavailable(exc) from exc

    return CatalogPoliciesResponse(count=len(policies), policies=policies)
