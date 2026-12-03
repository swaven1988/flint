from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

_JOB_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,99}\Z")
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\Z")
_THREAD_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}\Z")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")

Platform = Literal[
    "local",
    "spark-standalone",
    "databricks",
    "emr",
    "dataproc",
    "k8s",
    "yarn",
]
DataFormat = Literal["csv", "parquet", "delta", "iceberg", "json", "jdbc", "table"]
WriteMode = Literal["overwrite", "append", "merge"]
TransformationOp = Literal[
    "deduplicate",
    "filter",
    "select",
    "rename",
    "cast",
    "join",
    "aggregate",
    "mask_pii",
    "scd2",
    "custom",
]


def _validate_identifiers(cols: list[str]) -> list[str]:
    for col in cols:
        if not _IDENT_RE.fullmatch(col):
            raise ValueError(f"Invalid column identifier: {col!r}")
    return cols


class DataEndpoint(BaseModel):
    """Source or target dataset specification."""

    model_config = ConfigDict(extra="forbid")

    format: DataFormat
    location: str = Field(
        ...,
        min_length=1,
        max_length=256,
        description="File path, S3/GCS URI, or database.table identifier",
    )
    options: dict[str, str] = Field(
        default_factory=dict,
        description="Reader/writer options such as header=true",
    )

    @field_validator("location")
    @classmethod
    def validate_location(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("location must not be blank")
        if _CONTROL_CHAR_RE.search(cleaned):
            raise ValueError("location must not contain newlines or control characters")
        return cleaned


class TransformationStep(BaseModel):
    """Ordered, structured transformation extracted from natural language."""

    model_config = ConfigDict(extra="forbid")

    operation: TransformationOp
    columns: list[str] = Field(default_factory=list)
    expression: str | None = Field(default=None, max_length=500)
    notes: str | None = Field(default=None, max_length=300)

    @field_validator("columns")
    @classmethod
    def validate_columns(cls, cols: list[str]) -> list[str]:
        return _validate_identifiers(cols)


class PipelineSpec(BaseModel):
    """Typed contract shared across NL parser, code generators, validators, and UI."""

    model_config = ConfigDict(extra="forbid")

    job_name: str = Field(..., description="Alphanumeric/snake_case pipeline identifier")
    description: str = Field(..., min_length=5, max_length=500)
    language: Literal["pyspark", "sql"] = "pyspark"
    platform: Platform = "local"

    source: DataEndpoint
    target: DataEndpoint
    write_mode: WriteMode = "overwrite"
    partition_by: list[str] = Field(default_factory=list)
    transformations: list[TransformationStep] = Field(default_factory=list)

    # Forward-compatible hooks for M2/M3 (safe defaults in M1)
    pii_columns: list[str] = Field(default_factory=list)
    dq_enabled: bool = False
    assumptions: list[str] = Field(
        default_factory=list,
        description="Explicit defaults inferred when the prompt omitted details",
    )

    @field_validator("job_name")
    @classmethod
    def validate_job_name(cls, value: str) -> str:
        if not _JOB_NAME_RE.fullmatch(value):
            raise ValueError("job_name must be alphanumeric with '_' or '-' (max 100 chars)")
        return value

    @field_validator("partition_by", "pii_columns")
    @classmethod
    def validate_ident_lists(cls, cols: list[str]) -> list[str]:
        return _validate_identifiers(cols)


# ── API Request / Response Contracts ──────────────────────────────────────────


class GeneratePipelineRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requirement: str = Field(..., min_length=10, max_length=2000)
    thread_id: str | None = Field(
        default=None,
        description="Pass an existing thread_id to iteratively refine a prior PipelineSpec",
    )
    target_language: Literal["pyspark"] = "pyspark"  # "sql" enabled in M2
    platform: Platform = "local"
    dry_run: bool = False

    @field_validator("thread_id")
    @classmethod
    def validate_thread_id(cls, value: str | None) -> str | None:
        if value is not None and not _THREAD_ID_RE.fullmatch(value):
            raise ValueError("thread_id must be alphanumeric with '_' or '-' (max 64 chars)")
        return value


class ValidationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    syntax_valid: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class TokenUsage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class GeneratePipelineResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    thread_id: str
    status: Literal["success", "validation_failed", "dry_run"]
    spec: PipelineSpec
    code: str | None = None
    validation: ValidationReport | None = None
    repair_attempts: int = Field(default=0, ge=0)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    model_used: str
    latency_ms: int = Field(..., ge=0)


class ErrorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    error_code: str
    message: str
    request_id: str
