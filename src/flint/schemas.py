from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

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


class KeyValueOption(BaseModel):
    """A single reader or writer configuration option."""

    model_config = ConfigDict(extra="forbid")
    key: str
    value: str


class DataEndpoint(BaseModel):
    """Source or target dataset specification."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    format: DataFormat
    location: str = Field(
        ...,
        min_length=1,
        max_length=256,
        description="File path, S3/GCS URI, or database.table identifier",
    )
    options: list[KeyValueOption] = Field(
        default_factory=list,
        description="Reader/writer options such as header=true",
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if not _IDENT_RE.fullmatch(value):
            raise ValueError(f"Invalid dataset name: {value!r}")
        return value

    @field_validator("location")
    @classmethod
    def validate_location(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("location must not be blank")
        if _CONTROL_CHAR_RE.search(cleaned):
            raise ValueError("location must not contain newlines or control characters")
        return cleaned


class TargetEndpoint(DataEndpoint):
    """Target dataset with independent write configuration."""

    input: str = Field(..., min_length=1)
    write_mode: WriteMode = "overwrite"
    partition_by: list[str] = Field(default_factory=list)

    @field_validator("input")
    @classmethod
    def validate_input(cls, value: str) -> str:
        if not _IDENT_RE.fullmatch(value):
            raise ValueError(f"Invalid input dataset name: {value!r}")
        return value

    @field_validator("partition_by")
    @classmethod
    def validate_partition_by(cls, cols: list[str]) -> list[str]:
        return _validate_identifiers(cols)


class TransformationStep(BaseModel):
    """Ordered, structured transformation extracted from natural language."""

    model_config = ConfigDict(extra="forbid")

    operation: TransformationOp
    inputs: list[str] = Field(..., min_length=1)
    output: str = Field(..., min_length=1)
    columns: list[str] = Field(default_factory=list)
    expression: str | None = Field(default=None, max_length=500)
    notes: str | None = Field(default=None, max_length=300)

    @field_validator("inputs")
    @classmethod
    def validate_inputs(cls, values: list[str]) -> list[str]:
        return _validate_identifiers(values)

    @field_validator("output")
    @classmethod
    def validate_output(cls, value: str) -> str:
        if not _IDENT_RE.fullmatch(value):
            raise ValueError(f"Invalid output dataset name: {value!r}")
        return value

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

    sources: list[DataEndpoint] = Field(..., min_length=1)
    targets: list[TargetEndpoint] = Field(..., min_length=1)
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

    @field_validator("pii_columns")
    @classmethod
    def validate_ident_lists(cls, cols: list[str]) -> list[str]:
        return _validate_identifiers(cols)


    @model_validator(mode="after")
    def validate_dataset_relationships(self) -> PipelineSpec:
        available_datasets: set[str] = set()

        for source in self.sources:
            if source.name in available_datasets:
                raise ValueError(f"Duplicate source name: {source.name}")

            available_datasets.add(source.name)
        for step in self.transformations:
            for input_name in step.inputs:
                if input_name not in available_datasets:
                    raise ValueError(f"Unknown input dataset: {input_name}")
            if step.output in available_datasets:
                raise ValueError(f"Duplicate dataset name: {step.output}")

            available_datasets.add(step.output)

        target_names: set[str] = set()

        for target in self.targets:
            if target.input not in available_datasets:
                raise ValueError(f"Unknown target input dataset: {target.input}")

            if target.name in available_datasets or target.name in target_names:
                raise ValueError(f"Duplicate dataset name: {target.name}")

            target_names.add(target.name)

        return self


class ColumnSchema(BaseModel):
    """Metadata for a column retrieved from the catalog."""

    model_config = ConfigDict(extra="forbid")

    name: str
    data_type: str | None = None
    nullable: bool = True
    is_pii: bool = False
    comment: str | None = None


class TableSchema(BaseModel):
    """Metadata for a table retrieved from the catalog."""

    model_config = ConfigDict(extra="forbid")

    full_name: str
    dialect: Literal["spark", "hive", "postgres", "snowflake"] = "spark"
    columns: list[ColumnSchema] = Field(default_factory=list)
    partition_columns: list[str] = Field(default_factory=list)
    raw_ddl: str = ""
    match_type: Literal["exact", "vector"] = "exact"


class PolicyRule(BaseModel):
    """Organizational policy retrieved from the catalog."""

    model_config = ConfigDict(extra="forbid")

    policy_id: str
    title: str
    category: Literal["pii", "partitioning", "naming", "security"]
    severity: Literal["INFO", "WARN", "BLOCK"] = "WARN"
    body: str


class ValidationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    syntax_valid: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class CodeArtifact(BaseModel):
    """Generated code and its individual validation results."""

    model_config = ConfigDict(extra="forbid")

    code: str
    validation: ValidationReport | None = None
    repair_attempts: int = Field(default=0, ge=0)
    used_template: bool = False


# ── API Request / Response Contracts ──────────────────────────────────────────
class GeneratePipelineRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requirement: str = Field(..., min_length=10, max_length=2000)
    thread_id: str | None = Field(
        default=None,
        description="Pass an existing thread_id to iteratively refine a prior PipelineSpec",
    )

    # Legacy M1 field retained until API and graph migration.
    target_language: Literal["pyspark"] = "pyspark"
    artifact_types: list[Literal["pyspark", "sql", "airflow_dag"]] = Field(
        default_factory=lambda: ["pyspark"],
        min_length=1,
    )
    catalog_tables: list[str] = Field(default_factory=list)
    platform: Platform = "local"
    dry_run: bool = False

    @field_validator("artifact_types")
    @classmethod
    def validate_artifact_types(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("Duplicate artifact types are not allowed")
        return values

    @field_validator("thread_id")
    @classmethod
    def validate_thread_id(cls, value: str | None) -> str | None:
        if value is not None and not _THREAD_ID_RE.fullmatch(value):
            raise ValueError("thread_id must be alphanumeric with '_' or '-' (max 64 chars)")
        return value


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
    artifacts: dict[str, CodeArtifact] = Field(default_factory=dict)
    code: str | None = None
    validation: ValidationReport | None = None
    repair_attempts: int = Field(default=0, ge=0)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    model_used: str
    latency_ms: int = Field(..., ge=0)

    @field_validator("artifacts")
    @classmethod
    def validate_artifacts(cls, values: dict[str, CodeArtifact]) -> dict[str, CodeArtifact]:
        allowed_types = {"pyspark", "sql", "airflow_dag"}

        for artifact_type in values:
            if artifact_type not in allowed_types:
                raise ValueError(f"Unsupported artifact type: {artifact_type}")

        return values


class ErrorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    error_code: str
    message: str
    request_id: str
