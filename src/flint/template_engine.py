from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from flint.schemas import KeyValueOption, PipelineSpec

ArtifactType = Literal["pyspark", "sql", "airflow_dag"]

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

PRESET_TEMPLATES: dict[str, str] = {
    "csv_to_parquet_dedup": "pyspark_csv_to_parquet_dedup.py.j2",
    "partitioned_append": "pyspark_partitioned_append.py.j2",
    "airflow_spark_submit_dag": "airflow_spark_submit_dag.py.j2",
}

_PLATFORM_SPARK_CONN_IDS: dict[str, str] = {
    "local": "spark_default",
    "spark-standalone": "spark_standalone",
    "yarn": "spark_yarn",
    "emr": "emr_default",
    "dataproc": "dataproc_default",
    "databricks": "databricks_default",
    "k8s": "spark_k8s",
}

_NON_IDENT_RE = re.compile(r"[^a-zA-Z0-9_]+")


@dataclass(frozen=True)
class TemplateMatch:
    """Result returned when a PipelineSpec matches a deterministic preset template."""

    preset_name: str
    artifact_type: ArtifactType
    template_name: str
    code: str


def _safe_doc(value: str) -> str:
    """Sanitize free text for safe inclusion inside a Python triple-quoted docstring."""
    return (
        value.replace("\\", "\\\\")
        .replace('"""', "'''")
        .replace("\r\n", " ")
        .replace("\n", " ")
        .strip()
    )


def _create_environment() -> Environment:
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    env.filters["pyrepr"] = repr
    env.filters["safe_doc"] = _safe_doc
    return env


_ENV = _create_environment()


def list_presets() -> list[str]:
    """Return all registered deterministic preset names in stable order."""
    return list(PRESET_TEMPLATES.keys())


def _merge_pii_columns(spec: PipelineSpec) -> list[str]:
    """Collect deduplicated PII columns from spec.pii_columns and mask_pii steps."""
    seen: list[str] = []
    for col in spec.pii_columns:
        if col not in seen:
            seen.append(col)
    for step in spec.transformations:
        if step.operation == "mask_pii":
            for col in step.columns:
                if col not in seen:
                    seen.append(col)
    return seen


def _csv_options_with_defaults(options: list[KeyValueOption]) -> list[KeyValueOption]:
    """Ensure CSV reader options include sensible header/inferSchema defaults when omitted."""
    existing_keys = {opt.key.lower() for opt in options}
    merged = list(options)
    if "header" not in existing_keys:
        merged.append(KeyValueOption(key="header", value="true"))
    if "inferschema" not in existing_keys:
        merged.append(KeyValueOption(key="inferSchema", value="true"))
    return merged


def _sanitize_airflow_id(raw: str, prefix: str) -> str:
    cleaned = _NON_IDENT_RE.sub("_", raw.strip()).strip("_").lower()
    if not cleaned:
        cleaned = "pipeline"
    if cleaned[0].isdigit():
        cleaned = f"{prefix}_{cleaned}"
    return f"{prefix}_{cleaned}" if not cleaned.startswith(f"{prefix}_") else cleaned


def _default_spark_conf(spec: PipelineSpec) -> dict[str, str]:
    conf: dict[str, str] = {
        "spark.sql.sources.partitionOverwriteMode": "dynamic",
    }
    if spec.platform == "yarn":
        conf["spark.submit.deployMode"] = "cluster"
    elif spec.platform == "local":
        conf["spark.master"] = "local[*]"
    return conf


def _steps_are_supported_for_partitioned_append(spec: PipelineSpec) -> bool:
    for step in spec.transformations:
        if step.operation == "filter":
            if not step.expression:
                return False
        elif step.operation == "select":
            if not step.columns:
                return False
        elif step.operation in {"deduplicate", "mask_pii"}:
            continue
        else:
            return False
    return True


def match_preset(spec: PipelineSpec, artifact_type: ArtifactType = "pyspark") -> str | None:
    """Return a deterministic preset name if spec qualifies, or None to use LLM generation."""
    if artifact_type == "airflow_dag":
        return "airflow_spark_submit_dag"

    if artifact_type != "pyspark":
        return None

    # Multi-source joins or multi-target fan-outs require LLM code synthesis.
    if len(spec.sources) != 1 or len(spec.targets) != 1:
        return None

    source = spec.sources[0]
    target = spec.targets[0]
    ops = [step.operation for step in spec.transformations]

    # Preset 1: CSV -> Parquet/Delta/Iceberg with deduplication (optional PII masking)
    if (
        source.format == "csv"
        and target.format in {"parquet", "delta", "iceberg"}
        and target.write_mode != "merge"
        and "deduplicate" in ops
        and all(op in {"deduplicate", "mask_pii"} for op in ops)
    ):
        return "csv_to_parquet_dedup"

    # Preset 2: Partitioned append into files or catalog tables with simple transforms
    if (
        target.write_mode == "append"
        and len(target.partition_by) >= 1
        and source.format != "jdbc"
        and target.format != "jdbc"
        and _steps_are_supported_for_partitioned_append(spec)
    ):
        return "partitioned_append"

    # Preset 1 fallback: simple CSV -> Parquet/Delta/Iceberg copy (no transformations)
    if (
        source.format == "csv"
        and target.format in {"parquet", "delta", "iceberg"}
        and target.write_mode != "merge"
        and not ops
    ):
        return "csv_to_parquet_dedup"

    return None


def render_preset(
    preset_name: str,
    spec: PipelineSpec,
    *,
    schedule: str = "@daily",
    application_path: str | None = None,
) -> str:
    """Render a named deterministic Jinja2 template for the given PipelineSpec."""
    if preset_name not in PRESET_TEMPLATES:
        raise ValueError(
            f"Unknown preset {preset_name!r}. Available presets: {sorted(PRESET_TEMPLATES)}"
        )

    template = _ENV.get_template(PRESET_TEMPLATES[preset_name])

    if preset_name == "csv_to_parquet_dedup":
        source = spec.sources[0]
        target = spec.targets[0]
        dedup_steps = [s for s in spec.transformations if s.operation == "deduplicate"]
        dedup_columns: list[str] = []
        for step in dedup_steps:
            for col in step.columns:
                if col not in dedup_columns:
                    dedup_columns.append(col)
        return template.render(
            spec=spec,
            source=source,
            target=target,
            source_options=_csv_options_with_defaults(source.options),
            has_dedup=bool(dedup_steps),
            dedup_columns=dedup_columns,
            pii_columns=_merge_pii_columns(spec),
        )

    if preset_name == "partitioned_append":
        source = spec.sources[0]
        target = spec.targets[0]
        source_options = (
            _csv_options_with_defaults(source.options)
            if source.format == "csv"
            else list(source.options)
        )
        return template.render(
            spec=spec,
            source=source,
            target=target,
            source_options=source_options,
            steps=spec.transformations,
            pii_columns=_merge_pii_columns(spec),
        )

    # airflow_spark_submit_dag
    dag_id = _sanitize_airflow_id(spec.job_name, prefix="flint")
    task_id = _sanitize_airflow_id(spec.job_name, prefix="run")
    app_path = application_path or f"jobs/{spec.job_name}.py"
    conn_id = _PLATFORM_SPARK_CONN_IDS.get(spec.platform, "spark_default")
    tags = ["flint", spec.platform, spec.language]
    return template.render(
        spec=spec,
        dag_id=dag_id,
        task_id=task_id,
        application_path=app_path,
        conn_id=conn_id,
        schedule=schedule,
        spark_conf=_default_spark_conf(spec),
        tags=tags,
    )


def render_if_matched(
    spec: PipelineSpec,
    artifact_type: ArtifactType = "pyspark",
    *,
    schedule: str = "@daily",
    application_path: str | None = None,
) -> TemplateMatch | None:
    """Match and deterministically render a preset template, or return None for LLM fallback."""
    preset = match_preset(spec, artifact_type=artifact_type)
    if preset is None:
        return None
    code = render_preset(
        preset,
        spec,
        schedule=schedule,
        application_path=application_path,
    )
    return TemplateMatch(
        preset_name=preset,
        artifact_type=artifact_type,
        template_name=PRESET_TEMPLATES[preset],
        code=code,
    )
