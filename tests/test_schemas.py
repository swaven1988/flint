from __future__ import annotations

import pytest
from pydantic import ValidationError

from flint.schemas import (
    DataEndpoint,
    GeneratePipelineRequest,
    GeneratePipelineResponse,
    PipelineSpec,
    TokenUsage,
    TransformationStep,
    ValidationReport,
)


def _sample_spec() -> PipelineSpec:
    return PipelineSpec(
        job_name="orders_csv_dedup_to_parquet",
        description="Read orders CSV, remove duplicates on order_id, and write Parquet.",
        source=DataEndpoint(
            format="csv",
            location="data/raw/orders.csv",
            options={"header": "true", "inferSchema": "true"},
        ),
        target=DataEndpoint(format="parquet", location="data/curated/orders"),
        transformations=[
            TransformationStep(operation="deduplicate", columns=["order_id"]),
        ],
        assumptions=["Assumed CSV includes header row"],
    )


def test_pipeline_spec_valid_and_defaults() -> None:
    spec = _sample_spec()
    assert spec.language == "pyspark"
    assert spec.platform == "local"
    assert spec.write_mode == "overwrite"
    assert spec.partition_by == []
    assert spec.pii_columns == []
    assert spec.dq_enabled is False
    assert spec.transformations[0].columns == ["order_id"]


def test_pipeline_spec_rejects_invalid_job_name_and_identifiers() -> None:
    with pytest.raises(ValidationError):
        PipelineSpec(
            job_name="bad job name; drop table",
            description="Invalid job name test case.",
            source=DataEndpoint(format="csv", location="data/in.csv"),
            target=DataEndpoint(format="parquet", location="data/out"),
        )

    with pytest.raises(ValidationError):
        TransformationStep(operation="deduplicate", columns=["order_id; os.system('rm')"])

    with pytest.raises(ValidationError):
        PipelineSpec(
            job_name="orders_job",
            description="Invalid pii column identifier test.",
            source=DataEndpoint(format="csv", location="data/in.csv"),
            target=DataEndpoint(format="parquet", location="data/out"),
            pii_columns=["123_invalid"],
        )


def test_data_endpoint_location_hygiene() -> None:
    ep = DataEndpoint(format="csv", location="  data/raw/orders.csv  ")
    assert ep.location == "data/raw/orders.csv"

    with pytest.raises(ValidationError):
        DataEndpoint(format="csv", location="   ")

    with pytest.raises(ValidationError):
        DataEndpoint(format="csv", location="data/orders.csv\nimport os")


def test_models_forbid_extra_fields() -> None:
    with pytest.raises(ValidationError):
        DataEndpoint(format="csv", location="data/in.csv", unexpected="nope")

    with pytest.raises(ValidationError):
        GeneratePipelineRequest(
            requirement="Read orders.csv and write parquet to curated.",
            extra_flag=True,
        )


def test_generate_pipeline_request_m1_constraints() -> None:
    req = GeneratePipelineRequest(
        requirement="Read data/raw/orders.csv, deduplicate on order_id, write Parquet.",
        thread_id="thr_abc123",
        dry_run=True,
    )
    assert req.target_language == "pyspark"
    assert req.platform == "local"
    assert req.dry_run is True

    # SQL is disabled at API request boundary in M1
    with pytest.raises(ValidationError):
        GeneratePipelineRequest(
            requirement="Read data/raw/orders.csv and output SQL query.",
            target_language="sql",
        )

    # Invalid thread_id rejected
    with pytest.raises(ValidationError):
        GeneratePipelineRequest(
            requirement="Read data/raw/orders.csv and write Parquet.",
            thread_id="../bad/thread",
        )

    # Too-short requirement rejected
    with pytest.raises(ValidationError):
        GeneratePipelineRequest(requirement="short")


def test_generate_pipeline_response_round_trip() -> None:
    resp = GeneratePipelineResponse(
        request_id="req_12345678",
        thread_id="thr_1234567890",
        status="success",
        spec=_sample_spec(),
        code="from pyspark.sql import SparkSession\n",
        validation=ValidationReport(passed=True, syntax_valid=True),
        repair_attempts=0,
        token_usage=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        model_used="gpt-4o-mini-2024-07-18",
        latency_ms=850,
    )
    dumped = resp.model_dump()
    assert dumped["status"] == "success"
    assert dumped["token_usage"]["total_tokens"] == 150
    assert GeneratePipelineResponse.model_validate(dumped) == resp
