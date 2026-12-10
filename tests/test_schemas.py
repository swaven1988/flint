from __future__ import annotations

import pytest
from pydantic import ValidationError

from flint.schemas import (
    CodeArtifact,
    ColumnSchema,
    DataEndpoint,
    GeneratePipelineRequest,
    GeneratePipelineResponse,
    KeyValueOption,
    PipelineSpec,
    PolicyRule,
    TableSchema,
    TargetEndpoint,
    TokenUsage,
    TransformationStep,
    ValidationReport,
)


def _sample_spec() -> PipelineSpec:
    return PipelineSpec(
        job_name="orders_csv_dedup_to_parquet",
        description="Read orders CSV, remove duplicates on order_id, and write Parquet.",
        sources=[
            DataEndpoint(
                name="orders",
                format="csv",
                location="data/raw/orders.csv",
                options=[
                    KeyValueOption(key="header", value="true"),
                    KeyValueOption(key="inferSchema", value="true"),
                ],
            ),
        ],
        targets=[
            TargetEndpoint(
                name="curated_orders",
                input="clean_orders",
                format="parquet",
                location="data/curated/orders",
            ),
        ],
        transformations=[
            TransformationStep(
                operation="deduplicate",
                inputs=["orders"],
                output="clean_orders",
                columns=["order_id"],
            ),
        ],
        assumptions=["Assumed CSV includes header row"],
    )


def test_pipeline_spec_rejects_invalid_job_name_and_identifiers() -> None:
    with pytest.raises(ValidationError, match="job_name"):
        PipelineSpec.model_validate(
            {
                **_sample_spec().model_dump(),
                "job_name": "bad job name; drop table",
            }
        )

    with pytest.raises(ValidationError, match="Invalid column identifier"):
        TransformationStep(
            operation="deduplicate",
            inputs=["orders"],
            output="clean_orders",
            columns=["order_id; os.system('rm')"],
        )

    with pytest.raises(ValidationError, match="Invalid column identifier"):
        PipelineSpec.model_validate(
            {
                **_sample_spec().model_dump(),
                "pii_columns": ["123_invalid"],
            }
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
    ep = DataEndpoint(
        name="orders",
        format="csv",
        location="  data/raw/orders.csv  ",
    )
    assert ep.location == "data/raw/orders.csv"

    with pytest.raises(ValidationError, match="location must not be blank"):
        DataEndpoint(
            name="orders",
            format="csv",
            location="   ",
        )

    with pytest.raises(ValidationError, match="control characters"):
        DataEndpoint(
            name="orders",
            format="csv",
            location="data/orders.csv\nimport os",
        )


def test_models_forbid_extra_fields() -> None:
    with pytest.raises(ValidationError, match="extra_forbidden"):
        DataEndpoint(
            name="orders",
            format="csv",
            location="data/in.csv",
            unexpected="nope",
        )

    with pytest.raises(ValidationError, match="extra_forbidden"):
        GeneratePipelineRequest(
            requirement="Read orders.csv and write parquet to curated.",
            extra_flag=True,
        )

    with pytest.raises(ValidationError, match="extra_forbidden"):
        KeyValueOption(
            key="header",
            value="true",
            unexpected="nope",
        )


def test_generate_pipeline_request_m2_constraints() -> None:
    req = GeneratePipelineRequest(
        requirement="Read orders CSV and write Parquet.",
        thread_id="thr_abc123",
        dry_run=True,
    )

    assert req.artifact_types == ["pyspark"]
    assert req.catalog_tables == []
    assert req.platform == "local"
    assert req.dry_run is True

    with pytest.raises(ValidationError, match="thread_id"):
        GeneratePipelineRequest(
            requirement="Read orders CSV and write Parquet.",
            thread_id="../bad/thread",
        )

    with pytest.raises(ValidationError, match="requirement"):
        GeneratePipelineRequest(requirement="short")


def test_generate_pipeline_request_multiple_artifacts() -> None:
    req = GeneratePipelineRequest(
        requirement="Read orders CSV and write Parquet.",
        artifact_types=["pyspark", "sql", "airflow_dag"],
        catalog_tables=["sales.orders", "sales.customers"],
    )

    assert req.artifact_types == ["pyspark", "sql", "airflow_dag"]
    assert req.catalog_tables == ["sales.orders", "sales.customers"]

    with pytest.raises(ValidationError, match="artifact_types"):
        GeneratePipelineRequest(
            requirement="Read orders CSV and write Parquet.",
            artifact_types=["java"],
        )

    with pytest.raises(ValidationError, match="artifact_types"):
        GeneratePipelineRequest(
            requirement="Read orders CSV and write Parquet.",
            artifact_types=[],
        )

    with pytest.raises(ValidationError, match="Duplicate artifact types"):
        GeneratePipelineRequest(
            requirement="Read orders CSV and write Parquet.",
            artifact_types=["pyspark", "pyspark"],
        )


def test_generate_pipeline_response_round_trip() -> None:
    resp = GeneratePipelineResponse(
        request_id="req_12345678",
        thread_id="thr_1234567890",
        status="success",
        spec=_sample_spec(),
        artifacts={
            "pyspark": CodeArtifact(
                code="from pyspark.sql import SparkSession\n",
                validation=ValidationReport(
                    passed=True,
                    syntax_valid=True,
                ),
                repair_attempts=0,
            ),
            "sql": CodeArtifact(
                code="SELECT * FROM orders",
                validation=ValidationReport(
                    passed=True,
                    syntax_valid=True,
                ),
                repair_attempts=1,
            ),
        },
        token_usage=TokenUsage(
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
        ),
        model_used="gpt-4o-mini-2024-07-18",
        latency_ms=850,
    )

    dumped = resp.model_dump()

    assert dumped["status"] == "success"
    assert dumped["token_usage"]["total_tokens"] == 150
    assert len(dumped["artifacts"]) == 2
    assert dumped["artifacts"]["pyspark"]["repair_attempts"] == 0
    assert dumped["artifacts"]["sql"]["repair_attempts"] == 1
    assert GeneratePipelineResponse.model_validate(dumped) == resp


def test_minimal_pipeline_without_transformations() -> None:
    spec = PipelineSpec(
        job_name="simple_csv_to_parquet",
        description="Read CSV and write Parquet.",
        sources=[
            DataEndpoint(
                name="orders",
                format="csv",
                location="data/orders.csv",
            ),
        ],
        targets=[
            TargetEndpoint(
                name="output_orders",
                input="orders",
                format="parquet",
                location="data/output",
            ),
        ],
    )

    assert len(spec.sources) == 1
    assert len(spec.targets) == 1
    assert spec.transformations == []
    assert spec.sources[0].options == []
    assert spec.targets[0].options == []
    assert spec.targets[0].partition_by == []
    assert spec.pii_columns == []
    assert spec.assumptions == []


def test_multi_source_multi_target_pipeline() -> None:
    spec = PipelineSpec(
        job_name="customer_orders_pipeline",
        description="Join customers and orders and write to multiple targets.",
        sources=[
            DataEndpoint(
                name="customers",
                format="csv",
                location="data/customers.csv",
            ),
            DataEndpoint(
                name="orders",
                format="parquet",
                location="data/orders",
            ),
        ],
        transformations=[
            TransformationStep(
                operation="join",
                inputs=["customers", "orders"],
                output="customer_orders",
                columns=["customer_id"],
            ),
        ],
        targets=[
            TargetEndpoint(
                name="parquet_output",
                input="customer_orders",
                format="parquet",
                location="data/output/parquet",
                write_mode="overwrite",
            ),
            TargetEndpoint(
                name="delta_output",
                input="customer_orders",
                format="delta",
                location="data/output/delta",
                write_mode="append",
                partition_by=["order_date"],
            ),
        ],
    )

    assert len(spec.sources) == 2
    assert len(spec.targets) == 2
    assert spec.transformations[0].inputs == ["customers", "orders"]
    assert spec.targets[0].input == "customer_orders"
    assert spec.targets[1].input == "customer_orders"
    assert spec.targets[0].write_mode == "overwrite"
    assert spec.targets[1].write_mode == "append"
    assert spec.targets[0].partition_by == []
    assert spec.targets[1].partition_by == ["order_date"]


def test_invalid_dataset_relationships() -> None:
    # Duplicate source name
    data = _sample_spec().model_dump()
    data["sources"].append(data["sources"][0])

    with pytest.raises(ValidationError, match="Duplicate source name"):
        PipelineSpec.model_validate(data)

    # Unknown transformation input
    data = _sample_spec().model_dump()
    data["transformations"][0]["inputs"] = ["unknown_dataset"]

    with pytest.raises(ValidationError, match="Unknown input dataset"):
        PipelineSpec.model_validate(data)

    # Duplicate transformation output
    data = _sample_spec().model_dump()
    data["transformations"][0]["output"] = "orders"

    with pytest.raises(ValidationError, match="Duplicate dataset name"):
        PipelineSpec.model_validate(data)

    # Unknown target input
    data = _sample_spec().model_dump()
    data["targets"][0]["input"] = "unknown_dataset"

    with pytest.raises(ValidationError, match="Unknown target input dataset"):
        PipelineSpec.model_validate(data)

    # Duplicate target name
    data = _sample_spec().model_dump()
    data["targets"].append(data["targets"][0])

    with pytest.raises(ValidationError, match="Duplicate dataset name"):
        PipelineSpec.model_validate(data)


def test_pipeline_requires_sources_and_targets() -> None:
    # Empty sources
    data = _sample_spec().model_dump()
    data["sources"] = []

    with pytest.raises(ValidationError, match="sources"):
        PipelineSpec.model_validate(data)

    # Empty targets
    data = _sample_spec().model_dump()
    data["targets"] = []

    with pytest.raises(ValidationError, match="targets"):
        PipelineSpec.model_validate(data)


def test_transformation_execution_order() -> None:
    data = _sample_spec().model_dump()

    data["transformations"].append(
        {
            "operation": "filter",
            "inputs": ["clean_orders"],
            "output": "filtered_orders",
        }
    )

    data["targets"][0]["input"] = "filtered_orders"

    # Correct execution order
    spec = PipelineSpec.model_validate(data)
    assert len(spec.transformations) == 2

    # Incorrect execution order
    data["transformations"].reverse()

    with pytest.raises(ValidationError, match="Unknown input dataset"):
        PipelineSpec.model_validate(data)


def test_catalog_retrieval_models() -> None:
    column = ColumnSchema(name="customer_id")

    assert column.data_type is None
    assert column.nullable is True
    assert column.is_pii is False
    assert column.comment is None

    table = TableSchema(
        full_name="sales.customers",
        columns=[column],
        match_type="exact",
    )

    assert table.dialect == "spark"
    assert table.columns[0].name == "customer_id"
    assert table.partition_columns == []
    assert table.raw_ddl == ""
    assert table.match_type == "exact"

    policy = PolicyRule(
        policy_id="PII_001",
        title="Mask customer email",
        category="pii",
        body="Mask email addresses before writing to targets.",
    )

    assert policy.severity == "WARN"
    assert policy.category == "pii"


def test_invalid_artifact_response() -> None:
    with pytest.raises(ValidationError, match="Unsupported artifact type"):
        GeneratePipelineResponse(
            request_id="req_12345678",
            thread_id="thr_1234567890",
            status="success",
            spec=_sample_spec(),
            artifacts={
                "java": CodeArtifact(code="public class Main {}"),
            },
            model_used="test-model",
            latency_ms=100,
        )

    with pytest.raises(ValidationError, match="repair_attempts"):
        CodeArtifact(
            code="SELECT * FROM orders",
            repair_attempts=-1,
        )


def test_invalid_dataset_identifiers() -> None:
    with pytest.raises(ValidationError, match="Invalid dataset name"):
        DataEndpoint(
            name="123_orders",
            format="csv",
            location="data/orders.csv",
        )

    with pytest.raises(ValidationError, match="Invalid input dataset name"):
        TargetEndpoint(
            name="output_orders",
            input="invalid input",
            format="parquet",
            location="data/output",
        )

    with pytest.raises(ValidationError, match="Invalid output dataset name"):
        TransformationStep(
            operation="deduplicate",
            inputs=["orders"],
            output="invalid output",
        )

    with pytest.raises(ValidationError, match="inputs"):
        TransformationStep(
            operation="deduplicate",
            inputs=[],
            output="clean_orders",
        )

    with pytest.raises(ValidationError, match="Invalid column identifier"):
        TargetEndpoint(
            name="output_orders",
            input="orders",
            format="parquet",
            location="data/output",
            partition_by=["123_date"],
        )


def test_pipeline_spec_valid_and_defaults() -> None:
    spec = _sample_spec()

    assert spec.language == "pyspark"
    assert spec.platform == "local"
    assert spec.targets[0].write_mode == "overwrite"
    assert spec.targets[0].partition_by == []
    assert spec.pii_columns == []
    assert spec.dq_enabled is False

    assert len(spec.sources) == 1
    assert len(spec.targets) == 1
    assert spec.sources[0].name == "orders"
    assert spec.targets[0].input == "clean_orders"

    assert spec.transformations[0].columns == ["order_id"]
    assert spec.transformations[0].inputs == ["orders"]
    assert spec.transformations[0].output == "clean_orders"


@pytest.mark.integration
def test_openai_strict_pipeline_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langchain.chat_models import init_chat_model

    from flint.config import settings

    monkeypatch.setenv("LANGSMITH_TRACING", "false")

    model = init_chat_model(
        settings.llm_model,
        temperature=0,
        timeout=settings.llm_timeout_seconds,
    )

    structured_model = model.with_structured_output(
        PipelineSpec,
        method="function_calling",
        strict=True,
    )

    result = structured_model.invoke(
        "Create a pipeline that reads data/orders.csv "
        "with header=true and writes to data/output "
        "in Parquet format without transformations."
    )

    assert isinstance(result, PipelineSpec)
    assert len(result.sources) == 1
    assert len(result.targets) == 1
    assert result.transformations == []
    assert KeyValueOption(key="header", value="true") in result.sources[0].options


@pytest.mark.integration
def test_gemini_pipeline_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langchain.chat_models import init_chat_model

    from flint.config import settings

    monkeypatch.setenv("LANGSMITH_TRACING", "false")

    assert settings.fallback_model is not None
    assert settings.fallback_model.startswith("google_genai:")

    model = init_chat_model(
        settings.fallback_model,
        temperature=0,
        timeout=settings.llm_timeout_seconds,
    )

    structured_model = model.with_structured_output(PipelineSpec)

    result = structured_model.invoke(
        "Create a pipeline that reads data/orders.csv "
        "with header=true and writes to data/output "
        "in Parquet format without transformations."
    )

    assert isinstance(result, PipelineSpec)
    assert len(result.sources) == 1
    assert len(result.targets) == 1
    assert result.transformations == []
    assert KeyValueOption(key="header", value="true") in result.sources[0].options
