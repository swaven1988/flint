import json
from threading import Barrier
from unittest.mock import MagicMock, patch

import pytest
from langgraph.errors import GraphRecursionError

from flint.graph import build_pipeline_graph
from flint.prompts import (
    GENERATE_CODE_PROMPT,
    GENERATE_DAG_PROMPT,
    GENERATE_SQL_PROMPT,
    REPAIR_DAG_PROMPT,
    REPAIR_SQL_PROMPT,
)
from flint.schemas import (
    ColumnSchema,
    PipelineSpec,
    PolicyRule,
    TableSchema,
)


@pytest.fixture(autouse=True)
def mock_retrieval(request):
    """Mock catalog retrieval for offline graph tests."""
    if request.node.get_closest_marker("integration"):
        yield
        return

    with patch(
        "flint.graph.retrieve_context",
        return_value={
            "schema_context": [],
            "policy_context": [],
        },
    ) as mock:
        yield mock


def _orders_spec(*, with_dedup: bool = True) -> PipelineSpec:
    transformations = (
        [
            {
                "operation": "deduplicate",
                "inputs": ["orders"],
                "output": "orders_dedup",
                "columns": ["order_id"],
            }
        ]
        if with_dedup
        else []
    )

    target_input = "orders_dedup" if with_dedup else "orders"

    return PipelineSpec(
        job_name="orders_pipeline",
        description="Remove duplicate orders and save as Parquet",
        sources=[
            {
                "name": "orders",
                "format": "csv",
                "location": "data/raw/orders.csv",
            }
        ],
        targets=[
            {
                "name": "orders_curated",
                "input": target_input,
                "format": "parquet",
                "location": "data/curated/orders",
            }
        ],
        transformations=transformations,
    )


def test_successful_pipeline_generation():
    spec = _orders_spec(with_dedup=True)

    generated_code = """
from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("orders_pipeline").getOrCreate()
df = spark.read.csv("data/raw/orders.csv", header=True)
df = df.dropDuplicates(["order_id"])
df.write.mode("overwrite").parquet("data/curated/orders")
spark.stop()
"""

    mock_parser = MagicMock()
    mock_parser.invoke.return_value = spec

    mock_generator = MagicMock()
    mock_generator.invoke.return_value.content = generated_code

    with patch(
        "flint.graph.get_llm",
        side_effect=[mock_parser, mock_generator],
    ) as mock_get_llm:
        graph = build_pipeline_graph()

        result = graph.invoke(
            {
                "requirement": (
                    "Read orders CSV, remove duplicates on order_id, and save as Parquet."
                ),
                "target_language": "pyspark",
                "platform": "local",
                "dry_run": False,
            },
            config={
                "configurable": {"thread_id": "test_success"},
                "recursion_limit": 12,
            },
        )

    assert result["spec"] == spec
    assert result["code"] == generated_code.strip()
    assert result["validation"].passed is True
    assert result["validation"].syntax_valid is True
    assert result["repair_attempts"] == 0
    assert mock_get_llm.call_count == 2


def test_dry_run_skips_code_generation():
    spec = _orders_spec(with_dedup=False)

    mock_parser = MagicMock()
    mock_parser.invoke.return_value = spec

    with patch(
        "flint.graph.get_llm",
        return_value=mock_parser,
    ) as mock_get_llm:
        graph = build_pipeline_graph()

        result = graph.invoke(
            {
                "requirement": "Read orders CSV and save as Parquet.",
                "target_language": "pyspark",
                "platform": "local",
                "dry_run": True,
            },
            config={
                "configurable": {"thread_id": "test_dry_run"},
                "recursion_limit": 12,
            },
        )

    assert result["spec"] == spec
    assert result["code"] is None
    assert result["validation"] is None
    assert result["repair_attempts"] == 0
    assert mock_get_llm.call_count == 1


def test_successful_code_repair():
    spec = _orders_spec(with_dedup=True)

    invalid_code = 'df = df.dropDuplicates(["order_id"]'

    repaired_code = """
from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("orders_pipeline").getOrCreate()
df = spark.read.csv("data/raw/orders.csv", header=True)
df = df.dropDuplicates(["order_id"])
df.write.mode("overwrite").parquet("data/curated/orders")
spark.stop()
"""

    mock_parser = MagicMock()
    mock_parser.invoke.return_value = spec

    mock_generator = MagicMock()
    mock_generator.invoke.return_value.content = invalid_code

    mock_repair = MagicMock()
    mock_repair.invoke.return_value.content = repaired_code

    with patch(
        "flint.graph.get_llm",
        side_effect=[mock_parser, mock_generator, mock_repair],
    ) as mock_get_llm:
        graph = build_pipeline_graph()

        result = graph.invoke(
            {
                "requirement": "Remove duplicate orders and save as Parquet.",
                "target_language": "pyspark",
                "platform": "local",
                "dry_run": False,
            },
            config={
                "configurable": {"thread_id": "test_repair"},
                "recursion_limit": 12,
            },
        )

    assert result["spec"] == spec
    assert result["code"] == repaired_code.strip()
    assert result["validation"].passed is True
    assert result["validation"].syntax_valid is True
    assert result["repair_attempts"] == 1
    assert mock_get_llm.call_count == 3


def test_maximum_repair_attempts():
    spec = _orders_spec(with_dedup=False)

    invalid_code = 'df = df.dropDuplicates(["order_id"]'

    mock_parser = MagicMock()
    mock_parser.invoke.return_value = spec

    mock_generator = MagicMock()
    mock_generator.invoke.return_value.content = invalid_code

    mock_repair = MagicMock()
    mock_repair.invoke.return_value.content = invalid_code

    with (
        patch(
            "flint.graph.get_llm",
            side_effect=[
                mock_parser,
                mock_generator,
                mock_repair,
                mock_repair,
            ],
        ) as mock_get_llm,
        patch("flint.graph.settings.max_repair_attempts", 2),
    ):
        graph = build_pipeline_graph()

        result = graph.invoke(
            {
                "requirement": "Remove duplicate orders and save as Parquet.",
                "target_language": "pyspark",
                "platform": "local",
                "dry_run": False,
            },
            config={
                "configurable": {"thread_id": "test_max_repairs"},
                "recursion_limit": 12,
            },
        )

    assert result["validation"].passed is False
    assert result["validation"].syntax_valid is False
    assert result["repair_attempts"] == 2
    assert mock_get_llm.call_count == 4
    assert mock_repair.invoke.call_count == 2


def test_multi_turn_refinement():
    original_spec = _orders_spec(with_dedup=True)

    refined_spec = PipelineSpec.model_validate(
        {
            **original_spec.model_dump(),
            "transformations": [
                {
                    "operation": "deduplicate",
                    "inputs": ["orders"],
                    "output": "orders_dedup",
                    "columns": ["order_id"],
                },
                {
                    "operation": "filter",
                    "inputs": ["orders_dedup"],
                    "output": "orders_filtered",
                    "expression": "amount > 100",
                },
            ],
            "targets": [
                {
                    "name": "orders_curated",
                    "input": "orders_filtered",
                    "format": "parquet",
                    "location": "data/curated/orders",
                }
            ],
        }
    )

    mock_parser = MagicMock()
    mock_parser.invoke.side_effect = [
        original_spec,
        refined_spec,
    ]

    with patch(
        "flint.graph.get_llm",
        return_value=mock_parser,
    ) as mock_get_llm:
        graph = build_pipeline_graph()

        config = {
            "configurable": {"thread_id": "test_multi_turn"},
            "recursion_limit": 12,
        }

        first_result = graph.invoke(
            {
                "requirement": "Remove duplicate orders and save as Parquet.",
                "dry_run": True,
                "target_language": "pyspark",
                "platform": "local",
            },
            config=config,
        )

        second_result = graph.invoke(
            {
                "requirement": "Also filter orders where amount > 100.",
                "dry_run": True,
                "target_language": "pyspark",
                "platform": "local",
            },
            config=config,
        )

    assert first_result["spec"] == original_spec
    assert second_result["spec"] == refined_spec
    assert len(second_result["spec"].transformations) == 2
    assert second_result["spec"].sources == original_spec.sources
    assert second_result["spec"].targets[0].location == original_spec.targets[0].location
    assert mock_get_llm.call_count == 2

    second_messages = mock_parser.invoke.call_args_list[1].args[0]
    second_prompt = second_messages[1][1]

    assert "Previous PipelineSpec:" in second_prompt
    assert original_spec.model_dump_json(indent=2) in second_prompt
    assert "Also filter orders where amount > 100." in second_prompt


def test_per_request_state_reset():
    spec = _orders_spec(with_dedup=False)

    def parse_response(messages, config):
        callback = config["callbacks"][0]
        callback.prompt_tokens = 100
        callback.completion_tokens = 50
        callback.total_tokens = 150
        callback.model_used = "mock-parser"
        return spec

    mock_parser = MagicMock()
    mock_parser.invoke.side_effect = parse_response

    mock_generator = MagicMock()
    mock_generator.invoke.return_value.content = "print("

    def repair_response(messages, config):
        callback = config["callbacks"][0]
        callback.prompt_tokens = 200
        callback.completion_tokens = 100
        callback.total_tokens = 300
        callback.model_used = "mock-repair"

        response = MagicMock()
        response.content = 'print("Repaired")'
        return response

    mock_repair = MagicMock()
    mock_repair.invoke.side_effect = repair_response

    with (
        patch(
            "flint.graph.get_llm",
            side_effect=[
                mock_parser,
                mock_generator,
                mock_repair,
                mock_parser,
            ],
        ),
        patch("flint.graph.settings.max_repair_attempts", 2),
    ):
        graph = build_pipeline_graph()

        config = {
            "configurable": {"thread_id": "test_state_reset"},
            "recursion_limit": 12,
        }

        first_result = graph.invoke(
            {
                "requirement": "Read orders and save as Parquet.",
                "target_language": "pyspark",
                "platform": "local",
                "dry_run": False,
            },
            config=config,
        )

        second_result = graph.invoke(
            {
                "requirement": "Keep the existing pipeline specification.",
                "target_language": "pyspark",
                "platform": "local",
                "dry_run": True,
            },
            config=config,
        )

    assert first_result["repair_attempts"] == 1
    assert first_result["validation"].passed is True
    assert first_result["code"] is not None
    assert first_result["token_usage"].total_tokens == 450
    assert first_result["model_used"] == "mock-repair"

    assert second_result["repair_attempts"] == 0
    assert second_result["validation"] is None
    assert second_result["code"] is None
    assert second_result["token_usage"].total_tokens == 150
    assert second_result["model_used"] == "mock-parser"
    assert second_result["spec"] == spec


def test_recursion_limit_enforcement():
    spec = _orders_spec(with_dedup=False)

    mock_parser = MagicMock()
    mock_parser.invoke.return_value = spec

    mock_generator = MagicMock()
    mock_generator.invoke.return_value.content = "print("

    mock_repair = MagicMock()
    mock_repair.invoke.return_value.content = "print("

    with (
        patch(
            "flint.graph.get_llm",
            side_effect=[
                mock_parser,
                mock_generator,
                mock_repair,
                mock_repair,
            ],
        ),
        patch("flint.graph.settings.max_repair_attempts", 2),
    ):
        graph = build_pipeline_graph()

        with pytest.raises(GraphRecursionError):
            graph.invoke(
                {
                    "requirement": "Read orders and save as Parquet.",
                    "target_language": "pyspark",
                    "platform": "local",
                    "dry_run": False,
                },
                config={
                    "configurable": {
                        "thread_id": "test_recursion_limit",
                    },
                    "recursion_limit": 4,
                },
            )


def test_parallel_artifact_generation():
    spec = _orders_spec(with_dedup=True)

    generated_outputs = {
        GENERATE_CODE_PROMPT: ('df = df.dropDuplicates(["order_id"])'),
        GENERATE_SQL_PROMPT: ("SELECT DISTINCT order_id FROM orders"),
        GENERATE_DAG_PROMPT: """
from airflow import DAG
from airflow.providers.apache.spark.operators.spark_submit import SparkSubmitOperator

with DAG(dag_id="orders_pipeline") as dag:
    spark_task = SparkSubmitOperator(
        task_id="process_orders",
        application="orders_pipeline.py",
    )
""",
    }

    barrier = Barrier(3)

    mock_parser = MagicMock()
    mock_parser.invoke.return_value = spec

    def generate_response(messages, config):
        system_prompt = messages[0][1]

        barrier.wait(timeout=10)

        response = MagicMock()
        response.content = generated_outputs[system_prompt]
        return response

    mock_generator = MagicMock()
    mock_generator.invoke.side_effect = generate_response

    def mock_llm(schema=None):
        if schema is PipelineSpec:
            return mock_parser

        return mock_generator

    with patch(
        "flint.graph.get_llm",
        side_effect=mock_llm,
    ) as mock_get_llm:
        graph = build_pipeline_graph()

        result = graph.invoke(
            {
                "requirement": "Remove duplicate orders and save as Parquet.",
                "artifact_types": [
                    "pyspark",
                    "sql",
                    "airflow_dag",
                ],
                "target_language": "pyspark",
                "platform": "local",
                "dry_run": False,
            },
            config={
                "configurable": {
                    "thread_id": "test_parallel_artifacts",
                },
                "recursion_limit": 12,
                "max_concurrency": 3,
            },
        )

    artifacts = result["artifacts"]

    assert set(artifacts) == {
        "pyspark",
        "sql",
        "airflow_dag",
    }

    for artifact in artifacts.values():
        assert artifact.validation.passed is True
        assert artifact.repair_attempts == 0

    assert result["code"] == artifacts["pyspark"].code
    assert result["validation"] == artifacts["pyspark"].validation
    assert mock_get_llm.call_count == 4
    assert mock_generator.invoke.call_count == 3


def test_selective_artifact_generation():
    spec = _orders_spec(with_dedup=True)

    mock_parser = MagicMock()
    mock_parser.invoke.return_value = spec

    mock_generator = MagicMock()
    mock_generator.invoke.return_value.content = "SELECT DISTINCT order_id FROM orders"

    with patch(
        "flint.graph.get_llm",
        side_effect=[mock_parser, mock_generator],
    ) as mock_get_llm:
        graph = build_pipeline_graph()

        result = graph.invoke(
            {
                "requirement": "Generate SQL to remove duplicate orders.",
                "artifact_types": ["sql"],
                "platform": "local",
                "dry_run": False,
            },
            config={
                "configurable": {
                    "thread_id": "test_selective_artifacts",
                },
                "recursion_limit": 12,
            },
        )

    assert set(result["artifacts"]) == {"sql"}
    assert result["artifacts"]["sql"].validation.passed is True
    assert result["artifacts"]["sql"].repair_attempts == 0

    assert result["code"] is None
    assert result["validation"] is None
    assert result["repair_attempts"] == 0

    messages = mock_generator.invoke.call_args.args[0]
    assert messages[0][1] == GENERATE_SQL_PROMPT

    assert mock_get_llm.call_count == 2


def test_independent_artifact_repair():
    spec = _orders_spec(with_dedup=True)

    generated_outputs = {
        GENERATE_CODE_PROMPT: ('df = df.dropDuplicates(["order_id"])'),
        GENERATE_SQL_PROMPT: "SELECT (",
        REPAIR_SQL_PROMPT: "SELECT (",
    }

    mock_parser = MagicMock()
    mock_parser.invoke.return_value = spec

    def generate_response(messages, config):
        system_prompt = messages[0][1]

        response = MagicMock()
        response.content = generated_outputs[system_prompt]
        return response

    mock_generator = MagicMock()
    mock_generator.invoke.side_effect = generate_response

    def mock_llm(schema=None):
        if schema is PipelineSpec:
            return mock_parser

        return mock_generator

    with (
        patch(
            "flint.graph.get_llm",
            side_effect=mock_llm,
        ) as mock_get_llm,
        patch("flint.graph.settings.max_repair_attempts", 2),
    ):
        graph = build_pipeline_graph()

        result = graph.invoke(
            {
                "requirement": "Generate PySpark and SQL for orders.",
                "artifact_types": ["pyspark", "sql"],
                "dry_run": False,
            },
            config={
                "configurable": {
                    "thread_id": "test_independent_repair",
                },
                "recursion_limit": 12,
            },
        )

    artifacts = result["artifacts"]

    assert set(artifacts) == {"pyspark", "sql"}

    assert artifacts["pyspark"].validation.passed is True
    assert artifacts["pyspark"].repair_attempts == 0

    assert artifacts["sql"].validation.passed is False
    assert artifacts["sql"].repair_attempts == 2

    prompts_used = [call.args[0][0][1] for call in mock_generator.invoke.call_args_list]

    assert prompts_used.count(GENERATE_CODE_PROMPT) == 1
    assert prompts_used.count(GENERATE_SQL_PROMPT) == 1
    assert prompts_used.count(REPAIR_SQL_PROMPT) == 2

    assert mock_get_llm.call_count == 5


def test_dag_repair_uses_dedicated_repair_prompt():
    spec = _orders_spec(with_dedup=True)

    valid_dag = """
from airflow import DAG
from airflow.providers.apache.spark.operators.spark_submit import SparkSubmitOperator

with DAG(dag_id="orders_pipeline") as dag:
    spark_task = SparkSubmitOperator(
        task_id="process_orders",
        application="orders_pipeline.py",
    )
"""

    generated_outputs = {
        GENERATE_DAG_PROMPT: "with DAG(",
        REPAIR_DAG_PROMPT: valid_dag,
    }

    mock_parser = MagicMock()
    mock_parser.invoke.return_value = spec

    def generate_response(messages, config):
        response = MagicMock()
        response.content = generated_outputs[messages[0][1]]
        return response

    mock_generator = MagicMock()
    mock_generator.invoke.side_effect = generate_response

    def mock_llm(schema=None):
        if schema is PipelineSpec:
            return mock_parser

        return mock_generator

    with (
        patch("flint.graph.get_llm", side_effect=mock_llm),
        patch("flint.graph.settings.max_repair_attempts", 2),
    ):
        graph = build_pipeline_graph()

        result = graph.invoke(
            {
                "requirement": "Generate an Airflow DAG for orders.",
                "artifact_types": ["airflow_dag"],
                "dry_run": False,
            },
            config={
                "configurable": {"thread_id": "test_dag_repair_prompt"},
                "recursion_limit": 12,
            },
        )

    artifact = result["artifacts"]["airflow_dag"]

    assert artifact.validation.passed is True
    assert artifact.repair_attempts == 1

    prompts_used = [call.args[0][0][1] for call in mock_generator.invoke.call_args_list]

    assert prompts_used == [GENERATE_DAG_PROMPT, REPAIR_DAG_PROMPT]


def test_parallel_token_usage_aggregation():
    spec = _orders_spec(with_dedup=True)

    def parse_response(messages, config):
        callback = config["callbacks"][0]
        callback.prompt_tokens = 100
        callback.completion_tokens = 50
        callback.total_tokens = 150
        callback.model_used = "mock-parser"
        return spec

    mock_parser = MagicMock()
    mock_parser.invoke.side_effect = parse_response

    generated_outputs = {
        GENERATE_CODE_PROMPT: (
            'df = df.dropDuplicates(["order_id"])',
            200,
            100,
        ),
        GENERATE_SQL_PROMPT: (
            "SELECT (",
            300,
            150,
        ),
        REPAIR_SQL_PROMPT: (
            "SELECT DISTINCT order_id FROM orders",
            100,
            50,
        ),
    }

    def generate_response(messages, config):
        system_prompt = messages[0][1]

        code, prompt_tokens, completion_tokens = generated_outputs[system_prompt]

        callback = config["callbacks"][0]
        callback.prompt_tokens = prompt_tokens
        callback.completion_tokens = completion_tokens
        callback.total_tokens = prompt_tokens + completion_tokens
        callback.model_used = "mock-generator"

        response = MagicMock()
        response.content = code
        return response

    mock_generator = MagicMock()
    mock_generator.invoke.side_effect = generate_response

    def mock_llm(schema=None):
        if schema is PipelineSpec:
            return mock_parser

        return mock_generator

    with (
        patch(
            "flint.graph.get_llm",
            side_effect=mock_llm,
        ) as mock_get_llm,
        patch("flint.graph.settings.max_repair_attempts", 2),
    ):
        graph = build_pipeline_graph()

        result = graph.invoke(
            {
                "requirement": "Generate PySpark and SQL for orders.",
                "artifact_types": ["pyspark", "sql"],
                "dry_run": False,
            },
            config={
                "configurable": {
                    "thread_id": "test_token_aggregation",
                },
                "recursion_limit": 12,
            },
        )

    usage = result["token_usage"]

    assert usage.prompt_tokens == 700
    assert usage.completion_tokens == 350
    assert usage.total_tokens == 1050

    assert result["artifacts"]["pyspark"].validation.passed is True
    assert result["artifacts"]["pyspark"].repair_attempts == 0
    assert result["artifacts"]["sql"].validation.passed is True
    assert result["artifacts"]["sql"].repair_attempts == 1

    assert mock_get_llm.call_count == 4


def test_artifact_context_grounding(mock_retrieval):
    spec = _orders_spec(with_dedup=True)

    table = TableSchema(
        full_name="sales.orders",
        columns=[
            ColumnSchema(
                name="order_id",
                data_type="BIGINT",
            ),
        ],
    )

    policy = PolicyRule(
        policy_id="test_naming",
        title="Column naming convention",
        category="naming",
        body="Use snake_case for column names.",
    )

    mock_retrieval.return_value = {
        "schema_context": [table],
        "policy_context": [policy],
    }

    mock_parser = MagicMock()
    mock_parser.invoke.return_value = spec

    mock_generator = MagicMock()
    mock_generator.invoke.return_value.content = "SELECT DISTINCT order_id FROM sales.orders"

    with patch(
        "flint.graph.get_llm",
        side_effect=[mock_parser, mock_generator],
    ):
        graph = build_pipeline_graph()

        result = graph.invoke(
            {
                "requirement": "Remove duplicate orders from sales.orders.",
                "artifact_types": ["sql"],
                "catalog_tables": ["sales.orders"],
                "dry_run": False,
            },
            config={
                "configurable": {
                    "thread_id": "test_context_grounding",
                },
                "recursion_limit": 12,
            },
        )

    mock_retrieval.assert_called_once_with(
        "Remove duplicate orders from sales.orders.",
        catalog_tables=["sales.orders"],
    )

    parser_messages = mock_parser.invoke.call_args.args[0]
    parser_input = parser_messages[1][1]

    assert "sales.orders" in parser_input
    assert "order_id" in parser_input
    assert policy.body in parser_input

    generator_messages = mock_generator.invoke.call_args.args[0]
    generator_input = json.loads(generator_messages[1][1])

    assert generator_input["PipelineSpec"] == spec.model_dump(mode="json")
    assert generator_input["schema_context"] == [table.model_dump(mode="json")]
    assert generator_input["policy_context"] == [policy.model_dump(mode="json")]

    assert result["artifacts"]["sql"].validation.passed is True


@pytest.mark.integration
def test_live_pipeline_generation():
    graph = build_pipeline_graph()

    result = graph.invoke(
        {
            "requirement": (
                "Read orders from data/raw/orders.csv, "
                "remove duplicates on order_id, "
                "and save as Parquet to data/curated/orders."
            ),
            "target_language": "pyspark",
            "platform": "local",
            "dry_run": False,
        },
        config={
            "configurable": {
                "thread_id": "live_pipeline_test",
            },
            "recursion_limit": 12,
        },
    )

    assert isinstance(result["spec"], PipelineSpec)
    assert result["spec"].sources[0].format == "csv"
    assert result["spec"].targets[0].format == "parquet"
    assert result["spec"].transformations[0].operation == "deduplicate"
    assert result["spec"].transformations[0].columns == ["order_id"]

    assert isinstance(result["code"], str)
    assert "dropDuplicates" in result["code"]
    assert result["validation"].passed is True
    assert result["token_usage"].total_tokens > 0
    assert result["model_used"]


def test_artifact_state_reset():
    spec = _orders_spec(with_dedup=True)

    generated_outputs = {
        GENERATE_CODE_PROMPT: 'df = df.dropDuplicates(["order_id"])',
        GENERATE_SQL_PROMPT: "SELECT DISTINCT order_id FROM orders",
    }

    mock_parser = MagicMock()
    mock_parser.invoke.return_value = spec

    def generate_response(messages, config):
        system_prompt = messages[0][1]

        response = MagicMock()
        response.content = generated_outputs[system_prompt]
        return response

    mock_generator = MagicMock()
    mock_generator.invoke.side_effect = generate_response

    def mock_llm(schema=None):
        if schema is PipelineSpec:
            return mock_parser

        return mock_generator

    with patch(
        "flint.graph.get_llm",
        side_effect=mock_llm,
    ) as mock_get_llm:
        graph = build_pipeline_graph()

        config = {
            "configurable": {
                "thread_id": "test_artifact_state_reset",
            },
            "recursion_limit": 12,
        }

        first_result = graph.invoke(
            {
                "requirement": "Generate PySpark and SQL for orders.",
                "artifact_types": ["pyspark", "sql"],
                "dry_run": False,
            },
            config=config,
        )

        second_result = graph.invoke(
            {
                "requirement": "Generate only SQL for the existing pipeline.",
                "artifact_types": ["sql"],
                "dry_run": False,
            },
            config=config,
        )

        third_result = graph.invoke(
            {
                "requirement": "Preview the existing pipeline specification.",
                "artifact_types": ["pyspark", "sql"],
                "dry_run": True,
            },
            config=config,
        )

    assert set(first_result["artifacts"]) == {"pyspark", "sql"}
    assert first_result["code"] is not None
    assert first_result["validation"].passed is True

    assert set(second_result["artifacts"]) == {"sql"}
    assert second_result["code"] is None
    assert second_result["validation"] is None
    assert second_result["repair_attempts"] == 0

    assert third_result["artifacts"] == {}
    assert third_result["code"] is None
    assert third_result["validation"] is None
    assert third_result["repair_attempts"] == 0
    assert third_result["spec"] == spec

    assert mock_parser.invoke.call_count == 3
    assert mock_generator.invoke.call_count == 3
    assert mock_get_llm.call_count == 6
