from unittest.mock import MagicMock, patch

import pytest
from langgraph.errors import GraphRecursionError

from flint.graph import build_pipeline_graph
from flint.schemas import PipelineSpec


def test_successful_pipeline_generation():
    spec = PipelineSpec(
        job_name="orders_pipeline",
        description="Remove duplicate orders and save as Parquet",
        source={
            "format": "csv",
            "location": "data/raw/orders.csv",
        },
        target={
            "format": "parquet",
            "location": "data/curated/orders",
        },
        transformations=[
            {
                "operation": "deduplicate",
                "columns": ["order_id"],
            }
        ],
    )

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
                    "Read orders CSV, remove duplicates "
                    "on order_id, and save as Parquet."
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
    spec = PipelineSpec(
        job_name="orders_pipeline",
        description="Read orders and save as Parquet",
        source={
            "format": "csv",
            "location": "data/raw/orders.csv",
        },
        target={
            "format": "parquet",
            "location": "data/curated/orders",
        },
    )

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
    spec = PipelineSpec(
        job_name="orders_pipeline",
        description="Remove duplicate orders and save as Parquet",
        source={
            "format": "csv",
            "location": "data/raw/orders.csv",
        },
        target={
            "format": "parquet",
            "location": "data/curated/orders",
        },
        transformations=[
            {
                "operation": "deduplicate",
                "columns": ["order_id"],
            }
        ],
    )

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
    spec = PipelineSpec(
        job_name="orders_pipeline",
        description="Remove duplicate orders and save as Parquet",
        source={
            "format": "csv",
            "location": "data/raw/orders.csv",
        },
        target={
            "format": "parquet",
            "location": "data/curated/orders",
        },
    )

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
    original_spec = PipelineSpec(
        job_name="orders_pipeline",
        description="Remove duplicate orders and save as Parquet",
        source={
            "format": "csv",
            "location": "data/raw/orders.csv",
        },
        target={
            "format": "parquet",
            "location": "data/curated/orders",
        },
        transformations=[
            {
                "operation": "deduplicate",
                "columns": ["order_id"],
            }
        ],
    )

    refined_spec = PipelineSpec.model_validate(
        {
            **original_spec.model_dump(),
            "transformations": [
                {
                    "operation": "deduplicate",
                    "columns": ["order_id"],
                },
                {
                    "operation": "filter",
                    "expression": "amount > 100",
                },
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
    assert second_result["spec"].source == original_spec.source
    assert second_result["spec"].target == original_spec.target
    assert mock_get_llm.call_count == 2

    second_messages = mock_parser.invoke.call_args_list[1].args[0]
    second_prompt = second_messages[1][1]

    assert "Previous PipelineSpec:" in second_prompt
    assert original_spec.model_dump_json(indent=2) in second_prompt
    assert "Also filter orders where amount > 100." in second_prompt
def test_per_request_state_reset():
    spec = PipelineSpec(
        job_name="orders_pipeline",
        description="Read orders and save as Parquet",
        source={
            "format": "csv",
            "location": "data/raw/orders.csv",
        },
        target={
            "format": "parquet",
            "location": "data/curated/orders",
        },
    )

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
    spec = PipelineSpec(
        job_name="orders_pipeline",
        description="Read orders and save as Parquet",
        source={
            "format": "csv",
            "location": "data/raw/orders.csv",
        },
        target={
            "format": "parquet",
            "location": "data/curated/orders",
        },
    )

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
    assert result["spec"].source.format == "csv"
    assert result["spec"].target.format == "parquet"
    assert result["spec"].transformations[0].operation == "deduplicate"
    assert result["spec"].transformations[0].columns == ["order_id"]

    assert isinstance(result["code"], str)
    assert "dropDuplicates" in result["code"]
    assert result["validation"].passed is True
    assert result["token_usage"].total_tokens > 0
    assert result["model_used"]

    print("\nGenerated PipelineSpec:")
    print(result["spec"].model_dump_json(indent=2))

    print("\nGenerated PySpark code:")
    print(result["code"])

    print("\nToken usage:", result["token_usage"])
    print("Model used:", result["model_used"])
    print("Repair attempts:", result["repair_attempts"])