import ast

import pytest

from flint.llm import get_llm
from flint.prompts import (
    GENERATE_CODE_PROMPT,
    PARSE_SPEC_PROMPT,
    REPAIR_CODE_PROMPT,
)
from flint.schemas import PipelineSpec


@pytest.mark.integration
def test_parse_pipeline_spec():
    requirement = (
        "Read data/raw/orders.csv, remove duplicates on order_id, "
        "and save as Parquet to data/curated/orders."
    )

    llm = get_llm(schema=PipelineSpec)

    spec = llm.invoke([
        ("system", PARSE_SPEC_PROMPT),
        ("human", requirement),
    ])

    print("\nGenerated PipelineSpec:\n")
    print(spec.model_dump_json(indent=2))

    assert isinstance(spec, PipelineSpec)
    assert spec.language == "pyspark"
    assert spec.source.format == "csv"
    assert spec.source.location == "data/raw/orders.csv"
    assert spec.target.format == "parquet"
    assert spec.target.location == "data/curated/orders"
    assert len(spec.transformations) == 1
    assert spec.transformations[0].operation == "deduplicate"
    assert spec.transformations[0].columns == ["order_id"]


@pytest.mark.integration
def test_generate_pyspark_code():
    spec = PipelineSpec(
        job_name="orders_pipeline",
        description="Remove duplicate orders and save as Parquet",
        source={
            "format": "csv",
            "location": "data/raw/orders.csv",
            "options": {"header": "true"},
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

    llm = get_llm()

    response = llm.invoke([
        ("system", GENERATE_CODE_PROMPT),
        ("human", spec.model_dump_json(indent=2)),
    ])

    code = response.content

    print("\nGenerated PySpark code:\n")
    print(code)

    assert isinstance(code, str)
    assert code.strip()
    assert "```" not in code
    assert "SparkSession" in code
    assert "order_id" in code
    assert "dropDuplicates" in code
    assert spec.source.location in code
    assert spec.target.location in code

    ast.parse(code)

@pytest.mark.integration
def test_repair_pyspark_code():
    spec = PipelineSpec(
        job_name="orders_pipeline",
        description="Remove duplicate orders and save as Parquet",
        source={
            "format": "csv",
            "location": "data/raw/orders.csv",
            "options": {"header": "true"},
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

    invalid_code = """
from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("orders_pipeline").getOrCreate()

df = spark.read.csv("data/raw/orders.csv", header=True)

df = df.dropDuplicates(["order_id"]

df.write.mode("overwrite").parquet("data/curated/orders")

spark.stop()
"""

    validation_errors = [
        "SyntaxError: missing closing parenthesis in dropDuplicates."
    ]

    llm = get_llm()

    response = llm.invoke([
        ("system", REPAIR_CODE_PROMPT),
        ("human", f"""
PipelineSpec:
{spec.model_dump_json(indent=2)}

Previously generated code:
{invalid_code}

Validation errors:
{validation_errors}
"""),
    ])

    repaired_code = response.content

    print("\nRepaired PySpark code:\n")
    print(repaired_code)

    assert isinstance(repaired_code, str)
    assert repaired_code.strip()
    assert "```" not in repaired_code
    assert repaired_code != invalid_code
    assert "SparkSession" in repaired_code
    assert "dropDuplicates" in repaired_code
    assert "order_id" in repaired_code
    assert spec.source.location in repaired_code
    assert spec.target.location in repaired_code

    ast.parse(repaired_code)