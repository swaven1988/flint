import ast
import json

import pytest
import sqlglot

from flint.llm import get_llm
from flint.prompts import (
    GENERATE_CODE_PROMPT,
    GENERATE_DAG_PROMPT,
    GENERATE_SQL_PROMPT,
    PARSE_SPEC_PROMPT,
    REPAIR_CODE_PROMPT,
    REPAIR_DAG_PROMPT,
    REPAIR_SQL_PROMPT,
)
from flint.schemas import PipelineSpec


@pytest.fixture
def orders_spec():
    return PipelineSpec(
        job_name="orders_pipeline",
        description="Remove duplicate orders and save as Parquet",
        sources=[
            {
                "name": "orders",
                "format": "csv",
                "location": "data/raw/orders.csv",
                "options": [
                    {"key": "header", "value": "true"}
                ],
            }
        ],
        targets=[
            {
                "name": "orders_target",
                "format": "parquet",
                "location": "data/curated/orders",
                "input": "clean_orders",
                "write_mode": "overwrite",
            }
        ],
        transformations=[
            {
                "operation": "deduplicate",
                "inputs": ["orders"],
                "output": "clean_orders",
                "columns": ["order_id"],
            }
        ],
    )


@pytest.fixture
def catalog_context():
    return [
        {
            "full_name": "sales.orders",
            "dialect": "spark",
            "match_type": "exact",
            "columns": [
                {"name": "order_id", "data_type": "BIGINT"},
                {"name": "customer_id", "data_type": "BIGINT"},
                {"name": "amount", "data_type": "DOUBLE"},
            ],
        },
        {
            "full_name": "sales.customers",
            "dialect": "spark",
            "match_type": "exact",
            "columns": [
                {"name": "customer_id", "data_type": "BIGINT"},
                {
                    "name": "email",
                    "data_type": "STRING",
                    "is_pii": True,
                },
            ],
        },
    ]


@pytest.fixture
def sql_spec():
    return PipelineSpec(
        job_name="orders_sql_pipeline",
        description="Filter orders with amount greater than 100",
        language="sql",
        sources=[
            {
                "name": "orders",
                "format": "table",
                "location": "sales.orders",
            }
        ],
        targets=[
            {
                "name": "filtered_target",
                "format": "table",
                "location": "sales.filtered_orders",
                "input": "filtered_orders",
                "write_mode": "append",
            }
        ],
        transformations=[
            {
                "operation": "filter",
                "inputs": ["orders"],
                "output": "filtered_orders",
                "columns": ["amount"],
                "expression": "amount > 100",
            }
        ],
    )


def build_prompt_input(
    spec,
    schema_context=None,
    policy_context=None,
):
    return json.dumps(
        {
            "PipelineSpec": spec.model_dump(),
            "schema_context": schema_context or [],
            "policy_context": policy_context or [],
        },
        indent=2,
    )


def assert_clean_output(content):
    assert isinstance(content, str)
    assert content.strip()
    assert "```" not in content


# --------------------------------------------------
# Offline prompt contract tests
# --------------------------------------------------


@pytest.mark.parametrize(
    "prompt",
    [
        PARSE_SPEC_PROMPT,
        GENERATE_CODE_PROMPT,
        REPAIR_CODE_PROMPT,
        GENERATE_SQL_PROMPT,
        REPAIR_SQL_PROMPT,
        GENERATE_DAG_PROMPT,
    ],
)
def test_prompt_context_contract(prompt):
    assert isinstance(prompt, str)
    assert prompt.strip()
    assert "PipelineSpec" in prompt
    assert "schema_context" in prompt
    assert "policy_context" in prompt
    assert "schema-free" in prompt


def test_parser_m2_contract():
    for field in [
        "sources",
        "targets",
        "inputs",
        "output",
        "write_mode",
        "partition_by",
    ]:
        assert field in PARSE_SPEC_PROMPT

    assert '"key": "header"' in PARSE_SPEC_PROMPT
    assert '"value": "true"' in PARSE_SPEC_PROMPT


def test_parser_example_matches_schema():
    example = PARSE_SPEC_PROMPT.split(
        "Expected PipelineSpec:", 1
    )[1]

    example = example.split(
        "Use this example", 1
    )[0].strip()

    spec = PipelineSpec.model_validate_json(example)

    assert len(spec.sources) == 1
    assert len(spec.targets) == 1
    assert spec.targets[0].input == spec.transformations[0].output


def test_dag_prompt_contract():
    assert "SparkSubmitOperator" in GENERATE_DAG_PROMPT
    assert "DAG(...)" in GENERATE_DAG_PROMPT


def test_repair_dag_prompt_contract():
    assert REPAIR_DAG_PROMPT != GENERATE_DAG_PROMPT
    assert "failed static validation" in REPAIR_DAG_PROMPT
    assert "validation errors" in REPAIR_DAG_PROMPT
    assert "SparkSubmitOperator" in REPAIR_DAG_PROMPT
    assert "DAG(...)" in REPAIR_DAG_PROMPT


# --------------------------------------------------
# Live parser tests
# --------------------------------------------------


@pytest.mark.integration
def test_parse_pipeline_spec():
    requirement = (
        "Read data/raw/orders.csv with a header, "
        "remove duplicates on order_id, and save as "
        "Parquet to data/curated/orders."
    )

    llm = get_llm(schema=PipelineSpec)

    spec = llm.invoke([
        ("system", PARSE_SPEC_PROMPT),
        ("human", requirement),
    ])

    assert isinstance(spec, PipelineSpec)
    assert spec.language == "pyspark"

    assert len(spec.sources) == 1
    assert spec.sources[0].format == "csv"
    assert spec.sources[0].location == "data/raw/orders.csv"

    options = {
        option.key: option.value
        for option in spec.sources[0].options
    }
    assert options["header"].lower() == "true"

    assert len(spec.targets) == 1
    assert spec.targets[0].format == "parquet"
    assert spec.targets[0].location == "data/curated/orders"

    assert len(spec.transformations) == 1

    step = spec.transformations[0]

    assert step.operation == "deduplicate"
    assert step.columns == ["order_id"]
    assert step.inputs == [spec.sources[0].name]
    assert spec.targets[0].input == step.output


@pytest.mark.integration
def test_parse_minimal_pipeline():
    requirement = (
        "Read data/raw/orders.parquet and copy it "
        "unchanged to data/curated/orders in Parquet format."
    )

    llm = get_llm(schema=PipelineSpec)

    spec = llm.invoke([
        ("system", PARSE_SPEC_PROMPT),
        (
            "human",
            json.dumps({
                "requirement": requirement,
                "schema_context": [],
                "policy_context": [],
            }),
        ),
    ])

    assert isinstance(spec, PipelineSpec)
    assert len(spec.sources) == 1
    assert len(spec.targets) == 1
    assert spec.transformations == []
    assert spec.pii_columns == []
    assert spec.sources[0].location == "data/raw/orders.parquet"
    assert spec.targets[0].location == "data/curated/orders"
    assert spec.targets[0].input == spec.sources[0].name


@pytest.mark.integration
def test_parse_multi_source_multi_target(catalog_context):
    requirement = (
        "Read sales.orders and sales.customers as tables. "
        "Inner join them using their shared customer identifier. "
        "Write the joined dataset as Parquet to "
        "data/curated/orders using overwrite mode, "
        "and as JSON to data/export/orders using append mode."
    )

    llm = get_llm(schema=PipelineSpec)

    spec = llm.invoke([
        ("system", PARSE_SPEC_PROMPT),
        (
            "human",
            json.dumps({
                "requirement": requirement,
                "schema_context": catalog_context,
                "policy_context": [],
            }),
        ),
    ])

    assert isinstance(spec, PipelineSpec)
    assert len(spec.sources) == 2
    assert len(spec.targets) == 2

    assert {source.location for source in spec.sources} == {
        "sales.orders",
        "sales.customers",
    }

    joins = [
        step for step in spec.transformations
        if step.operation == "join"
    ]

    assert len(joins) == 1

    join = joins[0]

    assert set(join.inputs) == {
        source.name for source in spec.sources
    }
    assert join.columns == ["customer_id"]

    targets = {
        target.location: target
        for target in spec.targets
    }

    assert targets["data/curated/orders"].format == "parquet"
    assert targets["data/curated/orders"].write_mode == "overwrite"

    assert targets["data/export/orders"].format == "json"
    assert targets["data/export/orders"].write_mode == "append"

    assert all(
        target.input == join.output
        for target in spec.targets
    )


@pytest.mark.integration
def test_parse_policy_grounded_pipeline(catalog_context):
    policies = [
        {
            "policy_id": "POL-PII-TEST",
            "title": "Mask email before curated writes",
            "category": "pii",
            "severity": "BLOCK",
            "body": (
                "Replace email values with the literal "
                "'REDACTED' before writing customer data "
                "to the curated layer."
            ),
        }
    ]

    requirement = (
        "Read sales.customers as a table and write "
        "as Parquet to data/curated/customers."
    )

    llm = get_llm(schema=PipelineSpec)

    spec = llm.invoke([
        ("system", PARSE_SPEC_PROMPT),
        (
            "human",
            json.dumps({
                "requirement": requirement,
                "schema_context": catalog_context,
                "policy_context": policies,
            }),
        ),
    ])

    assert isinstance(spec, PipelineSpec)
    assert "email" in spec.pii_columns

    masking_steps = [
        step for step in spec.transformations
        if step.operation == "mask_pii"
    ]

    assert masking_steps
    assert "email" in masking_steps[0].columns
    assert spec.targets[0].input == masking_steps[-1].output


# --------------------------------------------------
# Live PySpark tests
# --------------------------------------------------


@pytest.mark.integration
def test_generate_pyspark_code(orders_spec):
    llm = get_llm()

    response = llm.invoke([
        ("system", GENERATE_CODE_PROMPT),
        ("human", build_prompt_input(orders_spec)),
    ])

    code = response.content

    assert_clean_output(code)

    assert "SparkSession" in code
    assert "order_id" in code
    assert "dropDuplicates" in code
    assert orders_spec.sources[0].location in code
    assert orders_spec.targets[0].location in code

    ast.parse(code)


@pytest.mark.integration
def test_repair_pyspark_code(orders_spec):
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
        (
            "human",
            f"""
{build_prompt_input(orders_spec)}

Previously generated code:
{invalid_code}

Validation errors:
{validation_errors}
""",
        ),
    ])

    code = response.content

    assert_clean_output(code)

    assert code != invalid_code
    assert "SparkSession" in code
    assert "dropDuplicates" in code
    assert "order_id" in code
    assert orders_spec.sources[0].location in code
    assert orders_spec.targets[0].location in code

    ast.parse(code)


# --------------------------------------------------
# Live SQL tests
# --------------------------------------------------


@pytest.mark.integration
def test_generate_sql_code(sql_spec, catalog_context):
    llm = get_llm()

    response = llm.invoke([
        ("system", GENERATE_SQL_PROMPT),
        (
            "human",
            build_prompt_input(sql_spec, catalog_context),
        ),
    ])

    code = response.content

    assert_clean_output(code)

    statements = sqlglot.parse(code, read="spark")

    assert statements
    assert "sales.orders" in code.lower().replace("`", "")
    assert "sales.filtered_orders" in code.lower().replace("`", "")
    assert "amount" in code.lower()
    assert "100" in code


@pytest.mark.integration
def test_repair_sql_code(sql_spec, catalog_context):
    invalid_sql = """
INSERT INTO sales.filtered_orders
SELECT *
FROM sales.orders
WHERE amount > ;
"""

    llm = get_llm()

    response = llm.invoke([
        ("system", REPAIR_SQL_PROMPT),
        (
            "human",
            f"""
{build_prompt_input(sql_spec, catalog_context)}

Previously generated SQL:
{invalid_sql}

Validation errors:
Missing right-hand operand in WHERE condition.
""",
        ),
    ])

    code = response.content

    assert_clean_output(code)

    assert code != invalid_sql
    assert "sales.orders" in code.lower().replace("`", "")
    assert "sales.filtered_orders" in code.lower().replace("`", "")
    assert "amount" in code.lower()
    assert "100" in code

    assert sqlglot.parse(code, read="spark")


# --------------------------------------------------
# Live Airflow DAG test
# --------------------------------------------------


@pytest.mark.integration
def test_generate_airflow_dag(orders_spec):
    llm = get_llm()

    response = llm.invoke([
        ("system", GENERATE_DAG_PROMPT),
        ("human", build_prompt_input(orders_spec)),
    ])

    code = response.content

    assert_clean_output(code)

    tree = ast.parse(code)

    calls = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
    }

    assert "DAG" in calls
    assert "SparkSubmitOperator" in calls
    assert orders_spec.job_name in code