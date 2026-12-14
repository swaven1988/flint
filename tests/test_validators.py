import ast

from flint.schemas import ColumnSchema, TableSchema
from flint.validators import (
    check_safety,
    strip_code_fences,
    validate_code,
    validate_dag,
    validate_sql,
)


def test_strip_code_fences_plain_code():
    code = "x = 10"

    assert strip_code_fences(code) == code


def test_strip_code_fences_python():
    code = "```python\nx = 10\n```"

    assert strip_code_fences(code) == "x = 10"


def test_validate_valid_pyspark_code():
    code = """
from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("orders").getOrCreate()

df = spark.read.csv("orders.csv", header=True)
df = df.dropDuplicates(["order_id"])
df.write.mode("overwrite").parquet("output/orders")

spark.stop()
"""

    report = validate_code(code)

    assert report.passed is True
    assert report.syntax_valid is True
    assert report.errors == []


def test_validate_invalid_syntax():
    code = "print('Hello'"

    report = validate_code(code)

    assert report.passed is False
    assert report.syntax_valid is False
    assert "SyntaxError" in report.errors[0]


def test_validate_empty_code():
    report = validate_code("")

    assert report.passed is False
    assert report.syntax_valid is False
    assert "Generated code is empty." in report.errors


def test_disallowed_import():
    tree = ast.parse("import os")

    errors = check_safety(tree)

    assert "Disallowed import: os" in errors


def test_disallowed_from_import():
    tree = ast.parse("from subprocess import run")

    errors = check_safety(tree)

    assert "Disallowed import: subprocess" in errors


def test_disallowed_function_call():
    tree = ast.parse("eval('2 + 2')")

    errors = check_safety(tree)

    assert "Disallowed function call: eval" in errors


def test_multiple_safety_violations():
    code = """
import os
import subprocess

eval("2 + 2")
"""

    report = validate_code(code)

    assert report.passed is False
    assert report.syntax_valid is True
    assert len(report.errors) == 3

def test_strip_code_fences_sql():
    code = "```sql\nSELECT 1;\n```"

    assert strip_code_fences(code) == "SELECT 1;"


def test_validate_valid_sql():
    code = "SELECT order_id, amount FROM sales.orders;"

    report = validate_sql(code)

    assert report.passed is True
    assert report.syntax_valid is True
    assert report.errors == []


def test_validate_invalid_sql_syntax():
    code = "SELECT (order_id FROM sales.orders;"

    report = validate_sql(code)

    assert report.passed is False
    assert report.syntax_valid is False
    assert "SQL syntax error" in report.errors[0]


def test_validate_empty_sql():
    report = validate_sql("")

    assert report.passed is False
    assert report.syntax_valid is False
    assert "Generated SQL is empty." in report.errors


def test_validate_sql_with_fences():
    code = "```sql\nSELECT * FROM sales.orders;\n```"

    report = validate_sql(code)

    assert report.passed is True
    assert report.syntax_valid is True


def test_validate_multiple_sql_statements():
    code = """
    CREATE OR REPLACE TEMP VIEW filtered_orders AS
    SELECT * FROM sales.orders WHERE amount > 100;

    SELECT * FROM filtered_orders;
    """

    report = validate_sql(code)

    assert report.passed is True
    assert report.syntax_valid is True


def test_validate_sql_without_statements():
    report = validate_sql(";")

    assert report.passed is False
    assert report.syntax_valid is False

def test_validate_sql_known_columns():
    report = validate_sql(
        "SELECT order_id, amount FROM sales.orders;",
        schema_context=_sample_schema_context(),
    )

    assert report.passed is True
    assert report.syntax_valid is True
    assert report.errors == []

def _sample_schema_context() -> list[TableSchema]:
    return [
        TableSchema(
            full_name="sales.orders",
            columns=[
                ColumnSchema(name="order_id", data_type="BIGINT"),
                ColumnSchema(name="customer_id", data_type="BIGINT"),
                ColumnSchema(name="amount", data_type="DOUBLE"),
            ],
        ),
        TableSchema(
            full_name="sales.customers",
            columns=[
                ColumnSchema(name="customer_id", data_type="BIGINT"),
                ColumnSchema(name="email", data_type="STRING"),
            ],
        ),
    ]
def test_validate_sql_unknown_column():
    report = validate_sql(
        "SELECT revenue FROM sales.orders;",
        schema_context=_sample_schema_context(),
    )

    assert report.passed is False
    assert report.syntax_valid is True
    assert "Unknown column: revenue" in report.errors


def test_validate_sql_unknown_qualified_column():
    report = validate_sql(
        "SELECT o.revenue FROM sales.orders AS o;",
        schema_context=_sample_schema_context(),
    )

    assert report.passed is False
    assert report.syntax_valid is True
    assert "Unknown column: o.revenue" in report.errors


def test_validate_sql_short_table_name():
    report = validate_sql(
        "SELECT order_id FROM orders;",
        schema_context=_sample_schema_context(),
    )

    assert report.passed is True


def test_validate_sql_valid_join():
    code = """
    SELECT o.order_id, c.email
    FROM sales.orders AS o
    JOIN sales.customers AS c
        ON o.customer_id = c.customer_id;
    """

    report = validate_sql(
        code,
        schema_context=_sample_schema_context(),
    )

    assert report.passed is True
    assert report.errors == []


def test_validate_sql_invalid_join_column():
    code = """
    SELECT o.order_id, c.amount
    FROM sales.orders AS o
    JOIN sales.customers AS c
        ON o.customer_id = c.customer_id;
    """

    report = validate_sql(
        code,
        schema_context=_sample_schema_context(),
    )

    assert report.passed is False
    assert report.syntax_valid is True
    assert "Unknown column: c.amount" in report.errors


def test_validate_sql_without_schema_context():
    report = validate_sql(
        "SELECT revenue FROM sales.orders;",
        schema_context=[],
    )

    assert report.passed is True
    assert report.syntax_valid is True


def test_validate_sql_uncataloged_table():
    report = validate_sql(
        "SELECT product_id FROM inventory.products;",
        schema_context=_sample_schema_context(),
    )

    assert report.passed is True
    assert report.syntax_valid is True

def test_validate_sql_unknown_column_in_join():
    code = """
    SELECT revenue
    FROM sales.orders AS o
    JOIN sales.customers AS c
        ON o.customer_id = c.customer_id;
    """

    report = validate_sql(
        code,
        schema_context=_sample_schema_context(),
    )

    assert report.passed is False
    assert "Unknown column: revenue" in report.errors


def test_validate_sql_calculated_column():
    code = """
    SELECT amount * 2 AS adjusted_amount
    FROM sales.orders
    ORDER BY adjusted_amount;
    """

    report = validate_sql(
        code,
        schema_context=_sample_schema_context(),
    )

    assert report.passed is True


def test_validate_sql_valid_cte():
    code = """
    WITH filtered_orders AS (
        SELECT order_id, amount
        FROM sales.orders
        WHERE amount > 100
    )
    SELECT order_id FROM filtered_orders;
    """

    report = validate_sql(
        code,
        schema_context=_sample_schema_context(),
    )

    assert report.passed is True


def test_validate_sql_invalid_cte_column():
    code = """
    WITH filtered_orders AS (
        SELECT revenue
        FROM sales.orders
    )
    SELECT revenue FROM filtered_orders;
    """

    report = validate_sql(
        code,
        schema_context=_sample_schema_context(),
    )

    assert report.passed is False
    assert "Unknown column: revenue" in report.errors

def test_validate_valid_dag():
    code = """
from airflow import DAG
from airflow.providers.apache.spark.operators.spark_submit import SparkSubmitOperator
from datetime import datetime

with DAG(
    dag_id="orders_pipeline",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
) as dag:
    spark_task = SparkSubmitOperator(
        task_id="process_orders",
        application="/opt/spark/jobs/orders.py",
        conn_id="spark_default",
    )
"""

    report = validate_dag(code)

    assert report.passed is True
    assert report.syntax_valid is True
    assert report.errors == []


def test_validate_dag_invalid_syntax():
    report = validate_dag("dag = DAG(")

    assert report.passed is False
    assert report.syntax_valid is False


def test_validate_dag_empty_code():
    report = validate_dag("")

    assert report.passed is False
    assert report.syntax_valid is False


def test_validate_dag_missing_definition():
    code = """
task = SparkSubmitOperator(task_id="process_orders")
"""

    report = validate_dag(code)

    assert report.passed is False
    assert report.syntax_valid is True
    assert "Missing Airflow DAG definition." in report.errors


def test_validate_dag_missing_spark_operator():
    code = """
from airflow import DAG

dag = DAG(dag_id="orders_pipeline")
"""

    report = validate_dag(code)

    assert report.passed is False
    assert report.syntax_valid is True
    assert "Missing SparkSubmitOperator task." in report.errors


def test_validate_dag_unsafe_code():
    code = """
import os

dag = DAG(dag_id="orders_pipeline")
task = SparkSubmitOperator(task_id="process_orders")
"""

    report = validate_dag(code)

    assert report.passed is False
    assert report.syntax_valid is True
    assert "Disallowed import: os" in report.errors