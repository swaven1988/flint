import ast

from flint.validators import (
    check_safety,
    strip_code_fences,
    validate_code,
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