import ast
import re

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError, TokenError
from sqlglot.optimizer.scope import traverse_scope

from flint.schemas import TableSchema, ValidationReport

DISALLOWED_IMPORTS = {
    "os",
    "subprocess",
    "sys",
    "shutil",
    "socket",
    "ctypes",
    "importlib",
}

DISALLOWED_CALLS = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
}


def strip_code_fences(code: str) -> str:
    """Remove surrounding Markdown code fences from generated artifacts."""
    code = code.strip()

    pattern = r"^```(?:python|py|sql|spark|sparksql)?[ \t]*\n(.*?)\n```$"

    match = re.fullmatch(pattern, code, flags=re.DOTALL)

    if match:
        return match.group(1).strip()

    return code

def check_safety(tree: ast.AST) -> list[str]:
    """Detect prohibited imports and function calls."""
    errors = []

    for node in ast.walk(tree):

        if isinstance(node, ast.Import):
            for alias in node.names:
                module = alias.name.split(".")[0]

                if module in DISALLOWED_IMPORTS:
                    errors.append(
                        f"Disallowed import: {alias.name}"
                    )

        elif isinstance(node, ast.ImportFrom):
            module = (node.module or "").split(".")[0]

            if module in DISALLOWED_IMPORTS:
                errors.append(
                    f"Disallowed import: {node.module}"
                )

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in DISALLOWED_CALLS:
                    errors.append(
                        f"Disallowed function call: {node.func.id}"
                    )

    return errors


def validate_code(code: str) -> ValidationReport:
    """Validate generated Python code without executing it."""
    cleaned_code = strip_code_fences(code)

    if not cleaned_code:
        return ValidationReport(
            passed=False,
            syntax_valid=False,
            errors=["Generated code is empty."],
        )

    try:
        tree = ast.parse(cleaned_code)

    except SyntaxError as exc:
        return ValidationReport(
            passed=False,
            syntax_valid=False,
            errors=[
                f"SyntaxError at line {exc.lineno}: {exc.msg}"
            ],
        )

    errors = check_safety(tree)

    return ValidationReport(
        passed=not errors,
        syntax_valid=True,
        errors=errors,
    )

def _match_table_schema(
    table: exp.Table,
    schema_context: list[TableSchema],
) -> TableSchema | None:
    """Find the catalog schema matching a SQL table reference."""
    full_name = ".".join(
        part.name for part in table.parts
    ).lower()

    for schema in schema_context:
        if schema.full_name.lower() == full_name:
            return schema

    if len(table.parts) == 1:
        matches = [
            schema
            for schema in schema_context
            if schema.full_name.lower().split(".")[-1] == full_name
        ]

        if len(matches) == 1:
            return matches[0]

    return None

def _validate_sql_columns(
    statement: exp.Expression,
    schema_context: list[TableSchema],
) -> list[str]:
    """Validate SQL columns against matching catalog schemas."""
    errors: list[str] = []

    for scope in traverse_scope(statement):
        known_sources: dict[str, set[str]] = {}
        unknown_sources: set[str] = set()

        for alias, (_, source) in scope.selected_sources.items():
            alias = alias.lower()

            if isinstance(source, exp.Table):
                schema = _match_table_schema(
                    source, schema_context
                )

                if schema is not None and schema.columns:
                    known_sources[alias] = {
                        column.name.lower()
                        for column in schema.columns
                    }
                else:
                    unknown_sources.add(alias)
            else:
                unknown_sources.add(alias)

        for column in scope.columns:
            column_name = column.name.lower()
            table_alias = column.table.lower()

            if column.is_star:
                continue

            if table_alias:
                if table_alias in known_sources:
                    if column_name not in known_sources[table_alias]:
                        errors.append(
                            f"Unknown column: {column.sql()}"
                        )

            elif known_sources and not unknown_sources:
                if not scope.is_correlated_subquery:
                    if not any(
                        column_name in columns
                        for columns in known_sources.values()
                    ):
                        errors.append(
                            f"Unknown column: {column.name}"
                        )

    return list(dict.fromkeys(errors))

def validate_sql(
    code: str,
    dialect: str = "spark",
    schema_context: list[TableSchema] | None = None,
) -> ValidationReport:
    """Validate SQL syntax and catalog-grounded column references."""
    cleaned_code = strip_code_fences(code)

    if not cleaned_code:
        return ValidationReport(
            passed=False,
            syntax_valid=False,
            errors=["Generated SQL is empty."],
        )

    try:
        statements = sqlglot.parse(
            cleaned_code,
            read=dialect,
        )

    except (ParseError, TokenError) as exc:
        return ValidationReport(
            passed=False,
            syntax_valid=False,
            errors=[f"SQL syntax error: {exc}"],
        )

    if not any(statement is not None for statement in statements):
        return ValidationReport(
            passed=False,
            syntax_valid=False,
            errors=["No SQL statements found."],
        )

    errors: list[str] = []

    if schema_context:
        for statement in statements:
            if statement is not None:
                errors.extend(
                    _validate_sql_columns(
                        statement, schema_context
                    )
                )

    return ValidationReport(
        passed=not errors,
        syntax_valid=True,
        errors=list(dict.fromkeys(errors)),
    )
def validate_dag(code: str) -> ValidationReport:
    """Validate generated Airflow DAG code."""
    report = validate_code(code)

    if not report.passed:
        return report

    cleaned_code = strip_code_fences(code)
    tree = ast.parse(cleaned_code)

    call_names: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                call_names.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                call_names.add(node.func.attr)

    errors: list[str] = []

    if "DAG" not in call_names:
        errors.append("Missing Airflow DAG definition.")

    if "SparkSubmitOperator" not in call_names:
        errors.append("Missing SparkSubmitOperator task.")

    return ValidationReport(
        passed=not errors,
        syntax_valid=True,
        errors=errors,
    )