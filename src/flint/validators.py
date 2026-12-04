import ast
import re

from flint.schemas import ValidationReport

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
    """Remove surrounding Markdown code fences from generated code."""
    code = code.strip()

    pattern = r"^```(?:python|py)?[ \t]*\n(.*?)\n```$"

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