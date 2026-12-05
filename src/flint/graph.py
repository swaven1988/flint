from typing import TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from flint.config import settings
from flint.llm import TokenUsageCallback, get_llm
from flint.prompts import (
    GENERATE_CODE_PROMPT,
    PARSE_SPEC_PROMPT,
    REPAIR_CODE_PROMPT,
)
from flint.schemas import PipelineSpec, TokenUsage, ValidationReport
from flint.validators import strip_code_fences, validate_code


class PipelineState(TypedDict, total=False):
    """Shared state for the Flint pipeline generation workflow."""

    requirement: str
    target_language: str
    platform: str
    dry_run: bool

    spec: PipelineSpec | None
    code: str | None
    validation: ValidationReport | None

    repair_attempts: int
    token_usage: TokenUsage
    model_used: str


def parse_spec(state: PipelineState) -> PipelineState:
    """Convert natural language requirements into a PipelineSpec."""
    callback = TokenUsageCallback()

    llm = get_llm(schema=PipelineSpec)

    requirement = state["requirement"]
    previous_spec = state.get("spec")

    if previous_spec is not None:
        requirement = (
            f"Previous PipelineSpec:\n"
            f"{previous_spec.model_dump_json(indent=2)}\n\n"
            f"New user requirement:\n{requirement}\n\n"
            "Refine the previous PipelineSpec based on the new requirement. "
            "Preserve all existing requirements unless explicitly changed."
        )

    messages = [
        ("system", PARSE_SPEC_PROMPT),
        (
            "human",
            f"Requirement: {requirement}\n"
            f"Target language: {state.get('target_language', 'pyspark')}\n"
            f"Platform: {state.get('platform', 'local')}",
        ),
    ]

    spec = llm.invoke(
        messages,
        config={"callbacks": [callback]},
    )

    return {
        "spec": spec,
        "code": None,
        "validation": None,
        "repair_attempts": 0,
        "token_usage": TokenUsage(**callback.get_token_usage()),
        "model_used": callback.model_used,
    }


def generate_code(state: PipelineState) -> PipelineState:
    """Generate PySpark code from the PipelineSpec."""
    callback = TokenUsageCallback()

    llm = get_llm()

    spec = state["spec"]

    if spec is None:
        raise ValueError("PipelineSpec is missing.")

    messages = [
        ("system", GENERATE_CODE_PROMPT),
        ("human", spec.model_dump_json(indent=2)),
    ]

    response = llm.invoke(
        messages,
        config={"callbacks": [callback]},
    )

    previous_usage = state["token_usage"]

    return {
        "code": response.content,
        "token_usage": TokenUsage(
            prompt_tokens=(
                previous_usage.prompt_tokens + callback.prompt_tokens
            ),
            completion_tokens=(
                previous_usage.completion_tokens + callback.completion_tokens
            ),
            total_tokens=(
                previous_usage.total_tokens + callback.total_tokens
            ),
        ),
        "model_used": callback.model_used or state["model_used"],
    }


def validate_code_node(state: PipelineState) -> PipelineState:
    """Perform static validation of generated PySpark code."""
    code = state["code"]

    if not isinstance(code, str):
        raise ValueError("Generated code must be a string.")

    cleaned_code = strip_code_fences(code)

    report = validate_code(cleaned_code)

    return {
        "code": cleaned_code,
        "validation": report,
    }


def repair_code(state: PipelineState) -> PipelineState:
    """Repair generated code using validation errors."""
    callback = TokenUsageCallback()

    llm = get_llm()

    spec = state["spec"]
    code = state["code"]
    validation = state["validation"]

    if spec is None or code is None or validation is None:
        raise ValueError("Required repair information is missing.")

    messages = [
        ("system", REPAIR_CODE_PROMPT),
        (
            "human",
            f"PipelineSpec:\n{spec.model_dump_json(indent=2)}\n\n"
            f"Previously generated code:\n{code}\n\n"
            f"Validation errors:\n{validation.errors}",
        ),
    ]

    response = llm.invoke(
        messages,
        config={"callbacks": [callback]},
    )

    previous_usage = state["token_usage"]

    return {
        "code": response.content,
        "validation": None,
        "repair_attempts": state["repair_attempts"] + 1,
        "token_usage": TokenUsage(
            prompt_tokens=(
                previous_usage.prompt_tokens + callback.prompt_tokens
            ),
            completion_tokens=(
                previous_usage.completion_tokens + callback.completion_tokens
            ),
            total_tokens=(
                previous_usage.total_tokens + callback.total_tokens
            ),
        ),
        "model_used": callback.model_used or state["model_used"],
    }


def route_after_parse(state: PipelineState) -> str:
    """Decide whether to generate code or stop after parsing."""
    if state.get("dry_run", False):
        return END

    return "generate_code"


def route_after_validation(state: PipelineState) -> str:
    """Decide whether to repair the code or finish."""
    validation = state["validation"]

    if validation is None:
        raise ValueError("Validation report is missing.")

    if validation.passed:
        return END

    if state["repair_attempts"] >= settings.max_repair_attempts:
        return END

    return "repair_code"


def build_pipeline_graph():
    """Build and compile the Flint pipeline generation graph."""
    workflow = StateGraph(PipelineState)

    workflow.add_node("parse_spec", parse_spec)
    workflow.add_node("generate_code", generate_code)
    workflow.add_node("validate_code", validate_code_node)
    workflow.add_node("repair_code", repair_code)

    workflow.add_edge(START, "parse_spec")

    workflow.add_conditional_edges(
        "parse_spec",
        route_after_parse,
        {
            END: END,
            "generate_code": "generate_code",
        },
    )

    workflow.add_edge("generate_code", "validate_code")

    workflow.add_conditional_edges(
        "validate_code",
        route_after_validation,
        {
            END: END,
            "repair_code": "repair_code",
        },
    )

    workflow.add_edge("repair_code", "validate_code")

    return workflow.compile(checkpointer=MemorySaver())