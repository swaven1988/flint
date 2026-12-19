import json
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Overwrite, Send

from flint.config import settings
from flint.llm import TokenUsageCallback, get_llm
from flint.prompts import (
    GENERATE_CODE_PROMPT,
    GENERATE_DAG_PROMPT,
    GENERATE_SQL_PROMPT,
    PARSE_SPEC_PROMPT,
    REPAIR_CODE_PROMPT,
    REPAIR_SQL_PROMPT,
)
from flint.rag.retriever import retrieve_context
from flint.schemas import (
    CodeArtifact,
    PipelineSpec,
    PolicyRule,
    TableSchema,
    TokenUsage,
    ValidationReport,
)
from flint.validators import (
    strip_code_fences,
    validate_code,
    validate_dag,
    validate_sql,
)


def merge_artifacts(
    existing: dict[str, CodeArtifact],
    new: dict[str, CodeArtifact],
) -> dict[str, CodeArtifact]:
    """Merge independently generated artifacts."""
    return {**existing, **new}

def merge_token_usage(
    existing: TokenUsage,
    new: TokenUsage,
) -> TokenUsage:
    """Combine token usage from independent graph nodes."""
    return TokenUsage(
        prompt_tokens=existing.prompt_tokens + new.prompt_tokens,
        completion_tokens=(
            existing.completion_tokens + new.completion_tokens
        ),
        total_tokens=existing.total_tokens + new.total_tokens,
    )


class PipelineState(TypedDict, total=False):
    """Shared state for the Flint pipeline generation workflow."""

    requirement: str
    target_language: str
    platform: str
    dry_run: bool

    artifact_types: list[str]
    catalog_tables: list[str]

    schema_context: list[TableSchema]
    policy_context: list[PolicyRule]

    spec: PipelineSpec | None
    artifacts: Annotated[
        dict[str, CodeArtifact],
        merge_artifacts,
    ]

    # Legacy fields for backward compatibility.
    code: str | None
    validation: ValidationReport | None
    repair_attempts: int

    token_usage: Annotated[TokenUsage, merge_token_usage]
    model_used: str

def retrieve_context_node(state: PipelineState) -> PipelineState:
    """Retrieve catalog schemas and policies before parsing."""

    requirement = state["requirement"]
    previous_spec = state.get("spec")

    if previous_spec is not None:
        requirement = (
            f"Previous PipelineSpec:\n"
            f"{previous_spec.model_dump_json(indent=2)}\n\n"
            f"New user requirement:\n{requirement}"
        )

    context = retrieve_context(
        requirement,
        catalog_tables=state.get("catalog_tables", []),
    )

    return {
        "schema_context": context["schema_context"],
        "policy_context": context["policy_context"],
    }


def parse_spec(state: PipelineState) -> PipelineState:
    """Convert natural language requirements into a grounded PipelineSpec."""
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

    schema_context = [
        table.model_dump(mode="json")
        for table in state.get("schema_context", [])
    ]

    policy_context = [
        policy.model_dump(mode="json")
        for policy in state.get("policy_context", [])
    ]

    messages = [
        ("system", PARSE_SPEC_PROMPT),
        (
            "human",
            f"Requirement: {requirement}\n"
            f"Target language: {state.get('target_language', 'pyspark')}\n"
            f"Platform: {state.get('platform', 'local')}\n\n"
            f"schema_context:\n{json.dumps(schema_context, indent=2)}\n\n"
            f"policy_context:\n{json.dumps(policy_context, indent=2)}",
        ),
    ]

    spec = llm.invoke(
        messages,
        config={"callbacks": [callback]},
    )

    return {
        "spec": spec,
        "artifacts": Overwrite(value={}),
        "code": None,
        "validation": None,
        "repair_attempts": 0,
        "token_usage": Overwrite(
         value=TokenUsage(**callback.get_token_usage())
),
        "model_used": callback.model_used,
    }
def build_artifact_prompt_input(state: PipelineState) -> str:
    """Build grounded prompt input for artifact generation."""
    spec = state.get("spec")

    if spec is None:
        raise ValueError("PipelineSpec is missing.")

    return json.dumps(
        {
            "PipelineSpec": spec.model_dump(mode="json"),
            "schema_context": [
                table.model_dump(mode="json")
                for table in state.get("schema_context", [])
            ],
            "policy_context": [
                policy.model_dump(mode="json")
                for policy in state.get("policy_context", [])
            ],
        },
        indent=2,
    )
def invoke_artifact_llm(
    system_prompt: str,
    human_prompt: str,
) -> tuple[str, TokenUsage, str]:
    """Generate artifact code and capture token usage."""
    callback = TokenUsageCallback()
    llm = get_llm()

    messages = [
        ("system", system_prompt),
        ("human", human_prompt),
    ]

    response = llm.invoke(
        messages,
        config={"callbacks": [callback]},
    )

    if not isinstance(response.content, str):
        raise ValueError("Generated code must be a string.")

    return (
        strip_code_fences(response.content),
        TokenUsage(**callback.get_token_usage()),
        callback.model_used or "",
    )
def validate_artifact(
    artifact_type: str,
    code: str,
    state: PipelineState,
) -> ValidationReport:
    """Validate generated code based on its artifact type."""

    if artifact_type == "pyspark":
        return validate_code(code)

    if artifact_type == "sql":
        return validate_sql(
            code,
            schema_context=state.get("schema_context", []),
        )

    if artifact_type == "airflow_dag":
        return validate_dag(code)

    raise ValueError(f"Unsupported artifact type: {artifact_type}")
def generate_artifact(
    state: PipelineState,
    artifact_type: str,
    generation_prompt: str,
    repair_prompt: str,
) -> PipelineState:
    """Generate, validate and repair an artifact independently."""

    prompt_input = build_artifact_prompt_input(state)

    code, token_usage, model_used = invoke_artifact_llm(
        generation_prompt,
        prompt_input,
    )

    validation = validate_artifact(artifact_type, code, state)
    repair_attempts = 0

    while (
        not validation.passed
        and repair_attempts < settings.max_repair_attempts
    ):
        repair_input = (
            f"{prompt_input}\n\n"
            f"Previously generated code:\n{code}\n\n"
            f"Validation errors:\n{validation.errors}\n\n"
            "Fix the validation errors and return the corrected code."
        )

        code, repair_usage, repair_model = invoke_artifact_llm(
            repair_prompt,
            repair_input,
        )

        token_usage = merge_token_usage(
            token_usage,
            repair_usage,
        )

        model_used = repair_model or model_used
        repair_attempts += 1

        validation = validate_artifact(artifact_type, code, state)

    result: PipelineState = {
        "artifacts": {
            artifact_type: CodeArtifact(
                code=code,
                validation=validation,
                repair_attempts=repair_attempts,
            ),
        },
        "token_usage": token_usage,
    }

    if artifact_type == "pyspark" and model_used:
        result["model_used"] = model_used

    return result
def generate_pyspark(state: PipelineState) -> PipelineState:
    """Generate and validate a PySpark artifact."""
    return generate_artifact(
        state,
        artifact_type="pyspark",
        generation_prompt=GENERATE_CODE_PROMPT,
        repair_prompt=REPAIR_CODE_PROMPT,
    )


def generate_sql(state: PipelineState) -> PipelineState:
    """Generate and validate a Spark SQL artifact."""
    return generate_artifact(
        state,
        artifact_type="sql",
        generation_prompt=GENERATE_SQL_PROMPT,
        repair_prompt=REPAIR_SQL_PROMPT,
    )


def generate_dag(state: PipelineState) -> PipelineState:
    """Generate and validate an Airflow DAG artifact."""
    return generate_artifact(
        state,
        artifact_type="airflow_dag",
        generation_prompt=GENERATE_DAG_PROMPT,
        repair_prompt=GENERATE_DAG_PROMPT,
    )
def finalize_artifacts(state: PipelineState) -> PipelineState:
    """Populate legacy response fields from the PySpark artifact."""

    artifacts = state.get("artifacts", {})
    pyspark_artifact = artifacts.get("pyspark")

    if pyspark_artifact is None:
        return {
            "code": None,
            "validation": None,
            "repair_attempts": 0,
        }

    return {
        "code": pyspark_artifact.code,
        "validation": pyspark_artifact.validation,
        "repair_attempts": pyspark_artifact.repair_attempts,
}

def route_after_parse(state: PipelineState) -> str | list[Send]:
    """Dispatch requested artifacts for parallel generation."""
    if state.get("dry_run", False):
        return END

    artifact_types = state.get("artifact_types", ["pyspark"])

    node_mapping = {
        "pyspark": "generate_pyspark",
        "sql": "generate_sql",
        "airflow_dag": "generate_dag",
    }

    return [
        Send(node_mapping[artifact_type], state)
        for artifact_type in artifact_types
    ]
def build_pipeline_graph():
    """Build and compile the Flint pipeline generation graph."""
    workflow = StateGraph(PipelineState)

    workflow.add_node("retrieve_context", retrieve_context_node)
    workflow.add_node("parse_spec", parse_spec)
    workflow.add_node("generate_pyspark", generate_pyspark)
    workflow.add_node("generate_sql", generate_sql)
    workflow.add_node("generate_dag", generate_dag)
    workflow.add_node("finalize_artifacts", finalize_artifacts)

    workflow.add_edge(START, "retrieve_context")
    workflow.add_edge("retrieve_context", "parse_spec")

    workflow.add_conditional_edges(
        "parse_spec",
        route_after_parse,
        {
            END: END,
            "generate_pyspark": "generate_pyspark",
            "generate_sql": "generate_sql",
            "generate_dag": "generate_dag",
        },
    )

    workflow.add_edge("generate_pyspark", "finalize_artifacts")
    workflow.add_edge("generate_sql", "finalize_artifacts")
    workflow.add_edge("generate_dag", "finalize_artifacts")

    workflow.add_edge("finalize_artifacts", END)

    return workflow.compile(checkpointer=MemorySaver())
