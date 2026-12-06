from __future__ import annotations

import asyncio
import time
import uuid
from functools import lru_cache
from typing import Any, Protocol

from anthropic import APIError as AnthropicAPIError
from fastapi import APIRouter, Depends, HTTPException, Request
from google.genai.errors import APIError as GoogleAPIError
from httpx import TimeoutException as HttpxTimeoutError
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError
from openai import APIError, APITimeoutError
from pydantic import ValidationError

from flint.config import settings
from flint.llm import TokenUsageCallback
from flint.schemas import (
    ErrorResponse,
    GeneratePipelineRequest,
    GeneratePipelineResponse,
    TokenUsage,
)

router = APIRouter(prefix="/api/v1", tags=["pipelines"])


class PipelineGraphRunner(Protocol):
    async def ainvoke(
        self,
        input: dict[str, Any],
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...


@lru_cache(maxsize=1)
def _load_default_graph() -> PipelineGraphRunner:
    try:
        from flint.graph import build_pipeline_graph
    except ImportError as exc:
        raise RuntimeError(
            "Pipeline graph module (flint.graph.build_pipeline_graph) is not available yet."
        ) from exc
    return build_pipeline_graph()


def get_pipeline_graph() -> PipelineGraphRunner:
    """FastAPI dependency returning the compiled LangGraph runner (overridable in tests)."""
    try:
        return _load_default_graph()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=ErrorResponse(
                error_code="GRAPH_NOT_READY",
                message=str(exc),
                request_id=f"req_{uuid.uuid4().hex[:8]}",
            ).model_dump(),
        ) from exc


@router.get("/health")
def health() -> dict[str, str | None]:
    return {
        "status": "ok",
        "model": settings.llm_model,
        "fallback_model": settings.fallback_model,
    }


@router.post("/pipelines/generate", response_model=GeneratePipelineResponse)
async def generate_pipeline(
    req: GeneratePipelineRequest,
    request: Request,
    graph: PipelineGraphRunner = Depends(get_pipeline_graph),  # noqa: B008
) -> GeneratePipelineResponse:
    request_id = f"req_{uuid.uuid4().hex[:8]}"
    request.state.request_id = request_id
    thread_id = req.thread_id or f"thr_{uuid.uuid4().hex[:10]}"
    usage_cb = TokenUsageCallback()
    started = time.perf_counter()

    config: dict[str, Any] = {
        "configurable": {"thread_id": thread_id},
        "callbacks": [usage_cb],
        "recursion_limit": settings.recursion_limit,
    }
    payload: dict[str, Any] = {
        "requirement": req.requirement,
        "target_language": req.target_language,
        "platform": req.platform,
        "dry_run": req.dry_run,
    }

    try:
        result = await asyncio.wait_for(
            graph.ainvoke(payload, config=config),
            timeout=settings.request_timeout_seconds,
        )
    except ValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail=ErrorResponse(
                error_code="SPEC_VALIDATION_ERROR",
                message="Could not parse a valid PipelineSpec from the requirement.",
                request_id=request_id,
            ).model_dump(),
        ) from exc
    except (TimeoutError, APITimeoutError, HttpxTimeoutError) as exc:
        raise HTTPException(
            status_code=502,
            detail=ErrorResponse(
                error_code="LLM_PROVIDER_TIMEOUT",
                message="Pipeline generation timed out waiting for the LLM provider.",
                request_id=request_id,
            ).model_dump(),
        ) from exc
    except (APIError, AnthropicAPIError, GoogleAPIError, ChatGoogleGenerativeAIError) as exc:
        raise HTTPException(
            status_code=502,
            detail=ErrorResponse(
                error_code="LLM_PROVIDER_ERROR",
                message=type(exc).__name__,
                request_id=request_id,
            ).model_dump(),
        ) from exc

    latency_ms = int((time.perf_counter() - started) * 1000)
    validation = result.get("validation")
    if req.dry_run:
        status = "dry_run"
    elif validation and validation.passed:
        status = "success"
    else:
        status = "validation_failed"

    state_usage = result.get("token_usage")
    if isinstance(state_usage, TokenUsage):
        token_usage = state_usage
    elif isinstance(state_usage, dict):
        token_usage = TokenUsage(**state_usage)
    else:
        token_usage = TokenUsage(**usage_cb.get_token_usage())

    model_used = result.get("model_used") or usage_cb.model_used or settings.llm_model

    return GeneratePipelineResponse(
        request_id=request_id,
        thread_id=thread_id,
        status=status,
        spec=result["spec"],
        code=None if req.dry_run else result.get("code"),
        validation=None if req.dry_run else validation,
        repair_attempts=result.get("repair_attempts", 0),
        token_usage=token_usage,
        model_used=model_used,
        latency_ms=latency_ms,
    )
