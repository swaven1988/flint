from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError
from pydantic import ValidationError

from flint.api.main import create_app
from flint.config import settings
from flint.schemas import PipelineSpec, ValidationReport


class _StubGraph:
    def __init__(
        self,
        response: dict[str, Any] | None = None,
        exc: Exception | None = None,
        delay_seconds: float = 0.0,
        emit_usage: bool = False,
    ) -> None:
        self.response = response or {}
        self.exc = exc
        self.delay_seconds = delay_seconds
        self.emit_usage = emit_usage
        self.calls: list[tuple[dict[str, Any], dict[str, Any] | None]] = []

    async def ainvoke(
        self,
        payload: dict[str, Any],
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.calls.append((payload, config))
        if self.delay_seconds:
            await asyncio.sleep(self.delay_seconds)
        if self.exc is not None:
            raise self.exc
        if self.emit_usage and config and config.get("callbacks"):
            cb = config["callbacks"][0]
            gen = SimpleNamespace(
                message=SimpleNamespace(
                    usage_metadata={"input_tokens": 120, "output_tokens": 80, "total_tokens": 200},
                    response_metadata={"model_name": "gpt-4o-mini-2024-07-18"},
                )
            )
            cb.on_llm_end(SimpleNamespace(generations=[[gen]]))
        return self.response


def test_health_endpoint() -> None:
    client = TestClient(create_app())
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model"] == settings.llm_model
    assert body["fallback_model"] == settings.fallback_model


def test_generate_pipeline_success(
    make_api_client,
    sample_spec: PipelineSpec,
    valid_report: ValidationReport,
) -> None:
    stub = _StubGraph(
        response={
            "spec": sample_spec,
            "code": "from pyspark.sql import SparkSession\n",
            "validation": valid_report,
            "repair_attempts": 0,
        },
        emit_usage=True,
    )
    client = make_api_client(stub)

    resp = client.post(
        "/api/v1/pipelines/generate",
        json={
            "requirement": "Read data/raw/orders.csv, deduplicate on order_id, write Parquet.",
            "target_language": "pyspark",
            "platform": "local",
            "dry_run": False,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "success"
    assert body["request_id"].startswith("req_")
    assert body["thread_id"].startswith("thr_")
    assert body["spec"]["job_name"] == sample_spec.job_name
    assert "SparkSession" in body["code"]
    assert body["validation"]["passed"] is True
    assert body["repair_attempts"] == 0
    assert body["model_used"] == "gpt-4o-mini-2024-07-18"
    assert body["token_usage"] == {
        "prompt_tokens": 120,
        "completion_tokens": 80,
        "total_tokens": 200,
    }
    assert body["latency_ms"] >= 0

    # Verify thread_id and recursion_limit were forwarded to the graph
    _, cfg = stub.calls[0]
    assert cfg is not None
    assert cfg["configurable"]["thread_id"] == body["thread_id"]
    assert cfg["recursion_limit"] == settings.recursion_limit


def test_generate_pipeline_preserves_thread_id_and_dry_run(
    make_api_client,
    sample_spec: PipelineSpec,
) -> None:
    # Even if checkpoint state still had stale code/validation, dry_run must not return them
    stub = _StubGraph(
        response={
            "spec": sample_spec,
            "code": "stale_code",
            "validation": ValidationReport(passed=True, syntax_valid=True),
            "repair_attempts": 0,
        }
    )
    client = make_api_client(stub)

    resp = client.post(
        "/api/v1/pipelines/generate",
        json={
            "requirement": "Partition the existing orders pipeline by order_date.",
            "thread_id": "thr_existing_01",
            "dry_run": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "dry_run"
    assert body["thread_id"] == "thr_existing_01"
    assert body["code"] is None
    assert body["validation"] is None


def test_generate_pipeline_validation_failed(
    make_api_client,
    sample_spec: PipelineSpec,
    failed_report: ValidationReport,
) -> None:
    stub = _StubGraph(
        response={
            "spec": sample_spec,
            "code": "def broken(:",
            "validation": failed_report,
            "repair_attempts": 2,
        }
    )
    client = make_api_client(stub)

    resp = client.post(
        "/api/v1/pipelines/generate",
        json={"requirement": "Read data/raw/orders.csv and write Parquet to curated."},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "validation_failed"
    assert body["repair_attempts"] == 2
    assert body["validation"]["passed"] is False


def test_generate_pipeline_rejects_invalid_payloads(make_api_client) -> None:
    client = make_api_client(_StubGraph())

    # SQL disabled in M1
    r_sql = client.post(
        "/api/v1/pipelines/generate",
        json={
            "requirement": "Read data/raw/orders.csv and output SQL transformation.",
            "target_language": "sql",
        },
    )
    assert r_sql.status_code == 422

    # Invalid thread_id
    r_thread = client.post(
        "/api/v1/pipelines/generate",
        json={
            "requirement": "Read data/raw/orders.csv and save as Parquet.",
            "thread_id": "bad/thread",
        },
    )
    assert r_thread.status_code == 422

    # Requirement too short
    r_short = client.post("/api/v1/pipelines/generate", json={"requirement": "short"})
    assert r_short.status_code == 422


def test_generate_pipeline_maps_spec_validation_error_to_422(make_api_client) -> None:
    try:
        PipelineSpec.model_validate({})
    except ValidationError as exc:
        val_err = exc

    client = make_api_client(_StubGraph(exc=val_err))
    resp = client.post(
        "/api/v1/pipelines/generate",
        json={"requirement": "Clean my orders table somehow with no details."},
    )
    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert detail["error_code"] == "SPEC_VALIDATION_ERROR"
    assert detail["request_id"].startswith("req_")


def test_generate_pipeline_maps_llm_error_to_502(make_api_client) -> None:
    client = make_api_client(
        _StubGraph(exc=ChatGoogleGenerativeAIError("secret_api_key_must_not_leak"))
    )
    resp = client.post(
        "/api/v1/pipelines/generate",
        json={"requirement": "Read data/raw/orders.csv and save as Parquet."},
    )
    assert resp.status_code == 502
    detail = resp.json()["detail"]
    assert detail["error_code"] == "LLM_PROVIDER_ERROR"
    assert detail["message"] == "ChatGoogleGenerativeAIError"
    assert "secret_api_key_must_not_leak" not in resp.text
    assert detail["request_id"].startswith("req_")

def test_generate_pipeline_maps_internal_error_to_500() -> None:
    from flint.api.routes import get_pipeline_graph

    app = create_app()
    stub = _StubGraph(exc=RuntimeError("internal_error_must_not_leak"))
    app.dependency_overrides[get_pipeline_graph] = lambda: stub

    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post(
        "/api/v1/pipelines/generate",
        json={"requirement": "Read data/raw/orders.csv and save as Parquet."},
    )

    assert resp.status_code == 500
    body = resp.json()
    assert body["error_code"] == "INTERNAL_ERROR"
    assert body["message"] == "An unexpected internal error occurred."
    assert body["request_id"].startswith("req_")
    assert "internal_error_must_not_leak" not in resp.text


def test_generate_pipeline_reads_usage_and_model_from_graph_state(
    make_api_client,
    sample_spec: PipelineSpec,
    valid_report: ValidationReport,
) -> None:
    from flint.schemas import TokenUsage

    stub = _StubGraph(
        response={
            "spec": sample_spec,
            "code": "from pyspark.sql import SparkSession\n",
            "validation": valid_report,
            "repair_attempts": 1,
            "token_usage": TokenUsage(prompt_tokens=300, completion_tokens=150, total_tokens=450),
            "model_used": "gpt-4o-mini-2024-07-18",
        }
    )
    client = make_api_client(stub)

    resp = client.post(
        "/api/v1/pipelines/generate",
        json={"requirement": "Read data/raw/orders.csv and save as Parquet to curated."},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_used"] == "gpt-4o-mini-2024-07-18"
    assert body["token_usage"] == {
        "prompt_tokens": 300,
        "completion_tokens": 150,
        "total_tokens": 450,
    }
    assert body["repair_attempts"] == 1


def test_generate_pipeline_maps_timeout_to_502(make_api_client, monkeypatch) -> None:
    monkeypatch.setattr(settings, "request_timeout_seconds", 0.05)
    client = make_api_client(_StubGraph(delay_seconds=0.3))
    resp = client.post(
        "/api/v1/pipelines/generate",
        json={"requirement": "Read data/raw/orders.csv and save as Parquet."},
    )
    assert resp.status_code == 502
    detail = resp.json()["detail"]
    assert detail["error_code"] == "LLM_PROVIDER_TIMEOUT"
    assert detail["request_id"].startswith("req_")
