from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient

from flint.api.main import create_app
from flint.api.routes import get_pipeline_graph
from flint.schemas import DataEndpoint, PipelineSpec, TransformationStep, ValidationReport


@pytest.fixture(autouse=True)
def _disable_langsmith_for_offline_tests(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prevent offline unit tests from attempting to upload mock traces to LangSmith."""
    if request.node.get_closest_marker("integration") is None:
        monkeypatch.setenv("LANGSMITH_TRACING", "false")


@pytest.fixture
def sample_spec() -> PipelineSpec:
    return PipelineSpec(
        job_name="orders_csv_dedup_to_parquet",
        description="Read orders CSV, remove duplicate order_id rows, and write Parquet.",
        source=DataEndpoint(
            format="csv",
            location="data/raw/orders.csv",
            options={"header": "true", "inferSchema": "true"},
        ),
        target=DataEndpoint(format="parquet", location="data/curated/orders"),
        transformations=[
            TransformationStep(operation="deduplicate", columns=["order_id"]),
        ],
        assumptions=["CSV includes header row", "Defaulted write_mode to overwrite"],
    )


@pytest.fixture
def valid_report() -> ValidationReport:
    return ValidationReport(passed=True, syntax_valid=True, errors=[], warnings=[])


@pytest.fixture
def failed_report() -> ValidationReport:
    return ValidationReport(
        passed=False,
        syntax_valid=False,
        errors=["Python syntax error at line 3: invalid syntax"],
        warnings=[],
    )


@pytest.fixture
def make_api_client() -> Callable[[Any], TestClient]:
    """Create a FastAPI TestClient with an injected mock graph runner."""

    def _factory(mock_graph: Any) -> TestClient:
        app = create_app()
        app.dependency_overrides[get_pipeline_graph] = lambda: mock_graph
        return TestClient(app)

    return _factory
