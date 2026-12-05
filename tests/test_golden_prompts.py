import pytest
from fastapi.testclient import TestClient

from flint.api.main import create_app

pytestmark = pytest.mark.integration


@pytest.fixture
def client(monkeypatch):
    """Create a test client using the real LangGraph workflow."""
    monkeypatch.setenv("LANGSMITH_TRACING", "false")

    with TestClient(create_app()) as test_client:
        yield test_client


def test_csv_to_parquet_deduplication(client):
    """Verify CSV-to-Parquet generation with deduplication."""
    response = client.post(
        "/api/v1/pipelines/generate",
        json={
            "requirement": (
                "Read orders from data/raw/orders.csv, "
                "remove duplicates on order_id, and save "
                "as Parquet to data/curated/orders."
            ),
            "target_language": "pyspark",
            "platform": "local",
            "dry_run": False,
        },
    )

    assert response.status_code == 200

    result = response.json()
    spec = result["spec"]

    assert result["status"] == "success"
    assert spec["source"]["format"] == "csv"
    assert spec["source"]["location"] == "data/raw/orders.csv"
    assert spec["target"]["format"] == "parquet"
    assert spec["target"]["location"] == "data/curated/orders"

    assert len(spec["transformations"]) == 1
    assert spec["transformations"][0]["operation"] == "deduplicate"
    assert spec["transformations"][0]["columns"] == ["order_id"]

    assert "dropDuplicates" in result["code"]
    assert "order_id" in result["code"]
    assert result["validation"]["passed"] is True
    assert result["validation"]["syntax_valid"] is True
    assert result["token_usage"]["total_tokens"] > 0
    assert result["model_used"]
    assert result["thread_id"]
def test_filter_and_aggregation(client):
    """Verify filtering and aggregation by region."""
    response = client.post(
        "/api/v1/pipelines/generate",
        json={
            "requirement": (
                "Read sales data from data/raw/sales.parquet, "
                "filter records where amount is greater than 100, "
                "group by region, calculate the total amount "
                "as total_sales, and save the results as Parquet "
                "to data/curated/regional_sales."
            ),
            "target_language": "pyspark",
            "platform": "local",
            "dry_run": False,
        },
    )

    assert response.status_code == 200

    result = response.json()
    spec = result["spec"]
    transformations = spec["transformations"]
    code = result["code"]

    assert result["status"] == "success"
    assert spec["source"]["format"] == "parquet"
    assert spec["source"]["location"] == "data/raw/sales.parquet"
    assert spec["target"]["format"] == "parquet"
    assert spec["target"]["location"] == "data/curated/regional_sales"

    assert len(transformations) == 2
    assert transformations[0]["operation"] == "filter"
    assert transformations[1]["operation"] == "aggregate"
    assert "region" in transformations[1]["columns"]

    assert ".filter(" in code
    assert "amount" in code
    assert "100" in code
    assert ".groupBy(" in code
    assert "total_sales" in code
    assert result["validation"]["passed"] is True
    assert result["validation"]["syntax_valid"] is True
    assert result["token_usage"]["total_tokens"] > 0
def test_inner_join(client):
    """Verify inner join generation with two source datasets."""
    response = client.post(
        "/api/v1/pipelines/generate",
        json={
            "requirement": (
                "Read orders from data/raw/orders.parquet "
                "and customers from data/raw/customers.parquet. "
                "Perform an inner join on customer_id and save "
                "the joined results as Parquet to "
                "data/curated/customer_orders."
            ),
            "target_language": "pyspark",
            "platform": "local",
            "dry_run": False,
        },
    )

    assert response.status_code == 200

    result = response.json()
    spec = result["spec"]
    code = result["code"]

    assert result["status"] == "success"
    assert spec["source"]["format"] == "parquet"
    assert spec["source"]["location"] == "data/raw/orders.parquet"
    assert spec["target"]["format"] == "parquet"
    assert spec["target"]["location"] == "data/curated/customer_orders"

    assert len(spec["transformations"]) == 1
    assert spec["transformations"][0]["operation"] == "join"
    assert "customer_id" in spec["transformations"][0]["columns"]

    assert "data/raw/orders.parquet" in code
    assert "data/raw/customers.parquet" in code
    assert ".join(" in code
    assert "customer_id" in code
    assert "inner" in code
    assert result["validation"]["passed"] is True
    assert result["validation"]["syntax_valid"] is True
    assert result["token_usage"]["total_tokens"] > 0

    # Verify that the second source is preserved in the specification.
    assert "data/raw/customers.parquet" in str(spec), (
        "PipelineSpec does not preserve the second source path."
    )
def test_partitioning_and_append_mode(client):
    """Verify partitioned Parquet output with append mode."""
    response = client.post(
        "/api/v1/pipelines/generate",
        json={
            "requirement": (
                "Read events from data/raw/events.parquet "
                "and save as Parquet to data/curated/events, "
                "partitioned by event_date, using append mode."
            ),
            "target_language": "pyspark",
            "platform": "local",
            "dry_run": False,
        },
    )

    assert response.status_code == 200

    result = response.json()
    spec = result["spec"]
    code = result["code"]

    assert result["status"] == "success"
    assert spec["source"]["format"] == "parquet"
    assert spec["source"]["location"] == "data/raw/events.parquet"
    assert spec["target"]["format"] == "parquet"
    assert spec["target"]["location"] == "data/curated/events"

    assert spec["write_mode"] == "append"
    assert spec["partition_by"] == ["event_date"]

    assert ".partitionBy(" in code
    assert "event_date" in code
    assert ".mode(" in code
    assert "append" in code
    assert result["validation"]["passed"] is True
    assert result["validation"]["syntax_valid"] is True
    assert result["token_usage"]["total_tokens"] > 0
def test_ambiguous_requirement(client):
    """Verify safe handling of incomplete pipeline requirements."""
    response = client.post(
        "/api/v1/pipelines/generate",
        json={
            "requirement": (
                "Read customer data from data/raw/customers.csv, "
                "clean the data, and save it to "
                "data/curated/customers."
            ),
            "target_language": "pyspark",
            "platform": "local",
            "dry_run": False,
        },
    )

    assert response.status_code in (200, 422)

    result = response.json()

    if response.status_code == 422:
        assert result["detail"]["error_code"] == "SPEC_VALIDATION_ERROR"
        assert result["detail"]["message"]
        assert result["detail"]["request_id"]
        return

    spec = result["spec"]

    assert result["status"] == "success"
    assert spec["source"]["format"] == "csv"
    assert spec["source"]["location"] == "data/raw/customers.csv"
    assert spec["target"]["location"] == "data/curated/customers"
    assert spec["assumptions"]
    assert spec["transformations"] == []
    assert result["validation"]["passed"] is True
    assert result["validation"]["syntax_valid"] is True
def test_multi_turn_refinement(client):
    """Verify conversation memory and dry-run switching."""
    first_response = client.post(
        "/api/v1/pipelines/generate",
        json={
            "requirement": (
                "Read orders from data/raw/orders.csv, "
                "remove duplicates on order_id, and save "
                "as Parquet to data/curated/orders."
            ),
            "target_language": "pyspark",
            "platform": "local",
            "dry_run": False,
        },
    )

    assert first_response.status_code == 200

    first_result = first_response.json()

    assert first_result["status"] == "success"
    assert first_result["validation"]["passed"] is True

    thread_id = first_result["thread_id"]
    original_spec = first_result["spec"]

    # Turn 2: Refine the existing pipeline in dry-run mode.
    second_response = client.post(
        "/api/v1/pipelines/generate",
        json={
            "requirement": (
                "Also filter orders where amount is greater than 100."
            ),
            "thread_id": thread_id,
            "target_language": "pyspark",
            "platform": "local",
            "dry_run": True,
        },
    )

    assert second_response.status_code == 200

    second_result = second_response.json()
    refined_spec = second_result["spec"]

    assert second_result["thread_id"] == thread_id
    assert second_result["status"] == "dry_run"
    assert second_result["code"] is None
    assert second_result["validation"] is None
    assert second_result["repair_attempts"] == 0

    assert refined_spec["source"] == original_spec["source"]
    assert refined_spec["target"] == original_spec["target"]
    assert len(refined_spec["transformations"]) == 2

    assert refined_spec["transformations"][0]["operation"] == "deduplicate"
    assert refined_spec["transformations"][0]["columns"] == ["order_id"]
    assert refined_spec["transformations"][1]["operation"] == "filter"
    assert "amount" in str(refined_spec["transformations"][1])
    assert "100" in str(refined_spec["transformations"][1])

    # Turn 3: Generate code from the refined specification.
    third_response = client.post(
        "/api/v1/pipelines/generate",
        json={
            "requirement": (
                "Generate the PySpark code for the current pipeline "
                "without changing any existing requirements."
            ),
            "thread_id": thread_id,
            "target_language": "pyspark",
            "platform": "local",
            "dry_run": False,
        },
    )

    assert third_response.status_code == 200

    third_result = third_response.json()
    final_spec = third_result["spec"]
    code = third_result["code"]

    assert third_result["thread_id"] == thread_id
    assert third_result["status"] == "success"

    assert final_spec["source"] == refined_spec["source"]
    assert final_spec["target"] == refined_spec["target"]
    assert final_spec["transformations"] == refined_spec["transformations"]

    assert "dropDuplicates" in code
    assert ".filter(" in code
    assert "order_id" in code
    assert "amount" in code
    assert "100" in code
    assert third_result["validation"]["passed"] is True
    assert third_result["validation"]["syntax_valid"] is True
    assert third_result["token_usage"]["total_tokens"] > 0