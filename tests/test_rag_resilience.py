"""Offline tests: retrieval degrades to minimal mode when Postgres is unavailable."""

from unittest.mock import MagicMock, patch

import psycopg

from flint.config import settings
from flint.rag.retriever import retrieve_context


def test_retrieve_context_falls_back_when_database_unreachable():
    vector_store = MagicMock()

    with patch(
        "flint.rag.retriever.psycopg.connect",
        side_effect=psycopg.OperationalError("connection refused"),
    ):
        result = retrieve_context(
            "Read data/raw/orders.csv and save as Parquet.",
            vector_store=vector_store,
        )

    assert result == {"schema_context": [], "policy_context": []}
    vector_store.similarity_search.assert_not_called()
    vector_store.similarity_search_with_relevance_scores.assert_not_called()


def test_retrieve_context_falls_back_when_query_fails_mid_retrieval():
    with (
        patch("flint.rag.retriever.psycopg.connect"),
        patch(
            "flint.rag.retriever.is_catalog_empty",
            side_effect=psycopg.OperationalError("server closed the connection"),
        ),
    ):
        result = retrieve_context("Read sales.orders and save as Parquet.")

    assert result == {"schema_context": [], "policy_context": []}


def test_retrieve_context_uses_bounded_connect_timeout():
    with (
        patch("flint.rag.retriever.psycopg.connect") as mock_connect,
        patch("flint.rag.retriever.is_catalog_empty", return_value=True),
    ):
        retrieve_context("Read sales.orders and save as Parquet.")

    _, kwargs = mock_connect.call_args
    assert kwargs["connect_timeout"] == settings.database_connect_timeout_seconds


def test_retrieve_context_logs_warning_on_fallback(caplog):
    with (
        patch(
            "flint.rag.retriever.psycopg.connect",
            side_effect=psycopg.OperationalError("connection refused"),
        ),
        caplog.at_level("WARNING", logger="flint.rag.retriever"),
    ):
        retrieve_context("Read sales.orders and save as Parquet.")

    assert "minimal mode" in caplog.text
