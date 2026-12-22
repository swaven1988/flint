from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from flint.rag.retriever import (
    contains_raw_file_reference,
    extract_qualified_names,
    find_raw_file_references,
    input_file_dataset_names,
    lookup_policy,
    lookup_short_name,
    lookup_table,
    merge_schemas,
    retrieve_context,
    retrieve_exact_schemas,
    retrieve_semantic_policies,
    retrieve_semantic_schemas,
    search_documents,
)
from flint.schemas import PolicyRule, TableSchema


def test_extract_qualified_names():
    requirement = "Join sales.orders with sales.customers"

    result = extract_qualified_names(requirement)

    assert result == ["sales.orders", "sales.customers"]


def test_extract_qualified_names_removes_duplicates():
    requirement = "Read sales.orders and aggregate sales.orders"

    result = extract_qualified_names(requirement)

    assert result == ["sales.orders"]


def test_extract_qualified_names_case_insensitive():
    requirement = "Read SALES.ORDERS"

    result = extract_qualified_names(requirement)

    assert result == ["sales.orders"]


def test_extract_qualified_names_no_matches():
    requirement = "Analyze customer purchasing behavior"

    result = extract_qualified_names(requirement)

    assert result == []

def test_contains_raw_csv_file():
    requirement = "Read orders.csv and remove duplicates"

    assert contains_raw_file_reference(requirement) is True


def test_contains_raw_parquet_file():
    requirement = "Read /data/customers.parquet"

    assert contains_raw_file_reference(requirement) is True


def test_contains_raw_cloud_file():
    requirement = "Read s3://bucket/events.json"

    assert contains_raw_file_reference(requirement) is True


def test_contains_raw_file_case_insensitive():
    requirement = "Read ORDERS.CSV"

    assert contains_raw_file_reference(requirement) is True


def test_contains_raw_file_no_match():
    requirement = "Join sales.orders with sales.customers"

    assert contains_raw_file_reference(requirement) is False

def test_lookup_table_found():
    conn = MagicMock()
    cursor = conn.cursor.return_value.__enter__.return_value

    cursor.fetchone.return_value = (
        "sales.orders",
        "spark",
        [
            {
                "name": "order_id",
                "data_type": "BIGINT",
                "nullable": False,
                "is_pii": False,
                "comment": None,
            }
        ],
        [],
        "CREATE TABLE sales.orders (order_id BIGINT)",
    )

    result = lookup_table(conn, "sales.orders")

    assert result is not None
    assert result.full_name == "sales.orders"
    assert result.dialect == "spark"
    assert result.match_type == "exact"
    assert len(result.columns) == 1
    assert result.columns[0].name == "order_id"
    assert result.columns[0].data_type == "BIGINT"


def test_lookup_table_not_found():
    conn = MagicMock()
    cursor = conn.cursor.return_value.__enter__.return_value

    cursor.fetchone.return_value = None

    result = lookup_table(conn, "finance.transactions")

    assert result is None

def test_lookup_short_name_unique_match():
    conn = MagicMock()
    cursor = conn.cursor.return_value.__enter__.return_value

    cursor.fetchall.return_value = [("sales.orders",)]

    cursor.fetchone.return_value = (
        "sales.orders",
        "spark",
        [],
        [],
        "CREATE TABLE sales.orders (order_id BIGINT)",
    )

    result = lookup_short_name(conn, "orders")

    assert result is not None
    assert result.full_name == "sales.orders"
    assert result.match_type == "exact"


def test_lookup_short_name_ambiguous():
    conn = MagicMock()
    cursor = conn.cursor.return_value.__enter__.return_value

    cursor.fetchall.return_value = [
        ("sales.orders",),
        ("finance.orders",),
    ]

    result = lookup_short_name(conn, "orders")

    assert result is None


def test_lookup_short_name_not_found():
    conn = MagicMock()
    cursor = conn.cursor.return_value.__enter__.return_value

    cursor.fetchall.return_value = []

    result = lookup_short_name(conn, "transactions")

    assert result is None

def test_retrieve_exact_schemas_explicit_hint():
    conn = MagicMock()
    schema = TableSchema(full_name="sales.orders")

    with (
        patch(
            "flint.rag.retriever.lookup_table",
            return_value=schema,
        ) as mock_lookup,
        patch(
            "flint.rag.retriever.extract_short_names",
            return_value=[],
        ),
    ):
        result = retrieve_exact_schemas(
            conn,
            "Remove duplicate records",
            catalog_tables=["sales.orders"],
        )

    assert result == [schema]
    mock_lookup.assert_called_once_with(conn, "sales.orders")


def test_retrieve_exact_schemas_removes_duplicates():
    conn = MagicMock()
    schema = TableSchema(full_name="sales.orders")

    with (
        patch(
            "flint.rag.retriever.lookup_table",
            return_value=schema,
        ),
        patch(
            "flint.rag.retriever.extract_short_names",
            return_value=[],
        ),
    ):
        result = retrieve_exact_schemas(
            conn,
            "Remove duplicates from sales.orders",
            catalog_tables=["sales.orders"],
        )

    assert len(result) == 1
    assert result[0].full_name == "sales.orders"

def test_retrieve_semantic_schemas():
    conn = MagicMock()
    vector_store = MagicMock()

    document = Document(
        page_content="Customer purchase and order information",
        metadata={
            "doc_type": "ddl",
            "full_name": "sales.orders",
        },
    )

    schema = TableSchema(full_name="sales.orders")

    with (
        patch(
            "flint.rag.retriever.search_documents",
            return_value=[document],
        ) as mock_search,
        patch(
            "flint.rag.retriever.lookup_table",
            return_value=schema,
        ),
    ):
        result = retrieve_semantic_schemas(
            conn,
            vector_store,
            "Analyze customer purchasing behavior",
            top_k=5,
        )

    assert len(result) == 1
    assert result[0].full_name == "sales.orders"
    assert result[0].match_type == "vector"

    mock_search.assert_called_once_with(
        vector_store,
        "Analyze customer purchasing behavior",
        5,
        doc_type="ddl",
    )


def test_retrieve_semantic_schemas_no_matches():
    conn = MagicMock()
    vector_store = MagicMock()

    with patch(
        "flint.rag.retriever.search_documents",
        return_value=[],
    ):
        result = retrieve_semantic_schemas(
            conn,
            vector_store,
            "Analyze customer purchasing behavior",
            top_k=5,
        )

    assert result == []

def test_lookup_policy_found():
    conn = MagicMock()
    cursor = conn.cursor.return_value.__enter__.return_value

    cursor.fetchone.return_value = (
        "POL-PII-001",
        "Mask PII columns",
        "pii",
        "BLOCK",
        "Mask sensitive columns before writing to curated tables.",
    )

    result = lookup_policy(conn, "POL-PII-001")

    assert result is not None
    assert result.policy_id == "POL-PII-001"
    assert result.category == "pii"
    assert result.severity == "BLOCK"


def test_lookup_policy_not_found():
    conn = MagicMock()
    cursor = conn.cursor.return_value.__enter__.return_value

    cursor.fetchone.return_value = None

    result = lookup_policy(conn, "UNKNOWN-POLICY")

    assert result is None


def test_retrieve_semantic_policies():
    conn = MagicMock()
    vector_store = MagicMock()

    document = Document(
        page_content="Mask sensitive customer information",
        metadata={
            "doc_type": "policy",
            "policy_id": "POL-PII-001",
        },
    )

    policy = PolicyRule(
        policy_id="POL-PII-001",
        title="Mask PII columns",
        category="pii",
        severity="BLOCK",
        body="Mask sensitive customer information.",
    )

    with (
        patch(
            "flint.rag.retriever.search_documents",
            return_value=[document],
        ) as mock_search,
        patch(
            "flint.rag.retriever.lookup_policy",
            return_value=policy,
        ),
    ):
        result = retrieve_semantic_policies(
            conn,
            vector_store,
            "Mask sensitive customer information",
            top_k=5,
        )

    assert result == [policy]

    mock_search.assert_called_once_with(
        vector_store,
        "Mask sensitive customer information",
        5,
        doc_type="policy",
    )

def test_merge_schemas_exact_first():
    exact = TableSchema(
        full_name="sales.orders",
        match_type="exact",
    )

    semantic = TableSchema(
        full_name="sales.customers",
        match_type="vector",
    )

    result = merge_schemas([exact], [semantic])

    assert result == [exact, semantic]


def test_merge_schemas_prioritizes_exact_match():
    exact = TableSchema(
        full_name="sales.orders",
        match_type="exact",
    )

    semantic = TableSchema(
        full_name="sales.orders",
        match_type="vector",
    )

    result = merge_schemas([exact], [semantic])

    assert len(result) == 1
    assert result[0].match_type == "exact"


def test_merge_schemas_empty():
    result = merge_schemas([], [])

    assert result == []

def test_search_documents_without_threshold():
    vector_store = MagicMock()

    document = Document(page_content="Order information")

    vector_store.similarity_search.return_value = [document]

    with patch(
        "flint.rag.retriever.settings.rag_score_threshold",
        None,
    ):
        result = search_documents(
            vector_store,
            "Analyze orders",
            top_k=5,
            doc_type="ddl",
        )

    assert result == [document]

    vector_store.similarity_search.assert_called_once_with(
        query="Analyze orders",
        k=5,
        filter={"doc_type": "ddl"},
    )

    vector_store.similarity_search_with_relevance_scores.assert_not_called()


def test_search_documents_with_threshold():
    vector_store = MagicMock()

    relevant = Document(page_content="Order information")
    irrelevant = Document(page_content="Unrelated information")

    vector_store.similarity_search_with_relevance_scores.return_value = [
        (relevant, 0.85),
        (irrelevant, 0.30),
    ]

    with patch(
        "flint.rag.retriever.settings.rag_score_threshold",
        0.70,
    ):
        result = search_documents(
            vector_store,
            "Analyze orders",
            top_k=5,
            doc_type="ddl",
        )

    assert result == [relevant]

    vector_store.similarity_search_with_relevance_scores.assert_called_once_with(
        query="Analyze orders",
        k=5,
        filter={"doc_type": "ddl"},
    )

    vector_store.similarity_search.assert_not_called()

def test_retrieve_context_hybrid():
    vector_store = MagicMock()

    exact = TableSchema(
        full_name="sales.orders",
        match_type="exact",
    )

    semantic = TableSchema(
        full_name="sales.customers",
        match_type="vector",
    )

    policy = PolicyRule(
        policy_id="POL-PII-001",
        title="Mask PII columns",
        category="pii",
        severity="BLOCK",
        body="Mask sensitive customer information.",
    )

    with (
        patch("flint.rag.retriever.psycopg.connect"),
        patch(
            "flint.rag.retriever.is_catalog_empty",
            return_value=False,
        ),
        patch(
            "flint.rag.retriever.retrieve_exact_schemas",
            return_value=[exact],
        ),
        patch(
            "flint.rag.retriever.retrieve_semantic_schemas",
            return_value=[semantic],
        ),
        patch(
            "flint.rag.retriever.retrieve_semantic_policies",
            return_value=[policy],
        ),
    ):
        result = retrieve_context(
            "Analyze sales.orders and customer information",
            vector_store=vector_store,
            top_k=5,
        )

    assert result["schema_context"] == [exact, semantic]
    assert result["policy_context"] == [policy]

def test_retrieve_context_empty_catalog():
    vector_store = MagicMock()

    with (
        patch("flint.rag.retriever.psycopg.connect"),
        patch(
            "flint.rag.retriever.is_catalog_empty",
            return_value=True,
        ),
    ):
        result = retrieve_context(
            "Read orders and remove duplicates",
            vector_store=vector_store,
        )

    assert result == {
        "schema_context": [],
        "policy_context": [],
    }

    vector_store.similarity_search.assert_not_called()
    vector_store.similarity_search_with_relevance_scores.assert_not_called()


def test_retrieve_context_raw_file():
    vector_store = MagicMock()

    with (
        patch("flint.rag.retriever.psycopg.connect"),
        patch(
            "flint.rag.retriever.is_catalog_empty",
            return_value=False,
        ),
        patch(
            "flint.rag.retriever.retrieve_exact_schemas",
            return_value=[],
        ),
    ):
        result = retrieve_context(
            "Read orders.csv and write to customers.parquet",
            vector_store=vector_store,
        )

    assert result == {
        "schema_context": [],
        "policy_context": [],
    }

    vector_store.similarity_search.assert_not_called()
    vector_store.similarity_search_with_relevance_scores.assert_not_called()


def test_retrieve_context_uncataloged_table():
    vector_store = MagicMock()

    with (
        patch("flint.rag.retriever.psycopg.connect"),
        patch(
            "flint.rag.retriever.is_catalog_empty",
            return_value=False,
        ),
        patch(
            "flint.rag.retriever.retrieve_exact_schemas",
            return_value=[],
        ),
    ):
        result = retrieve_context(
            "Read finance.transactions",
            vector_store=vector_store,
        )

    assert result == {
        "schema_context": [],
        "policy_context": [],
    }

    vector_store.similarity_search.assert_not_called()
    vector_store.similarity_search_with_relevance_scores.assert_not_called()

@pytest.mark.integration
def test_retrieve_context_live_catalog():
    result = retrieve_context(
        "Join sales.orders with sales.customers "
        "and mask sensitive customer information."
    )

    schemas = result["schema_context"]
    policies = result["policy_context"]

    exact_names = {
        schema.full_name
        for schema in schemas
        if schema.match_type == "exact"
    }

    assert "sales.orders" in exact_names
    assert "sales.customers" in exact_names

    assert all(schema.columns for schema in schemas)

    assert any(
        policy.category == "pii"
        for policy in policies
    )

@pytest.mark.integration
def test_retrieve_context_live_semantic():
    result = retrieve_context(
        "Analyze customer purchasing behavior and transaction amounts"
    )

    schemas = result["schema_context"]

    vector_names = {
        schema.full_name
        for schema in schemas
        if schema.match_type == "vector"
    }

    assert "sales.orders" in vector_names
    assert "sales.customers" in vector_names

def test_retrieve_context_raw_file_with_matching_table_name():
    vector_store = MagicMock()

    with (
        patch("flint.rag.retriever.psycopg.connect"),
        patch(
            "flint.rag.retriever.is_catalog_empty",
            return_value=False,
        ),
        patch(
            "flint.rag.retriever.extract_short_names",
            return_value=["orders"],
        ),
        patch(
            "flint.rag.retriever.lookup_short_name",
            return_value=TableSchema(
                full_name="sales.orders",
                match_type="exact",
            ),
        ),
        patch(
            "flint.rag.retriever.lookup_table",
            return_value=None,
        ),
    ):
        result = retrieve_context(
            "Read orders from data/raw/orders.csv, "
            "remove duplicates on order_id, and save "
            "as Parquet to data/curated/orders.",
            vector_store=vector_store,
        )

    assert result == {
        "schema_context": [],
        "policy_context": [],
    }

    vector_store.similarity_search.assert_not_called()
    vector_store.similarity_search_with_relevance_scores.assert_not_called()


# --------------------------------------------------
# Raw input vs output file references (PR #15 follow-up)
# --------------------------------------------------

ORDERS = TableSchema(full_name="sales.orders", match_type="exact")
CUSTOMERS = TableSchema(full_name="sales.customers", match_type="exact")
SHORT_NAME_TABLES = {"orders": ORDERS, "customers": CUSTOMERS}


@pytest.mark.parametrize(
    ("requirement", "expected"),
    [
        (
            "Read orders from data/raw/orders.csv, remove duplicates on "
            "order_id, and save as Parquet to data/curated/orders.parquet",
            [
                ("data/raw/orders.csv", "input"),
                ("data/curated/orders.parquet", "output"),
            ],
        ),
        (
            "Read the orders table and write to data/curated/orders.parquet",
            [("data/curated/orders.parquet", "output")],
        ),
        (
            "Load data/raw/orders.csv into sales.orders",
            [("data/raw/orders.csv", "input")],
        ),
        (
            "Use s3://lake/out/orders.parquet as the target",
            [("s3://lake/out/orders.parquet", "output")],
        ),
        (
            "Convert ORDERS.CSV to parquet",
            [("ORDERS.CSV", "input")],
        ),
        (
            "Join data/raw/orders.csv with data/raw/customers.json and "
            "save to s3://lake/curated/orders/",
            [
                ("data/raw/orders.csv", "input"),
                ("data/raw/customers.json", "input"),
                ("s3://lake/curated/orders/", "output"),
            ],
        ),
        (
            "Read the orders table -> data/curated/orders.parquet",
            [("data/curated/orders.parquet", "output")],
        ),
        (
            "Read sales.orders. Then write the result to data/out/orders.csv",
            [("data/out/orders.csv", "output")],
        ),
    ],
)
def test_find_raw_file_references_infers_direction(requirement, expected):
    assert find_raw_file_references(requirement) == expected


@pytest.mark.parametrize(
    ("requirement", "expected"),
    [
        ("Read s3://lake/raw/orders_2024.parquet", {"orders_2024", "orders", "2024"}),
        ("Read s3://lake/raw/customers/ and dedupe", {"customers"}),
        ("Read the orders table and save to data/curated/orders.parquet", set()),
    ],
)
def test_input_file_dataset_names(requirement, expected):
    assert input_file_dataset_names(requirement) == expected


@pytest.mark.parametrize(
    ("requirement", "short_names", "expected"),
    [
        # Regression from the first PR #15 version: an OUTPUT file must not
        # hide the catalog table being read.
        (
            "Read the orders table, deduplicate on order_id and write to "
            "data/curated/orders.parquet",
            ["orders"],
            [ORDERS],
        ),
        # Original bug: a raw INPUT file named like a table must not pull in
        # the catalog table (and its PII policies).
        (
            "Read orders from data/raw/orders.csv, remove duplicates on "
            "order_id, and save as Parquet to data/curated/orders.",
            ["orders"],
            [],
        ),
        # Mixed file + unqualified table: only the name tied to the input file
        # is skipped, other catalog tables are still matched.
        (
            "Join data/raw/orders.csv with customers and save to "
            "data/curated/enriched.parquet",
            ["orders", "customers"],
            [CUSTOMERS],
        ),
        # An explicit "<name> table" reference always wins.
        (
            "Read data/raw/orders.csv and enrich it with the orders table",
            ["orders"],
            [ORDERS],
        ),
    ],
)
def test_retrieve_exact_schemas_raw_file_scoping(requirement, short_names, expected):
    conn = MagicMock()

    with (
        patch("flint.rag.retriever.lookup_table", return_value=None),
        patch(
            "flint.rag.retriever.extract_short_names",
            return_value=short_names,
        ),
        patch(
            "flint.rag.retriever.lookup_short_name",
            side_effect=lambda conn, name: SHORT_NAME_TABLES.get(name),
        ),
    ):
        result = retrieve_exact_schemas(conn, requirement)

    assert result == expected


def test_retrieve_exact_schemas_mixed_file_and_qualified_table():
    conn = MagicMock()

    with (
        patch(
            "flint.rag.retriever.lookup_table",
            side_effect=lambda conn, name: (
                CUSTOMERS if name == "sales.customers" else None
            ),
        ),
        patch(
            "flint.rag.retriever.extract_short_names",
            return_value=["orders"],
        ),
        patch(
            "flint.rag.retriever.lookup_short_name",
            side_effect=lambda conn, name: SHORT_NAME_TABLES.get(name),
        ),
    ):
        result = retrieve_exact_schemas(
            conn,
            "Join data/raw/orders.csv with sales.customers",
        )

    assert result == [CUSTOMERS]


def test_retrieve_context_output_file_only_still_uses_semantic_search():
    vector_store = MagicMock()
    semantic = TableSchema(full_name="sales.transactions", match_type="vector")

    with (
        patch("flint.rag.retriever.psycopg.connect"),
        patch("flint.rag.retriever.is_catalog_empty", return_value=False),
        patch("flint.rag.retriever.extract_short_names", return_value=[]),
        patch("flint.rag.retriever.lookup_table", return_value=None),
        patch(
            "flint.rag.retriever.retrieve_semantic_schemas",
            return_value=[semantic],
        ) as mock_semantic,
        patch("flint.rag.retriever.retrieve_semantic_policies", return_value=[]),
    ):
        result = retrieve_context(
            "Aggregate daily transaction totals and write to "
            "data/out/daily_totals.parquet",
            vector_store=vector_store,
        )

    mock_semantic.assert_called_once()
    assert result["schema_context"] == [semantic]


def test_extract_qualified_names_ignores_file_paths():
    requirement = (
        "Join data/raw/orders.csv with sales.customers and write to "
        "s3://lake/out/daily_totals.parquet"
    )

    assert extract_qualified_names(requirement) == ["sales.customers"]
