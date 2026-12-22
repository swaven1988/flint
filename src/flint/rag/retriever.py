"""Hybrid retrieval of catalog table schemas and organizational policies."""

import logging
import re
from typing import Protocol

import psycopg
from langchain_core.documents import Document

from flint.config import settings
from flint.rag.ingest import to_libpq_dsn
from flint.schemas import ColumnSchema, PolicyRule, TableSchema

logger = logging.getLogger(__name__)


class VectorStoreReader(Protocol):
    """Interface for vector similarity search."""

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        filter: dict | None = None,
    ) -> list[Document]:
        ...

    def similarity_search_with_relevance_scores(
        self,
        query: str,
        k: int = 5,
        filter: dict | None = None,
    ) -> list[tuple[Document, float]]:
        ...

def create_vector_reader() -> VectorStoreReader:
    """Create the configured vector store for retrieval."""

    from langchain_openai import OpenAIEmbeddings
    from langchain_postgres import PGVector

    model_name = settings.embedding_model.split(":", 1)[-1]

    embeddings = OpenAIEmbeddings(model=model_name)

    return PGVector(
        embeddings=embeddings,
        collection_name=settings.vector_collection_name,
        connection=settings.database_url,
        use_jsonb=True,
    )

def lookup_table(
    conn: psycopg.Connection,
    table_name: str,
) -> TableSchema | None:
    """Retrieve a table schema by its fully qualified name."""

    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT full_name, dialect, columns_json,
                   partition_columns, raw_ddl
            FROM catalog_tables
            WHERE full_name = %s
            """,
            (table_name.strip().lower(),),
        )
        row = cur.fetchone()

    if row is None:
        return None

    return TableSchema(
        full_name=row[0],
        dialect=row[1],
        columns=[
            ColumnSchema(**column) for column in row[2]
        ],
        partition_columns=row[3],
        raw_ddl=row[4],
        match_type="exact",
    )
def lookup_short_name(
    conn: psycopg.Connection,
    table_name: str,
) -> TableSchema | None:
    """Retrieve a table by its unambiguous short name."""

    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT full_name
            FROM catalog_tables
            WHERE table_name = %s
            """,
            (table_name.strip().lower(),),
        )
        rows = cur.fetchall()

    if len(rows) != 1:
        return None

    return lookup_table(conn, rows[0][0])

def extract_qualified_names(requirement: str) -> list[str]:
    """Extract fully qualified table-name candidates."""

    pattern = r"\b[a-zA-Z_]\w*\.[a-zA-Z_]\w*\b"

    matches = re.findall(pattern, requirement.lower())

    return list(dict.fromkeys(matches))
def extract_short_names(
    conn: psycopg.Connection,
    requirement: str,
) -> list[str]:
    """Identify known short table names in the requirement."""

    with conn.cursor() as cur:
        cur.execute(
            "SELECT DISTINCT table_name FROM catalog_tables"
        )
        rows = cur.fetchall()

    text = requirement.lower()

    return [
        row[0]
        for row in rows
        if re.search(
            rf"(?<![\w.]){re.escape(row[0])}(?![\w.])",
            text,
        )
    ]
def retrieve_exact_schemas(
    conn: psycopg.Connection,
    requirement: str,
    catalog_tables: list[str] | None = None,
) -> list[TableSchema]:
    """Retrieve exact catalog matches without duplicates."""

    schemas: dict[str, TableSchema] = {}

    for name in catalog_tables or []:
        if "." in name:
            schema = lookup_table(conn, name)
        else:
            schema = lookup_short_name(conn, name)

        if schema is not None:
            schemas[schema.full_name] = schema

    for name in extract_qualified_names(requirement):
        schema = lookup_table(conn, name)

        if schema is not None:
            schemas[schema.full_name] = schema

    if not contains_raw_file_reference(requirement):
        for name in extract_short_names(conn, requirement):
            schema = lookup_short_name(conn, name)

            if schema is not None:
                schemas[schema.full_name] = schema

    return list(schemas.values())

def search_documents(
    vector_store: VectorStoreReader,
    requirement: str,
    top_k: int,
    doc_type: str,
) -> list[Document]:
    """Retrieve documents with optional relevance filtering."""

    filters = {"doc_type": doc_type}
    threshold = settings.rag_score_threshold

    if threshold is None:
        return vector_store.similarity_search(
            query=requirement,
            k=top_k,
            filter=filters,
        )

    results = vector_store.similarity_search_with_relevance_scores(
        query=requirement,
        k=top_k,
        filter=filters,
    )

    return [
        document
        for document, score in results
        if score >= threshold
    ]
def retrieve_semantic_schemas(
    conn: psycopg.Connection,
    vector_store: VectorStoreReader,
    requirement: str,
    top_k: int,
) -> list[TableSchema]:
    """Retrieve semantically relevant table schemas."""

    documents = search_documents(
    vector_store,
    requirement,
    top_k,
    doc_type="ddl",
)

    schemas: dict[str, TableSchema] = {}

    for document in documents:
        full_name = document.metadata.get("full_name")

        if not full_name:
            continue

        schema = lookup_table(conn, full_name)

        if schema is not None:
            schema.match_type = "vector"
            schemas[schema.full_name] = schema

    return list(schemas.values())
def lookup_policy(
    conn: psycopg.Connection,
    policy_id: str,
) -> PolicyRule | None:
    """Retrieve an organizational policy by its ID."""

    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT policy_id, title, category, severity, body
            FROM catalog_policies
            WHERE policy_id = %s
            """,
            (policy_id,),
        )
        row = cur.fetchone()

    if row is None:
        return None

    return PolicyRule(
        policy_id=row[0],
        title=row[1],
        category=row[2],
        severity=row[3],
        body=row[4],
    )
def retrieve_semantic_policies(
    conn: psycopg.Connection,
    vector_store: VectorStoreReader,
    requirement: str,
    top_k: int,
) -> list[PolicyRule]:
    """Retrieve semantically relevant organizational policies."""

    documents = search_documents(
    vector_store,
    requirement,
    top_k,
    doc_type="policy",
)

    policies: dict[str, PolicyRule] = {}

    for document in documents:
        policy_id = document.metadata.get("policy_id")

        if not policy_id:
            continue

        policy = lookup_policy(conn, policy_id)

        if policy is not None:
            policies[policy.policy_id] = policy

    return list(policies.values())
def merge_schemas(
    exact_schemas: list[TableSchema],
    semantic_schemas: list[TableSchema],
) -> list[TableSchema]:
    """Merge schema results, prioritizing exact matches."""

    schemas = {
        schema.full_name: schema
        for schema in exact_schemas
    }

    for schema in semantic_schemas:
        schemas.setdefault(schema.full_name, schema)

    return list(schemas.values())

def is_catalog_empty(conn: psycopg.Connection) -> bool:
    """Check whether the catalog contains any tables or policies."""

    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                EXISTS (SELECT 1 FROM catalog_tables),
                EXISTS (SELECT 1 FROM catalog_policies)
            """
        )
        has_tables, has_policies = cur.fetchone()

    return not (has_tables or has_policies)
def contains_raw_file_reference(requirement: str) -> bool:
    """Detect raw data file references in the requirement."""

    pattern = r"\b[\w./-]+\.(?:csv|parquet|json|jsonl|orc|avro|tsv)\b"

    return bool(re.search(pattern, requirement, re.IGNORECASE))

def empty_context() -> dict[str, list[TableSchema] | list[PolicyRule]]:
    """Return the minimal-mode retrieval result (no catalog grounding)."""

    return {
        "schema_context": [],
        "policy_context": [],
    }


def retrieve_context(
    requirement: str,
    *,
    catalog_tables: list[str] | None = None,
    vector_store: VectorStoreReader | None = None,
    top_k: int | None = None,
) -> dict[str, list[TableSchema] | list[PolicyRule]]:
    """Retrieve table schemas and organizational policies.

    Falls back to empty context (minimal mode) when Postgres is unreachable,
    so schema-free prompts keep working without Docker and requests never hang
    on a dead database (bounded by ``database_connect_timeout_seconds``).
    """

    k = settings.rag_top_k if top_k is None else top_k

    try:
        with psycopg.connect(
            to_libpq_dsn(settings.database_url),
            connect_timeout=settings.database_connect_timeout_seconds,
        ) as conn:
            return _retrieve_with_connection(
                conn, requirement, catalog_tables, vector_store, k
            )
    except psycopg.OperationalError as exc:
        logger.warning(
            "Catalog database unavailable; continuing without catalog "
            "grounding (minimal mode): %s",
            exc,
        )
        return empty_context()


def _retrieve_with_connection(
    conn: psycopg.Connection,
    requirement: str,
    catalog_tables: list[str] | None,
    vector_store: VectorStoreReader | None,
    k: int,
) -> dict[str, list[TableSchema] | list[PolicyRule]]:
    """Run hybrid retrieval on an open catalog connection."""

    if is_catalog_empty(conn):
        return empty_context()

    exact_schemas = retrieve_exact_schemas(conn, requirement, catalog_tables)

    if not exact_schemas and contains_raw_file_reference(requirement):
        return empty_context()

    if not exact_schemas and (
        catalog_tables or extract_qualified_names(requirement)
    ):
        return empty_context()

    if vector_store is None:
        vector_store = create_vector_reader()

    semantic_schemas = retrieve_semantic_schemas(
        conn, vector_store, requirement, k
    )

    policies = retrieve_semantic_policies(conn, vector_store, requirement, k)

    return {
        "schema_context": merge_schemas(exact_schemas, semantic_schemas),
        "policy_context": policies,
    }
