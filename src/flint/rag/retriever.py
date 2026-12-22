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
    """Extract fully qualified table-name candidates.

    File paths are masked first, so ``orders.csv`` or
    ``data/out/daily_totals.parquet`` are never mistaken for ``schema.table``.
    """

    pattern = r"\b[a-zA-Z_]\w*\.[a-zA-Z_]\w*\b"

    text = _RAW_FILE_PATTERN.sub(" ", requirement)
    matches = re.findall(pattern, text.lower())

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

    raw_input_names = input_file_dataset_names(requirement)

    for name in extract_short_names(conn, requirement):
        if name in raw_input_names and not is_explicit_table_reference(
            requirement, name
        ):
            # The short name refers to a raw input file (e.g. "orders" in
            # "read orders from data/raw/orders.csv"), not the catalog table.
            continue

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
RAW_FILE_EXTENSIONS = ("csv", "tsv", "parquet", "json", "jsonl", "orc", "avro", "txt")

# A raw data file is either a path ending in a data-file extension
# (data/raw/orders.csv, ORDERS.CSV) or any object-store / filesystem URI
# (s3://bucket/raw/orders/, abfss://..., hdfs://..., file:///...).
_RAW_FILE_PATTERN = re.compile(
    r"(?<![\w/.-])(?:"
    r"[a-z][a-z0-9+.-]*://[^\s,;'\"()]+"
    r"|[\w./\\-]*\w\.(?:" + "|".join(RAW_FILE_EXTENSIONS) + r")"
    r")(?![\w])",
    re.IGNORECASE,
)

# Direction cues, matched against the words around a file reference. The
# nearest cue before the path wins; a role noun right after it overrides.
_OUTPUT_CUES = frozenset(
    {
        "to", "into", "onto", "write", "writes", "writing", "written",
        "save", "saves", "saving", "saved", "store", "stores", "storing",
        "persist", "persists", "output", "outputs", "export", "exports",
        "dump", "sink", "land", "lands", "overwrite", "overwrites",
        "append", "appends", "publish", "publishes", "produce", "produces",
        "create", "creates", "generate", "generates", "emit", "emits",
        "materialize", "materializes", "upsert", "upserts", "target",
        "destination", "->", "=>", "\u2192",
    }
)
_INPUT_CUES = frozenset(
    {
        "from", "read", "reads", "reading", "load", "loads", "loading",
        "ingest", "ingests", "ingesting", "source", "sources", "scan",
        "scans", "consume", "consumes", "extract", "extracts", "import",
        "imports", "parse", "parses", "fetch", "fetches", "input", "inputs",
        "join", "joins", "joining", "with", "using", "merge", "union",
        "combine", "enrich", "lookup",
    }
)
_TRAILING_INPUT_ROLES = frozenset({"source", "input", "sources", "inputs"})
_TRAILING_OUTPUT_ROLES = frozenset(
    {"target", "output", "destination", "sink", "targets", "outputs"}
)
_CUE_TOKEN = re.compile(r"->|=>|\u2192|[a-z]+", re.IGNORECASE)
_CLAUSE_BREAK = re.compile(r"[.;!?]\s|\bthen\b", re.IGNORECASE)


def contains_raw_file_reference(requirement: str) -> bool:
    """Detect raw data file references (input or output) in the requirement."""

    return bool(_RAW_FILE_PATTERN.search(requirement))


def find_raw_file_references(requirement: str) -> list[tuple[str, str]]:
    """Return ``(path, role)`` for every raw file reference.

    ``role`` is ``"input"`` or ``"output"``, inferred from the surrounding
    words rather than from fixed phrasings:

    * the nearest direction cue *before* the path, looking back no further
      than the previous file reference or clause break (``read ... from X``
      -> input, ``write/save ... to X`` -> output, ``load X into ...`` ->
      input because ``load`` is the nearest cue before ``X``);
    * a role noun right *after* the path overrides it
      (``X as the source`` -> input, ``X as target`` -> output);
    * with no cue at all, a bare file mention is treated as an input.
    """

    references: list[tuple[str, str]] = []
    window_start = 0

    for match in _RAW_FILE_PATTERN.finditer(requirement):
        before = requirement[window_start : match.start()]
        breaks = list(_CLAUSE_BREAK.finditer(before))
        if breaks:
            before = before[breaks[-1].end() :]

        role = "input"
        for token in reversed(_CUE_TOKEN.findall(before.lower())):
            if token in _OUTPUT_CUES:
                role = "output"
                break
            if token in _INPUT_CUES:
                role = "input"
                break

        after = _CUE_TOKEN.findall(
            requirement[match.end() : match.end() + 40].lower()
        )[:4]
        if any(token in _TRAILING_OUTPUT_ROLES for token in after):
            role = "output"
        elif any(token in _TRAILING_INPUT_ROLES for token in after):
            role = "input"

        references.append((match.group(0), role))
        window_start = match.end()

    return references


def contains_raw_input_file_reference(requirement: str) -> bool:
    """True when at least one raw file is read as a pipeline input."""

    return any(
        role == "input" for _, role in find_raw_file_references(requirement)
    )


def input_file_dataset_names(requirement: str) -> set[str]:
    """Dataset names implied by raw *input* files.

    ``data/raw/orders.csv`` -> ``{"orders"}``,
    ``s3://lake/raw/orders_2024.parquet`` -> ``{"orders_2024", "orders", "2024"}``,
    ``s3://lake/raw/customers/`` -> ``{"customers"}``. Output files never
    contribute, so writing to ``.../orders.parquet`` does not hide the
    ``orders`` catalog table.
    """

    names: set[str] = set()

    for path, role in find_raw_file_references(requirement):
        if role != "input":
            continue

        segment = re.split(r"[/\\]", path.rstrip("/\\.,"))[-1].lower()
        stem = re.sub(
            r"\.(?:" + "|".join(RAW_FILE_EXTENSIONS) + r")$", "", segment
        )
        if stem:
            names.add(stem)
            names.update(part for part in re.split(r"[^a-z0-9]+", stem) if part)

    return names


def is_explicit_table_reference(requirement: str, name: str) -> bool:
    """True when the text explicitly calls ``name`` a table.

    For example ``the orders table`` or ``table orders``.
    """

    escaped = re.escape(name)
    pattern = rf"(?<![\w./]){escaped}\s+table\b|\btable\s+{escaped}(?![\w.])"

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

    if not exact_schemas and contains_raw_input_file_reference(requirement):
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
