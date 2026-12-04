# Flint — M1 Day-1 Q&A (Lakshmi & Venkatesh)

## 1. PipelineSpec: What fields should we include in our final schema?
**Answer:** Lock the following strict Pydantic v2 models in `src/flint/schemas.py` (`ConfigDict(extra="forbid")` + regex validation on `job_name`, `thread_id`, and column names):

- **Core fields:**
  - `job_name: str` — alphanumeric/snake_case identifier (`^[a-zA-Z0-9][a-zA-Z0-9_-]{0,99}\Z`)
  - `description: str` (`5–500` chars)
  - `language: Literal["pyspark", "sql"] = "pyspark"` *(M1 API requests restrict `target_language` to `"pyspark"`; `"sql"` opens in M2)*
  - `platform: Literal["local", "spark-standalone", "databricks", "emr", "dataproc", "k8s", "yarn"] = "local"`
  - `source: DataEndpoint` & `target: DataEndpoint` — each with `format` (`csv | parquet | delta | iceberg | json | jdbc | table`), `location` (`1–256` chars, no newlines/control chars), and `options: dict[str, str] = {}`
  - `write_mode: Literal["overwrite", "append", "merge"] = "overwrite"`
  - `partition_by: list[str] = []`
  - `transformations: list[TransformationStep] = []` — each with `operation` (`deduplicate | filter | select | rename | cast | join | aggregate | mask_pii | scd2 | custom`), `columns: list[str] = []`, `expression: str | None = None`, `notes: str | None = None`
- **M2/M3 forward-compatible hooks (safe empty defaults in M1):**
  - `pii_columns: list[str] = []`
  - `dq_enabled: bool = False`
  - `assumptions: list[str] = []`

**Why:** Keeps a strict, testable contract between NL intent and PySpark codegen, prevents code injection via identifiers, and avoids schema rewrites in M2/M3.

---

## 2. LLM providers: Which primary and fallback models should we use? Can we use OpenAI as primary and Gemini as fallback?
**Answer:** **Yes.**
- **Primary:** `openai:gpt-4o-mini`
- **Fallback:** `google_genai:gemini-3.5-flash-lite`
- Loaded via LangChain's `init_chat_model()` + `with_fallbacks([backup])`.

**Why:** `gpt-4o-mini` is fast, cost-effective, and supports nested Pydantic `with_structured_output(PipelineSpec)`; `gemini-3.5-flash-lite` has been successfully tested for standard responses, structured PipelineSpec generation, and automatic failover.
---

## 3. API contract: Can we finalize the request and response schemas today?
**Answer:** **Yes — let's lock `src/flint/schemas.py` today:**
- **Request (`GeneratePipelineRequest`):** `requirement` (`10–2000` chars), `thread_id: str | None = None`, `target_language: Literal["pyspark"] = "pyspark"`, `platform` (default `"local"`), `dry_run: bool = False`.
- **Response (`GeneratePipelineResponse`):** `request_id`, `thread_id`, `status` (`"success" | "validation_failed" | "dry_run"`), `spec: PipelineSpec`, `code: str | None`, `validation: ValidationReport | None` (`passed`, `syntax_valid`, `errors`, `warnings`), `repair_attempts: int = 0`, `token_usage: TokenUsage` (`prompt_tokens`, `completion_tokens`, `total_tokens`), `model_used: str`, `latency_ms: int`.
- **Errors:** `422` (invalid input / schema failure), `502` (`LLM_PROVIDER_ERROR` for upstream LLM outages/timeouts), `500` (`INTERNAL_ERROR` generic envelope).
- **Endpoints:** Core M1 = `GET /api/v1/health`, `POST /api/v1/pipelines/generate` | M1 Stretch = `POST /api/v1/pipelines/generate/stream`, `GET /api/v1/pipelines/{thread_id}/history`.

**Why:** Locking the contract today lets both of us build AI/LangGraph and FastAPI in parallel against mocks without blocking each other.

---

## 4. Configuration: What environment variables should I use in `llm.py` to align with your `config.py`?
**Answer:** `src/flint/config.py` loads `.env` centrally via `pydantic-settings` (`Settings(BaseSettings)` with `env_prefix="FLINT_"`). In `src/flint/llm.py`, import `settings` from `flint.config` instead of calling raw `os.getenv()`.

### `config.py` ↔ `llm.py` Environment Variable Mapping

| `.env` Variable | `config.py` Attribute (`settings.*`) | Type & Default | Used By (`llm.py` / SDK / Graph) |
|---|---|---|---|
| `FLINT_LLM_MODEL` | `settings.llm_model` | `str = "openai:gpt-4o-mini"` | `llm.py` → `init_chat_model(settings.llm_model, ...)` |
| `FLINT_FALLBACK_MODEL` | `settings.fallback_model` | `str \| None = "google_genai:gemini-3.5-flash-lite"` | `llm.py` → `with_fallbacks([backup])` when set |
| `FLINT_LLM_TEMPERATURE` | `settings.llm_temperature` | `float = 0.0` | `llm.py` → default `temperature` passed to `init_chat_model()` |
| `FLINT_LLM_TIMEOUT_SECONDS` | `settings.llm_timeout_seconds` | `int = 60` | `llm.py` / `routes.py` → per-call / request timeout guard |
| `FLINT_MAX_REPAIR_ATTEMPTS` | `settings.max_repair_attempts` | `int = 2` | `graph.py` → caps `validate_code ↺ repair_code` loop |
| `FLINT_RECURSION_LIMIT` | `settings.recursion_limit` | `int = 12` | `routes.py` → LangGraph `config["recursion_limit"]` |
| `OPENAI_API_KEY` | *(auto-read by SDK)* | `str` (required for OpenAI) | `langchain-openai` automatically reads from env |
| `GOOGLE_API_KEY` | *(auto-read by SDK)* | `str` (required for Gemini) | `langchain-google-genai` automatically reads from env |
| `ANTHROPIC_API_KEY` | *(auto-read by SDK)* | `str \| None` (optional in M1) | `langchain-anthropic` automatically reads from env |
| `LANGSMITH_TRACING` | *(auto-read by SDK)* | `bool = true` | LangChain / LangGraph auto-tracing switch |
| `LANGSMITH_API_KEY` | *(auto-read by SDK)* | `str` (individual dev key) | Authenticates traces to LangSmith |
| `LANGSMITH_PROJECT` | *(auto-read by SDK)* | `str = "flint-m1"` | Groups all M1 traces under one LangSmith project |

**Why:** One validated `Settings` object auto-loads `.env`, guarantees `llm.py` and `config.py` use the exact same field names/types, avoids scattered `os.getenv()` calls, and makes test overrides clean.

---

## 5. API keys: Should we use individual API keys or shared project API keys?
**Answer:** **Use individual API keys** in each developer's local `.env` (gitignored) for M1. Commit only `.env.example` with placeholders.

**Why:** Avoids sharing credentials over chat/email, keeps quotas and revocation separate, and CI runs offline mocked tests (`uv run pytest -m "not integration"`) so no live keys are needed in CI for M1.

---

## 6. LangSmith: Should we create a shared LangSmith project for Flint?
**Answer:** **Yes — let's use a shared LangSmith project (`LANGSMITH_PROJECT=flint-m1`) for M1** (each of us using our own personal `LANGSMITH_API_KEY` inside a shared workspace; if free-tier seats limit adding a second member, we can both name our project `flint-m1` and share run links during integration). *(We can evaluate self-hosted Langfuse later in M5 if needed.)*

**Why:** LangSmith works with **zero code changes** on LangGraph, gives native visual state diffs and retry/token tracking during Day-5 E2E testing, and keeps us 100% aligned with the locked M1 plan.
