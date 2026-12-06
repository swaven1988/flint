# Flint — Sparking Production Pipelines from Intent

> **Flint** turns natural-language data engineering requirements into governed, production-ready data pipelines (**PySpark, SQL, Airflow DAGs, DQ rules, and K8s manifests**) using **LangChain** and **LangGraph**.

---

## Project Documents

| Document | Purpose |
|---|---|
| [docs/Flint_Initial_Project_Plan.docx](docs/Flint_Initial_Project_Plan.docx) | Revised M1–M5 project plan, LangGraph topology, locked `Python 3.12.x` stack, Sprint 1 cadence, and Lakshmi/Venkatesh responsibility split |
| [docs/Flint_Sprint_Plan.xlsx](docs/Flint_Sprint_Plan.xlsx) | Interactive Excel Sprint Plan workbook (Dashboard KPIs, Sprint 1 day-by-day tracker, M2–M5 roadmap, Risks) |
| [docs/m1_day1_qa.md](docs/m1_day1_qa.md) | Finalized M1 Day-1 Q&A (`PipelineSpec`, LLM providers, API contract, `config.py` ↔ `llm.py` env vars, LangSmith) |
| [docs/Data_Platform_Copilot_Initial_Plan.docx](docs/Data_Platform_Copilot_Initial_Plan.docx) | Original initial proposal (kept for reference) |
| [Google Slides Pitch & Architecture Deck](https://docs.google.com/presentation/d/16u8jihLNuIB2d12dZgNNCoUJ0YsKlCTYEe3h4x0KOM0/edit) | 10-slide executive pitch & LangChain/LangGraph architecture deck |

---

## Milestone 1 Flow (Shipped — `v0.1.0-m1`)

```text
Requirement (NL) + optional thread_id
  → FastAPI (/api/v1/pipelines/generate & stretch /generate/stream)
  → LangGraph StateGraph (MemorySaver checkpointer):
       parse_spec → generate_code → validate_code ↺ repair_code (max 2 retries)
  → JSON / SSE Response { thread_id, spec, code, validation, repair_attempts, token_usage }
```

## Locked M1 Baseline

- **Python:** `3.12.x` (`>=3.12,<3.13`) managed via `uv` + `uv.lock`
- **Backend & Config:** FastAPI `0.115.x`, Uvicorn `0.32.x` (`--workers 1` in M1), Pydantic `2.10.x`, `pydantic-settings 2.7+`
- **AI / Graph:** LangChain `0.3.x`, LangGraph `0.3.x`
- **Initial LLM Providers:** `langchain-openai 0.3.x`, `langchain-anthropic 0.3.x`, `langchain-google-genai 2.x` (extensible via `init_chat_model()`)
- **Quality & CI:** `pytest 8.3+`, `pytest-asyncio 0.24+`, `httpx 0.28+`, `ruff 0.8+`

---

## Directory Structure (`v0.1.0-m1`)

```text
flint/
├── README.md
├── .gitignore                      # Ignores .venv, .env, caches & build artifacts
├── .python-version                 # Pins Python 3.12 for uv
├── pyproject.toml                  # Locked dependencies & ruff/pytest config
├── uv.lock                         # Reproducible dependency lockfile
├── .env.example                    # FLINT_* provider keys & LangSmith tracing vars
├── .github/workflows/ci.yml        # Automated ruff + offline pytest CI checks
├── docs/                           # Project plan, sprint plan workbook & reference docs
├── src/
│   └── flint/
│       ├── __init__.py
│       ├── config.py               # Centralized env settings & limits (pydantic-settings)
│       ├── schemas.py              # Shared PipelineSpec & API request/response contracts
│       ├── prompts.py              # Spec parsing, PySpark codegen & repair templates
│       ├── llm.py                  # LangChain model factory, fallback & token callback
│       ├── validators.py           # Python AST & AST-walk PySpark static safety checks
│       ├── graph.py                # LangGraph StateGraph (parse → generate → validate ↺ repair)
│       └── api/
│           ├── __init__.py
│           ├── main.py             # FastAPI app, CORS & global error handlers
│           └── routes.py           # Core: /health, /generate | Stretch: /generate/stream, /history
└── tests/
    ├── conftest.py                 # Shared pytest fixtures & offline tracing guard
    ├── test_config.py              # Offline config.py & FLINT_* settings tests
    ├── test_schemas.py             # Offline PipelineSpec & request/thread_id validation tests
    ├── test_llm.py                 # Offline model factory & callback tests + live key smoke
    ├── test_prompts.py             # Prompt integration tests
    ├── test_validators.py          # Offline AST syntax & safety validator unit tests
    ├── test_graph.py               # Offline graph routing, dry_run & repair-cap tests
    ├── test_api.py                 # Offline FastAPI contract & error-handling tests
    └── test_golden_prompts.py      # 6 live E2E golden NL prompts + 3-turn refinement test
```

---

## Local Setup (`uv` + Project `.venv`)

All dependencies are installed strictly inside a project-local `.venv/` (never globally). `uv` automatically reads `.python-version` (`3.12`) and `uv.lock` so both environments match identically.

### 1. Install `uv` (One-Time)

**macOS (MacBook — Terminal / zsh):**
```bash
brew install uv
# or via official installer:
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
# or via winget:
winget install --id=astral-sh.uv -e
```

Verify installation:
```bash
uv --version
```

### 2. Clone & Sync `.venv`

**macOS (MacBook):**
```bash
git clone <repo-url>
cd flint
uv sync
```

**Windows (PowerShell or Git Bash):**
```bash
git clone <repo-url>
cd flint
uv sync
```
*(If Python `3.12` is not installed yet, `uv sync` downloads it automatically and creates `.venv/` inside the project.)*

### 3. Activate `.venv` (Optional)

You can run any tool directly with `uv run ...` without activating `.venv`, or activate it manually:

- **macOS (zsh / bash):**
  ```bash
  source .venv/bin/activate
  ```
- **Windows (Git Bash):**
  ```bash
  source .venv/Scripts/activate
  ```
- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```

Verify the active interpreter points to `.venv`:
```bash
uv run python -c "import sys; print(sys.executable, sys.version.split()[0])"
```

### 4. Common Development Commands

```bash
# Lint & format check
uv run ruff check .

# Run offline unit & API tests (CI mode — no live LLM keys required)
uv run pytest -m "not integration"

# Run live golden prompt tests (requires API keys in .env)
uv run pytest -m integration

# Start FastAPI dev server (single worker required for M1 MemorySaver)
# Swagger UI: http://127.0.0.1:8000/docs
uv run uvicorn flint.api.main:app --reload --workers 1
```
