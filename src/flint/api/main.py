from __future__ import annotations

import uuid

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from flint.api.catalog_routes import router as catalog_router
from flint.api.routes import router
from flint.schemas import ErrorResponse


def create_app() -> FastAPI:
    """Create and configure the Flint FastAPI application."""
    app = FastAPI(
        title="Flint — Sparking Production Pipelines from Intent",
        version="0.1.0",
        description=(
            "Natural-language to governed PySpark data pipelines via LangChain & LangGraph."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", f"req_{uuid.uuid4().hex[:8]}")
        envelope = ErrorResponse(
            error_code="INTERNAL_ERROR",
            message="An unexpected internal error occurred.",
            request_id=request_id,
        )
        return JSONResponse(status_code=500, content=envelope.model_dump())

    app.include_router(router)
    app.include_router(catalog_router)
    return app


app = create_app()
