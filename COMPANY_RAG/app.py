"""Production API wrapper for the Finance RAG engine.

This service is intentionally stateless after startup: each API replica loads
the same PDF corpus/indexes from disk or mounted storage and can be placed
behind a load balancer. Heavy ingestion should move to workers as the product
scales; this API focuses on serving audited finance answers.
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from threading import Lock
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from finance_rag_system import Chunk, Config, FinanceRAGEngine


logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(message)s",
)
_log = logging.getLogger("finance_rag_api")


class _RequestIdAdapter(logging.LoggerAdapter):
    def process(self, msg: str, kwargs: Dict[str, Any]) -> tuple[str, Dict[str, Any]]:
        request_id = self.extra.get("request_id", "-")
        return f"request_id={request_id} {msg}", kwargs


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000)
    company: Optional[str] = Field(default=None, max_length=80)
    year: Optional[int] = Field(default=None, ge=1990, le=2099)
    top_k: int = Field(default=5, ge=1, le=20)
    include_context: bool = False


class CompareRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000)
    companies: Optional[List[str]] = Field(default=None, max_length=10)
    year: Optional[int] = Field(default=None, ge=1990, le=2099)


class Source(BaseModel):
    chunk_id: str
    company: str
    year: int
    doc_type: str
    page: int
    section: str
    chunk_type: str
    preview: Optional[str] = None


class QueryResponse(BaseModel):
    answer: str
    route: Dict[str, Any]
    sources: List[Source]
    latency_ms: int


class CompareResponse(BaseModel):
    results: Dict[str, str]
    latency_ms: int


class HealthResponse(BaseModel):
    status: str
    initialized: bool
    version: str


_engine: Optional[FinanceRAGEngine] = None
_engine_lock = Lock()


def _load_engine() -> FinanceRAGEngine:
    """Lazy-load the engine once per API process."""
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                pdfs_dir = os.getenv("PDFS_DIR", "pdfs")
                _engine = FinanceRAGEngine(pdfs_dir=pdfs_dir, config=Config.from_env())
    return _engine


def _source_from_chunk(chunk: Chunk, include_context: bool) -> Source:
    preview = None
    if include_context:
        text = chunk.full_text.replace("\n", " ").strip()
        preview = text[:1000]
    return Source(
        chunk_id=chunk.stable_id,
        company=chunk.company,
        year=chunk.year,
        doc_type=chunk.doc_type,
        page=chunk.page,
        section=chunk.section,
        chunk_type=chunk.chunk_type,
        preview=preview,
    )


app = FastAPI(
    title="Finance RAG Intelligence API",
    version=os.getenv("APP_VERSION", "0.1.0"),
    description="Auditable financial RAG API over SEC filings and annual reports.",
)

allowed_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "").split(",")
    if origin.strip()
]
if allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )


@app.middleware("http")
async def request_logging(request: Request, call_next: Any) -> Any:
    request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
    logger = _RequestIdAdapter(_log, {"request_id": request_id})
    start = time.perf_counter()
    try:
        response = await call_next(request)
        response.headers["x-request-id"] = request_id
        return response
    finally:
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        logger.info("%s %s completed in %sms", request.method, request.url.path, elapsed_ms)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        initialized=_engine is not None,
        version=app.version,
    )


@app.get("/ready")
async def ready() -> Dict[str, Any]:
    """Initialize the engine and return serving stats."""
    engine = await run_in_threadpool(_load_engine)
    return {"status": "ready", "stats": engine.stats()}


@app.get("/stats")
async def stats() -> Dict[str, Any]:
    engine = await run_in_threadpool(_load_engine)
    return engine.stats()


@app.post("/v1/query", response_model=QueryResponse)
async def query(payload: QueryRequest) -> QueryResponse:
    start = time.perf_counter()
    engine = await run_in_threadpool(_load_engine)
    try:
        chunks = await run_in_threadpool(
            engine.retrieve,
            payload.query,
            payload.company,
            payload.year,
            payload.top_k,
        )
        answer = await run_in_threadpool(engine.generate, payload.query, chunks)
        route = engine.explain_routing(payload.query)
    except Exception as exc:
        _log.exception("query failed", extra={"request_id": "-"})
        raise HTTPException(status_code=500, detail="Query failed.") from exc

    return QueryResponse(
        answer=answer,
        route=route,
        sources=[_source_from_chunk(c, payload.include_context) for c in chunks],
        latency_ms=int((time.perf_counter() - start) * 1000),
    )


@app.post("/v1/compare", response_model=CompareResponse)
async def compare(payload: CompareRequest) -> CompareResponse:
    start = time.perf_counter()
    engine = await run_in_threadpool(_load_engine)
    try:
        results = await run_in_threadpool(
            engine.compare,
            payload.query,
            payload.companies,
            payload.year,
        )
    except Exception as exc:
        _log.exception("compare failed", extra={"request_id": "-"})
        raise HTTPException(status_code=500, detail="Compare failed.") from exc
    return CompareResponse(
        results=results,
        latency_ms=int((time.perf_counter() - start) * 1000),
    )


@app.post("/v1/retrieve", response_model=List[Source])
async def retrieve(payload: QueryRequest) -> List[Source]:
    engine = await run_in_threadpool(_load_engine)
    try:
        chunks = await run_in_threadpool(
            engine.retrieve,
            payload.query,
            payload.company,
            payload.year,
            payload.top_k,
        )
    except Exception as exc:
        _log.exception("retrieve failed", extra={"request_id": "-"})
        raise HTTPException(status_code=500, detail="Retrieve failed.") from exc
    return [_source_from_chunk(c, include_context=True) for c in chunks]


@app.get("/v1/companies")
async def companies() -> Dict[str, Any]:
    engine = await run_in_threadpool(_load_engine)
    return {"companies": engine.COMPANIES, "years": engine.YEARS}
