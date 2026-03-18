"""FastAPI application entry point.

Uses the application factory pattern (create_application()) combined with
an async lifespan context manager for clean startup/shutdown semantics.

Design decisions:
- Lifespan over @app.on_event: lifespan is the modern FastAPI/Starlette approach,
  provides proper async context management, and avoids deprecation warnings.
- Application factory: create_application() returns a configured FastAPI instance,
  making the app importable and testable without side effects on import.
- Request ID middleware: every request/response carries an X-Request-ID header
  that is also bound to structlog's context vars, correlating all log lines
  within a single request without passing loggers through function signatures.
- RAGChatbot on app.state: the chatbot is attached to app.state (not a global)
  so it can be cleanly injected into route handlers and properly replaced
  during testing without module-level side effects.
"""

import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import structlog
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from starlette.responses import Response

from core.config import Settings, get_settings
from core.logging import configure_logging, get_logger
from models.schemas import ChatRequest, ChatResponse, ErrorResponse, HealthResponse
from RAG.rag import RAGChatbot

# ── Lifespan ───────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manages application startup initialisation and graceful shutdown.

    All heavy initialisation (model loading, DB connections) happens here
    rather than at module-import time so that:
    1. The process fails fast with a clear error if configuration is invalid.
    2. Tests can import the module without triggering model loading.
    3. Shutdown cleanup runs deterministically when the server stops.

    Args:
        app: The FastAPI application instance.

    Yields:
        Control back to FastAPI while the application serves requests.
    """
    settings: Settings = get_settings()
    configure_logging(settings.log_level)

    startup_logger = get_logger("app.lifespan")
    startup_logger.info(
        "Application starting up",
        name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        ollama_model=settings.ollama_model,
        groq_model=settings.groq_model,
    )

    # Attach shared state — using app.state avoids module-level globals,
    # keeping the app fully testable via dependency overrides.
    app.state.settings = settings
    app.state.chatbot = RAGChatbot(settings)

    startup_logger.info(
        "Application ready to serve requests",
        redis_url=settings.redis_url,
        max_rewrite_loops=settings.max_rewrite_loops,
    )

    yield  # ← Application serves requests here

    startup_logger.info("Application shutting down gracefully")


# ── Application Factory ────────────────────────────────────────────────────────


def create_application() -> FastAPI:
    """Builds and configures the FastAPI application instance.

    Using a factory function (instead of a bare module-level FastAPI())
    makes the app easily testable: tests can call create_application() to
    get a fresh, isolated instance without shared state.

    Returns:
        A fully configured FastAPI application instance.
    """
    settings: Settings = get_settings()

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Production-grade Agentic RAG Medical Assistant. "
            "Powered by a fine-tuned LLaMA 3.1 8B (Ollama), "
            "Groq-accelerated Gemma2-9b routing, LangGraph CRAG orchestration, "
            "Redis-backed session history, and dual-layer medical safety guardrails."
        ),
        lifespan=lifespan,
        # Hide API docs in production to reduce attack surface.
        docs_url="/docs" if settings.environment != "production" else None,
        redoc_url="/redoc" if settings.environment != "production" else None,
        openapi_url="/openapi.json" if settings.environment != "production" else None,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Tighten to specific origins in production
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "X-Response-Time-Ms"],
    )

    return application


app: FastAPI = create_application()
templates: Jinja2Templates = Jinja2Templates(directory="templates")
_logger = get_logger("app")


# ── Middleware ─────────────────────────────────────────────────────────────────


@app.middleware("http")
async def request_context_middleware(request: Request, call_next) -> Response:
    """Injects a unique request ID into every request/response cycle.

    The request_id is:
    1. Read from the incoming X-Request-ID header (for upstream propagation).
    2. Generated as a new UUID if the header is absent.
    3. Bound to structlog's context vars so ALL log lines within this request
       automatically carry the request_id without manual passing.
    4. Written to the X-Request-ID and X-Response-Time-Ms response headers
       for downstream tracing and SLA monitoring.

    Args:
        request: The incoming HTTP request.
        call_next: The next middleware or route handler.

    Returns:
        The HTTP response with tracing headers attached.
    """
    request_id: str = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    start_time: float = time.monotonic()

    # Bind to structlog context — all logs within this request inherit request_id
    structlog.contextvars.bind_contextvars(request_id=request_id)

    response: Response = await call_next(request)

    elapsed_ms: float = round((time.monotonic() - start_time) * 1000, 2)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Response-Time-Ms"] = str(elapsed_ms)

    _logger.info(
        "HTTP request completed",
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        elapsed_ms=elapsed_ms,
    )

    # Clear context vars after each request to prevent state leakage
    # between requests on the same worker coroutine.
    structlog.contextvars.clear_contextvars()
    return response


# ── Routes ─────────────────────────────────────────────────────────────────────


@app.get(
    "/",
    response_class=HTMLResponse,
    include_in_schema=False,
)
async def serve_frontend(request: Request) -> HTMLResponse:
    """Serves the single-page chat UI (Jinja2 template).

    Args:
        request: The incoming HTTP request (required by Jinja2Templates).

    Returns:
        The rendered index.html page.
    """
    return templates.TemplateResponse("index.html", {"request": request})


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Infrastructure"],
    summary="Liveness health check",
    description=(
        "Kubernetes liveness probe endpoint. "
        "Returns 200 when the application is running."
    ),
)
async def health_check(request: Request) -> HealthResponse:
    """Lightweight liveness probe — no heavy dependency checks.

    For a readiness probe (checking Redis, Ollama connectivity), implement
    a separate /ready endpoint that performs actual dependency health checks.

    Args:
        request: The incoming HTTP request (used to read app.state).

    Returns:
        HealthResponse with status, version, and environment.
    """
    settings: Settings = request.app.state.settings
    return HealthResponse(
        status="healthy",
        version=settings.app_version,
        environment=settings.environment,
    )


@app.post(
    "/chat",
    response_model=ChatResponse,
    responses={
        422: {"model": ErrorResponse, "description": "PII detected or invalid input"},
        500: {"model": ErrorResponse, "description": "Internal pipeline error"},
    },
    tags=["Chat"],
    summary="Submit a medical query to the agentic RAG pipeline",
    description=(
        "Processes a medical question through the full CRAG pipeline: "
        "topic classification → ChromaDB retrieval → document grading → "
        "optional query rewriting → LLaMA 3.1 answer generation. "
        "Off-topic queries are routed to Wikipedia. "
        "All responses pass through dual-layer medical safety guardrails."
    ),
    status_code=status.HTTP_200_OK,
)
async def chat_endpoint(payload: ChatRequest, request: Request) -> ChatResponse:
    """Main chat endpoint — processes a query through the full agentic pipeline.

    Session continuity: if session_id is provided in the request, the pipeline
    loads the existing Redis chat history for that session. If omitted, a new
    UUID is generated, effectively starting a fresh conversation.

    Error handling follows the principle of minimum information disclosure:
    - 422 for client-side errors (PII, invalid input) with a descriptive message.
    - 500 for server-side errors with a generic message (details in logs only).

    Args:
        payload: Validated ChatRequest containing the user query and optional session_id.
        request: The FastAPI Request object for accessing app.state.

    Returns:
        ChatResponse containing the answer, session_id, and request_id.

    Raises:
        HTTPException(422): If the query contains detectable PII.
        HTTPException(500): If an unexpected error occurs in the pipeline.
    """
    # Generate or propagate session and request identifiers
    session_id: str = payload.session_id or str(uuid.uuid4())
    request_id: str = str(uuid.uuid4())

    bound_logger = _logger.bind(session_id=session_id, request_id=request_id)
    bound_logger.info(
        "Chat request received",
        query_length=len(payload.user_query),
    )

    chatbot: RAGChatbot = request.app.state.chatbot

    try:
        answer: str = await chatbot.get_response(
            user_query=payload.user_query,
            session_id=session_id,
        )
    except ValueError as exc:
        # ValueError is raised by the PII guardrail — a client-side issue.
        # 422 is correct: the entity is unprocessable due to content policy.
        bound_logger.warning("Query rejected by input guardrail", reason=str(exc))
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        # All other exceptions are unexpected server-side failures.
        # Log the full traceback internally; return a generic message externally.
        bound_logger.error(
            "Unhandled error in chat pipeline",
            error=str(exc),
            exc_info=True,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred. Please try again later.",
        ) from exc

    bound_logger.info("Chat response generated and delivered successfully")

    return ChatResponse(
        answer=answer,
        session_id=session_id,
        request_id=request_id,
    )
