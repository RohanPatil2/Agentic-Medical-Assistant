"""Pydantic request and response schemas for all API endpoints.

Centralising schemas here (not in app.py or routers) enforces separation of
concerns: the routing layer only references these types, never defines them.
All models use pydantic v2 for strict type coercion and rich validation errors.

Usage:
    from models.schemas import ChatRequest, ChatResponse, HealthResponse
"""

from typing import Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Validated payload for the POST /chat endpoint.

    Attributes:
        user_query: The user's natural language medical question.
            Bounded to prevent prompt-injection via oversized inputs.
        session_id: Optional UUID string to continue an existing conversation.
            If omitted, the endpoint generates a new UUID, starting a fresh
            session backed by Redis.
    """

    user_query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The user's medical question.",
        examples=["What are the early symptoms of type 2 diabetes?"],
    )
    session_id: Optional[str] = Field(
        default=None,
        description=(
            "Session UUID for multi-turn conversation continuity. "
            "Auto-generated if not provided."
        ),
        examples=["550e8400-e29b-41d4-a716-446655440000"],
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "user_query": "What causes high blood pressure?",
                    "session_id": None,
                },
                {
                    "user_query": "Can you explain more about medication options?",
                    "session_id": "550e8400-e29b-41d4-a716-446655440000",
                },
            ]
        }
    }


class ChatResponse(BaseModel):
    """Full chat response with traceability metadata.

    Including session_id and request_id in every response gives clients
    everything they need for multi-turn conversations and distributed tracing
    without a separate state endpoint.

    Attributes:
        answer: The assistant's response to the user's query.
        session_id: The session UUID (echoed back for stateless clients).
        request_id: Unique ID for this specific request, correlates with logs.
    """

    answer: str = Field(..., description="The assistant's medical response.")
    session_id: str = Field(
        ...,
        description="Session UUID. Use this in subsequent requests for conversation continuity.",
    )
    request_id: str = Field(
        ...,
        description="Unique request ID for log correlation and support tracing.",
    )


class HealthResponse(BaseModel):
    """Kubernetes-compatible liveness/readiness probe response.

    Attributes:
        status: Always "healthy" when the service is up. Extend to include
            dependency checks (Redis, Ollama) for a readiness probe.
        version: Application semantic version from settings.
        environment: Deployment environment (development/staging/production).
    """

    status: str = Field(..., description="Service health status.")
    version: str = Field(..., description="Application version.")
    environment: str = Field(default="unknown", description="Deployment environment.")


class ErrorResponse(BaseModel):
    """Structured error payload for HTTP 4xx/5xx responses.

    Using a typed schema (instead of bare strings) allows API clients to
    programmatically inspect error codes without string parsing.

    Attributes:
        detail: Human-readable error description.
        error_code: Machine-readable error identifier for client handling.
        request_id: Optional request ID for log correlation.
    """

    detail: str = Field(..., description="Human-readable error description.")
    error_code: str = Field(..., description="Machine-readable error code.")
    request_id: Optional[str] = Field(
        default=None,
        description="Request ID for log correlation.",
    )
