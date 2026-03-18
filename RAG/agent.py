"""LangGraph state and structured-output schemas for the agentic RAG pipeline.

Defines the data contracts that flow through the state machine:
- AgentState: the mutable graph state passed between every node.
- GradeQuestion: structured output for the topic-classification node.
- GradeDocuments: structured output for the document-relevance grader node.

Keeping schemas in a dedicated module (not inside rag.py) enforces a clear
boundary: the graph wiring and business logic live in rag.py, while the data
shapes are independently testable and importable from here.
"""

from typing import List, Literal

from pydantic import BaseModel, Field
from typing_extensions import TypedDict


class AgentState(TypedDict):
    """Mutable state object threaded through every LangGraph node.

    Each field is written by exactly one node and read by downstream nodes.
    Fields are typed precisely to catch integration mismatches at import time
    rather than at runtime.

    Attributes:
        question: The current (possibly rewritten) user question.
        grades: Relevance scores for each retrieved document, populated by
            the document_grader node.
        llm_output: The final response string, set by either generate_answer
            or web_search and read by get_response.
        documents: Raw page_content strings of retrieved ChromaDB chunks,
            populated by retrieve_docs.
        on_topic: Classification result from the topic_decision node.
            Typed as Literal["Yes", "No"] — NOT bool — because the Groq
            structured output produces these exact string tokens.
        session_id: Per-request UUID injected at graph invocation time and
            read by generate_answer to isolate Redis chat history per user.
        rewrite_count: Monotonically increasing counter incremented by
            rewrite_query. Checked in the gen_router conditional edge as
            the primary guard against infinite retrieval loops.
    """

    question: str
    grades: List[Literal["Yes", "No"]]
    llm_output: str
    documents: List[str]
    on_topic: Literal["Yes", "No"]  # Fixed from bool — stores literal LLM token
    session_id: str  # Per-request UUID for Redis chat history isolation
    rewrite_count: int  # Loop iteration counter for the infinite-loop guardrail


class GradeQuestion(BaseModel):
    """Structured output schema for the topic-classification LangGraph node.

    Using Literal["Yes", "No"] instead of bool because Groq/Gemma2 produces
    these exact string tokens, eliminating a conversion step and making the
    routing logic (which compares .lower() == "yes") trivially readable.
    """

    score: Literal["Yes", "No"] = Field(
        description=(
            "Is the question about medical topics such as symptoms, diseases, "
            "diagnosis, medications, or anatomy? "
            "'Yes' → medical (on-topic), 'No' → non-medical (off-topic)."
        )
    )


class GradeDocuments(BaseModel):
    """Structured output schema for the document-relevance grader node.

    A document is graded relevant if it contains keywords or semantic meaning
    that would help answer the user's question. Binary grading keeps the
    routing decision simple and the LLM prompt short.
    """

    score: Literal["Yes", "No"] = Field(
        description=(
            "Is the retrieved document relevant to the question? "
            "'Yes' → relevant, 'No' → irrelevant."
        )
    )
