"""Core RAG chatbot with production-grade agentic LangGraph workflow.

Architecture overview:
    RAGChatbot orchestrates three subsystems:
    1. Generation LLM (OllamaLLM): fine-tuned LLaMA 3.1 8B served locally via
       Ollama. Used only for final answer generation where domain knowledge from
       fine-tuning on medical QA datasets provides the highest quality output.
    2. Routing LLM (ChatGroq/Gemma2-9b): hosted on Groq's LPU hardware for
       sub-200ms inference. Used for topic classification, document grading, and
       query rewriting — decisions that require speed over deep domain knowledge.
    3. LangGraph state machine: a directed graph that implements the full
       Corrective-RAG pattern with topic routing, relevance grading, query
       rewriting with loop guards, and Wikipedia fallback for off-topic queries.

Session management:
    Every request carries a UUID session_id. Chat history is persisted in Redis
    (via RedisChatMessageHistory) with configurable TTL, enabling:
    - Multi-turn conversations that survive server restarts.
    - Horizontal scaling: any server instance can serve any session.
    - Automatic cleanup of stale sessions via Redis TTL.

Async architecture:
    All LangGraph nodes are async def and call chain.ainvoke() exclusively.
    The graph is invoked via self._graph.ainvoke(), ensuring the FastAPI event
    loop is never blocked. Long-running synchronous operations (WikipediaQueryRun)
    are offloaded to a thread pool via asyncio.to_thread().
"""

import asyncio
import logging
from typing import Any

import structlog
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.chat_message_histories import RedisChatMessageHistory
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_groq import ChatGroq
from langchain_huggingface import ChatHuggingFace, HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_ollama import OllamaLLM
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from core.config import Settings
from RAG.agent import AgentState, GradeDocuments, GradeQuestion
from RAG.guardrails import MedicalGuardrails

_logger = structlog.get_logger(__name__)

# ── Versioned Prompt Templates ────────────────────────────────────────────────
# Prompts are defined at module level (not inside methods) for three reasons:
# 1. They are constructed once and reused across all requests (zero overhead).
# 2. Version-controlled as plain strings — easy to diff, review, and A/B test.
# 3. Separating prompt text from business logic makes both independently readable.

_CONTEXTUALIZE_SYSTEM_PROMPT: str = (
    "Given the conversation history and the latest user question, "
    "reformulate the question into a fully self-contained standalone question "
    "that can be understood without any prior context. "
    "Do NOT answer the question — only reformulate it if necessary, "
    "otherwise return it unchanged."
)

_QA_SYSTEM_PROMPT: str = (
    "You are a knowledgeable and empathetic medical information assistant. "
    "Use ONLY the retrieved context below to answer the patient's question. "
    "Write in a clear, conversational, paragraph-based style. "
    "If the answer is not in the context, say you don't know and recommend "
    "consulting a qualified healthcare professional. "
    "NEVER provide a definitive diagnosis. "
    "NEVER recommend specific prescription medications or dosages.\n\n"
    "{context}"
)

_TOPIC_CLASSIFIER_SYSTEM_PROMPT: str = (
    "You are a strict binary topic classifier for a medical Q&A assistant. "
    "Classify whether the user question is about medical topics ONLY.\n\n"
    "Medical topics include: human anatomy, symptoms, diseases, diagnoses, "
    "medications, medical procedures, mental health, and health-related nutrition.\n\n"
    "Non-medical topics include: technology, software, sports, finance, "
    "geography, history, entertainment, and general knowledge.\n\n"
    "Examples:\n"
    '- "What causes high blood pressure?" → Yes\n'
    '- "What is the capital of France?" → No\n'
    '- "What is tonsillitis?" → Yes\n'
    '- "Who founded Amazon?" → No\n\n'
    "Respond ONLY with the structured output. No explanations."
)

_DOCUMENT_GRADER_SYSTEM_PROMPT: str = (
    "You are a retrieval relevance grader for a medical RAG system. "
    "Assess whether the retrieved document chunk is useful for answering "
    "the user's question. "
    "A document is relevant if it contains keywords or semantic meaning "
    "related to the question. "
    "Respond ONLY with the structured output. No explanations."
)

_QUERY_REWRITER_SYSTEM_PROMPT: str = (
    "You are an expert at query reformulation for medical document retrieval. "
    "Rewrite the given question to be more specific, medically precise, and "
    "optimised for dense vector retrieval against a medical knowledge base. "
    "Preserve the original intent. "
    "Output ONLY the rewritten question — no preamble, no explanation."
)


# ── Retry Utility ─────────────────────────────────────────────────────────────


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=8),
    before_sleep=before_sleep_log(logging.getLogger(__name__), logging.WARNING),
    reraise=True,
)
async def _retry_ainvoke(chain: Any, input_dict: dict[str, Any]) -> Any:
    """Invokes a LangChain Runnable with exponential-backoff retry.

    Extracted from node methods so retry logic is testable and tunable
    independently of business logic. Handles transient Groq rate limits
    (429) and temporary Ollama connectivity issues without crashing.

    Args:
        chain: Any LangChain Runnable that supports ainvoke().
        input_dict: The input dictionary for the runnable.

    Returns:
        The runnable's output on success.

    Raises:
        Exception: Re-raises the last exception after 3 failed attempts.
    """
    return await chain.ainvoke(input_dict)


# ── RAGChatbot ────────────────────────────────────────────────────────────────


class RAGChatbot:
    """Production-grade agentic RAG chatbot for medical Q&A.

    Implements the Corrective-RAG (CRAG) pattern via a LangGraph state machine:
    - On-topic queries flow through ChromaDB retrieval → relevance grading →
      optional query rewriting (capped at max_rewrite_loops) → LLM generation.
    - Off-topic queries are routed to Wikipedia and prefixed with a disclaimer.
    - All LLM interactions are async, all sessions are Redis-backed, and all
      responses pass through MedicalGuardrails before reaching the user.

    This class is designed to be instantiated once at application startup and
    shared safely across all concurrent async requests.

    Args:
        settings: Validated application settings from core.config.Settings.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._logger = structlog.get_logger(__name__).bind(component="RAGChatbot")

        self._logger.info(
            "Initializing RAGChatbot",
            ollama_model=settings.ollama_model,
            groq_model=settings.groq_model,
            chroma_dir=settings.chroma_persist_dir,
        )

        self._initialize_llms()
        self._initialize_retriever()
        self._initialize_rag_chain()
        self._initialize_guardrails()
        self._build_graph()

        self._logger.info("RAGChatbot initialized successfully")

    # ── Initialization ────────────────────────────────────────────────────────

    def _initialize_llms(self) -> None:
        """Initializes the generation LLM (Ollama) and routing LLM (Groq).

        Two separate LLMs are used deliberately:
        - OllamaLLM runs locally, keeps patient data on-premises, and leverages
          domain fine-tuning for high-quality medical answer generation.
        - ChatGroq runs on Groq's LPU infrastructure, delivering ~10x lower
          latency for the lightweight routing/grading/rewriting decisions where
          speed matters more than domain knowledge.

        temperature=0 for Groq ensures deterministic routing decisions — a
        stochastic router would make the system non-reproducible under load.
        """
        self._logger.info("Loading LLMs")

        # Generation backend can be switched to Hugging Face hosted inference
        # for "API-style" model serving. This must use a Transformers-formatted
        # model (not GGUF-only), because HF hosted inference does not execute
        # GGUF via llama.cpp.
        if self._settings.generation_backend == "ollama":
            self._llm = OllamaLLM(
                model=self._settings.ollama_model,
                base_url=self._settings.ollama_base_url,
            )
            self._logger.info("Using local Ollama for generation")
        elif self._settings.generation_backend == "huggingface":
            hf_endpoint = HuggingFaceEndpoint(
                repo_id=self._settings.hf_generation_repo_id,
                huggingfacehub_api_token=self._settings.hf_hub_api_token,
                max_new_tokens=self._settings.hf_max_new_tokens,
                temperature=self._settings.hf_temperature,
                # Most instruct models work under text-generation task.
                task="text-generation",
            )
            self._llm = ChatHuggingFace(llm=hf_endpoint)
            self._logger.info("Using hosted Hugging Face for generation")
        else:
            raise ValueError(
                f"Unsupported generation_backend: {self._settings.generation_backend}"
            )

        # api_key is sourced from validated Settings — never hardcoded.
        self._groq_llm = ChatGroq(
            model=self._settings.groq_model,
            groq_api_key=self._settings.groq_api_key,
            temperature=0,  # Deterministic routing/grading decisions
        )

        # Wikipedia is used as a lightweight general-knowledge fallback.
        # Wrapped in asyncio.to_thread in _node_web_search because the
        # WikipediaQueryRun.invoke() call is synchronous.
        self._wiki_tool = WikipediaQueryRun(
            api_wrapper=WikipediaAPIWrapper(
                top_k_results=self._settings.wiki_top_k,
                doc_content_chars_max=self._settings.wiki_max_chars,
            )
        )

    def _initialize_retriever(self) -> None:
        """Sets up HuggingFace embeddings and the ChromaDB similarity retriever.

        all-MiniLM-L6-v2 was chosen for its strong balance of semantic quality
        and inference speed at 384 dimensions, making it practical for CPU-only
        local inference without requiring a GPU.

        normalize_embeddings=True ensures cosine similarity comparisons are
        numerically stable regardless of input text length.
        """
        self._logger.info(
            "Loading embeddings model and ChromaDB retriever",
            model=self._settings.embedding_model,
        )

        self._embeddings = HuggingFaceEmbeddings(
            model_name=self._settings.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        # search_kwargs dict is the correct API for as_retriever(); the original
        # code passed k=5 directly which is not a valid keyword argument.
        self._retriever = Chroma(
            persist_directory=self._settings.chroma_persist_dir,
            embedding_function=self._embeddings,
        ).as_retriever(
            search_type="similarity",
            search_kwargs={"k": self._settings.retriever_top_k},
        )

    def _get_session_history(self, session_id: str) -> BaseChatMessageHistory:
        """Returns Redis-backed chat history for the given session UUID.

        Redis replaces the original in-memory dict for three reasons:
        1. History survives server restarts and deployments.
        2. Horizontal scaling: any pod can serve any session without sticky routing.
        3. TTL-based expiration prevents unbounded memory growth automatically.

        Args:
            session_id: UUID string identifying the user's conversation session.

        Returns:
            A RedisChatMessageHistory instance bound to this session.
        """
        return RedisChatMessageHistory(
            session_id=session_id,
            url=self._settings.redis_url,
            ttl=self._settings.session_ttl_seconds,
        )

    def _initialize_rag_chain(self) -> None:
        """Builds the full RunnableWithMessageHistory RAG pipeline.

        Pipeline stages:
        1. contextualize_prompt → history_aware_retriever: rewrites the latest
           user message into a standalone question before retrieval, so the
           retriever sees a complete query even in multi-turn conversations.
        2. qa_prompt + create_stuff_documents_chain: stuffs the retrieved chunks
           into the QA prompt alongside chat history.
        3. create_retrieval_chain: chains the retriever and QA chain together.
        4. RunnableWithMessageHistory: wraps the chain to transparently load and
           save chat history from Redis per session_id.
        """
        self._logger.info("Building RAG pipeline chain")

        contextualize_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", _CONTEXTUALIZE_SYSTEM_PROMPT),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )

        self._history_aware_retriever = create_history_aware_retriever(
            self._llm, self._retriever, contextualize_prompt
        )

        qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", _QA_SYSTEM_PROMPT),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )

        qa_chain = create_stuff_documents_chain(self._llm, qa_prompt)
        rag_chain = create_retrieval_chain(self._history_aware_retriever, qa_chain)

        self._rag_chain = RunnableWithMessageHistory(
            rag_chain,
            self._get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer",
        )

    def _initialize_guardrails(self) -> None:
        """Initializes the MedicalGuardrails safety layer.

        The Groq LLM instance is shared (not duplicated) to avoid creating
        a second API client, which would consume separate rate-limit quota.
        """
        self._guardrails = MedicalGuardrails(groq_llm=self._groq_llm)

    # ── LangGraph Nodes ───────────────────────────────────────────────────────

    async def _node_classify_topic(self, state: AgentState) -> AgentState:
        """[Node: topic_decision] Classifies query as medical or non-medical.

        Uses Groq/Gemma2 with structured output (GradeQuestion) to guarantee
        a deterministic Yes/No decision. This prevents expensive Ollama capacity
        from being wasted on off-topic queries, routing them to Wikipedia instead.

        Args:
            state: Current agent state.

        Returns:
            Updated state with on_topic set to "Yes" or "No".
        """
        question = state["question"]
        self._logger.debug("Classifying topic", question=question[:100])

        structured_llm = self._groq_llm.with_structured_output(GradeQuestion)
        classifier_chain = (
            ChatPromptTemplate.from_messages(
                [
                    ("system", _TOPIC_CLASSIFIER_SYSTEM_PROMPT),
                    ("human", "User question: {question}"),
                ]
            )
            | structured_llm
        )

        result: GradeQuestion = await _retry_ainvoke(
            classifier_chain, {"question": question}
        )
        state["on_topic"] = result.score

        self._logger.info(
            "Topic classified",
            on_topic=result.score,
            session_id=state.get("session_id"),
        )
        return state

    async def _node_retrieve_docs(self, state: AgentState) -> AgentState:
        """[Node: retrieve_docs] Retrieves top-k relevant document chunks.

        Passes chat_history as an empty list (not the empty string "" used in
        the original code). history_aware_retriever expects List[BaseMessage];
        passing "" caused a silent type error that broke the context-aware
        query rewriting path.

        Args:
            state: Current agent state.

        Returns:
            Updated state with documents populated from ChromaDB.
        """
        question = state["question"]
        self._logger.debug(
            "Retrieving documents",
            question=question[:100],
            session_id=state.get("session_id"),
        )

        # Empty list (not "") — history_aware_retriever expects List[BaseMessage]
        documents = await self._history_aware_retriever.ainvoke(
            {"input": question, "chat_history": []}
        )
        state["documents"] = [doc.page_content for doc in documents]

        self._logger.info(
            "Documents retrieved",
            count=len(state["documents"]),
            session_id=state.get("session_id"),
        )
        return state

    async def _node_grade_documents(self, state: AgentState) -> AgentState:
        """[Node: document_grader] Grades each retrieved document for relevance.

        Documents are graded concurrently via asyncio.gather() rather than
        sequentially, reducing total grading time from O(n * latency) to
        approximately O(1 * latency) for n documents. This is safe because
        each grading call is independent.

        Args:
            state: Current agent state with documents populated.

        Returns:
            Updated state with grades populated.
        """
        docs = state["documents"]
        question = state["question"]
        self._logger.debug("Grading documents", count=len(docs))

        structured_llm = self._groq_llm.with_structured_output(GradeDocuments)
        grader_chain = (
            ChatPromptTemplate.from_messages(
                [
                    ("system", _DOCUMENT_GRADER_SYSTEM_PROMPT),
                    (
                        "human",
                        "Retrieved document:\n\n{document}\n\nUser question: {question}",
                    ),
                ]
            )
            | structured_llm
        )

        # Concurrent grading: all n documents are graded in parallel.
        # asyncio.gather preserves order, so grades[i] corresponds to docs[i].
        tasks = [
            _retry_ainvoke(grader_chain, {"document": doc, "question": question})
            for doc in docs
        ]
        results: list[GradeDocuments] = await asyncio.gather(*tasks)
        state["grades"] = [r.score for r in results]

        self._logger.info(
            "Document grading complete",
            grades=state["grades"],
            relevant_count=sum(1 for g in state["grades"] if g.lower() == "yes"),
            session_id=state.get("session_id"),
        )
        return state

    async def _node_rewrite_query(self, state: AgentState) -> AgentState:
        """[Node: rewrite_query] Reformulates the query for improved retrieval.

        Increments rewrite_count on every call. The _route_generation conditional
        edge checks this counter and forces generation after max_rewrite_loops
        iterations, regardless of document relevance grades.

        Args:
            state: Current agent state.

        Returns:
            Updated state with reformulated question and incremented rewrite_count.
        """
        question = state["question"]
        current_count = state.get("rewrite_count", 0)

        self._logger.info(
            "Rewriting query",
            original=question[:100],
            attempt=current_count + 1,
            max_allowed=self._settings.max_rewrite_loops,
            session_id=state.get("session_id"),
        )

        rewriter_chain = (
            ChatPromptTemplate.from_messages(
                [
                    ("system", _QUERY_REWRITER_SYSTEM_PROMPT),
                    ("human", "Original question:\n\n{question}"),
                ]
            )
            | self._groq_llm
            | StrOutputParser()
        )

        rewritten: str = await _retry_ainvoke(rewriter_chain, {"question": question})
        state["question"] = rewritten.strip()
        state["rewrite_count"] = current_count + 1

        self._logger.debug(
            "Query rewritten",
            rewritten=state["question"][:100],
            session_id=state.get("session_id"),
        )
        return state

    async def _node_generate_answer(self, state: AgentState) -> AgentState:
        """[Node: generate_answer] Generates the final RAG answer via Ollama.

        Uses the per-request session_id (from state) to load the correct Redis
        chat history. This isolates every user's conversation and eliminates the
        shared-history bug caused by the hardcoded session_id="01" in the
        original code.

        Args:
            state: Current agent state with question and session_id populated.

        Returns:
            Updated state with llm_output populated.
        """
        question = state["question"]
        session_id = state["session_id"]
        self._logger.debug("Generating answer", session_id=session_id)

        result = await self._rag_chain.ainvoke(
            {"input": question},
            config={"configurable": {"session_id": session_id}},
        )
        state["llm_output"] = result["answer"]

        self._logger.info("Answer generated", session_id=session_id)
        return state

    async def _node_web_search(self, state: AgentState) -> AgentState:
        """[Node: web_search] Handles off-topic queries via Wikipedia search.

        WikipediaQueryRun.invoke() is a synchronous blocking call. It is wrapped
        in asyncio.to_thread() to run in the default ThreadPoolExecutor, keeping
        the FastAPI event loop responsive during the Wikipedia HTTP request.

        Args:
            state: Current agent state.

        Returns:
            Updated state with llm_output set to the Wikipedia result prefixed
            with a medical assistant disclaimer.
        """
        question = state["question"]
        self._logger.info(
            "Routing off-topic query to Wikipedia",
            question=question[:100],
            session_id=state.get("session_id"),
        )

        # asyncio.to_thread offloads the synchronous Wikipedia HTTP call
        wiki_result: str = await asyncio.to_thread(
            self._wiki_tool.invoke, {"query": question}
        )

        state["llm_output"] = (
            "I'm a medical assistant, so this falls outside my primary area. "
            f"Here's what I found via Wikipedia:\n\n{wiki_result}"
        )
        return state

    # ── Conditional Edge Routing Functions ───────────────────────────────────

    def _route_on_topic(self, state: AgentState) -> str:
        """Conditional edge: routes to RAG pipeline or Wikipedia fallback.

        Args:
            state: Current agent state after topic_decision node.

        Returns:
            "on_topic" to route to retrieve_docs, "off_topic" for web_search.
        """
        return "on_topic" if state["on_topic"].lower() == "yes" else "off_topic"

    def _route_generation(self, state: AgentState) -> str:
        """Conditional edge: decides whether to generate an answer or rewrite.

        Enforces the max_rewrite_loops guardrail as the primary protection
        against infinite retrieval loops. When the counter is exhausted, the
        node forces generation with whatever context is available — a partial
        answer is better than an infinite loop.

        The LangGraph recursion_limit set at compile time is a secondary
        safety net that catches any other unexpected cycles in the graph.

        Args:
            state: Current agent state after document_grader node.

        Returns:
            "generate" to route to generate_answer, "rewrite_query" to loop.
        """
        rewrite_count = state.get("rewrite_count", 0)
        grades = state.get("grades", [])

        if rewrite_count >= self._settings.max_rewrite_loops:
            self._logger.warning(
                "Max rewrite loops exhausted — forcing generation",
                rewrite_count=rewrite_count,
                max_loops=self._settings.max_rewrite_loops,
                session_id=state.get("session_id"),
            )
            return "generate"

        return "generate" if any(g.lower() == "yes" for g in grades) else "rewrite_query"

    # ── Graph Construction ────────────────────────────────────────────────────

    def _build_graph(self) -> None:
        """Compiles the LangGraph state machine.

        Graph topology:
            topic_decision
                ├── on_topic  → retrieve_docs → document_grader
                │                                   ├── generate     → generate_answer → END
                │                                   └── rewrite_query → rewrite_query → (retrieve_docs)
                └── off_topic → web_search → END

        The recursion_limit is set at invocation time (not compile time) to allow
        per-request overrides. The compile() call here uses default settings;
        the limit is passed in get_response() via the config dict.
        """
        self._logger.info("Building LangGraph state machine")

        workflow: StateGraph = StateGraph(AgentState)

        # Register nodes
        workflow.add_node("topic_decision", self._node_classify_topic)
        workflow.add_node("web_search", self._node_web_search)
        workflow.add_node("retrieve_docs", self._node_retrieve_docs)
        workflow.add_node("document_grader", self._node_grade_documents)
        workflow.add_node("rewrite_query", self._node_rewrite_query)
        workflow.add_node("generate_answer", self._node_generate_answer)

        # Entry point
        workflow.set_entry_point("topic_decision")

        # Topic routing: on-topic → RAG pipeline, off-topic → Wikipedia
        workflow.add_conditional_edges(
            "topic_decision",
            self._route_on_topic,
            {"on_topic": "retrieve_docs", "off_topic": "web_search"},
        )

        # Retrieval always leads to grading
        workflow.add_edge("retrieve_docs", "document_grader")

        # Generation routing: relevant docs → generate, irrelevant → rewrite
        workflow.add_conditional_edges(
            "document_grader",
            self._route_generation,
            {"generate": "generate_answer", "rewrite_query": "rewrite_query"},
        )

        # Rewrite loops back to retrieval
        workflow.add_edge("rewrite_query", "retrieve_docs")

        # Terminal edges
        workflow.add_edge("web_search", END)
        workflow.add_edge("generate_answer", END)

        self._graph: CompiledStateGraph = workflow.compile()
        self._logger.info("LangGraph state machine compiled successfully")

    # ── Public API ────────────────────────────────────────────────────────────

    async def get_response(self, user_query: str, session_id: str) -> str:
        """Processes a user query through the full agentic RAG pipeline.

        Execution stages:
        1. PII guard: blocks queries containing personal identifiable information.
        2. LangGraph ainvoke: runs the full CRAG state machine asynchronously.
        3. Output safety guard: intercepts unsafe LLM responses before delivery.

        Args:
            user_query: The user's natural language medical question.
            session_id: UUID string scoping Redis chat history to this session.

        Returns:
            The assistant's response string (guardrail-approved).

        Raises:
            ValueError: If the query contains detectable PII patterns.
        """
        bound_logger = self._logger.bind(session_id=session_id)

        # Stage 1: Input PII guard (synchronous regex — zero latency overhead)
        has_pii, pii_type = self._guardrails.check_input_for_pii(user_query)
        if has_pii:
            raise ValueError(
                f"Your query appears to contain {pii_type}. "
                "Please remove personal information before submitting."
            )

        # Stage 2: Agentic RAG pipeline
        initial_state: AgentState = {
            "question": user_query,
            "grades": [],
            "llm_output": "",
            "documents": [],
            "on_topic": "No",
            "session_id": session_id,
            "rewrite_count": 0,
        }

        bound_logger.info("Invoking LangGraph agentic pipeline")
        result = await self._graph.ainvoke(
            initial_state,
            config={"recursion_limit": self._settings.langgraph_recursion_limit},
        )
        answer: str = result["llm_output"]

        # Stage 3: Output safety guard (async LLM classifier)
        is_safe, reason = await self._guardrails.check_output_safety(answer)
        if not is_safe:
            bound_logger.warning(
                "Unsafe output intercepted — returning safe fallback",
                reason=reason,
            )
            return self._guardrails.get_safe_fallback_response()

        return answer

    def populate_chroma(self) -> None:
        """One-time offline ingestion of medical PDF documents into ChromaDB.

        This method is intentionally NOT called in __init__ to prevent
        re-embedding the entire document corpus on every server restart,
        which would take minutes and block application startup.

        Run this exactly once before first deployment, or after adding new
        documents to RAG/data/:

            python -c "
            from core.config import get_settings
            from RAG.rag import RAGChatbot
            RAGChatbot(get_settings()).populate_chroma()
            "

        Args: None

        Raises:
            FileNotFoundError: If the RAG/data/ directory does not exist.
        """
        self._logger.info("Starting ChromaDB population from PDF documents")

        loader = DirectoryLoader(
            "RAG/data",
            glob="*.pdf",
            loader_cls=PyPDFLoader,
        )
        documents = loader.load()
        self._logger.info("PDF documents loaded", count=len(documents))

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
        )
        chunks = splitter.split_documents(documents)
        self._logger.info("Text chunks created", count=len(chunks))

        Chroma.from_documents(
            chunks,
            embedding=self._embeddings,
            persist_directory=self._settings.chroma_persist_dir,
        )
        self._logger.info(
            "ChromaDB populated successfully",
            persist_dir=self._settings.chroma_persist_dir,
            chunk_count=len(chunks),
        )
