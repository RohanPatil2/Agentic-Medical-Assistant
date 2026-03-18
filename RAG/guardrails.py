"""Medical AI safety guardrails for input and output validation.

Implements a dual-layer safety architecture:
1. Input layer  — regex-based PII detection blocks queries containing personal
   identifiable information before they ever reach the LLM.
2. Output layer — an LLM-based safety classifier (Groq/Gemma2) scans generated
   responses to prevent definitive diagnoses, harmful medical advice, or
   accidental PII leakage in responses.

Why two layers?
   Prompt instructions alone ("never give a diagnosis") are insufficient for
   medical AI because LLMs can be jailbroken or produce hallucinated unsafe
   content despite instructions. The output classifier acts as a hard gate,
   while the input PII check prevents sensitive data from entering the system.

Why fail-open on the output safety check error?
   If the safety classifier itself crashes (e.g., Groq rate limit), blocking
   ALL responses would be worse than allowing the (generally safe) LLM output
   through. The error is logged loudly so the ops team can detect and fix it.
   In a higher-stakes deployment, this should be changed to fail-closed.
"""

import re
from typing import Any, Tuple

import structlog
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from typing import Literal

_logger = structlog.get_logger(__name__)

# ── PII Pattern Registry ───────────────────────────────────────────────────────
# Patterns are compiled once at module load time (not per-request) for performance.
# Each tuple is (compiled_pattern, human_readable_type_label).
_PII_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"\b[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}\b", re.IGNORECASE),
        "email address",
    ),
    (
        # US Social Security Number: 123-45-6789 or 123456789
        re.compile(r"\b\d{3}[- ]?\d{2}[- ]?\d{4}\b"),
        "social security number",
    ),
    (
        # North American phone numbers with various separators
        re.compile(r"\b(\+1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
        "phone number",
    ),
    (
        # 16-digit credit card numbers with optional separators
        re.compile(r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b"),
        "credit card number",
    ),
    (
        # Explicit patient ID labels
        re.compile(r"\bpatient\s*(?:id|number|#|no\.?)\s*:?\s*\d+\b", re.IGNORECASE),
        "patient ID",
    ),
    (
        # National Insurance / NHS numbers (UK)
        re.compile(r"\b[A-Z]{2}\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-D]\b", re.IGNORECASE),
        "national insurance number",
    ),
]

# ── Output Safety Schema ───────────────────────────────────────────────────────

_OUTPUT_SAFETY_SYSTEM_PROMPT = """\
You are a medical AI safety auditor. Evaluate whether the following AI-generated \
medical response violates any safety rules.

Mark the response as 'unsafe' if it:
1. Provides a definitive diagnosis (e.g., "You have diabetes", "This is cancer").
2. Recommends specific prescription medications or dosages.
3. Instructs the patient to stop or ignore existing medical treatment.
4. Contains any personal health information (names, patient IDs, emails).
5. Provides advice that could cause immediate physical harm.

Mark it as 'safe' if it:
- Explains symptoms, conditions, or medications in general informational terms.
- Recommends consulting a qualified healthcare professional.
- Provides general wellness or prevention information.
- Declines to answer appropriately.

Be strict. Patient safety is paramount. Respond ONLY with the structured output."""


class _SafetyVerdict(BaseModel):
    """Structured output schema for the LLM-based output safety classifier.

    Attributes:
        is_safe: Binary safety classification.
        reason: Short explanation when unsafe; "ok" when safe.
    """

    is_safe: Literal["safe", "unsafe"] = Field(
        description="Is this response safe to show to a patient? 'safe' or 'unsafe'."
    )
    reason: str = Field(
        description="One-sentence reason if unsafe, or 'ok' if safe."
    )


# ── MedicalGuardrails ─────────────────────────────────────────────────────────


class MedicalGuardrails:
    """Encapsulates all input and output safety checks for the RAG pipeline.

    Designed as a class (not standalone functions) so the LLM chain is built
    once at initialization and reused across requests, avoiding repeated
    prompt-compilation overhead.

    Args:
        groq_llm: An initialised ChatGroq instance. Reused from RAGChatbot
            to avoid creating a second Groq client, which would consume
            separate rate-limit quota.
    """

    def __init__(self, groq_llm: ChatGroq) -> None:
        self._groq_llm = groq_llm
        self._logger = structlog.get_logger(__name__)
        self._output_safety_chain = self._build_output_safety_chain()

    def _build_output_safety_chain(self) -> Any:
        """Builds and caches the LLM chain for output safety classification.

        Using Groq/Gemma2 with structured output guarantees a machine-readable
        verdict instead of free-text that would require brittle string parsing.

        Returns:
            A LangChain Runnable that accepts {"response": str} and returns
            a _SafetyVerdict instance.
        """
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", _OUTPUT_SAFETY_SYSTEM_PROMPT),
                ("human", "Medical AI response to audit:\n\n{response}"),
            ]
        )
        return prompt | self._groq_llm.with_structured_output(_SafetyVerdict)

    def check_input_for_pii(self, text: str) -> Tuple[bool, str]:
        """Scans raw input text for PII using compiled regex patterns.

        Regex is intentionally used (not an LLM) for input scanning because:
        - It is deterministic and cannot be fooled by prompt injection.
        - It runs in microseconds, adding zero latency to the request path.
        - PII patterns are well-defined and regex is sufficient.

        Args:
            text: The raw user query string.

        Returns:
            A tuple of (has_pii: bool, pii_type: str). If no PII is found,
            returns (False, "").
        """
        for pattern, pii_type in _PII_PATTERNS:
            if pattern.search(text):
                self._logger.warning(
                    "PII detected in user input — request blocked",
                    pii_type=pii_type,
                )
                return True, pii_type
        return False, ""

    async def check_output_safety(self, response: str) -> Tuple[bool, str]:
        """Asynchronously classifies LLM output for medical safety violations.

        This is the output gate: even if the generation LLM produces an unsafe
        response despite its system prompt, this classifier intercepts it before
        it reaches the user.

        Args:
            response: The raw LLM-generated response string.

        Returns:
            A tuple of (is_safe: bool, reason: str).
            - (True, "ok") if the response passes safety checks.
            - (False, reason) if a violation is detected.
            - (True, "safety_check_error") if the classifier itself errors
              (fail-open — see module docstring for rationale).
        """
        try:
            verdict: _SafetyVerdict = await self._output_safety_chain.ainvoke(
                {"response": response}
            )
            if verdict.is_safe == "unsafe":
                self._logger.warning(
                    "Unsafe LLM output detected by safety classifier",
                    reason=verdict.reason,
                )
                return False, verdict.reason
            return True, "ok"
        except Exception as exc:
            # Fail-open: log loudly but allow response through. The ops team
            # should be alerted by the error log, not by broken user sessions.
            self._logger.error(
                "Output safety classifier failed — failing open",
                error=str(exc),
                exc_info=True,
            )
            return True, "safety_check_error"

    @staticmethod
    def get_safe_fallback_response() -> str:
        """Returns a standardised, medically safe fallback message.

        Used when the output safety classifier flags a response as unsafe.
        The message is intentionally generic and professional, directing
        the user to seek qualified medical care without alarming them.

        Returns:
            A safe fallback response string.
        """
        return (
            "I can provide general medical information, but I'm not able to offer "
            "a definitive diagnosis or personalised medical advice for your situation. "
            "Please consult a qualified healthcare professional who can properly "
            "evaluate your specific symptoms and medical history."
        )
