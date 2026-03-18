"""Structured logging configuration using structlog.

Configures a unified logging pipeline that:
- In TTY (local dev): renders colorized, human-readable console output.
- In non-TTY (containers, CI): renders machine-parseable JSON for log
  aggregation pipelines (Datadog, ELK, Google Cloud Logging, etc.).

All log lines automatically carry a `request_id` field when bound via
the FastAPI request context middleware, enabling end-to-end trace correlation
without any manual passing of identifiers through function signatures.

Usage:
    from core.logging import configure_logging, get_logger
    configure_logging("INFO")
    logger = get_logger(__name__)
    logger.info("Event occurred", key="value")
"""

import logging
import sys
from typing import Any

import structlog


def configure_logging(log_level: str = "INFO") -> None:
    """Configures the global structlog + stdlib logging pipeline.

    Called once at application startup (in the FastAPI lifespan handler).
    Calling it multiple times is safe — structlog is idempotent on
    reconfiguration.

    The decision to use structlog over plain logging:
    - Context variables (request_id, session_id) are automatically merged
      into every log line without passing loggers around.
    - JSON output in production is machine-parseable without regex.
    - ConsoleRenderer in dev is far more readable than default logging format.

    Args:
        log_level: Standard logging level string (e.g., "INFO", "DEBUG").
    """
    level: int = getattr(logging, log_level.upper(), logging.INFO)

    # Shared processors run on every log record regardless of output format.
    # Ordered deliberately: contextvars first so downstream processors see them.
    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.ExceptionPrettyPrinter(),
    ]

    # Select renderer based on whether output is a terminal (dev) or pipe (prod).
    # sys.stderr.isatty() is more reliable than checking environment variables
    # because it correctly handles Docker TTY allocation flags.
    renderer: Any = (
        structlog.dev.ConsoleRenderer(colors=True, sort_keys=False)
        if sys.stderr.isatty()
        else structlog.processors.JSONRenderer()
    )

    structlog.configure(
        processors=[*shared_processors, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        cache_logger_on_first_use=True,
    )

    # Also configure stdlib logging so third-party libraries that use
    # logging.getLogger(...) route through our handler.
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stderr,
        level=level,
    )

    # Silence verbose third-party loggers that would otherwise flood output.
    _noisy_loggers = (
        "httpx",
        "httpcore",
        "chromadb",
        "langchain",
        "langchain_core",
        "urllib3",
        "sentence_transformers",
        "transformers",
    )
    for name in _noisy_loggers:
        logging.getLogger(name).setLevel(logging.WARNING)


def get_logger(name: str) -> Any:
    """Returns a structlog bound logger for the given module name.

    The returned logger supports key-value context binding via `.bind()`,
    which creates a child logger with the bound context merged into every
    subsequent log call.

    Args:
        name: Typically __name__ of the calling module.

    Returns:
        A structlog BoundLogger instance.

    Example:
        logger = get_logger(__name__)
        bound = logger.bind(session_id="abc-123")
        bound.info("Processing query", query_len=42)
    """
    return structlog.get_logger(name)
