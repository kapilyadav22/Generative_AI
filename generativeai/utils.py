import time
from typing import Callable, Iterable, List, TypeVar

from IPython.display import Markdown, display

T = TypeVar("T")


def get_text(content) -> str:
    """Safely extracts plain text whether payload is a string or a list of content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "")
            if isinstance(part, dict) and part.get("type") == "text"
            else str(part)
            for part in content
        )
    return str(content)


def print_md(content) -> None:
    """Renders LLM response or markdown string in Jupyter Notebooks."""
    display(Markdown(get_text(content)))


def call_with_retry(
    fn: Callable[[], T],
    *,
    max_retries: int = 3,
    base_delay: float = 2.0,
) -> T:
    """Execute a callable with exponential backoff on rate-limit (429) errors."""
    last_error = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_error = exc
            msg = str(exc)
            is_rate_limit = "429" in msg or "RESOURCE_EXHAUSTED" in msg
            if not is_rate_limit or attempt == max_retries:
                raise
            wait_seconds = base_delay * (2**attempt)
            time.sleep(wait_seconds)
    raise last_error  # pragma: no cover


def batch_add_documents(
    vectorstore,
    documents: Iterable,
    *,
    batch_size: int = 40,
    pause_seconds: float = 1.5,
) -> int:
    """Index documents into a vector store in rate-limit-safe batches."""
    docs: List = list(documents)
    for start in range(0, len(docs), batch_size):
        batch = docs[start : start + batch_size]
        call_with_retry(lambda b=batch: vectorstore.add_documents(b))
        if start + batch_size < len(docs) and pause_seconds > 0:
            time.sleep(pause_seconds)
    return len(docs)
