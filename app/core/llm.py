from functools import lru_cache

from app.core.config import settings
from app.observability.tracing import initialize_tracing

# The Langfuse class is a drop-in OpenAI client and preserves the SDK types.
from langfuse.openai import AsyncOpenAI

@lru_cache
def get_llm_client() -> AsyncOpenAI:
    """
    Initializes and caches the provider-agnostic, asynchronous LLM client.
    Reads endpoint, key, and model directly from config.
    """
    initialize_tracing()
    return AsyncOpenAI(
        api_key=settings.LLM_API_KEY,
        base_url=settings.LLM_BASE_URL or None,
        timeout=settings.LLM_TIMEOUT_SECONDS,
        max_retries=0,
    )
