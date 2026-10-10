"""Embed text batches within the embedding model's token window.

Chunks are bounded by characters, which cannot guarantee a token budget:
redacted legal text ("[*] ([*])") and financial tables tokenize far more
densely than prose, and the configured E5 model rejects any input over 512
tokens with HTTP 400. Without handling, one dense chunk fails its whole batch
and therefore the whole upload.

Only the text *sent for embedding* is shortened. Callers keep storing the
complete chunk text, so retrieval and the Writer still see every word; the
vector simply represents the chunk's leading portion.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Sequence

from openai import BadRequestError

logger = logging.getLogger(__name__)

CONTEXT_LENGTH_ERROR = "maximum context length"
MIN_EMBEDDING_CHARS = 200

EmbedCall = Callable[[list[str]], Awaitable[list[tuple[float, ...]]]]


def is_context_length_error(exc: BaseException) -> bool:
    return isinstance(exc, BadRequestError) and CONTEXT_LENGTH_ERROR in str(exc)


def shorten_for_embedding(text: str) -> str:
    """Drop the last fifth of an input that exceeded the token window."""
    body = text.removesuffix(" …")
    return body[: int(len(body) * 0.8)].rstrip() + " …"


async def embed_within_context(
    texts: Sequence[str],
    embed: EmbedCall,
) -> list[tuple[float, ...]]:
    """Embed ``texts`` in order, isolating and shortening any oversized input.

    A context-length rejection of a multi-item batch is split in half so that
    the other items keep their full text; a single oversized item is shortened
    until it fits. Every other error propagates unchanged.
    """
    try:
        return await embed(list(texts))
    except BadRequestError as exc:
        if not is_context_length_error(exc):
            raise
        if len(texts) > 1:
            middle = len(texts) // 2
            left = await embed_within_context(texts[:middle], embed)
            right = await embed_within_context(texts[middle:], embed)
            return [*left, *right]
        shortened = shorten_for_embedding(texts[0])
        if len(shortened) < MIN_EMBEDDING_CHARS:
            raise
        logger.warning(
            "Embedding input exceeded the model context; retrying with %d characters",
            len(shortened),
        )
        return await embed_within_context([shortened], embed)
