"""Governed search over full contract text (``contract_passages``).

The clause table holds only the passages CUAD's annotators labelled, so a
question about anything else (payment terms, confidentiality, force majeure)
found nothing. Full-text passages, loaded by ``scripts/ingest_full_text.py``,
carry the same governance metadata as the clauses and are searched with the
same governed hybrid ranking. Labelled clauses remain the first source; the
Retrieval node decides when to add passages.
"""

from __future__ import annotations

import logging
import re

import asyncpg

from app.core.config import settings
from app.retrieval.hybrid import hybrid_search
from app.retrieval.models import ContractClauseRecord, GovernedRetrievalRequest
from app.retrieval.structured import PASSAGE_TABLE

logger = logging.getLogger(__name__)

FULL_TEXT_TOOL = "full_text_search"


_CONTRACT_BOILERPLATE = re.compile(
    # "agreement" stays when it is the topic itself ("entire agreement").
    r"(?<!entire )(?<!entire-)"
    r"\b(?:agreements?|contracts?|clauses?|provisions?|documents?|does|do|"
    r"contains?|includes?|say|says|specify|specifies)\b",
    re.IGNORECASE,
)


def _topic_query(request: GovernedRetrievalRequest) -> str:
    """The question without the company names its filter already applies.

    Ranking "How must notices be given under the ConvergTV contract?" within
    the ConvergTV contract put the opening passages (which name the parties)
    first; with the name removed, the notices passage ranks first.
    """
    query = request.query
    for vendor in request.vendors:
        query = re.sub(re.escape(vendor), " ", query, flags=re.IGNORECASE)
    # Words present in nearly every passage outweigh the rare topic word
    # ("severability") in keyword ranking, which counts but does not weigh
    # terms by rarity.
    query = _CONTRACT_BOILERPLATE.sub(" ", query)
    query = " ".join(query.split())
    return query if len(query) >= 3 else request.query


async def full_text_search(
    request: GovernedRetrievalRequest,
) -> list[ContractClauseRecord]:
    """Rank governed full-text passages for the request's question."""
    # Passages have no CUAD category, so a clause-type filter would exclude
    # them all; every other filter (company, date, pinned documents, scope)
    # applies unchanged.
    passage_request = request.model_copy(
        update={
            "query": _topic_query(request),
            "clause_types": [],
            "limit": settings.FULL_TEXT_PASSAGE_LIMIT,
        }
    )
    try:
        return await hybrid_search(passage_request, table=PASSAGE_TABLE, any_term=True)
    except asyncpg.UndefinedTableError:
        # Deployment without the full-text load: clauses still answer.
        logger.warning("contract_passages is missing; full-text search skipped")
        return []
