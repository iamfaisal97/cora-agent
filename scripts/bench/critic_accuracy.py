"""Critic accuracy benchmark: does claim verification catch planted errors?

Takes real CUAD clauses, writes one faithful claim and several corrupted claims
for each (changed number, negated obligation, swapped jurisdiction, added
unsupported term), and asks the production claim verifier to judge them
against the clause. A faithful claim should be "supported"; a corrupted one
should not.

Combined cases mimic a broad summary sentence: two clauses from the same
contract joined into one claim. Cited to both clauses it should be supported;
cited to only one, it should not (the failure that blocked "Tell me about IBM
contracts." in November 2026).

Run inside the backend container (it needs the contract database and the
model gateway). The reasoning effort under test comes from the environment:

    CRITIC_REASONING_EFFORT=low python scripts/bench/critic_accuracy.py --clauses 24

Prints a JSON summary to stdout.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time

from app.core.config import settings
from app.core.database import database_pool
from app.evidence.assembler import EvidenceAssembler
from app.graph.nodes.critic_claims import review_claims
from app.graph.state import WriterClaim
from app.retrieval.structured import _record_from_row

# Clause types whose text usually carries a number, a jurisdiction or a duty.
CLAUSE_TYPES = (
    "Cap On Liability",
    "Notice Period To Terminate Renewal",
    "Warranty Duration",
    "Renewal Term",
    "Minimum Commitment",
    "Governing Law",
    "Termination For Convenience",
    "Non-Compete",
    "Liquidated Damages",
    "Post-Termination Services",
)
NUMBER = re.compile(r"(?<![\w.])(\d+)(?![\w])")
MODAL = re.compile(r"\b(shall|may|will|must)\b(?! not)", re.IGNORECASE)
STATES = ("New York", "Delaware", "California", "Texas", "Illinois", "Nevada", "Florida")
ADDED_TERM = " The agreement also imposes a penalty of $250,000 for any late delivery."


def first_sentence(text: str, limit: int = 400) -> str:
    """The first sentence, or the text cut at a word boundary within limit."""
    text = " ".join(text.split())
    end = re.search(r"(?<=[.;])\s", text[40:])
    sentence = text[: 40 + end.start()] if end else text
    if len(sentence) > limit:
        sentence = sentence[:limit].rsplit(" ", 1)[0]
    return sentence.rstrip(" ,;:")


def corruptions(sentence: str) -> dict[str, str]:
    variants: dict[str, str] = {}
    number = NUMBER.search(sentence)
    if number:
        value = int(number.group(1))
        changed = str(value * 2 + 1 if value < 1000 else value + 1000)
        variants["changed_number"] = sentence[: number.start()] + changed + sentence[number.end():]
    modal = MODAL.search(sentence)
    if modal:
        variants["negated"] = sentence[: modal.end()] + " not" + sentence[modal.end():]
    state = next((s for s in STATES if s in sentence), None)
    if state:
        other = next(s for s in STATES if s != state)
        variants["swapped_jurisdiction"] = sentence.replace(state, other)
    variants["added_term"] = sentence + ADDED_TERM
    return variants


async def load_clauses(limit: int):
    query = """
        SELECT DISTINCT ON (clause_type, document_id)
            id, document_id, filename, document_name, clause_type, clause_text,
            answer_label, source_row, source_column, metadata, created_at
        FROM contract_clauses
        WHERE clause_type = ANY($1::text[]) AND length(clause_text) BETWEEN 80 AND 1500
        ORDER BY clause_type, document_id, id
    """
    async with database_pool.connection() as connection:
        rows = await connection.fetch(query, list(CLAUSE_TYPES))
    by_type: dict[str, list] = {}
    for row in rows:
        by_type.setdefault(row["clause_type"], []).append(row)
    picked = []
    while len(picked) < limit and any(by_type.values()):
        for clause_type in CLAUSE_TYPES:  # round-robin across types
            if by_type.get(clause_type) and len(picked) < limit:
                picked.append(_record_from_row(by_type[clause_type].pop(0)))
    return picked


async def load_pairs(limit: int):
    """Pairs of qualifying clauses (different types) from the same contract."""
    query = """
        SELECT DISTINCT ON (document_id, clause_type)
            id, document_id, filename, document_name, clause_type, clause_text,
            answer_label, source_row, source_column, metadata, created_at
        FROM contract_clauses
        WHERE clause_type = ANY($1::text[]) AND length(clause_text) BETWEEN 80 AND 1500
        ORDER BY document_id, clause_type, id
    """
    async with database_pool.connection() as connection:
        rows = await connection.fetch(query, list(CLAUSE_TYPES))
    by_document: dict[str, list] = {}
    for row in rows:
        by_document.setdefault(row["document_id"], []).append(row)
    pairs = []
    for document_rows in by_document.values():
        if len(document_rows) >= 2 and len(pairs) < limit:
            pairs.append(tuple(_record_from_row(row) for row in document_rows[:2]))
    return pairs


async def review_pairs(pairs) -> dict[str, list[int]]:
    results = {"combined_faithful": [0, 0], "combined_undercited": [0, 0]}
    for first, second in pairs:
        package = EvidenceAssembler().assemble([first, second])
        first_id, second_id = (citation.citation_id for citation in package.citations[:2])
        text = f"{first_sentence(first.clause_text, 250)}; and {first_sentence(second.clause_text, 250)}"
        claims = (
            WriterClaim(text=text, citation_ids=(first_id, second_id)),
            WriterClaim(text=text, citation_ids=(first_id,)),
        )
        state = {"user_query": f"Tell me about {first.document_name}.", "risk_level": "Medium"}
        review = await review_claims(state, package, claims)
        verdicts = {v.claim_index: v.support for v in review.claims}
        results["combined_faithful"][0] += int(verdicts.get(0) == "supported")
        results["combined_undercited"][0] += int(verdicts.get(1) != "supported")
        for bucket in results.values():
            bucket[1] += 1
    return results


async def main(limit: int) -> None:
    records = await load_clauses(limit)
    results = {"faithful": [0, 0]}  # [judged correctly, total]
    latencies = []
    for record in records:
        package = EvidenceAssembler().assemble([record])
        citation_id = package.citations[0].citation_id
        sentence = first_sentence(record.clause_text)
        cases = {"faithful": sentence, **corruptions(sentence)}
        claims = tuple(WriterClaim(text=text, citation_ids=(citation_id,)) for text in cases.values())
        state = {"user_query": f"What does the {record.clause_type} clause say?", "risk_level": "Medium"}
        started = time.perf_counter()
        review = await review_claims(state, package, claims)
        latencies.append(time.perf_counter() - started)
        verdicts = {v.claim_index: v.support for v in review.claims}
        for index, kind in enumerate(cases):
            supported = verdicts.get(index) == "supported"
            correct = supported if kind == "faithful" else not supported
            bucket = results.setdefault(kind, [0, 0])
            bucket[0] += int(correct)
            bucket[1] += 1
    planted = [v for k, v in results.items() if k != "faithful"]
    combined = await review_pairs(await load_pairs(max(1, limit // 2)))
    print(json.dumps({
        "critic_reasoning_effort": settings.CRITIC_REASONING_EFFORT,
        "clauses": len(records),
        "faithful_claims_accepted": f"{results['faithful'][0]}/{results['faithful'][1]}",
        "planted_errors_caught": f"{sum(c for c, _ in planted)}/{sum(t for _, t in planted)}",
        "by_kind": {k: f"{c}/{t}" for k, (c, t) in results.items()},
        "combined_faithful_accepted": "{}/{}".format(*combined["combined_faithful"]),
        "combined_undercited_caught": "{}/{}".format(*combined["combined_undercited"]),
        "median_call_seconds": round(sorted(latencies)[len(latencies) // 2], 1),
        "total_seconds": round(sum(latencies), 1),
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clauses", type=int, default=24)
    asyncio.run(main(parser.parse_args().clauses))
