"""End-to-end answer benchmark: time and Critic outcome for a fixed question set.

Sends each question to a running CORA backend (guest mode) and records the
total time, outcome, revisions, claims supported and contracts cited, plus the
answer text for side-by-side reading.

    python scripts/bench/answer_latency.py --url http://127.0.0.1:8000 --label baseline > baseline.json

Uses only the standard library, so it runs anywhere with Python 3.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
import uuid

QUESTIONS = (
    "Which contracts have a non-compete clause?",
    "Which contracts have a most favored nation clause?",
    "What are the termination terms in the Newegg agreement?",
    "What does the IBM e-business Hosting Agreement say about liability caps?",
    "Compare the governing law across the IBM and Sagebrush agreements.",
    "What is the renewal term of the Sagebrush agreement?",
    "Summarize the Changepoint agreement.",
    "What notice is required to terminate for convenience in the Phototronics contract?",
    "Which contracts have a liquidated damages clause?",
    "What are the payment terms in the Todos agreement?",
    "Does the Zhongshan contract restrict assignment?",
    "What warranty does the Nationwide agreement give?",
)


def ask(url: str, question: str) -> dict:
    body = json.dumps({"message": question, "thread_id": str(uuid.uuid4())}).encode()
    request = urllib.request.Request(
        f"{url.rstrip('/')}/api/v1/chat", body, {"content-type": "application/json"}
    )
    started = time.time()
    try:
        data = json.load(urllib.request.urlopen(request, timeout=300))
    except Exception as exc:  # recorded, never fatal
        return {"question": question, "seconds": round(time.time() - started, 1), "outcome": type(exc).__name__}
    verification = data.get("verification") or {}
    claims = verification.get("claims", [])
    return {
        "question": question,
        "seconds": round(time.time() - started, 1),
        "outcome": data.get("outcome"),
        "critic": verification.get("decision"),
        "revisions": verification.get("revision_count", 0),
        "claims_supported": sum(c.get("support") == "supported" for c in claims),
        "claims": len(claims),
        "contracts_cited": len({c["document_id"] for c in data.get("citations", [])}),
        "answer": data.get("message") or "",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", required=True)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    rows = [ask(args.url, question) for question in QUESTIONS]
    seconds = [row["seconds"] for row in rows]
    print(json.dumps({
        "label": args.label,
        "median_seconds": statistics.median(seconds),
        "p90_seconds": sorted(seconds)[int(0.9 * (len(seconds) - 1))],
        "completed": sum(row.get("outcome") == "completed" for row in rows),
        "revisions": sum(row.get("revisions", 0) for row in rows),
        "claims_supported": f"{sum(r.get('claims_supported', 0) for r in rows)}/{sum(r.get('claims', 0) for r in rows)}",
        "rows": rows,
    }))


if __name__ == "__main__":
    main()
