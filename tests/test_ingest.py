"""Clause-text mapping for CUAD ingestion.

CUAD pairs each clause category as a base column (the extracted contract
language, a list of spans) and a ``*-Answer`` column (only a normalized value
such as ``Yes`` or ``7/27/97``). Ingestion previously stored the normalized
answer as ``clause_text``, so the Writer and search saw ``Yes`` instead of the
contract language for most clauses.
"""

import ingest


def _row(**columns: str) -> dict[str, str]:
    return {"Filename": "ACME_CORP-SERVICES AGREEMENT.PDF", **columns}


def _record(clause_type: str, answer: str, base: str):
    row = _row(**{clause_type: base, f"{clause_type}-Answer": answer})
    return ingest._record_from_answer(row, f"{clause_type}-Answer", clause_type, 2)


def test_boolean_clause_stores_contract_language_not_yes():
    record = _record(
        "Termination For Convenience",
        "Yes",
        "['Microsoft may terminate this Agreement at any time without cause.']",
    )

    assert record.clause_text == (
        "Microsoft may terminate this Agreement at any time without cause."
    )
    assert record.answer_label == "Yes"


def test_normalized_value_is_kept_alongside_the_language():
    record = _record(
        "Expiration Date",
        "perpetual",
        "['The Term continues indefinitely until terminated under Section 10.']",
    )

    assert record.clause_text == (
        "The Term continues indefinitely until terminated under Section 10. "
        "(Normalized answer: perpetual)"
    )
    assert record.answer_label == "perpetual"


def test_normalized_value_not_repeated_when_language_contains_it():
    record = _record(
        "Governing Law",
        "Washington",
        "['Governed by the laws in the State of Washington.']",
    )

    assert record.clause_text == "Governed by the laws in the State of Washington."


def test_omitted_markers_become_ellipses_and_spans_are_joined():
    record = _record(
        "Insurance",
        "Yes",
        "['Supplier will maintain insurance<omitted>covering the servers.', "
        "'Certificates are provided on request.']",
    )

    assert record.clause_text == (
        "Supplier will maintain insurance … covering the servers. … "
        "Certificates are provided on request."
    )


def test_parties_use_the_canonical_normalized_answer():
    record = _record(
        "Parties",
        'INKTOMI CORPORATION ("Inktomi"); MICROSOFT CORPORATION ("Microsoft")',
        "['Inktomi', 'Microsoft', 'MICROSOFT CORPORATION', 'INKTOMI CORPORATION']",
    )

    assert record.clause_text == (
        'INKTOMI CORPORATION ("Inktomi"); MICROSOFT CORPORATION ("Microsoft")'
    )


def test_empty_base_falls_back_to_answer():
    record = _record("Agreement Date", "1/1/2020", "[]")

    assert record.clause_text == "1/1/2020"


def test_unparseable_base_is_used_as_a_single_span():
    record = _record("Audit Rights", "Yes", "Supplier permits audits annually.")

    assert record.clause_text == "Supplier permits audits annually."


def test_placeholder_answers_are_still_skipped():
    # Row inclusion is unchanged, so a re-ingest updates existing rows in place
    # and never orphans or adds rows.
    assert _record("Audit Rights", "No", "[]") is None
    assert _record("Audit Rights", "", "['text']") is None


def test_records_carry_governance_metadata():
    record = _record("Audit Rights", "Yes", "['Supplier permits audits annually.']")

    assert record.metadata["sensitivity"] == ingest.GOVERNED_SENSITIVITY
    assert record.metadata["department"] in ingest.GOVERNED_DEPARTMENTS


# ── Embedding inputs that exceed the model's token window ───────────────────
# The E5 embedding model accepts at most 512 tokens. Dense legal text can
# exceed that within EMBEDDING_MAX_CHARS, which previously aborted ingestion.

_CONTEXT_ERROR = (
    'Embedding gateway HTTP 400: Bad Request; response={"error":{"message":'
    "\"This model's maximum context length is 512 tokens.\"}}"
)


def _fake_gateway(limit_chars, calls):
    def request(texts, **kwargs):
        calls.append([len(text) for text in texts])
        if any(len(text) > limit_chars for text in texts):
            raise RuntimeError(_CONTEXT_ERROR)
        return [[0.0] * kwargs["expected_dimensions"] for _ in texts]

    return request


def _embed(texts):
    return ingest._request_embeddings_resilient(
        texts,
        api_key="k",
        base_url="https://gateway.example/v1",
        model="m",
        expected_dimensions=4,
        timeout=1,
        retries=0,
    )


def test_oversized_embedding_input_is_shortened_until_it_fits(monkeypatch):
    calls = []
    monkeypatch.setattr(ingest, "_request_embeddings", _fake_gateway(900, calls))

    vectors = _embed(["x" * 1400])

    assert len(vectors) == 1
    assert calls[0] == [1400]
    assert calls[-1][0] <= 900


def test_one_oversized_item_does_not_fail_its_batch(monkeypatch):
    calls = []
    monkeypatch.setattr(ingest, "_request_embeddings", _fake_gateway(900, calls))

    vectors = _embed(["short"] * 3 + ["y" * 1400])

    assert len(vectors) == 4


def test_non_context_errors_are_not_retried_by_shortening(monkeypatch):
    def rejected(texts, **kwargs):
        raise RuntimeError("Embedding gateway HTTP 401: Unauthorized")

    monkeypatch.setattr(ingest, "_request_embeddings", rejected)

    try:
        _embed(["x" * 1400])
    except RuntimeError as exc:
        assert "401" in str(exc)
    else:
        raise AssertionError("expected the authorization error to propagate")


# ── Contract expiry dates for "expiring before" filters ─────────────────────

import pytest


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("7/27/97", "1997-07-27"),
        ("12/31/2025", "2025-12-31"),
        ("1/5/33", "2033-01-05"),
        ("[]/[]/2021", "2021-12-31"),       # redacted day+month -> latest possible
        ("[ ]/[ ]/2016", "2016-12-31"),
        ("07/[]/2003", "2003-07-31"),       # redacted day -> end of month
        ("02/[]/2024", "2024-02-29"),
        ("09/05/2019; perpetual", "2019-09-05"),
        ("perpetual", None),
        ("09/14/20[]", None),               # year redacted -> unknown
        ("4/30/[][]", None),
        ("[]/[]/[]", None),
        ("13/01/2020", None),
        ("", None),
    ],
)
def test_expiration_answers_parse_conservatively(answer, expected):
    assert ingest.expiration_date(answer) == expected


def test_every_clause_row_carries_its_contract_expiry():
    row = _row(**{
        "Audit Rights": "['Supplier permits audits.']",
        "Audit Rights-Answer": "Yes",
        "Expiration Date-Answer": "12/31/2025",
    })

    record = ingest._record_from_answer(row, "Audit Rights-Answer", "Audit Rights", 2)

    assert record.metadata["expiration_date"] == "2025-12-31"


def test_rows_without_a_parseable_expiry_get_no_date():
    record = _record("Audit Rights", "Yes", "['Supplier permits audits.']")

    assert "expiration_date" not in record.metadata
