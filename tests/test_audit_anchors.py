from datetime import UTC, datetime, timedelta

import pytest

from app.observability.audit.anchors import (
    AuditAnchorError,
    DirectoryAnchorSink,
    create_chain_anchor,
    verify_chain_anchor,
)


KEY = "anchor-test-key-with-at-least-thirty-two-bytes"
OTHER_KEY = "other-anchor-key-with-at-least-thirty-two"
NOW = datetime(2026, 9, 9, 12, 0, tzinfo=UTC)


def _anchor():
    return create_chain_anchor(
        trace_id="trace-1",
        event_count=4,
        head_event_mac="a" * 64,
        key=KEY,
        key_id="anchor-v1",
        anchored_at=NOW,
    )


def test_anchor_is_deterministic_and_authenticated():
    first = _anchor()
    second = _anchor()

    assert first == second
    assert verify_chain_anchor(first, key=KEY) is True
    assert verify_chain_anchor(first, key=OTHER_KEY) is False


def test_anchor_tampering_is_detected():
    tampered = _anchor().model_copy(update={"event_count": 5})

    assert verify_chain_anchor(tampered, key=KEY) is False


@pytest.mark.asyncio
async def test_directory_anchor_sink_is_immutable_and_idempotent(tmp_path):
    sink = DirectoryAnchorSink(tmp_path)
    anchor = _anchor()

    await sink.publish(anchor)
    await sink.publish(anchor)

    target = tmp_path / f"{anchor.anchor_id}.json"
    assert target.exists()
    assert await sink.read_latest("trace-1") == anchor
    target.write_text("tampered", encoding="utf-8")
    with pytest.raises(AuditAnchorError, match="conflicts"):
        await sink.publish(anchor)


@pytest.mark.asyncio
async def test_directory_anchor_sink_requires_absolute_path():
    with pytest.raises(AuditAnchorError, match="absolute"):
        await DirectoryAnchorSink("relative/path").publish(_anchor())


@pytest.mark.asyncio
async def test_external_anchor_reader_selects_latest_and_rejects_tampering(tmp_path):
    sink = DirectoryAnchorSink(tmp_path)
    first = _anchor()
    second = create_chain_anchor(
        trace_id="trace-1",
        event_count=5,
        head_event_mac="b" * 64,
        key=KEY,
        key_id="anchor-v1",
        anchored_at=NOW + timedelta(seconds=1),
    )
    await sink.publish(first)
    await sink.publish(second)

    assert await sink.read_latest("trace-1") == second

    (tmp_path / f"{second.anchor_id}.json").write_text(
        "tampered", encoding="utf-8"
    )
    with pytest.raises(AuditAnchorError, match="read failed"):
        await sink.read_latest("trace-1")
