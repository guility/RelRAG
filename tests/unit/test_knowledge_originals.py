"""Object store boundary: range integrity and immutable storage identities."""

import hashlib
from io import BytesIO
from unittest.mock import Mock
from uuid import uuid4

import pytest

from relrag.infrastructure.knowledge.objects import Originals
from relrag.infrastructure.s3_ingestion.config import S3DomainConfig

KEY = f"knowledge/public/{uuid4()}"
HASH = hashlib.sha256(b"abcdef").hexdigest()


@pytest.fixture
def store(monkeypatch):
    s3 = Mock()
    monkeypatch.setattr("relrag.infrastructure.knowledge.objects._make_client", lambda domain: s3)
    domain = S3DomainConfig("public", "", "", "", "incoming", "sealed", "", b"", "")
    return Originals(domain), s3


async def test_immutable_upload_uses_stream_and_checksum_and_rejects_wrong_size(store):
    originals, s3 = store
    stream = BytesIO(b"abcdef")
    s3.head_object.return_value = {"ContentLength": 6, "Metadata": {"sha256": HASH}}
    await originals.put(KEY, stream, 6, HASH)
    args = s3.put_object.call_args.kwargs
    assert (args["Bucket"], args["Key"], args["Body"], args["IfNoneMatch"]) == (
        "sealed",
        KEY,
        stream,
        "*",
    )
    assert args["ChecksumSHA256"] == "vvV+x/U6bUC+tkCngKY5yDvCmsipgW8fxsXG3Nk8RyE="
    for head in (
        {"ContentLength": 5, "Metadata": {"sha256": HASH}},
        {"ContentLength": 6, "Metadata": {"sha256": "wrong"}},
    ):
        s3.head_object.return_value = head
        with pytest.raises(OSError):
            await originals.put(KEY, stream, 6, HASH)
    await originals.delete(KEY)
    s3.delete_object.assert_called_once_with(Bucket="sealed", Key=KEY)


@pytest.mark.parametrize(
    "key",
    [
        "blobs/abc",
        "knowledge/public/../private",
        f"knowledge/confidential/{uuid4()}",
        "knowledge/public/",
    ],
)
async def test_never_touch_sibling_buckets_or_legacy_keys(store, key):
    originals, s3 = store
    with pytest.raises(ValueError):
        await originals.delete(key)
    assert not s3.mock_calls


@pytest.mark.parametrize(("start", "end"), [(-1, 3), (3, 2)])
async def test_invalid_range_does_not_request_full_object(store, start, end):
    originals, s3 = store
    with pytest.raises(ValueError):
        await anext(originals.read(KEY, start, end))
    assert not s3.mock_calls


@pytest.mark.parametrize(
    ("header", "length", "body"),
    [
        ("bytes 1-3/6", 3, b"bcd"),
        ("bytes 1-3/6", 3, b"b"),
        (None, 6, b"abcdef"),
        ("bytes 0-2/6", 3, b"abc"),
        ("bytes 1-3/6", 5, b"bcdef"),
    ],
)
async def test_range_and_close_on_all_paths(store, header, length, body):
    originals, s3 = store
    stream = BytesIO(body)
    s3.get_object.return_value = {"Body": stream, "ContentLength": length, "ContentRange": header}
    if body == b"bcd":
        assert [b async for b in originals.read(KEY, 1, 3)] == [b"bcd"]
    else:
        with pytest.raises(OSError):
            _ = [b async for b in originals.read(KEY, 1, 3)]
    s3.get_object.assert_called_once_with(Bucket="sealed", Key=KEY, Range="bytes=1-3")
    assert stream.closed


async def test_preflight_failure_before_http_headers_and_close_on_early_client_exit(store):
    originals, s3 = store
    stream = BytesIO()
    s3.get_object.return_value = {"Body": stream, "ContentLength": 2, "ContentRange": "bytes 0-1/2"}
    with pytest.raises(OSError):
        await originals.open_range(KEY, 0, 1)
    assert stream.closed
    payload = b"01234567" * 50_000
    for mode in ("headers", "cancel", "complete"):
        stream = BytesIO(payload)
        s3.get_object.return_value = {
            "Body": stream,
            "ContentLength": len(payload),
            "ContentRange": f"bytes 0-{len(payload) - 1}/{len(payload)}",
        }
        ready = await originals.open_range(KEY, 0, len(payload) - 1)
        if mode == "headers":
            await ready.close()
        elif mode == "cancel":
            assert await anext(ready) == payload[: 256 * 1024]
            await ready.aclose()
        else:
            assert b"".join([p async for p in ready]) == payload
        assert stream.closed
