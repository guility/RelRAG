"""The retrieval unit must identify the cited rows, including after retries."""

import io
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from openpyxl import Workbook

from relrag.infrastructure.document_parsers.registry import parse_file
from relrag.infrastructure.embedding.openai_provider import OpenAIEmbeddingProvider


def test_sheet_and_row_are_not_inferred_from_first_chunk_character():
    from relrag.application.use_cases.document.source_locations import anchored_chunks

    w = Workbook()
    w.active.append(["Instructions"])
    sheet = w.create_sheet("VARIABLES")
    sheet.append(["Name", "Method", "Metric"])
    sheet.append(["ANI", "Supervised Learning", "Accuracy"])
    sheet.append(["AGI", None, "Recall"])
    data = io.BytesIO()
    w.save(data)
    parsed = parse_file(data.getvalue(), "paper.xlsx")
    texts, locations = anchored_chunks(parsed.text, parsed.source_segments, lambda text: [text])
    i = next(i for i, text in enumerate(texts) if "ANI" in text)
    assert "Instructions" not in texts[i] and "AGI" not in texts[i]
    assert locations[i]["sheet"] == "VARIABLES"
    assert locations[i]["range"] == "A2:C2"
    assert locations[i + 1]["range"] == "A3:C3"


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("a.txt", b"Title\n\nSecond line"),
        ("a.md", b"# Title\n\nSecond line"),
        ("a.htm", b"<body><p>Title</p><p>Second line</p></body>"),
        ("a.eml", b"Subject: Title\n\nSecond line"),
        (
            "a.fb2",
            b"<FictionBook><body><section><p>Title</p><p>Second line</p></section></body></FictionBook>",
        ),
    ],
)
def test_block_coordinates_are_bound_to_text(name, data):
    parsed = parse_file(data, name)
    assert parsed.source_segments
    segment = parsed.source_segments[-1]
    assert parsed.text[segment.start : segment.end].endswith("Second line")
    assert segment.location["block"] >= 2


@pytest.mark.asyncio
async def test_bounded_batches_preserve_input_order():
    provider = OpenAIEmbeddingProvider("http://localhost", "test", "test")

    async def fake(**kwargs):
        values = kwargs["input"]
        assert len(values) <= 32
        return SimpleNamespace(
            data=[
                SimpleNamespace(index=i, embedding=[float(values[i])])
                for i in reversed(range(len(values)))
            ]
        )

    provider._client.embeddings.create = AsyncMock(side_effect=fake)
    assert await provider.embed(list(map(str, range(67)))) == [[float(i)] for i in range(67)]


def test_seaweed_filer_version_matches_object_api():
    from relrag.infrastructure.s3_ingestion.protobuf_event import parse_filer_s3_path

    prefix = "/buckets/b/x.versions/"
    assert parse_filer_s3_path(prefix + "v_" + "a" * 32) == ("b", "x", "a" * 32)
    assert parse_filer_s3_path(prefix + "v_custom") == ("b", "x", "v_custom")


@pytest.mark.asyncio
async def test_repeated_indices_are_retried_in_smaller_batches():
    provider = OpenAIEmbeddingProvider("http://localhost", "test", "giga-embeddings")

    async def fake(**kw):
        return SimpleNamespace(
            data=[
                SimpleNamespace(index=i % 2, embedding=[float(v)])
                for i, v in enumerate(kw["input"])
            ]
        )

    provider._client.embeddings.create = AsyncMock(side_effect=fake)
    assert await provider.embed(list(map(str, range(8)))) == [[float(i)] for i in range(8)]


def test_paged_tool_read_keeps_the_second_identical_row():
    from relrag.application.use_cases.document.source_locations import passages_in_window

    rows = [
        (
            i,
            f"Sheet!A{i}:C{i}\nrepeat",
            {"type": "spreadsheet_range", "sheet": "Sheet", "range": f"A{i}:C{i}"},
        )
        for i in [1, 2]
    ]
    found = list(passages_in_window("repeat\nrepeat", rows, 7, 12))
    assert len(found) == 1 and found[0]["chunk_id"] == "2" and found[0]["content"] == "repea"


def test_compound_search_keeps_late_quoted_passage_and_identifiers():
    from relrag.infrastructure.persistence.postgres.chunk_repository import _knowledge_terms

    phrases, terms = _knowledge_terms(
        '“first document” «second slide» "two extra" «three extra» «800+ тыс. запросов» NCT06533527 CLASMOD-AI'
    )
    assert "800+ тыс. запросов" in phrases
    assert "NCT06533527" in terms and "CLASMOD-AI" in terms


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [None, 429, 503])
async def test_model_failure_is_not_an_empty_embedding_batch(status):
    import httpx
    from openai import APIStatusError, APITimeoutError

    from relrag.infrastructure.embedding.openai_provider import EmbeddingsUnavailable

    req = httpx.Request("POST", "http://localhost/v1/embeddings")
    failure = (
        APITimeoutError(request=req)
        if status is None
        else APIStatusError("busy", response=httpx.Response(status, request=req), body=None)
    )
    provider = OpenAIEmbeddingProvider("http://localhost", "test", "giga-embeddings")
    provider._client.embeddings.create = AsyncMock(
        side_effect=[
            failure,
            SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[0.5] * 1024)]),
        ]
    )
    with pytest.raises(EmbeddingsUnavailable):
        await provider.embed(["query"])
    assert len((await provider.embed(["query"]))[0]) == 1024


@pytest.mark.asyncio
@pytest.mark.parametrize("reindex", [False, True])
async def test_publication_requires_the_same_source_version_and_hash(reindex):
    from uuid import uuid4

    from relrag.application.use_cases.document.load_document import IndexSource
    from relrag.infrastructure.persistence.postgres.unit_of_work import PostgresUnitOfWork

    source = IndexSource(uuid4(), "version-1", b"a" * 32)
    operation = AsyncMock(return_value=SimpleNamespace(fetchone=AsyncMock(return_value=None)))
    uow = PostgresUnitOfWork(None)
    uow._conn = SimpleNamespace(execute=operation)
    doc_id = uuid4()
    with pytest.raises(ValueError, match="superseded"):
        await uow.publish_extraction(source, uuid4(), doc_id, reindex=reindex)
    sql, args = operation.await_args.args
    assert "source_version_id=%s" in sql and "content_sha256=%s" in sql
    assert args[-4:] == (
        source.version,
        source.digest,
        "ready" if reindex else "pending",
        doc_id if reindex else None,
    )
