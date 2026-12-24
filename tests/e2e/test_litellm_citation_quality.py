"""Read-only retrieval checks. Set RELRAG_TEST_CASES to a local JSON file path.

Pass an array of five objects with knowledge_id, external_ref_id (Open WebUI
file ID), filename, query, marker and location. Use one case per format below.
For example, location is {"page": 2} or {"sheet": "Data", "range": "A7:B7"}.
Use the same store, gateway and delegated credentials as test_litellm_vector_store.
Run with pytest -s for metrics. Only ranks, formats and timings are reported.
"""

import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from unicodedata import normalize

import openai
import pytest

pytestmark = pytest.mark.e2e

# The five controls each have exactly one expected passage.
TARGETS = {
    ".html": ("text_block", {"block"}),
    ".pdf": ("pdf_page", {"page"}),
    ".doc": ("docx_paragraph", {"paragraph"}),
    ".docx": ("docx_table_row", {"row"}),
    ".xlsx": ("spreadsheet_range", {"sheet", "range"}),
}


def _text(value):
    return " ".join(normalize("NFC", value).split())


def _rank(hits, case, kind):
    rank = None
    seen = set()
    for i, hit in enumerate(hits, 1):
        attrs = hit.attributes or {}
        ref = attrs.get("external_ref_id")
        chunk = attrs.get("chunk_id")
        if (
            attrs.get("knowledge_id") != case["knowledge_id"]
            or not ref
            or not chunk
            or (ref, chunk) in seen
            or not hit.file_id
            or hit.file_id != attrs.get("document_id")
            or not hit.filename
            or hit.filename != attrs.get("source_file_name")
        ):
            pytest.fail(f"{kind} result {i} has invalid scope or identity")
        seen.add((ref, chunk))
        if ref != case["external_ref_id"]:
            continue
        loc = attrs.get("location")
        if isinstance(loc, str):
            loc = json.loads(loc)
        if (
            isinstance(loc, dict)
            and loc.get("version") == 1
            and loc.get("type") == kind
            and case["location"].items() <= loc.items()
            and normalize("NFC", hit.filename) == normalize("NFC", case["filename"])
            and _text(case["marker"]) in _text(" ".join(part.text for part in hit.content))
        ):
            rank = rank or i
    return rank


def test_litellm_citation_quality():
    path = os.getenv("RELRAG_TEST_CASES")
    if not path:
        pytest.skip("requires a local file of citation controls")
    cases = json.loads(Path(path).read_text(encoding="utf-8"))
    formats = [Path(case["filename"]).suffix.lower() for case in cases]
    assert sorted(formats) == sorted(TARGETS)
    for ext, case in zip(formats, cases, strict=True):
        assert all(
            case[key].strip() for key in ("knowledge_id", "external_ref_id", "query", "marker")
        )
        assert case["location"].keys() == TARGETS[ext][1]

    measurements = {}
    with openai.OpenAI(
        api_key=os.environ["RELRAG_TEST_LITELLM_KEY"],
        base_url=os.environ["RELRAG_TEST_LITELLM_URL"],
        max_retries=0,
        timeout=40,
    ) as client:
        for ext, case in zip(formats, cases, strict=True):
            scope = {"type": "eq", "key": "knowledge_id", "value": case["knowledge_id"]}
            start = perf_counter()
            try:
                page = client.vector_stores.search(
                    vector_store_id=os.environ["RELRAG_TEST_STORE_ID"],
                    query=case["query"],
                    filters=scope,
                    max_num_results=5,
                    extra_headers={"X-API-Key": os.environ["RELRAG_TEST_OBO"]},
                )
            except openai.APIError as exc:
                pytest.fail(
                    f"{ext} search failed: {type(exc).__name__} {getattr(exc, 'status_code', '')}",
                    pytrace=False,
                )
            ms = round((perf_counter() - start) * 1000, 1)
            if len(page.data) > 5:
                pytest.fail("Gateway ignored max_num_results")
            rank = _rank(page.data, case, TARGETS[ext][0])
            measurements[ext] = {"rank": rank, "ms": ms}

    ranks = [m["rank"] for m in measurements.values()]
    print(
        json.dumps(
            {
                "cases": measurements,
                "precision@1": ranks.count(1) / len(ranks),
                "recall@5": sum(bool(r) for r in ranks) / len(ranks),
                "mrr@5": round(sum(1 / r for r in ranks if r) / len(ranks), 4),
                "median_ms": median(m["ms"] for m in measurements.values()),
            }
        )
    )
    assert None not in ranks, measurements
