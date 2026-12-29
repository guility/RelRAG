"""Check both search envelopes at the HTTP boundary, before database access."""

from unittest.mock import AsyncMock
from uuid import uuid4

import falcon.asgi
import pytest
from falcon.testing import TestClient
from tests.api.conftest import AuthBypassMiddleware

from relrag.application.use_cases.search.hybrid_search import HybridSearchResult
from relrag.domain.exceptions import PermissionDenied
from relrag.interfaces.api.resources.search import SearchResource
from relrag.interfaces.api.resources.vector_store_search import VectorStoreSearchResource

INDEX = "00000000-0000-0000-0000-000000000001"
VECTOR = f"/v1/vector_stores/{INDEX}/search"
NATIVE = f"/v1/collections/{INDEX}/search"


@pytest.fixture
def search():
    service = AsyncMock()
    service.execute.return_value = [
        HybridSearchResult(
            chunk_id=uuid4(),
            pack_id=uuid4(),
            document_id=uuid4(),
            content="Result",
            score=0.5,
            vector_score=0.5,
            fts_score=0.0,
            trigram_score=0.0,
            document_title="Example",
            metadata={},
            location={"type": "pdf_page", "page": 2},
        )
    ]
    app = falcon.asgi.App(middleware=[AuthBypassMiddleware()])
    app.add_route("/v1/vector_stores/{vector_store_id}/search", VectorStoreSearchResource(service))
    app.add_route("/v1/collections/{collection_id}/search", SearchResource(service))
    return TestClient(app), service.execute


@pytest.mark.parametrize("path", [VECTOR, NATIVE])
@pytest.mark.parametrize("mode", ["hybrid", "vector", "fts", "trigram"])
def test_query_options_do_not_change_scope(search, path, mode):
    client, execute = search
    options = {"retrieval_mode": mode, "use_query_instruction": False}
    if path == VECTOR:
        options = {"ranking_options": {"relrag": options}}
    body = {"query": "text", "filters": {"knowledge_id": "kb"}, **options}
    assert client.simulate_post(path, json=body).status_code == 200
    request = execute.await_args.args[1]
    assert request.retrieval_mode == mode
    assert request.use_query_instruction is False
    assert request.filters == {"knowledge_id": "kb"}


@pytest.mark.parametrize("path", [NATIVE, VECTOR])
@pytest.mark.parametrize("ef_search", [40, 100, 250, 500, 1000])
def test_explicit_hnsw_breadth_is_forwarded_without_changing_scope(search, path, ef_search):
    client, execute = search
    options = {"ef_search": ef_search}
    if path == VECTOR:
        options = {"ranking_options": {"relrag": options}}
    filters = {"knowledge_id": "kb"}
    body = {"query": "text", "filters": filters, **options}
    response = client.simulate_post(path, json=body)
    assert response.status_code == 200
    request = execute.await_args.args[1]
    assert request.ef_search == ef_search
    assert request.candidate_limit == 100 and request.filters == filters
    key, field = ("data", "attributes") if path == VECTOR else ("results", "metadata")
    assert "ef_search" not in response.json[key][0][field]  # No confirmation from storage yet.
    execute.return_value[0].metadata["ef_search"] = ef_search
    metadata = client.simulate_post(path, json=body).json[key][0][field]
    assert metadata["ef_search"] == ef_search and metadata["knowledge_id"] == "kb"


@pytest.mark.parametrize("path", [NATIVE, VECTOR])
@pytest.mark.parametrize("trace", [False, True])
def test_search_trace_is_explicit(search, path, trace):
    client, execute = search
    options = {"trace_search": trace}
    if path == VECTOR:
        options = {"ranking_options": {"relrag": options}}
    if trace:
        execute.return_value[0].metadata["relrag_trace_ms"] = '{"total":1.25}'
    response = client.simulate_post(path, json={"query": "text", **options})
    assert response.status_code == 200
    assert execute.await_args.args[1].trace_search is trace
    key, field = ("data", "attributes") if path == VECTOR else ("results", "metadata")
    metadata = response.json[key][0][field]
    assert metadata.get("relrag_trace_ms") == ('{"total":1.25}' if trace else None)


@pytest.mark.parametrize(
    ("path", "options"),
    [
        (NATIVE, {}),
        (VECTOR, {}),
        (VECTOR, {"ranking_options": None}),
        (VECTOR, {"ranking_options": {"ranker": "auto"}}),
    ],
)
def test_default_hybrid_with_instruction(search, path, options):
    client, execute = search
    assert client.simulate_post(path, json={"query": "text", **options}).status_code == 200
    request = execute.await_args.args[1]
    assert request.retrieval_mode == "hybrid"
    assert request.use_query_instruction is True
    assert request.candidate_limit == 100
    assert request.ef_search is None
    assert request.trace_search is False


@pytest.mark.parametrize("path", [NATIVE, VECTOR])
@pytest.mark.parametrize(
    "options",
    [
        {"retrieval_mode": "unknown"},
        {"retrieval_mode": []},
        {"use_query_instruction": "false"},
        {"use_query_instruction": 1},
        {"use_query_instruction": None},
        {"ef_search": 39},
        {"ef_search": 1001},
        {"ef_search": "100"},
        {"ef_search": 250.0},
        {"ef_search": True},
        {"ef_search": None},
        {"trace_search": 1},
        {"trace_search": "true"},
        {"trace_search": None},
    ],
)
def test_invalid_query_options(search, path, options):
    client, execute = search
    if path == VECTOR:
        options = {"ranking_options": {"relrag": options}}
    assert client.simulate_post(path, json={"query": "text", **options}).status_code == 400
    execute.assert_not_awaited()


@pytest.mark.parametrize("ranking", [[], {"relrag": None}, {"relrag": {"filters": {}}}])
def test_bad_ranking_extension(search, ranking):
    client, execute = search
    body = {"query": "text", "ranking_options": ranking}
    assert client.simulate_post(VECTOR, json=body).status_code == 400
    execute.assert_not_awaited()


def test_vector_filename_takes_priority_over_embedded_title(search):
    client, execute = search
    execute.return_value[0].metadata["source_file_name"] = "trial.pdf"
    response = client.simulate_post(VECTOR, json={"query": "find text"})
    assert response.json["data"][0]["filename"] == "trial.pdf"
    assert client.simulate_post(NATIVE, json={"query": "find text"}).json["results"][0][
        "document_title"
    ] == "Example"


@pytest.mark.parametrize("options", [{}, {"max_num_results": None}, {"max_num_results": 3}])
def test_litellm_comparison_filter_and_optional_limit(search, options):
    client, execute = search
    scope = str(uuid4())
    response = client.simulate_post(
        VECTOR,
        json={
            "query": "find text",
            "filters": {"type": "eq", "key": "knowledge_id", "value": scope},
            **options,
        },
    )
    assert response.status_code == 200
    request = execute.await_args.args[1]
    assert request.limit == (options.get("max_num_results") or 10)
    assert request.filters == {"knowledge_id": {"eq": scope}}
    attrs = response.json["data"][0]["attributes"]
    assert attrs["knowledge_id"] == scope and attrs["location"]["page"] == 2


@pytest.mark.parametrize("path", [VECTOR, NATIVE])
@pytest.mark.parametrize("scope", ["kb", {"eq": "kb"}, {"one_of": ["kb"]}])
def test_native_filter_preserves_all_constraints(search, path, scope):
    client, execute = search
    filters = {
        "knowledge_id": scope,
        "external_ref_id": {"eq": "file-2"},
        "active": True,
        "year": {"gte": 2020, "lte": 2025},
        "type": "trial",
        "key": "phase",
        "value": {"one_of": ["I", "II"]},
    }
    response = client.simulate_post(path, json={"query": "find text", "filters": filters})
    assert response.status_code == 200
    assert execute.await_args.args[1].filters == filters
    row = (
        response.json["data"][0]["attributes"]
        if path == VECTOR
        else response.json["results"][0]["metadata"]
    )
    assert row["knowledge_id"] == "kb"


@pytest.mark.parametrize("path", [VECTOR, NATIVE])
@pytest.mark.parametrize(
    "filters",
    [
        [],
        "invalid",
        {"knowledge_id": {}},
        {"knowledge_id": {"eq": " "}},
        {"knowledge_id": {"one_of": []}},
        {"knowledge_id": {"eq": "kb", "one_of": ["other"]}},
        {"knowledge_id": {"gte": "kb"}},
        {"knowledge_id": "kb", "external_ref_id": {"lte": "file"}},
        {"knowledge_id": "kb", "external_ref_id": {"eq": " "}},
        {"knowledge_id": "kb", "external_ref_id": {"one_of": ["ok", False]}},
        {"status": {"unknown": "not-for-errors"}},
    ],
)
def test_invalid_filter_never_becomes_unscoped_search(search, path, filters):
    client, execute = search
    response = client.simulate_post(path, json={"query": "text", "filters": filters})
    assert response.status_code == 400
    assert "filter" in response.json["error"] and "not-for-errors" not in response.text
    execute.assert_not_awaited()


@pytest.mark.parametrize(
    "filters",
    [
        {"type": "eq", "key": "knowledge_id"},
        {"type": "eq", "key": "knowledge_id", "value": None},
        {"type": "eq", "key": "knowledge_id", "value": "kb", "status": "other"},
        {"type": "ne", "key": "knowledge_id", "value": "kb"},
        {"type": "or", "filters": []},
    ],
)
def test_bad_vector_comparison_is_rejected(search, filters):
    client, execute = search
    response = client.simulate_post(VECTOR, json={"query": "text", "filters": filters})
    assert response.status_code == 400 and "filter" in response.json["error"]
    execute.assert_not_awaited()


def test_native_does_not_interpret_comparison_syntax(search):
    client, execute = search
    filters = {"type": "eq", "key": "phase", "value": "III"}
    response = client.simulate_post(NATIVE, json={"query": "text", "filters": filters})
    assert response.status_code == 200
    assert execute.await_args.args[1].filters == filters


@pytest.mark.parametrize("filters", [{"type": "eq"}, {"key": "knowledge_id"}, {"value": "x"}])
def test_single_property_is_not_a_comparison(search, filters):
    client, execute = search
    response = client.simulate_post(VECTOR, json={"query": "text", "filters": filters})
    assert response.status_code == 200
    assert execute.await_args.args[1].filters == filters


@pytest.mark.parametrize("path", [VECTOR, NATIVE])
def test_malformed_json_and_invalid_id_do_not_expose_input(search, path):
    client, execute = search
    malformed = client.simulate_post(
        path, body='{"not-for-errors":', headers={"Content-Type": "application/json"}
    )
    assert malformed.status_code == 400 and malformed.json["error"] == "Invalid request body"
    unknown = client.simulate_post(path.replace(INDEX, "not-for-errors"), json={"query": "text"})
    assert unknown.status_code == 400 and "not-for-errors" not in unknown.text
    execute.assert_not_awaited()


@pytest.mark.parametrize("path,field", [(VECTOR, "max_num_results"), (NATIVE, "limit")])
@pytest.mark.parametrize("value", [False, True, 0, 101, "not-for-errors"])
def test_invalid_count_is_not_defaulted(search, path, field, value):
    client, execute = search
    response = client.simulate_post(path, json={"query": "find text", field: value})
    assert response.status_code == 400
    assert field in response.json["error"] and "not-for-errors" not in response.text
    execute.assert_not_awaited()


@pytest.mark.parametrize("path", [VECTOR, NATIVE])
def test_bad_request_and_empty_results_are_distinct_from_denial(search, path):
    client, execute = search
    for body, expected in [({"query": " "}, "query"), ([], "object")]:
        response = client.simulate_post(path, json=body)
        assert response.status_code == 400 and expected in response.json["error"]
    execute.assert_not_awaited()
    execute.return_value = []
    assert client.simulate_post(path, json={"query": "find text"}).status_code == 200
    execute.side_effect = PermissionDenied("private reason")
    denied = client.simulate_post(path, json={"query": "find text"})
    assert denied.status_code == 403 and "private" not in denied.text
