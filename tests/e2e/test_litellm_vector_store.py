"""Read-only check from an OpenAI SDK consumer, without the Open WebUI client.

Use a dedicated test gateway and a short-lived user assertion issued by a trusted
service. Set RELRAG_TEST_LITELLM_URL (including /v1) to opt in. The chosen query
must find the named file in the specified knowledge base.
"""

import os
from unicodedata import normalize

import openai
import pytest

pytestmark = pytest.mark.e2e


def test_litellm_scoped_search_and_errors():
    endpoint = os.getenv("RELRAG_TEST_LITELLM_URL")
    if not endpoint:
        pytest.skip("requires a dedicated LiteLLM test gateway")

    store_id = os.environ["RELRAG_TEST_STORE_ID"]
    knowledge_id = os.environ["RELRAG_TEST_KNOWLEDGE_ID"]
    filename = os.environ["RELRAG_TEST_FILENAME"]
    query = os.environ["RELRAG_TEST_QUERY"]
    scope = {"type": "eq", "key": "knowledge_id", "value": knowledge_id}
    delegated = {"X-API-Key": os.environ["RELRAG_TEST_OBO"]}
    with openai.OpenAI(
        api_key=os.environ["RELRAG_TEST_LITELLM_KEY"],
        base_url=endpoint,
        max_retries=0,
        timeout=40,
    ) as client:
        search = client.vector_stores.search
        with pytest.raises(openai.AuthenticationError) as missing_user:
            search(vector_store_id=store_id, query=query, filters=scope)
        assert missing_user.value.status_code == 401

        with pytest.raises(openai.BadRequestError) as invalid:
            search(
                vector_store_id=store_id,
                query=query,
                filters=scope,
                max_num_results=-1,
                extra_headers=delegated,
            )
        assert invalid.value.status_code == 400

        # Omission of max_num_results must work even when LiteLLM forwards null.
        page = search(vector_store_id=store_id, query=query, filters=scope, extra_headers=delegated)
        assert 0 < len(page.data) <= 10
        found = False
        for hit in page.data:
            attrs = hit.attributes
            assert attrs["knowledge_id"] == knowledge_id
            assert hit.file_id == attrs["document_id"]
            assert attrs["chunk_id"] and attrs["external_ref_id"] and attrs["location"]
            assert hit.content[0].text
            assert hit.filename == attrs["source_file_name"]
            if normalize("NFC", hit.filename) == normalize("NFC", filename):
                found = True
        assert found, "expected source file missing from the scoped search"
