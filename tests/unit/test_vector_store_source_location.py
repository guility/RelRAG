"""Verify source coordinates survive the OpenAI-compatible search envelope."""

import asyncio
from types import SimpleNamespace
from uuid import uuid4

from relrag.interfaces.api.resources.vector_store_search import VectorStoreSearchResource


def test_vector_store_search_returns_chunk_location_in_attributes() -> None:
    collection_id, document_id, chunk_id, pack_id = (uuid4() for _ in range(4))
    location = {"version": 1, "type": "pdf_page", "page": 7}
    search_result = SimpleNamespace(
        chunk_id=chunk_id,
        pack_id=pack_id,
        document_id=document_id,
        content="Quoted passage.",
        score=0.91,
        document_title="source.pdf",
        metadata={"source_file_type": "pdf"},
        location=location,
    )

    class FakeSearch:
        async def execute(self, *_args, **_kwargs):
            return [search_result]

    class FakeRequest:
        context = SimpleNamespace(user=SimpleNamespace(user_id="reader"))

        async def get_media(self):
            return {"query": "quoted passage", "max_num_results": 3}

    response = SimpleNamespace()
    asyncio.run(
        VectorStoreSearchResource(FakeSearch()).on_post(
            FakeRequest(), response, str(collection_id)
        )
    )

    assert response.status == "200 OK"
    assert response.media["data"][0]["attributes"]["chunk_id"] == str(chunk_id)
    assert response.media["data"][0]["attributes"]["location"] == location
