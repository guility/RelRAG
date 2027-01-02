from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from relrag.infrastructure.permission.permission_checker import RelRAGPermissionChecker
from relrag.infrastructure.persistence.postgres.chunk_repository import (
    _build_property_filter_conditions,
)


def _checker_for(*, classification, readable=(), public_indexes=()):
    uow = SimpleNamespace(
        collections=SimpleNamespace(
            get_search_classification=AsyncMock(return_value=classification),
            list_public_search_indexes=AsyncMock(return_value=list(public_indexes)),
        ),
        permissions=SimpleNamespace(list_readable_collections=AsyncMock(return_value=list(readable))),
    )

    @asynccontextmanager
    async def factory():
        yield uow

    return RelRAGPermissionChecker(factory), uow


@pytest.mark.asyncio
async def test_public_search_scope_is_only_the_requested_public_index() -> None:
    public_id = uuid4()
    other_public_id = uuid4()
    checker, uow = _checker_for(classification="public", public_indexes=(other_public_id,))

    assert await checker.resolve_search_scope("subject", public_id) == [public_id]
    uow.permissions.list_readable_collections.assert_not_awaited()
    uow.collections.list_public_search_indexes.assert_not_awaited()


@pytest.mark.asyncio
async def test_confidential_scope_requires_read_and_adds_public_indexes() -> None:
    confidential_id = uuid4()
    public_id = uuid4()
    checker, _ = _checker_for(
        classification="confidential",
        readable=((confidential_id, "confidential"),),
        public_indexes=(public_id,),
    )

    assert await checker.resolve_search_scope("subject", confidential_id) == [
        confidential_id,
        public_id,
    ]


@pytest.mark.asyncio
async def test_confidential_scope_fails_closed_without_read_grant() -> None:
    confidential_id = uuid4()
    checker, uow = _checker_for(classification="confidential")

    assert await checker.resolve_search_scope("subject", confidential_id) == []
    uow.collections.list_public_search_indexes.assert_not_awaited()


@pytest.mark.asyncio
async def test_deleted_or_unknown_collection_has_no_search_scope() -> None:
    checker, _ = _checker_for(classification=None)

    assert await checker.resolve_search_scope("subject", uuid4()) == []


def test_knowledge_id_filter_matches_logical_file_membership_in_scoped_collection() -> None:
    collection_id = uuid4()

    conditions, params = _build_property_filter_conditions(
        {"knowledge_id": {"eq": "open-webui-knowledge-id"}},
        [collection_id],
    )

    assert len(conditions) == 1
    assert "FROM logical_file lf" in conditions[0]
    assert "lf.collection_id = ANY(%s)" in conditions[0]
    assert "OpenWebUI-Knowledge-Ids" in conditions[0]
    assert params == [[collection_id], ["open-webui-knowledge-id"], ["open-webui-knowledge-id"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("classification", ["public", "confidential"])
async def test_anonymous_requires_explicit_grant_and_never_fans_out(classification):
    wanted = uuid4()
    checker, _ = _checker_for(classification=classification, public_indexes=(uuid4(),))
    assert await checker.resolve_search_scope("anonymous", wanted) == []
    checker, _ = _checker_for(
        classification=classification, readable=((wanted, classification),), public_indexes=(uuid4(),)
    )
    assert await checker.resolve_search_scope("anonymous", wanted) == [wanted]
