"""S3 configuration must fail before the worker acquires write permission."""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from relrag.infrastructure.s3_ingestion.config import load_domain_configs
from relrag.infrastructure.s3_ingestion.worker import S3IngestionWorker


@pytest.mark.parametrize(
    "fault", ["collection", "same_key", "short_key", "ingress", "blobs", "cross_bucket", "same_bucket", None]
)
def test_storage_domains_are_disjoint(monkeypatch, fault):
    public = str(uuid4())
    for domain in ["public", "confidential"]:
        for key, value in {
            "S3_ENDPOINT": "https://s3.example.test/",
            "S3_ACCESS_KEY": "test",
            "S3_SECRET_KEY": "test",
            "INGRESS_BUCKET": domain + "-in",
            "BLOB_BUCKET": domain + "-out",
            "COLLECTION_ID": public if domain == "public" else str(uuid4()),
            "DEDUP_SECRET": domain * 8,
        }.items():
            monkeypatch.setenv(f"RELRAG_{domain.upper()}_{key}", value)
    if fault is None:
        assert len(load_domain_configs()) == 2
        return
    key, bad = {
        "collection": ("COLLECTION_ID", public.upper()),
        "same_key": ("DEDUP_SECRET", "public" * 8),
        "short_key": ("DEDUP_SECRET", "tiny"),
        "ingress": ("INGRESS_BUCKET", "public-in"),
        "blobs": ("BLOB_BUCKET", "public-out"),
        "cross_bucket": ("INGRESS_BUCKET", "public-out"),
        "same_bucket": ("BLOB_BUCKET", "confidential-in"),
    }[fault]
    monkeypatch.setenv("RELRAG_CONFIDENTIAL_" + key, bad)
    with pytest.raises(ValueError):
        load_domain_configs()


@pytest.mark.parametrize("class_row", [None, ("public",), ("confidential",)])
async def test_worker_checks_classification_before_grant(class_row):
    @asynccontextmanager
    async def connection():
        yield session

    execute = AsyncMock()
    execute.return_value.fetchone.return_value = class_row
    session = SimpleNamespace(execute=execute, transaction=connection)
    worker = object.__new__(S3IngestionWorker)
    worker.pool = SimpleNamespace(connection=connection)
    worker.collection_id = uuid4()
    worker.domain = SimpleNamespace(name="confidential")
    if class_row == ("confidential",):
        await worker._ensure_worker_permission()
        assert "INSERT INTO permission" in execute.await_args.args[0]
    else:
        with pytest.raises(RuntimeError, match="classification"):
            await worker._ensure_worker_permission()
        assert all("INSERT" not in call.args[0] for call in execute.await_args_list)
