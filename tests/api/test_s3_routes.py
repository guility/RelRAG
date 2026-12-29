"""Exercise production route registration, without opening a network connection."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from falcon.testing import TestClient

from relrag import main
from relrag.config import Settings
from relrag.infrastructure.s3_ingestion.worker import S3IngestionWorker


@pytest.mark.parametrize(
    "method,path",
    [
        ("GET", "/v1/external/files/example"),
        ("DELETE", "/v1/collections/example/s3/files"),
        ("PUT", "/v1/collections/example/s3/files"),
    ],
)
def test_s3_route_rejects_unrelated_methods(monkeypatch, method, path):
    settings = Settings(_env_file=None, embedding_provider="hashing", keycloak_client_secret="")
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(main, "create_pool", lambda *_: AsyncMock())
    response = TestClient(main.create_relrag_app()).simulate_request(method=method, path=path)
    assert response.status_code == 405


@pytest.mark.parametrize(
    "ingress,blobs,invalid",
    [("Enabled", None, False), (None, None, True), ("Enabled", "Enabled", True)],
)
def test_versioning_is_only_for_ingress(ingress, blobs, invalid):
    worker = object.__new__(S3IngestionWorker)
    worker.domain = SimpleNamespace(ingress_bucket="incoming", blob_bucket="objects")
    worker.s3 = Mock()
    worker.s3.get_bucket_versioning.side_effect = lambda Bucket: {
        "Status": {"incoming": ingress, "objects": blobs}[Bucket]
    }
    if invalid:
        with pytest.raises(RuntimeError, match="version"):
            worker._verify_buckets()
    else:
        worker._verify_buckets()
