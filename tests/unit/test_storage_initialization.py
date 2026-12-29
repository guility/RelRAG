"""Initialization must be repeatable and must never weaken bucket version policy."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from botocore.exceptions import ClientError

from relrag.infrastructure.s3_ingestion import bootstrap, init_storage


def test_bootstrap_keeps_grants_and_collection_classification(monkeypatch):
    for key in ("PUBLIC_CONFIG_ID", "PUBLIC_COLLECTION_ID", "CONFIDENTIAL_CONFIG_ID", "CONFIDENTIAL_COLLECTION_ID"):
        monkeypatch.delenv("RELRAG_" + key, raising=False)
    settings = SimpleNamespace(database_url="stub", embedding_model="test", embedding_dimensions=1024)
    monkeypatch.setattr(bootstrap, "get_settings", lambda: settings)
    connect = MagicMock()
    monkeypatch.setattr(bootstrap.psycopg, "connect", connect)
    bootstrap.bootstrap()
    bootstrap.bootstrap()
    calls = connect.return_value.__enter__.return_value.execute.call_args_list
    assert len(calls) == 8 and calls[:4] == calls[4:]
    assert all("ON CONFLICT (id) DO NOTHING" in call.args[0] for call in calls)
    assert "'public'" in calls[2].args[0] and calls[2].args[1][0] == bootstrap.PUBLIC_COLLECTION_ID
    assert "'confidential'" in calls[3].args[0] and calls[3].args[1][0] == bootstrap.CONFIDENTIAL_COLLECTION_ID


@pytest.fixture
def bucket(monkeypatch):
    domain = SimpleNamespace(ingress_bucket="ingress", blob_bucket="objects")
    s3 = Mock()
    monkeypatch.setattr(init_storage, "load_domain_configs", lambda: [domain])
    monkeypatch.setattr(init_storage, "_make_client", lambda _: s3)
    monkeypatch.setattr(init_storage.time, "sleep", Mock())
    s3.get_bucket_versioning.return_value = {}
    return s3


def test_create_missing_and_retry_without_enabling_blob_versioning(bucket):
    missing = ClientError({"Error": {"Code": "NoSuchBucket"}}, "HeadBucket")
    bucket.head_bucket.side_effect = [RuntimeError("temporary"), missing, None, None, None]
    init_storage.initialize()
    init_storage.initialize()
    bucket.create_bucket.assert_called_once_with(Bucket="ingress")
    assert bucket.put_bucket_versioning.call_count == 2
    for call in bucket.put_bucket_versioning.call_args_list:
        assert call.kwargs == {"Bucket": "ingress", "VersioningConfiguration": {"Status": "Enabled"}}


@pytest.mark.parametrize("denied", [True, False])
def test_initializer_reports_invalid_or_inaccessible_storage(bucket, denied):
    if denied:
        bucket.head_bucket.side_effect = ClientError({"Error": {"Code": "AccessDenied"}}, "HeadBucket")
    else:
        bucket.get_bucket_versioning.return_value = {"Status": "Enabled"}
    with pytest.raises(RuntimeError, match="Timed out") as failure:
        init_storage.initialize()
    assert isinstance(failure.value.__cause__, ClientError if denied else RuntimeError)
    bucket.create_bucket.assert_not_called()


def test_entrypoints(monkeypatch):
    from runpy import run_path

    import relrag.config
    from relrag.infrastructure.s3_ingestion import config

    connect = MagicMock()
    monkeypatch.setattr(bootstrap.psycopg, "connect", connect)
    monkeypatch.setattr(relrag.config, "get_settings", lambda: SimpleNamespace(
        database_url="stub", embedding_model="test", embedding_dimensions=1024
    ))
    loader = Mock(return_value=[])
    monkeypatch.setattr(config, "load_domain_configs", loader)
    run_path(bootstrap.__file__, run_name="__main__")
    run_path(init_storage.__file__, run_name="__main__")
    connect.assert_called_once_with("stub")
    loader.assert_called_once()
