"""Initialize the two S3 bucket roles for each local domain."""

import time

from botocore.exceptions import ClientError

from relrag.infrastructure.s3_ingestion.config import S3DomainConfig, load_domain_configs
from relrag.infrastructure.s3_ingestion.worker import _make_client


def initialize() -> None:
    domains = load_domain_configs()
    last_error: Exception | None = None
    for _attempt in range(60):
        try:
            for domain in domains:
                _initialize_domain(domain)
            return
        except Exception as exc:
            last_error = exc
            time.sleep(2)
    raise RuntimeError("Timed out initializing S3 buckets") from last_error


def _initialize_domain(domain: S3DomainConfig) -> None:
    s3 = _make_client(domain)
    for bucket in (domain.ingress_bucket, domain.blob_bucket):
        try:
            s3.head_bucket(Bucket=bucket)
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            if code not in {"404", "NoSuchBucket", "NotFound"}:
                raise
            s3.create_bucket(Bucket=bucket)
    s3.put_bucket_versioning(
        Bucket=domain.ingress_bucket,
        VersioningConfiguration={"Status": "Enabled"},
    )
    blob_versioning = s3.get_bucket_versioning(Bucket=domain.blob_bucket)
    if blob_versioning.get("Status") == "Enabled":
        raise RuntimeError(f"Content-addressed bucket {domain.blob_bucket!r} must not be versioned")


if __name__ == "__main__":
    initialize()
