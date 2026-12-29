"""Configuration for the two physically separate S3 domains."""

import os
from dataclasses import dataclass
from urllib.parse import urlsplit
from uuid import UUID


@dataclass(frozen=True)
class S3DomainConfig:
    name: str
    endpoint_url: str
    access_key: str
    secret_key: str
    ingress_bucket: str
    blob_bucket: str
    collection_id: str
    dedup_secret: bytes
    kafka_topic: str


def load_domain_configs() -> list[S3DomainConfig]:
    """Load any configured public/confidential S3 domain from environment."""
    configs: list[S3DomainConfig] = []
    for name in ("public", "confidential"):
        prefix = f"RELRAG_{name.upper()}_"
        endpoint = os.getenv(prefix + "S3_ENDPOINT", "").strip()
        if not endpoint:
            continue
        required = {
            "access_key": os.getenv(prefix + "S3_ACCESS_KEY", ""),
            "secret_key": os.getenv(prefix + "S3_SECRET_KEY", ""),
            "ingress_bucket": os.getenv(prefix + "INGRESS_BUCKET", "relrag-ingress"),
            "blob_bucket": os.getenv(prefix + "BLOB_BUCKET", "relrag-blobs"),
            "collection_id": os.getenv(prefix + "COLLECTION_ID", ""),
            "dedup_secret": os.getenv(prefix + "DEDUP_SECRET", ""),
            "kafka_topic": os.getenv(prefix + "KAFKA_TOPIC", f"relrag-{name}-events"),
        }
        missing = [key for key, value in required.items() if not value]
        if missing:
            raise ValueError(f"Missing {name} S3 ingestion settings: {', '.join(missing)}")
        buckets = {required["ingress_bucket"], required["blob_bucket"]}
        collection_id = str(UUID(required["collection_id"]))
        secret = required["dedup_secret"].encode("utf-8")
        if len(buckets) != 2 or len(secret) < 32:
            raise ValueError("Each domain requires separate buckets and a 32-byte deduplication secret")
        for other in configs:
            same_host = urlsplit(endpoint).hostname == urlsplit(other.endpoint_url).hostname
            if same_host and buckets.intersection((other.ingress_bucket, other.blob_bucket)):
                raise ValueError("S3 domains cannot share buckets on one host")
            if collection_id == other.collection_id or secret == other.dedup_secret:
                raise ValueError("S3 domains require independent collections and deduplication secrets")
        configs.append(
            S3DomainConfig(
                name=name,
                endpoint_url=endpoint,
                access_key=required["access_key"],
                secret_key=required["secret_key"],
                ingress_bucket=required["ingress_bucket"],
                blob_bucket=required["blob_bucket"],
                collection_id=collection_id,
                dedup_secret=secret,
                kafka_topic=required["kafka_topic"],
            )
        )
    return configs


def kafka_bootstrap_servers() -> str:
    return os.getenv("RELRAG_S3_KAFKA_BOOTSTRAP", "redpanda:9092")


def kafka_group_id() -> str:
    return os.getenv("RELRAG_S3_KAFKA_GROUP_ID", "relrag-s3-inbox-v1")
