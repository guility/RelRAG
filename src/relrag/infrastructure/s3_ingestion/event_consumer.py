"""Durably copy SeaweedFS Filer Kafka notifications into PostgreSQL."""

import asyncio
import logging
from datetime import UTC, datetime

from aiokafka import AIOKafkaConsumer, TopicPartition
from aiokafka.errors import CommitFailedError
from aiokafka.structs import OffsetAndMetadata
from psycopg_pool import AsyncConnectionPool

from relrag.infrastructure.s3_ingestion.config import (
    S3DomainConfig,
    kafka_bootstrap_servers,
    kafka_group_id,
)
from relrag.infrastructure.s3_ingestion.protobuf_event import (
    decode_event,
    parse_filer_s3_path,
)

log = logging.getLogger(__name__)


async def consume_domain_events(
    pool: AsyncConnectionPool,
    domain: S3DomainConfig,
) -> None:
    """Consume one domain topic and commit Kafka offsets after inbox commit."""
    consumer = AIOKafkaConsumer(
        domain.kafka_topic,
        bootstrap_servers=kafka_bootstrap_servers(),
        group_id=f"{kafka_group_id()}-{domain.name}",
        enable_auto_commit=False,
        auto_offset_reset="earliest",
        isolation_level="read_committed",
        max_poll_records=10,
    )
    await consumer.start()
    log.info("S3 event consumer started domain=%s topic=%s", domain.name, domain.kafka_topic)
    try:
        async for record in consumer:
            path, is_directory, event_type = decode_event(record.value, record.key)
            parsed = parse_filer_s3_path(path)
            if parsed is not None:
                bucket, object_path, version_id = parsed
                if bucket == domain.ingress_bucket:
                    while True:
                        try:
                            async with pool.connection() as conn:
                                async with conn.transaction():
                                    inserted = await conn.execute(
                                        """
                                        INSERT INTO s3_event_inbox (
                                            domain, bucket, object_path, source_version_id,
                                            event_type, is_directory, kafka_topic,
                                            kafka_partition, kafka_offset, payload, state, received_at
                                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'pending', %s)
                                        ON CONFLICT (kafka_topic, kafka_partition, kafka_offset) DO NOTHING RETURNING id
                                        """,
                                        (
                                            domain.name,
                                            bucket,
                                            object_path,
                                            version_id,
                                            event_type,
                                            is_directory,
                                            record.topic,
                                            record.partition,
                                            record.offset,
                                            record.value,
                                            datetime.now(UTC),
                                        ),
                                    )
                                    inbox = await inserted.fetchone()
                                    await conn.execute(
                                        """
                                        INSERT INTO s3_consumer_cursor (
                                            kafka_topic, kafka_partition, last_durable_offset, updated_at
                                        ) VALUES (%s, %s, %s, %s)
                                        ON CONFLICT (kafka_topic, kafka_partition) DO UPDATE
                                        SET last_durable_offset = GREATEST(
                                            s3_consumer_cursor.last_durable_offset,
                                            EXCLUDED.last_durable_offset
                                        ), updated_at = EXCLUDED.updated_at
                                        """,
                                        (
                                            record.topic,
                                            record.partition,
                                            record.offset,
                                            datetime.now(UTC),
                                        ),
                                    )
                        except Exception:
                            log.exception(
                                "Failed to persist S3 event; retrying the same record "
                                "topic=%s partition=%s offset=%s",
                                record.topic,
                                record.partition,
                                record.offset,
                            )
                            await asyncio.sleep(1)
                            continue
                        if inbox and not is_directory:
                            log.info("Index queued operation_id=s3:%s", inbox[0])
                        break

            # The database inbox and cursor are committed before Kafka advances.
            try:
                await consumer.commit(
                    {
                        TopicPartition(record.topic, record.partition): OffsetAndMetadata(
                            record.offset + 1, ""
                        )
                    }
                )
            except CommitFailedError:
                log.warning(
                    "Kafka offset commit failed after durable S3 inbox write; "
                    "the PostgreSQL inbox remains authoritative topic=%s partition=%s offset=%s",
                    record.topic,
                    record.partition,
                    record.offset,
                )
    finally:
        await consumer.stop()
