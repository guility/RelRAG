from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from aiokafka.errors import CommitFailedError

from relrag.infrastructure.s3_ingestion import event_consumer


class _TransactionContext:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return False


class _Connection:
    def __init__(self, pool):
        self.pool = pool

    def transaction(self):
        return _TransactionContext()

    async def fetchone(self):
        return (42,)

    async def execute(self, statement, params):
        if "INSERT INTO s3_event_inbox" in statement:
            self.pool.inbox_insert_attempts += 1
            if self.pool.fail_inbox_write_attempts:
                self.pool.fail_inbox_write_attempts -= 1
                raise RuntimeError("database temporarily unavailable")
            self.pool.inbox_offsets.add((params[6], params[7], params[8]))
            return self
        elif "INSERT INTO s3_consumer_cursor" in statement:
            self.pool.cursor_offsets.add((params[0], params[1], params[2]))


class _Pool:
    def __init__(self, fail_inbox_write_attempts=0):
        self.fail_inbox_write_attempts = fail_inbox_write_attempts
        self.inbox_insert_attempts = 0
        self.inbox_offsets = set()
        self.cursor_offsets = set()

    @asynccontextmanager
    async def connection(self):
        yield _Connection(self)


class _Consumer:
    def __init__(self, record, **kwargs):
        self.record = record
        self.kwargs = kwargs
        self.yielded = 0
        self.commit_attempts = 0
        self.committed_offsets = []

    async def start(self):
        return None

    async def stop(self):
        return None

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.yielded == 2:
            raise StopAsyncIteration
        self.yielded += 1
        return self.record

    async def commit(self, offsets):
        self.commit_attempts += 1
        if self.commit_attempts == 1:
            raise CommitFailedError("consumer group rebalanced")
        self.committed_offsets.append(offsets)


class _SequenceConsumer(_Consumer):
    def __init__(self, records, **kwargs):
        super().__init__(records[0], **kwargs)
        self.records = records

    async def __anext__(self):
        if self.yielded == len(self.records):
            raise StopAsyncIteration
        record = self.records[self.yielded]
        self.yielded += 1
        return record


@pytest.mark.asyncio
async def test_durable_inbox_survives_offset_commit_rebalance_and_replay(monkeypatch):
    record = SimpleNamespace(
        value=b"\x12\x02\x10\x00",
        key=b"/buckets/relrag-ingress/probe/replay.txt",
        topic="relrag-public-events",
        partition=0,
        offset=7,
    )
    domain = SimpleNamespace(
        name="public",
        kafka_topic="relrag-public-events",
        ingress_bucket="relrag-ingress",
    )
    pool = _Pool()
    consumers = []

    def build_consumer(*_args, **kwargs):
        consumer = _Consumer(record, **kwargs)
        consumers.append(consumer)
        return consumer

    monkeypatch.setattr(event_consumer, "AIOKafkaConsumer", build_consumer)
    monkeypatch.setattr(event_consumer, "kafka_bootstrap_servers", lambda: "redpanda:9092")
    monkeypatch.setattr(event_consumer, "kafka_group_id", lambda: "relrag-s3-inbox-v1")

    await event_consumer.consume_domain_events(pool, domain)

    assert pool.inbox_insert_attempts == 2
    assert pool.inbox_offsets == {(record.topic, record.partition, record.offset)}
    assert pool.cursor_offsets == {(record.topic, record.partition, record.offset)}
    assert consumers[0].kwargs["max_poll_records"] == 10
    assert consumers[0].commit_attempts == 2
    assert len(consumers[0].committed_offsets) == 1


@pytest.mark.asyncio
async def test_inbox_write_failure_retries_before_advancing_to_later_offset(monkeypatch):
    record = SimpleNamespace(
        value=b"\x12\x02\x10\x00",
        key=b"/buckets/relrag-ingress/probe/replay.txt",
        topic="relrag-public-events",
        partition=0,
        offset=7,
    )
    later_record = SimpleNamespace(
        value=record.value,
        key=b"/buckets/relrag-ingress/probe/later.txt",
        topic=record.topic,
        partition=record.partition,
        offset=8,
    )
    domain = SimpleNamespace(
        name="public",
        kafka_topic="relrag-public-events",
        ingress_bucket="relrag-ingress",
    )
    pool = _Pool(fail_inbox_write_attempts=1)
    consumers = []

    def build_consumer(*_args, **kwargs):
        consumer = _SequenceConsumer([record, later_record], **kwargs)
        consumers.append(consumer)
        return consumer

    monkeypatch.setattr(event_consumer, "AIOKafkaConsumer", build_consumer)
    monkeypatch.setattr(event_consumer, "kafka_bootstrap_servers", lambda: "redpanda:9092")
    monkeypatch.setattr(event_consumer, "kafka_group_id", lambda: "relrag-s3-inbox-v1")

    await event_consumer.consume_domain_events(pool, domain)

    assert pool.inbox_insert_attempts == 3
    expected_offsets = {
        (record.topic, record.partition, record.offset),
        (later_record.topic, later_record.partition, later_record.offset),
    }
    assert pool.inbox_offsets == expected_offsets
    assert pool.cursor_offsets == expected_offsets
    assert consumers[0].yielded == 2
    assert consumers[0].commit_attempts == 2
    assert [next(iter(offsets.values())).offset for offsets in consumers[0].committed_offsets] == [9]
