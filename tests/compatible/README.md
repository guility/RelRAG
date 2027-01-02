# Live compatible API checks

These are opt-in, stateful HTTP tests. Run from a checkout with the project dependencies
against an isolated database, a disposable bucket and two synthetic principals.
The tests create fresh private knowledge bases and use only their own files.
They leave the test data in that instance for inspection. Discard the instance
when finished. No production secrets or third-party documents are needed.

Set these parameters through your local test secret provider.

* Set `RELRAG_TEST_DISPOSABLE=yes` and `RELRAG_TEST_URL` to the API root including
  `/v1`. Use HTTPS outside loopback.
* Set `RELRAG_TEST_OWNER_SUBJECT` and `RELRAG_TEST_SECOND_SUBJECT` to the stable
  user IDs used by the authorization service. Supply corresponding short-lived
  Bearer credentials in `RELRAG_TEST_OWNER_TOKEN` and `RELRAG_TEST_SECOND_TOKEN`.
* For a LiteLLM passthrough endpoint, also supply `RELRAG_TEST_LITELLM_KEY`. The
  user tokens are then delegated assertions. Allow sufficient lifetime for
  the test, or provide fresh credentials per request through `Actor.headers`
  in a trusted test harness. The API must preserve conditional headers, multipart,
  status codes, cache policy and binary responses.

```sh
python -m tests.compatible lifecycle
python -m tests.compatible load --files 16 --reads 30
```

For optional schema validation, use a test environment with PyYAML,
`jsonschema[format]` and `openapi-spec-validator` installed. The first
command checks the 112 examples without contacting a service. The second
validates lifecycle responses against their declared operation and status.

```sh
python -m tests.compatible.schema
python -m tests.compatible lifecycle --schema
```

The lifecycle run checks the HTTP behavior in [C01–C12](../../docs/compatible-api/relrag-compatible-api.md).
It compares scoped catalogues and conditional ACL changes, repeats create and upload
commands, checks aliases, byte ranges, ordered batches, an unindexable replacement,
publication and reindex, link removal and restoration by a new editor. It compares
the two citation envelopes and verifies access denial after revocation.
The duplicate JSON key check runs at the raw boundary because a gateway can
reserialize JSON before delivery.

The load run warms both routes and records a baseline. Two producers upload
synthetic 256-byte and 16-KiB TXT files to separate knowledge bases. Meanwhile
two readers search the first base through both routes, its control file is
reindexed and a status poller follows each accepted operation. The concurrent
sample window closes once writers finish and all receipts confirm publication.
Both routes then get another fixed-size series against the larger corpus. A failure cancels
the remaining tasks. Counts, nearest-rank percentiles and wall throughput are
reported only after all receipts reach publication, every exact marker is
found in the correct version, a stable citation still resolves, and the other
principal is denied. Times include transport, authentication and polling.
Report hardware, embedding provider, concurrent work and sample size alongside
these numbers. They do not predict larger corpora or prove an availability target.

The HTTP runner does not stop services, modify clocks or manipulate replication.
For interruption and queue controls, run the opt-in
[`test_knowledge_pressure.py`](../e2e/test_knowledge_pressure.py) from the
repository root. This requires the development profile, local hashing embeddings,
isolated S3 buckets and test PostgreSQL connections. The test creates a private
schema, holds a real range response before the first byte or after its first
chunk, checks access during and after revocation, and restarts the ASGI app with
an explicit queue limit. It removes its own schema and stored objects afterward.

```sh
RELRAG_TEST_KNOWLEDGE=1 python -m pytest tests/e2e/test_knowledge_pressure.py
```

Exercise replica lag, expired retention, gateway request normalization and
worker recovery separately before claiming full conformance.
