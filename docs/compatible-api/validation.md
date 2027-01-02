# Local validation of the 0.2.0 draft

This report covers one implementation and the [Open WebUI adapter](https://github.com/guility/open-webui/pull/1).
The [specification](relrag-compatible-api.md), [schema](relrag-compatible-api.openapi.yaml)
and [client](../../tests/compatible/README.md) can also be used independently.

## What changed for clients

| Previous failure | Check |
| --- | --- |
| A legitimate Vector Store search returned 401 through the gateway | Forward a signed subject through LiteLLM on both routes. Confirm owner and viewer hits, then revoke the viewer and check denial. |
| Original bytes depended on the UI | Accept the original with indexing paused. Compare exact bytes, conditional reads and ranges before publication. Reattach from a fresh client without S3 settings. |
| A private Vector Store response could be cached | Check `Cache-Control: private, no-store` on search responses including errors, with and without binary preference. |
| A multi-string query silently lost its second string | Reject arrays at the single-query boundary with 400. The adapter issues separate searches for multiple queries and retries the set once on a generation change. |
| A native result lost its element link | Compare both citation envelopes, reopen a saved result, and verify version, element and coordinates with a current reader grant. |

## Test boundaries

* The RelRAG unit, API and health run passed 927 tests. A separate run passed
  68 tests across the three `test_knowledge_*.py` E2E modules and
  `tests/unit/test_knowledge_originals.py`. The latter module overlaps the
  first run. Line coverage was 1,149/1,149 statements in
  `application.knowledge`, `infrastructure.knowledge` and
  `interfaces.api.resources.knowledge`. This figure excludes older modules,
  migrations and the client.
* All 112 schema examples matched their expected acceptance or rejection.
  Validated 131 live responses via the Open WebUI router and 132 via LiteLLM,
  covering all 20 HTTP operations on each path. Tests included both storage
  lifecycle and search, ordered batches, replayed requests, failed updates,
  retention, restoration and access changes. A JSON proxy can normalize repeated
  keys. Validate raw input at the first trusted endpoint. The adapter and
  direct API both reject duplicates.
* A physical PostgreSQL standby was paused at WAL replay with replication
  still flushing. Forty searches through Open WebUI kept the prior generation
  until replay resumed. The replacement waited for publication. The old
  receipt became superseded after the switch. Fault tests also use isolated
  schemas to delay selected writes, interrupt the worker and check cleanup.
* In a separate migration test, 10,000 synthetic bindings in schema 022 were
  backfilled through 023 and indexed with 024. A new object from SeaweedFS
  was published by the worker. Exact vector, full-text and hybrid searches
  all returned that 10,001st pack first. The initial 10,000 rows were
  prepared with SQL. This test measures correctness only.
* Chromium, Nginx, Keycloak and two test users exercised the workspace,
  Test Query, a saved citation, a direct link with a URL prefix, highlighting,
  download and revocation in open tabs. The assistant message was synthetic.
  A separate render used real retrieval, element resolution through LiteLLM
  and the DOCX generator with a synthetic chat history. It checked the
  selected paragraph and hyperlink, excluded adjacent and untrusted chat text,
  and rejected a repeat after revocation.

## Concurrent publication

Each run used two producers with 64 TXT files each, 256 bytes and 16 KiB
per stream respectively. Total input was 1,064,960 bytes per run.
Two readers checked an existing citation while a control version was
reindexed. Each route had warmup, 100 baseline reads, a variable number of
concurrent reads and 100 post-publication reads. See the
[load client](../../tests/compatible/load.py) for the assertions.

| Entry point | Search | During, n | Baseline p95 ms | During p50 ms | During p95 ms | During p99 ms | After p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Open WebUI ASGI | Native | 131 | 48.75 | 59.23 | 98.71 | 117.38 | 52.80 |
| Open WebUI ASGI | Vector Store | 132 | 46.88 | 57.56 | 100.36 | 121.90 | 51.59 |
| LiteLLM | Native | 127 | 25.14 | 46.73 | 97.51 | 147.51 | 61.21 |
| LiteLLM | Vector Store | 126 | 24.85 | 47.36 | 87.42 | 125.68 | 61.04 |

No failed searches in 1,316 timed requests. All 256 markers were found
at rank one in the intended version. The readers observed 59 and 54
generations respectively. Acceptance to first observed publication at p95
was 522.14 ms and 526.42 ms, including polling. The two runs were sequential
with a growing database. Do not infer proxy overhead from their difference.

A wider observation window included both runs and control operations.
Across 131 approximately one-second PostgreSQL samples the queue reached
eight jobs and the oldest pending job reached 0.67 s. At most 15 database
connections and one lock waiter were sampled. No deadlocks were recorded.
Flush-to-replay lag peaked at 9,032 bytes and returned to zero. No retired
objects were awaiting cleanup at the end. Sampling can miss shorter spikes.

## Reproduction and limits

Use an isolated development environment following the
[stack guide](../knowledge-development.md). With the test runner configured
for that environment, run the [HTTP checks](../../tests/compatible/README.md)
and `python -m tests.compatible load --files 64 --reads 100`.
Set `RELRAG_TEST_DISPOSABLE=yes` and `RELRAG_TEST_KNOWLEDGE=1` only in
a test instance. Run the database tests with the API, worker, S3 and both
PostgreSQL instances available.

The run used local application images with the candidate source mounted
read-only, a persistent SeaweedFS Enterprise trial, PostgreSQL 18 with pgvector,
and a local LiteLLM gateway. The public Compose example was configuration
checked separately. The load client supplied synthetic users at the ASGI
boundary. Browser login was exercised separately. Deterministic 1,024-dimensional
hashing embeddings check identity, routing and exact markers. Relevance with
a production embedding model, sustained capacity, large binary transfers,
database promotion and an automatic migration of older client-owned bases
are outside these measurements.
