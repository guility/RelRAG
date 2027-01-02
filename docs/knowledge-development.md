# Local knowledge-base development

[compose.knowledge.yaml](../compose.knowledge.yaml) builds the API, migrations,
storage initialization and worker from the repository Dockerfile. The gateway
is the only host port. The default Compose project for legacy users is unchanged.

* PostgreSQL A owns the catalogue and durable jobs. B is a physical standby.
  The one-shot setup waits for the named synchronous connection before starting
  the API. The worker probes B before publishing an immutable generation on A.
  Ordinary reindexing never promotes the standby.
* SeaweedFS Enterprise 4.59 runs in trial mode. Its named volume holds the
  cluster identity and data across stops. Check trial status before use and
  arrange a supported storage configuration before expiry. Retain the project
  name, volumes and secrets. Never recreate a cluster to renew the trial.
* LiteLLM exposes the storage and search routes in
  [the gateway example](../scripts/knowledge/litellm.yaml). The proxy has its
  own database. S3 credentials stay inside the storage and RelRAG services.
* The deterministic local hashing provider exercises plumbing. Use a separately
  evaluated embedding model for relevance measurements.

## Start a dedicated stack

Use Docker Compose v2. The build requires network access to the configured
registries. Runtime containers use an internal network. Generate development
secrets once in a private file outside the build context. The commands below
refuse to overwrite an existing file.

```sh
export KB_ENV="$HOME/.config/relrag/knowledge.env"
mkdir -p "$(dirname "$KB_ENV")"
python3 - <<'PY'
import os
import secrets

os.umask(0o077)
with open(os.environ["KB_ENV"], "x", encoding="utf-8") as config:
    for key in ("PG_PASSWORD", "PROXY_PASSWORD", "S3_ADMIN_SECRET", "S3_SECRET",
                "DEDUP_SECRET", "OBO_SECRET", "PROXY_KEY"):
        prefix = "sk-" if key == "PROXY_KEY" else ""
        config.write(f"KB_{key}={prefix}{secrets.token_hex(32)}\n")
PY
```

For subsequent sessions set `KB_ENV` to the same path and run these commands
from the repository root. Set `KB_LITELLM_IMAGE` to a locally approved pinned
image when using a custom LiteLLM build. The example targets 1.103.1.

```sh
docker compose --env-file "$KB_ENV" -f compose.knowledge.yaml config --quiet
docker compose --env-file "$KB_ENV" -f compose.knowledge.yaml build relrag-api
docker compose --env-file "$KB_ENV" -f compose.knowledge.yaml up -d --wait
docker compose --env-file "$KB_ENV" -f compose.knowledge.yaml ps -a
docker compose --env-file "$KB_ENV" -f compose.knowledge.yaml exec -T postgres \
  psql -U postgres -d relrag -c 'SELECT application_name,state,sync_state FROM pg_stat_replication'
docker compose --env-file "$KB_ENV" -f compose.knowledge.yaml exec -T reader \
  psql -U postgres -d relrag -c 'SELECT pg_is_in_recovery()'
```

Expect `relrag_reader | streaming | sync`, a reader in recovery, a healthy API,
a running worker, and successful exits for `enable-sync`, `s3-policy` and
`init-storage`. A reader first joins using a base backup, then reuses its
standby data directory on restart. A missing standby signal stops reader
startup. If replication is interrupted, restore the configured reader before
attempting writes. Do not disable synchronous replication to clear a backlog.

Set `RELRAG_SYNC_STANDBY_NAME` to the physical standby's unique replication
application name when using `RELRAG_READER_DATABASE_URL`. This profile uses
`relrag_reader`. RelRAG requires an active synchronous sender and verifies
the standby's flushed WAL position. The serving path checks replay separately.
The database role needs visibility of the writer's replication statistics.
In single-node development omit both variables. That mode provides only local
PostgreSQL durability.

## Connect a local adapter

The gateway base URL is `http://127.0.0.1:4000/relrag`. Set `KB_GATEWAY_PORT`
to choose a different loopback port. Check `GET /v1/capabilities` on this
base URL with a gateway credential and a signed per-user assertion. The
adapter must supply `X-Pass-X-RelRAG-OBO` on every request, including Vector
Store searches. The isolated example uses the local gateway master key for
bootstrap. Provision a dedicated limited client key for any shared gateway.
Keep signing material in a trusted server process. Never place the gateway
key or the signing secret in browser code. An unauthenticated request must
fail. Verify the deployment's forwarding of multipart bodies, `Range`,
`If-None-Match`, `If-Match` and `Idempotency-Key` against the
[compatibility profile](compatible-api/relrag-compatible-api.md).

The opt-in publication suite in
[tests/e2e/test_knowledge_publication.py](../tests/e2e/test_knowledge_publication.py)
requires a test runner with the test dependencies, access to the dedicated
writer, physical reader and S3 endpoint, and the worker environment. Set
`RELRAG_TEST_KNOWLEDGE=1` only on a disposable local stack. Each test creates
its own schemas and unique object keys. Delayed visibility is simulated by
a restricted view on the actual standby. The suite leaves WAL replay running.

## Admission and publication

Enable `RELRAG_COMPATIBLE_API=true` on both the API and the worker.
`RELRAG_COMPATIBLE_DOMAIN` defaults to `public`. Both processes must select
the same configured storage domain. Keep the legacy routes and existing
memberships during rollout. The flag does not import client-owned catalogues.
Use the returned operation ID to follow each version to publication.

| Setting | Default | Scope |
| --- | ---: | --- |
| `RELRAG_S3_MAX_OBJECT_MB` | 100 | Maximum original size in MiB |
| `RELRAG_KB_TRANSFERS` | 8 | Concurrent uploads per API process |
| `RELRAG_KB_DOWNLOADS` | 4 | Concurrent downloads per API process, maximum 6 |
| `RELRAG_KB_PUBLISHER_TRANSFERS` | 4 | Active reservations per subject and domain |
| `RELRAG_KB_QUEUE_LIMIT` | 10000 | Unpublished jobs per domain |
| `RELRAG_KB_QUEUE_BYTES` | 4294967296 | Pending original bytes per domain |
| `RELRAG_KB_WORKERS` | 2 | Publisher concurrency per worker process, maximum 8 |

Queue budgets apply to outstanding work. Plan persistent storage separately.
After a retryable failure reuse the same command key and payload. Reconcile
the operation status before issuing a different replacement. During reader
pressure the worker reduces parallelism to one, then increases it gradually
after healthy checks. A stalled or unavailable standby can delay writes.
Search still needs the writer for current grants and the publication manifest.
With either check unavailable, expect an explicit error. Reindexing switches
the generation within the existing database pair. Physical promotion needs
an independently planned and fenced maintenance procedure.

## Stop and resume

```sh
docker compose --env-file "$KB_ENV" -f compose.knowledge.yaml stop
docker compose --env-file "$KB_ENV" -f compose.knowledge.yaml up -d --wait
```

Use the same secrets when resuming. Preserve all named volumes. Keep gateway
access and the local PostgreSQL administrator role limited to this isolated
development environment.
