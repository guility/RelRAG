# ADR-0001. Independent knowledge bases and read generations

## Status

Accepted design. The [compatibility profile](../compatible-api/relrag-compatible-api.md)
defines the external contract. Implementations must verify the profile before
advertising it.

## Context

A client can go offline while uploading a batch. Read permission can change
while a file is being indexed or while an old generation is still visible on a
read replica. An acknowledgement from the object store alone cannot establish
which version is searchable.

## Decision

RelRAG owns the catalogue, access rules, versions, original bytes and
publication state. Interfaces delegate the authenticated identity. Machine
publishers use distinct service subjects. Upgrades keep the legacy collection
and external file routes until existing memberships and citations are reconciled.

* Check the actual upload stream, seal a unique immutable object and commit the
  version, membership and work together before acknowledging acceptance.
  A retry is scoped to the subject, knowledge base and operation. Validate the
  expected version and binding revision again at commit.
* Retain the previous publication during processing. Resolve the exact file,
  source version and element on every citation read. Recheck access for
  conditional responses and range requests.
* Build and probe each candidate through the configured reader before switching
  the published generation and receipts in one writer transaction. Readers
  retain their generation while ranking and reading evidence. Apply current
  exclusions before limiting candidates.
* A primary and physical standby may separate catalogue writes from search.
  Synchronous durability and reader visibility are different checks. A planned
  database role change requires fencing, draining and a verified replica.
  Ordinary reindexing changes the generation without promoting a database.
* After the last membership disappears, retain the file for the configured
  period (45 days by default). Only a current editor of that knowledge base may
  restore the binding before expiry. Delete by unique object incarnation.
  The client never receives a storage credential.

## Consequences

An unconfirmed write can require a retry. A stalled replica, storage outage or
unverifiable access must produce an explicit error. Search, admission,
publication and garbage collection require separate budgets and measurements.
The development storage profile uses SeaweedFS Enterprise under its trial
terms. Preserve cluster identity and data across restarts and check the
[deployment conditions](https://www.seaweedfs.com/docs/deploy/) before use.
