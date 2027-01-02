#!/bin/sh
# Sourced by the official PostgreSQL entrypoint during first initialization.
echo 'host replication postgres samenet scram-sha-256' >> "$PGDATA/pg_hba.conf"
