---
title: "PostgreSQL 16 Ledger Engine"
date: 2026-01-15
doc_timestamp: 2026-01-15
privacy_level: standard
authority_weight: 2.0
status: "accepted"
tags: [decision, database, postgres]
---

# PostgreSQL 16 Ledger Engine

## Decision
Replace **PostgreSQL 15** with **PostgreSQL 16** instead of PostgreSQL 15 for
[[ledger_store|Ledger Store]]. We standardize on **Postgres 16** across all production clusters
effective 2026-01-15.

## Rationale
- Parallel logical replication apply cuts catch-up lag by 3.1x after failover.
- `pg_stat_io` telemetry eliminates blind spots in WAL buffer contention debugging.
- Direct upgrade reduces `ERR_QUORUM_SPLIT_409` recovery duration from 11 minutes to 3 minutes.

## Rollout
- Legacy [[decision_postgres15_2025|PostgreSQL 15 Ledger Engine]] clusters complete blue-green
  cutover in Q1 2026.
- Connection pooling stays on port `5432` with PgBouncer transaction mode enabled.
