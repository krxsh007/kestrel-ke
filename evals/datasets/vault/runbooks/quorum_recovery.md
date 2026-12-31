---
title: "Quorum Split Recovery Runbook"
date: 2026-01-26
doc_timestamp: 2026-01-26
privacy_level: standard
tags: [runbook, postgres, ha]
---

# Quorum Split Recovery Runbook

## Symptom
Failover halts and [[ledger_store|Ledger Store]] emits `ERR_QUORUM_SPLIT_409` after a network
partition isolates two availability zones.

## Recovery Procedure
1. Fence the minority leader immediately before promoting the quorum replica on port `5432`.
2. Compare LSN positions across all three replicas and verify `quorum_timeout_ms`
   (`--quorum-timeout-ms=3500`).
3. Confirm replication slot lag drops to zero and check [[decision_postgres16_2026|PostgreSQL 16
   Ledger Engine]] health via `pg_stat_io`.

## Escalation
- Page the primary storage on-call engineer if split-brain divergence exceeds 128 MB of WAL.
