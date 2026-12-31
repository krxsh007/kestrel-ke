---
title: "SQLite WAL Contention Runbook"
date: 2026-01-24
doc_timestamp: 2026-01-24
privacy_level: standard
tags: [runbook, sqlite, wal]
---

# SQLite WAL Contention Runbook

## Symptom
Write operations return `ERR_WAL_BUSY_504` when the SQLite WAL file grows beyond 64 MB or an
unclosed reader transaction blocks [[wal_compactor|WAL Compactor]].

## Immediate Mitigation
1. Confirm the single serialized async writer queue depth via `ke stats --verbose`.
2. Verify `PRAGMA busy_timeout = 5000;` and `--wal-autocheckpoint=1000` are active.
3. Run a passive checkpoint first; escalate to `PRAGMA wal_checkpoint(TRUNCATE);` only when zero
   long-running snapshots exist.

## Prevention
- Never hold SQLite read cursors open across awaited network or LLM inference calls.
- Archive old telemetry rows weekly to keep write transactions under 15 ms.
