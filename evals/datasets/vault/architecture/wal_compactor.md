---
title: "WAL Compactor"
date: 2026-02-12
doc_timestamp: 2026-02-12
privacy_level: standard
tags: [architecture, data, storage]
---

# WAL Compactor

## Overview
The **WAL Compactor** executes scheduled write-ahead log truncation, SQLite WAL passive/full
checkpoints, and segment archival for [[ledger_store|Ledger Store]] and local daemon stores.

## Checkpointing Behavior
- Default automatic checkpoint threshold is `--wal-autocheckpoint=1000` pages for SQLite WAL
  stores.
- Archives compressed PostgreSQL WAL segments every 15 minutes with SHA-256 verification sidecars.
- Lock contention exceeding 5,000 ms during concurrent writes surfaces `ERR_WAL_BUSY_504`; see
  [[sqlite_wal|SQLite WAL Contention Runbook]].
