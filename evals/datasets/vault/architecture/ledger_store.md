---
title: "Ledger Store"
date: 2026-02-10
doc_timestamp: 2026-02-10
privacy_level: standard
tags: [architecture, data, storage]
---

# Ledger Store

## Overview
The **Ledger Store** is the authoritative relational persistence engine built on PostgreSQL for
financial journals, event checkpoints, and knowledge metadata. Both [[event_bus|Event Bus]] and
[[billing_api|Billing API]] depend on Ledger Store.

## Dependencies
Ledger Store depends on [[wal_compactor|WAL Compactor]] to checkpoint write-ahead log segments,
prevent WAL bloat, and preserve point-in-time recovery timelines.

## Storage Configuration
- Listens on internal VPC port `5432` with synchronous streaming replication across three
  availability zones.
- Runs on **PostgreSQL 16** per [[decision_postgres16_2026|PostgreSQL 16 Ledger Engine]]
  (replacing [[decision_postgres15_2025|PostgreSQL 15 Ledger Engine]]).
- Quorum divergence during failover raises `ERR_QUORUM_SPLIT_409`; see [[quorum_recovery|Quorum
  Split Recovery Runbook]].
