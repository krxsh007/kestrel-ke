---
title: "PostgreSQL 15 Ledger Engine"
date: 2025-01-15
doc_timestamp: 2025-01-15
privacy_level: standard
authority_weight: 1.0
status: "superseded"
tags: [decision, database, postgres]
---

# PostgreSQL 15 Ledger Engine

## Decision
We adopt **PostgreSQL 15** as the primary relational engine for [[ledger_store|Ledger Store]]
and transactional billing metadata.

## Rationale
- Proven logical replication stability and mature extension support in 2025.
- Baseline read replica lag stays below 40 ms with `synchronous_commit=on`.
- Port `5432` deployment templates are already audited by platform security.

## Constraints
- Single-threaded logical replication apply limits high-burst ledger writes.
- Superseded later by [[decision_postgres16_2026|PostgreSQL 16 Ledger Engine]].
