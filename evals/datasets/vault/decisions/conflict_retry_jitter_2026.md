---
title: "Retry Policy - Exponential Jitter"
date: 2026-02-01
doc_timestamp: 2026-02-01
privacy_level: standard
authority_weight: 1.5
status: "proposed"
tags: [decision, resilience, retry]
---

# Retry Policy - Exponential Jitter

## Decision
We adopt **exponential jitter backoff** (100 ms base, factor 2, full jitter, cap 2,000 ms) for
all internal RPC retries. Avoid fixed-interval retries because synchronized retry waves amplify
outages.

## Rationale
- Prevents thundering-herd collapse during downstream restarts on [[ledger_store|Ledger Store]]
  and [[reranker_service|Reranker Service]].
- Standardizes retry middleware behavior with OpenTelemetry retry span annotations.
