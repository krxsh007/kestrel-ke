---
title: "Event Bus"
date: 2026-02-08
doc_timestamp: 2026-02-08
privacy_level: standard
tags: [architecture, data, messaging]
---

# Event Bus

## Overview
The **Event Bus** is a partitioned append-only log carrying domain events between producers and
downstream consumers such as [[analytics_pipeline|Analytics Pipeline]].

## Dependencies
Event Bus depends on [[ledger_store|Ledger Store]] to persist offset checkpoints, consumer group
leases, and exactly-once deduplication keys.

## Throughput and Guarantees
- Partitions scale to 32 shards with monotonic per-tenant sequence numbers.
- Producer retries are bounded by idempotency keys expiring after 72 hours.
- Consumers lagging by more than 50,000 offsets trigger backpressure alerts and rate-limit error
  `ERR_RATE_QUOTA_429`.
