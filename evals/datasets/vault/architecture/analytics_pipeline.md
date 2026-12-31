---
title: "Analytics Pipeline"
date: 2026-02-06
doc_timestamp: 2026-02-06
privacy_level: standard
tags: [architecture, data, analytics]
---

# Analytics Pipeline

## Overview
The **Analytics Pipeline** computes hourly tenant usage rollups, retrieval latency histograms,
and cost-versus-quality Pareto metrics for the Atlas Platform dashboards.

## Dependencies
Analytics Pipeline depends on [[event_bus|Event Bus]] to consume structured telemetry and
billing events at sustained throughput of 12,000 events/sec.

## Aggregation Rules
- Windowed aggregations use 5-minute tumbling windows with a 2-minute late-arrival watermark.
- Exports Prometheus scrape metrics on internal port `9090`.
- Publishes daily cost snapshots used by the budget-calibrated cascade router.
