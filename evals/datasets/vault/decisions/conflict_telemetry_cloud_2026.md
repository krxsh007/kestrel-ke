---
title: "Telemetry Export - Cloud OTLP SaaS"
date: 2026-02-01
doc_timestamp: 2026-02-01
privacy_level: standard
authority_weight: 1.5
status: "proposed"
tags: [decision, observability, telemetry]
---

# Telemetry Export - Cloud OTLP SaaS

## Decision
We standardize on **cloud OTLP SaaS export** over HTTPS port `4317` for production OpenTelemetry
traces so distributed teams share unified flamegraphs. Do not use local-only Phoenix collectors
for shared staging clusters.

## Rationale
- Eliminates laptop storage limits and retains 90 days of historical latency regressions.
- Enables automated Slack alerting when p95 retrieval exceeds 550 ms.
