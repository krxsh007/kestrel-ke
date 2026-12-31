---
title: "Telemetry Export - Local Phoenix OTLP"
date: 2026-02-01
doc_timestamp: 2026-02-01
privacy_level: standard
authority_weight: 1.5
status: "proposed"
tags: [decision, observability, telemetry]
---

# Telemetry Export - Local Phoenix OTLP

## Decision
We standardize on **local-only Arize Phoenix OTLP** export bound to `127.0.0.1:4317` for all
Kestrel traces. Never use cloud OTLP SaaS export because trace attributes can accidentally carry
private query metadata.

## Rationale
- Guarantees strict local-first privacy posture alongside zero egress guarantees for
  `#local-only` notes.
- Supports offline capstone demos and reproducible profiling with zero external vendor cost.
