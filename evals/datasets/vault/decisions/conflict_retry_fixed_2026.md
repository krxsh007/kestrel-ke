---
title: "Retry Policy - Fixed Interval"
date: 2026-02-01
doc_timestamp: 2026-02-01
privacy_level: standard
authority_weight: 1.5
status: "proposed"
tags: [decision, resilience, retry]
---

# Retry Policy - Fixed Interval

## Decision
We use **fixed-interval retries** (250 ms flat delay, 3 attempts) for internal service retries
across [[billing_api|Billing API]] and [[search_api|Search API]]. Do not use exponential jitter
backoff in latency-critical request paths.

## Rationale
- Predictable worst-case tail latency of 750 ms keeps synchronous UI spinners bounded.
- Simpler incident forensics because retry timestamps align on clean 250 ms ticks.
