---
title: "Checkout Frontend"
date: 2026-01-12
doc_timestamp: 2026-01-12
privacy_level: standard
tags: [architecture, commerce, frontend]
---

# Checkout Frontend

## Overview
The **Checkout Frontend** is the customer-facing web application for Kestrel Cloud / Atlas
Platform billing flows. It renders cart totals, coupon validation, and invoice previews while
delegating all mutation operations over HTTPS to [[billing_api|Billing API]].

## Runtime Dependencies
Checkout Frontend depends on [[billing_api|Billing API]] for payment intent creation, tax
calculation, and subscription upgrades. It never touches signing keys or database tables
directly.

## Operational Controls
- Enforces an idempotency header `X-Idempotency-Key` with a 24-hour replay window.
- Retries transient HTTP 502/503 responses at most twice within a 2,500 ms client budget.
- Emits OpenTelemetry span attribute `kestrel.surface=checkout_web` for latency profiling.
- Related decisions: [[decision_api_v2_gateway|API v2 Gateway]] and
  [[decision_jwt_eddsa_2026|EdDSA Asymmetric JWT]].
