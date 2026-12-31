---
title: "Billing API"
date: 2026-01-18
doc_timestamp: 2026-01-18
privacy_level: standard
tags: [architecture, commerce, backend]
---

# Billing API

## Overview
The **Billing API** orchestrates subscription lifecycle transitions, metered usage aggregation,
and invoice finalization on the Atlas Platform. Upstream traffic arrives from
[[checkout_frontend|Checkout Frontend]] and [[api_v2_gateway|API v2 Gateway]].

## Dependencies
- Billing API depends on [[auth_gateway|Auth Gateway]] to validate caller bearer tokens, tenant
  scopes, and revocation status before authorizing any charge.
- Billing API depends on [[ledger_store|Ledger Store]] to commit double-entry journal rows
  atomically inside serializable transactions.

## SLA and Limits
- Target availability is 99.95% monthly with p99 write latency under 180 ms.
- Batch metering runs every 60 seconds with `--batch-limit=500` records per flush.
- Emits billing audit events tagged with `RFC-0208` correlation headers.
