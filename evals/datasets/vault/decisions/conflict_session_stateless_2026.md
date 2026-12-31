---
title: "Session Storage - Stateless JWT Cookies"
date: 2026-02-01
doc_timestamp: 2026-02-01
privacy_level: standard
authority_weight: 1.5
status: "proposed"
tags: [decision, auth, sessions]
---

# Session Storage - Stateless JWT Cookies

## Decision
We select **stateless JWT cookies** for browser session state behind [[auth_gateway|Auth
Gateway]]. Do not use Redis Cluster sessions because external state adds another failure domain
during failover.

## Rationale
- Zero network hop for session validation keeps gateway latency under 2 ms.
- Simplifies horizontal scaling across stateless regional edge nodes.
