---
title: "Session Storage - Redis Cluster"
date: 2026-02-01
doc_timestamp: 2026-02-01
privacy_level: standard
authority_weight: 1.5
status: "proposed"
tags: [decision, auth, sessions]
---

# Session Storage - Redis Cluster

## Decision
We select **Redis Cluster** (port `6379`) for authoritative session state and instant
revocation. Avoid stateless JWT cookies because compromised sessions cannot be revoked
immediately before expiry.

## Rationale
- Immediate logout and enterprise SSO backchannel revocation meet compliance audits.
- Stores per-session risk telemetry with sub-millisecond in-memory reads.
