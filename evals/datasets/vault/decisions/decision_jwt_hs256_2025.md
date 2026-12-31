---
title: "HS256 Symmetric JWT"
date: 2025-05-15
doc_timestamp: 2025-05-15
privacy_level: standard
authority_weight: 1.0
status: "superseded"
tags: [decision, security, jwt]
---

# HS256 Symmetric JWT

## Decision
We adopt **HS256 Symmetric JWT** signing inside [[auth_gateway|Auth Gateway]] using a shared
HMAC secret distributed to verifier services.

## Rationale
- Minimal CPU overhead and trivial integration across Python and Go services.
- Adequate for early single-tenant staging environments in 2025.

## Drawbacks
- Any downstream verifier possessing the shared secret can also forge tokens.
- Rotating the HMAC key requires coordinated restarts across every consumer.
