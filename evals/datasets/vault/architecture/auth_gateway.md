---
title: "Auth Gateway"
date: 2026-01-20
doc_timestamp: 2026-01-20
privacy_level: standard
tags: [architecture, security, auth]
---

# Auth Gateway

## Overview
The **Auth Gateway** terminates identity verification for internal microservices and external
API callers. Both [[billing_api|Billing API]] and [[api_v2_gateway|API v2 Gateway]] depend on
Auth Gateway for short-lived token issuance and introspection.

## Dependencies
Auth Gateway depends on [[token_signer|Token Signer]] to mint and verify EdDSA (`Ed25519`) JWT
credentials using rotating key IDs (`kid`).

## Verification Policy
- Default clock skew tolerance is 30 seconds (`--skew-leeway-sec=30`); requests beyond that
  boundary raise `ERR_JWT_SKEW_401`.
- Access tokens expire after 15 minutes; refresh tokens rotate on every exchange.
- See runbook [[jwt_clock_skew|JWT Clock Skew Runbook]] for NTP drift recovery.
- Active signing policy: [[decision_jwt_eddsa_2026|EdDSA Asymmetric JWT]] (replaces
  [[decision_jwt_hs256_2025|HS256 Symmetric JWT]]).
