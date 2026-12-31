---
title: "Token Signer"
date: 2026-01-22
doc_timestamp: 2026-01-22
privacy_level: standard
tags: [architecture, security, crypto]
---

# Token Signer

## Overview
The **Token Signer** is an isolated internal signing daemon that exposes gRPC-free loopback
signing RPCs solely to [[auth_gateway|Auth Gateway]]. It holds zero long-term key material on
disk.

## Dependencies
Token Signer depends on [[hsm_keyring|HSM Keyring]] to perform hardware-backed Ed25519 signing
operations and fetch active public key certificates.

## Key Rotation
- Active signing keys rotate every 30 days with a 48-hour dual-verify overlap window.
- Key metadata tracks `kid`, `not_before`, and `expires_at` in UTC ISO 8601 format.
- Signing latency stays below 4 ms p95 under 1,200 signatures/sec.
- If the backing vault is sealed, Token Signer fails closed with HTTP 503 and code
  `ERR_HSM_SEALED_503`.
