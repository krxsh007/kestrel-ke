---
title: "JWT Clock Skew Runbook"
date: 2026-01-27
doc_timestamp: 2026-01-27
privacy_level: standard
tags: [runbook, auth, jwt]
---

# JWT Clock Skew Runbook

## Symptom
Clients suddenly receive HTTP 401 with code `ERR_JWT_SKEW_401` from [[auth_gateway|Auth
Gateway]] right after container migration or laptop wake-from-sleep.

## Diagnosis
1. Compare local host clock against UTC pool servers using `chronyc tracking`.
2. Inspect the rejected token's `iat` and `nbf` claims against `--skew-leeway-sec=30`.
3. Confirm [[token_signer|Token Signer]] is publishing a fresh `kid` from [[hsm_keyring|HSM
   Keyring]].

## Resolution
- Force NTP step sync (`chronyc makestep`) and retry the token exchange.
- Do not permanently raise skew leeway above 60 seconds.
