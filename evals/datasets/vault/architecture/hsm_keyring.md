---
title: "HSM Keyring"
date: 2026-01-25
doc_timestamp: 2026-01-25
privacy_level: standard
tags: [architecture, security, hsm]
---

# HSM Keyring

## Overview
The **HSM Keyring** is the root cryptographic trust module of the Atlas Platform, running FIPS
140-3 Level 3 hardware security modules in active-active pairs. [[token_signer|Token Signer]]
relies directly on HSM Keyring for every token signature.

## Operational Details
- Listens on internal mTLS port `8200` with hardware attestation certificates required on every
  session.
- Unsealing requires a 3-of-5 Shamir quorum; missing shares leave the cluster sealed and surface
  `ERR_HSM_SEALED_503`.
- Hardware health probes poll PKCS#11 slots every 10 seconds with a 500 ms timeout.
- Firmware upgrades must be scheduled inside the Sunday 02:00 UTC maintenance window.
