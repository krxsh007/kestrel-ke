---
title: "EdDSA Asymmetric JWT"
date: 2026-05-15
doc_timestamp: 2026-05-15
privacy_level: standard
authority_weight: 2.0
status: "accepted"
tags: [decision, security, jwt]
---

# EdDSA Asymmetric JWT

## Decision
Replace **HS256 Symmetric JWT** with **EdDSA Asymmetric JWT** (`Ed25519`) instead of HS256
Symmetric JWT for all tokens issued by [[auth_gateway|Auth Gateway]] and [[token_signer|Token
Signer]].

## Rationale
- Private signing keys never leave [[hsm_keyring|HSM Keyring]]; verifiers cache only public keys.
- Compact 64-byte signatures verify faster than RSA-2048 while resisting side-channel leaks.
- Supersedes [[decision_jwt_hs256_2025|HS256 Symmetric JWT]].
