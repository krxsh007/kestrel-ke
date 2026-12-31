---
title: "API v1 Gateway"
date: 2025-02-10
doc_timestamp: 2025-02-10
privacy_level: standard
tags: [architecture, api, legacy, v1]
---

# API v1 Gateway

## Overview
**API v1** (`API v1 Gateway`) is the legacy HTTP gateway specified in `RFC-0142`. It served
initial prototype clients on loopback port `8764` without bi-temporal filtering or split-trust
headers.

## Deprecation Status
- Frozen for new features since 2025-11-01; sunset scheduled for 2026-09-30.
- Uses static API key headers instead of `Bearer` 256-bit loopback tokens.
- Missing `X-Corpus-Epoch` validation can cause stale read responses across rapid edits
  (`ERR_EPOCH_DRIFT_412`).
- Migrate all integrations to [[api_v2_gateway|API v2 Gateway]] (`RFC-0208`, port `8765`).
