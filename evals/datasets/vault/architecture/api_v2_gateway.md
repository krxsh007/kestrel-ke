---
title: "API v2 Gateway"
date: 2026-01-29
doc_timestamp: 2026-01-29
privacy_level: standard
tags: [architecture, api, v2]
---

# API v2 Gateway

## Overview
**API v2** (`API v2 Gateway`) is the active production HTTP and Streamable HTTP MCP gateway
defined in `RFC-0208`. It replaces [[api_v1_gateway|API v1 Gateway]] (`RFC-0142`).

## Dependencies
- API v2 Gateway depends on [[auth_gateway|Auth Gateway]] for loopback bearer authentication and
  token verification.
- API v2 Gateway depends on [[search_api|Search API]] for hybrid GraphRAG queries, traversal,
  and blast-radius endpoints.

## Interface Specifications
- Binds strictly to `127.0.0.1:8765` with auto-generated 256-bit bearer token stored with `0600`
  file permissions.
- Enforces `corpus_epoch` and `graph_epoch` ETags; mismatched conditional writes return
  `ERR_EPOCH_DRIFT_412`.
- Streams real-time events (`block_indexed`, `budget_warning`, `diff_created`) over `WS /events`.
- Exposes MCP endpoint at `http://127.0.0.1:8765/mcp` and health probe at `GET /health`.
