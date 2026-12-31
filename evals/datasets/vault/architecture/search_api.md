---
title: "Search API"
date: 2026-01-28
doc_timestamp: 2026-01-28
privacy_level: standard
tags: [architecture, retrieval, search]
---

# Search API

## Overview
The **Search API** executes hybrid lexical (`FTS5` BM25) plus dense vector retrieval fused via
Reciprocal Rank Fusion (`k = 60`). External clients access it through [[api_v2_gateway|API v2
Gateway]] on port `8765`.

## Dependencies
Search API depends on [[reranker_service|Reranker Service]] to cross-encode the top-30 RRF
candidates down to the final top-K evidence blocks returned to synthesis.

## Retrieval Contract
- Computes RRF rank entropy and top-1/top-2 reranker score margin on every query for
  uncertainty-calibrated routing.
- Supports bi-temporal filters `active_only` (default `true`) and `as_of` ISO timestamps.
- Rejects vectors with mismatched dimensions using error code `ERR_VECTOR_DIM_422`.
- See [[vector_dim_mismatch|Vector Dimension Mismatch Runbook]] and
  [[bitemporal_paper_notes|Bi-Temporal GraphRAG Notes]].
