---
title: "sqlite-vec Disk Index"
date: 2026-02-15
doc_timestamp: 2026-02-15
privacy_level: standard
authority_weight: 2.0
status: "accepted"
tags: [decision, retrieval, vectors]
---

# sqlite-vec Disk Index

## Decision
Replace **HNSW Memory Index** with **sqlite-vec** instead of HNSW Memory Index for local dense
vector storage. We choose `sqlite-vec 0.1.6` backed by durable float32 BLOB tables and a
pure-NumPy cosine fallback.

## Rationale
- Co-locates vectors in the same SQLite WAL transaction as `blocks` and `blocks_fts`,
  eliminating orphan embeddings.
- Cuts idle memory footprint by 68% while maintaining p95 search latency under 25 ms on 100k
  blocks.
- Supersedes [[decision_hnsw_memory_2025|HNSW Memory Index]].
