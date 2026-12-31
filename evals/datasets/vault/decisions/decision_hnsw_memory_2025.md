---
title: "HNSW Memory Index"
date: 2025-02-15
doc_timestamp: 2025-02-15
privacy_level: standard
authority_weight: 1.0
status: "superseded"
tags: [decision, retrieval, vectors]
---

# HNSW Memory Index

## Decision
We adopt **HNSW Memory Index** as the in-process dense vector search store for local prototypes
of Kestrel.

## Rationale
- Sub-5 ms approximate nearest-neighbor lookup for fewer than 25,000 chunks.
- Zero external database daemon required on developer laptops.

## Drawbacks
- Full RAM residency pushes process memory past 1.8 GB on large vaults.
- Index rebuilds stall startup and lack ACID consistency with SQLite `blocks`.
