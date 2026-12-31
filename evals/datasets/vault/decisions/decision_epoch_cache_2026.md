---
title: "Epoch-Safe DAG Cache"
date: 2026-06-15
doc_timestamp: 2026-06-15
privacy_level: standard
authority_weight: 2.0
status: "accepted"
tags: [decision, caching, retrieval]
---

# Epoch-Safe DAG Cache

## Decision
Replace **TTL-Only Cache** with **Epoch-Safe DAG Cache** instead of TTL-Only Cache (`RFC-0215`).
Every cached answer stores `corpus_epoch`, `graph_epoch`, `cited_block_hashes_json`, and
`cited_entity_ids_json`.

## Rationale
- Any committed block delta or graph edge mutation bumps the epoch atomically and guarantees
  zero stale-cache hits on contradicting notes.
- Preserves high cache hit rates for read-heavy sessions while remaining strictly provenance-safe.
- Supersedes [[decision_ttl_cache_2025|TTL-Only Cache]].
