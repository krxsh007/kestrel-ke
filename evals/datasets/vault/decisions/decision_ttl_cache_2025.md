---
title: "TTL-Only Cache"
date: 2025-06-15
doc_timestamp: 2025-06-15
privacy_level: standard
authority_weight: 1.0
status: "superseded"
tags: [decision, caching, retrieval]
---

# TTL-Only Cache

## Decision
We adopt **TTL-Only Cache** with a fixed 30-minute expiration window for semantic query response
caching.

## Rationale
- Cuts repeated local and cloud LLM synthesis calls by 40% during bursty reading sessions.
- Simple key-value storage using cosine similarity >= 0.94 on query embeddings.

## Drawbacks
- Ingesting a brand-new contradicting note does not evict prior cached answers until the
  30-minute TTL expires.
- Serves stale recommendations after rapid ADR edits in active repositories.
