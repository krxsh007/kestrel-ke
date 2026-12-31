---
title: "MiniLM-L6-v2 Embedder"
date: 2025-04-15
doc_timestamp: 2025-04-15
privacy_level: standard
authority_weight: 1.0
status: "superseded"
tags: [decision, ml, embeddings]
---

# MiniLM-L6-v2 Embedder

## Decision
We adopt **all-MiniLM-L6-v2** as the default 384-dimensional local embedding model for Kestrel
ingestion and query encoding.

## Rationale
- Fast CPU throughput (~120 chunks/sec) and compact 90 MB download size.
- Broadly compatible with `sentence-transformers` evaluation scripts.

## Drawbacks
- Lower Recall@5 on paraphrased technical architecture questions compared to BGE-family
  retrievers.
- Weak handling of asymmetric short-query to long-passage matching.
