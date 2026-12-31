---
title: "Bi-Temporal GraphRAG Paper Notes"
date: 2026-02-17
doc_timestamp: 2026-02-17
privacy_level: standard
tags: [research, paper, bitemporal]
---

# Bi-Temporal GraphRAG Paper Notes

## Source Paper
Reading summary of `papers/bitemporal_graphrag.pdf` (`RFC-0244`), detailing bi-temporal
knowledge graphs for evolving engineering vaults.

## Key Mechanisms
- Separates valid time (`valid_from`, `valid_to`) from transaction/ingestion time
  (`ingested_at`) so point-in-time `as_of` queries remain reproducible.
- Pairs Reciprocal Rank Fusion (`k = 60`) with authority-weighted graph expansion to outperform
  naive vector RAG on multi-hop temporal benchmarks by +18–25 points Recall@5.
- Uses zero-LLM `DEPENDS_ON` reverse BFS to compute blast radius in under 20 ms.
