---
title: "Evaluation Methodology and 4-Way Ablation"
date: 2026-02-19
doc_timestamp: 2026-02-19
privacy_level: standard
tags: [research, evals, benchmark]
---

# Evaluation Methodology and 4-Way Ablation

## Four-Way Ablation Matrix
Run with `ke eval --compare-baseline` across the 100 stratified golden Q&A pairs:
1. Naive Vector RAG (dense embeddings only)
2. Hybrid BM25 + Vector + Cross-Encoder Rerank
3. Static GraphRAG (without bi-temporal edges or privacy routing)
4. Full Kestrel Bi-Temporal Privacy-Aware Hybrid GraphRAG

## Target Thresholds
- Multi-hop Recall@5 lift: `+15%` to `+25%` over Naive Vector RAG
- MRR: `>= 0.80`
- Faithfulness (DeepEval/Ragas): `>= 0.90`
- Temporal Conflict F1: `>= 0.85`
- Blast-Radius Recall: `>= 0.95`
- Local Offload: `>= 70%`
- Privacy Leakage Rate: `0%`
