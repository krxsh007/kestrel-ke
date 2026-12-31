---
title: "BGE-Small-en-v1.5 Embedder"
date: 2026-04-15
doc_timestamp: 2026-04-15
privacy_level: standard
authority_weight: 2.0
status: "accepted"
tags: [decision, ml, embeddings]
---

# BGE-Small-en-v1.5 Embedder

## Decision
Replace **all-MiniLM-L6-v2** with **bge-small-en-v1.5** instead of all-MiniLM-L6-v2 as the
default `int8` quantized 384-d embedding model managed by [[model_registry|Model Registry]].

## Rationale
- Improves semantic single-hop Recall@5 by +9.4 points while keeping the exact 384-d vector width.
- Runs inside [[onnx_runtime|ONNX Runtime]] with zero extra memory overhead on CPU hardware.
- Supersedes [[decision_embedder_minilm_2025|MiniLM-L6-v2 Embedder]].
