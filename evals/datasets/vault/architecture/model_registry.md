---
title: "Model Registry"
date: 2026-02-04
doc_timestamp: 2026-02-04
privacy_level: standard
tags: [architecture, ml, infra]
---

# Model Registry

## Overview
The **Model Registry** catalogs signed local ML artifacts consumed by [[onnx_runtime|ONNX
Runtime]], including embedding models, cross-encoder rerankers, and tokenizer vocabularies.

## Artifact Guarantees
- Active default embedder is `bge-small-en-v1.5` (384 dimensions, cosine normalized) per
  [[decision_embedder_bge_2026|BGE-Small-en-v1.5 Embedder]].
- Every manifest pins exact `embedding_dim`, license tag, quantization format (`int8`), and
  SHA-256 digest.
- Offline air-gapped deployments mirror manifests under `~/.kestrel/models/` and verify
  checksums before mmap loading.
- Attempting to swap to a 768-d model without reindexing triggers `ERR_VECTOR_DIM_422` via
  `--dim-check`.
