---
title: "Vector Dimension Mismatch Runbook"
date: 2026-01-31
doc_timestamp: 2026-01-31
privacy_level: standard
tags: [runbook, vectors, embeddings]
---

# Vector Dimension Mismatch Runbook

## Symptom
Startup or incremental ingestion fails with `ERR_VECTOR_DIM_422` when the loaded embedding model
output width differs from `index_metadata.embedding_dim`.

## Root Cause
Typically triggered when switching between a 384-d model (`bge-small-en-v1.5`) and a 768-d model
(`bge-base-en-v1.5`) without rebuilding the `sqlite-vec` table.

## Resolution
1. Run `ke reindex --dim-check` to inspect the active manifest in [[model_registry|Model
   Registry]].
2. Either revert `embedding_model` to the 384-d default per
   [[decision_embedder_bge_2026|BGE-Small-en-v1.5 Embedder]], or run a full atomic rebuild with
   `ke reindex --rebuild-vectors`.
