---
title: "ONNX Runtime"
date: 2026-02-02
doc_timestamp: 2026-02-02
privacy_level: standard
tags: [architecture, ml, runtime]
---

# ONNX Runtime

## Overview
The **ONNX Runtime** execution layer runs quantized embedding and cross-encoder graphs locally
with zero cloud dependency. [[reranker_service|Reranker Service]] executes its scoring graphs
directly inside ONNX Runtime worker pools.

## Dependencies
ONNX Runtime depends on [[model_registry|Model Registry]] to resolve verified model manifests,
SHA-256 checksums, and quantization metadata at startup.

## Runtime Configuration
- Pinned to `ONNX Runtime 1.19` with `OMP_NUM_THREADS=4` for predictable laptop CPU usage.
- Keeps peak resident memory below 1.2 GB by lazily unloading idle reranker sessions after 600
  seconds.
- Uses CoreML execution provider when available on Apple Silicon, falling back cleanly to
  `CPUExecutionProvider`.
