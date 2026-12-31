---
title: "Reranker Service"
date: 2026-01-30
doc_timestamp: 2026-01-30
privacy_level: standard
tags: [architecture, retrieval, ml]
---

# Reranker Service

## Overview
The **Reranker Service** scores query-passage pairs using quantized cross-encoder models.
[[search_api|Search API]] invokes it synchronously after RRF fusion to lift precision@5 and
supply the top-1/top-2 confidence margin.

## Dependencies
Reranker Service depends on [[onnx_runtime|ONNX Runtime]] for CPU and Apple Silicon accelerated
inference.

## Hardware Profiles
- `cpu_lite` and `balanced`: `ms-marco-MiniLM-L-6-v2` (int8 quantized, batch size 16).
- `apple_silicon_high`: `bge-reranker-base` (fp16/int8 hybrid, batch size 32).
- Exceeding the 350 ms scoring deadline trips circuit-breaker error `ERR_RERANK_TIMEOUT_504` and
  falls back to raw RRF ordering.
