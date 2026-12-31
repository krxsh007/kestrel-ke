---
title: "Docling Heavy Parser"
date: 2025-03-15
doc_timestamp: 2025-03-15
privacy_level: standard
authority_weight: 1.0
status: "superseded"
tags: [decision, ingestion, pdf]
---

# Docling Heavy Parser

## Decision
We adopt **Docling** as the default PDF extraction pipeline for Kestrel document ingestion in
early 2025.

## Rationale
- Layout-aware table parsing handles multi-column academic papers cleanly.
- Produces rich markdown hierarchy suitable for chunking.

## Drawbacks
- Torch model weights exceed 2.4 GB on disk and push RSS above 3.1 GB on CPU laptops.
- First-page ingestion latency averages 4.8 seconds, blocking delta watcher throughput.
