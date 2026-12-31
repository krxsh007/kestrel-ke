---
title: "PyMuPDF Fast Parser"
date: 2026-03-15
doc_timestamp: 2026-03-15
privacy_level: standard
authority_weight: 2.0
status: "accepted"
tags: [decision, ingestion, pdf]
---

# PyMuPDF Fast Parser

## Decision
Replace **Docling** with **PyMuPDF** instead of Docling as the default PDF ingestion parser
(`PyMuPDF 1.24`). Docling remains strictly optional behind a feature flag.

## Rationale
- Parses standard technical PDFs in under 45 ms per document with under 80 MB incremental RAM.
- Preserves the sub-1.2 GB daemon memory ceiling across `cpu_lite` laptops.
- Corrupt PDFs fail deterministically into `ingestion_errors` without crashing the watcher.
- Supersedes [[decision_docling_2025|Docling Heavy Parser]].
