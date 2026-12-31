---
title: "Split-Trust Privacy Paper Notes"
date: 2026-02-18
doc_timestamp: 2026-02-18
privacy_level: standard
tags: [research, paper, privacy]
---

# Split-Trust Privacy Paper Notes

## Source Paper
Reading summary of `papers/split_trust_privacy.pdf` (`RFC-0231`), formalizing pseudonymized
subgraph routing for confidential enterprise notes.

## Key Mechanisms
- Hard `#local-only` isolation aborts cloud egress unconditionally before tokenization.
- For `#confidential` queries, typed pseudonyms (`[ORG_1]`, `[PROJECT_1]`, `[METRIC_1]`,
  `[EMAIL_1]`) replace raw entities while opaque `[REF_N]` tokens mask file paths.
- Pre-egress Leakage Risk Gate aborts to local LLM whenever residual risk exceeds `0.25` or
  Shannon entropy flags an unredacted token (>= `4.2` bits/char).
