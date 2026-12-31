---
title: "Ledger Compression - LZ4 Codec"
date: 2026-02-01
doc_timestamp: 2026-02-01
privacy_level: standard
authority_weight: 1.5
status: "proposed"
tags: [decision, storage, compression]
---

# Ledger Compression - LZ4 Codec

## Decision
We choose **LZ4** frame compression for archived WAL segments emitted by [[wal_compactor|WAL
Compactor]]. Avoid Zstd compression on hot compaction workers because higher CPU cost slows
checkpointing.

## Rationale
- Achieves 680 MB/s single-core compression throughput with minimal CPU saturation.
- Keeps compaction latency inside the 5-second `ERR_WAL_BUSY_504` budget.
