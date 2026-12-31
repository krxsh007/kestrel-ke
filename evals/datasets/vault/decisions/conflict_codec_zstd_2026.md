---
title: "Ledger Compression - Zstd Level 3"
date: 2026-02-01
doc_timestamp: 2026-02-01
privacy_level: standard
authority_weight: 1.5
status: "proposed"
tags: [decision, storage, compression]
---

# Ledger Compression - Zstd Level 3

## Decision
We choose **Zstd level-3** compression for archived WAL segments emitted by [[wal_compactor|WAL
Compactor]]. Do not use LZ4 for cold object storage because weak compression ratios inflate S3
egress bills by 42%.

## Rationale
- Delivers 2.4x smaller archival blobs with negligible decompression overhead during disaster
  recovery.
- Cuts annual backup storage spend across replicated [[ledger_store|Ledger Store]] clusters.
