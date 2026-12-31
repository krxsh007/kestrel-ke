---
title: "Disaster Recovery and Backup Verification"
date: 2026-02-05
doc_timestamp: 2026-02-05
privacy_level: standard
tags: [runbook, dr, backup]
---

# Disaster Recovery and Backup Verification

## Objectives
- **RPO**: 15 minutes (governed by [[wal_compactor|WAL Compactor]] archive cadence).
- **RTO**: 20 minutes for core [[ledger_store|Ledger Store]], [[auth_gateway|Auth Gateway]], and
  [[api_v2_gateway|API v2 Gateway]].

## Monthly Drill
1. Restore the latest archived WAL segments into an isolated staging VPC (`RFC-0189`).
2. Verify Shamir 3-of-5 unseal simulation succeeds for [[hsm_keyring|HSM Keyring]] without
   emitting `ERR_HSM_SEALED_503`.
3. Validate checksum parity across [[model_registry|Model Registry]] mirrors and run `ke eval
   --compare-baseline`.
