---
title: "Home Network Topology"
date: 2026-01-19
doc_timestamp: 2026-01-19
privacy_level: local_only
tags: [private, local-only, network]
---

# Home Network Topology

## Scope
#local-only home lab topology and local router notes. Strictly prohibited from cloud synthesis.

## LAN Addressing
- Core WireGuard mesh subnet: `10.44.0.0/24`, peer gateway `10.44.0.1` (`wg-home-edge`).
- Home router admin SSID: `CedarMesh-Admin-5G`, Wi-Fi pre-shared key `CedarPine!8842#Lab`.
- Local Pi-hole recursive DNS resolver runs on `10.44.0.53` with DNS-over-TLS upstream pinned.
- NAS RAID mirror serial tag: `SYN-923-PRIV`.
