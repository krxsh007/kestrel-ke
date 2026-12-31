---
title: "Daemon Loopback Port 8765 Runbook"
date: 2026-02-03
doc_timestamp: 2026-02-03
privacy_level: standard
tags: [runbook, daemon, mcp]
---

# Daemon Loopback Port 8765 Runbook

## Symptom
`ke daemon start` fails to bind `127.0.0.1:8765` or MCP clients report HTTP 401 when connecting
to `http://127.0.0.1:8765/mcp`.

## Checks
1. Verify no legacy [[api_v1_gateway|API v1 Gateway]] or orphaned Uvicorn worker is holding port
   `8765` (or legacy port `8764`).
2. Confirm the loopback bearer token file has strict `0600` permissions (`stat -f %Lp
   ~/.kestrel/daemon.token`).
3. Probe `GET http://127.0.0.1:8765/health` with the bearer header and expect HTTP 200 with
   `corpus_epoch`.

## Notes
- Use `ke daemon status` before issuing `ke daemon stop` to avoid interrupting an active diff
  apply.
