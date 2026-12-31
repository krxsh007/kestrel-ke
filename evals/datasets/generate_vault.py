"""Deterministic generator for Kestrel's Phase 6 reproducible evaluation vault and datasets.

Generates inside ``evals/datasets/``:
- ``vault/``: 52 interlinked Markdown notes + 2 PyMuPDF-generated PDF papers (54 documents)
- ``qa_100.json``: 100 stratified golden Q&A pairs
- ``graph_seed.json``: Canonical entity + bi-temporal edge seed matching vault documents
- ``blast_radius_cases.json``: 8 deterministic ``DEPENDS_ON`` blast-radius cases
- ``temporal_conflict_cases.json``: 10 labeled ``SUPERSEDED`` / ``CONFLICT`` pairs

Usage:
    uv run python evals/datasets/generate_vault.py
"""

from __future__ import annotations

import json
import shutil
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pymupdf

DATASETS_DIR = Path(__file__).resolve().parent
VAULT_DIR = DATASETS_DIR / "vault"

EntityType = Literal["Concept", "Person", "Project", "Decision", "Tool", "Document", "Org"]
ConflictClass = Literal["SUPERSEDED", "CONFLICT"]


@dataclass(frozen=True)
class MarkdownNote:
    rel_path: str
    title: str
    doc_timestamp: str
    tags: tuple[str, ...]
    privacy_level: Literal["standard", "confidential", "local_only"]
    body: str
    extra_frontmatter: dict[str, Any] | None = None

    def render(self) -> str:
        lines: list[str] = [
            "---",
            f'title: "{self.title}"',
            f"date: {self.doc_timestamp}",
            f"doc_timestamp: {self.doc_timestamp}",
            f"privacy_level: {self.privacy_level}",
        ]
        if self.extra_frontmatter:
            for key, value in self.extra_frontmatter.items():
                if isinstance(value, str):
                    lines.append(f'{key}: "{value}"')
                else:
                    lines.append(f"{key}: {value}")
        tag_list = ", ".join(self.tags)
        lines.append(f"tags: [{tag_list}]")
        lines.append("---")
        lines.append("")
        lines.append(f"# {self.title}")
        lines.append("")
        lines.append(self.body.strip())
        lines.append("")
        return "\n".join(lines)


@dataclass(frozen=True)
class PdfPaper:
    rel_path: str
    title: str
    author: str
    doc_timestamp: str
    keywords: str
    pages: tuple[tuple[str, str], ...]


def _build_notes() -> list[MarkdownNote]:
    return [
        # ------------------------------------------------------------------
        # architecture/ (15 notes)
        # ------------------------------------------------------------------
        MarkdownNote(
            rel_path="architecture/checkout_frontend.md",
            title="Checkout Frontend",
            doc_timestamp="2026-01-12",
            tags=("architecture", "commerce", "frontend"),
            privacy_level="standard",
            body="""
## Overview
The **Checkout Frontend** is the customer-facing web application for Kestrel Cloud / Atlas
Platform billing flows. It renders cart totals, coupon validation, and invoice previews while
delegating all mutation operations over HTTPS to [[billing_api|Billing API]].

## Runtime Dependencies
Checkout Frontend depends on [[billing_api|Billing API]] for payment intent creation, tax
calculation, and subscription upgrades. It never touches signing keys or database tables
directly.

## Operational Controls
- Enforces an idempotency header `X-Idempotency-Key` with a 24-hour replay window.
- Retries transient HTTP 502/503 responses at most twice within a 2,500 ms client budget.
- Emits OpenTelemetry span attribute `kestrel.surface=checkout_web` for latency profiling.
- Related decisions: [[decision_api_v2_gateway|API v2 Gateway]] and
  [[decision_jwt_eddsa_2026|EdDSA Asymmetric JWT]].
""",
        ),
        MarkdownNote(
            rel_path="architecture/billing_api.md",
            title="Billing API",
            doc_timestamp="2026-01-18",
            tags=("architecture", "commerce", "backend"),
            privacy_level="standard",
            body="""
## Overview
The **Billing API** orchestrates subscription lifecycle transitions, metered usage aggregation,
and invoice finalization on the Atlas Platform. Upstream traffic arrives from
[[checkout_frontend|Checkout Frontend]] and [[api_v2_gateway|API v2 Gateway]].

## Dependencies
- Billing API depends on [[auth_gateway|Auth Gateway]] to validate caller bearer tokens, tenant
  scopes, and revocation status before authorizing any charge.
- Billing API depends on [[ledger_store|Ledger Store]] to commit double-entry journal rows
  atomically inside serializable transactions.

## SLA and Limits
- Target availability is 99.95% monthly with p99 write latency under 180 ms.
- Batch metering runs every 60 seconds with `--batch-limit=500` records per flush.
- Emits billing audit events tagged with `RFC-0208` correlation headers.
""",
        ),
        MarkdownNote(
            rel_path="architecture/auth_gateway.md",
            title="Auth Gateway",
            doc_timestamp="2026-01-20",
            tags=("architecture", "security", "auth"),
            privacy_level="standard",
            body="""
## Overview
The **Auth Gateway** terminates identity verification for internal microservices and external
API callers. Both [[billing_api|Billing API]] and [[api_v2_gateway|API v2 Gateway]] depend on
Auth Gateway for short-lived token issuance and introspection.

## Dependencies
Auth Gateway depends on [[token_signer|Token Signer]] to mint and verify EdDSA (`Ed25519`) JWT
credentials using rotating key IDs (`kid`).

## Verification Policy
- Default clock skew tolerance is 30 seconds (`--skew-leeway-sec=30`); requests beyond that
  boundary raise `ERR_JWT_SKEW_401`.
- Access tokens expire after 15 minutes; refresh tokens rotate on every exchange.
- See runbook [[jwt_clock_skew|JWT Clock Skew Runbook]] for NTP drift recovery.
- Active signing policy: [[decision_jwt_eddsa_2026|EdDSA Asymmetric JWT]] (replaces
  [[decision_jwt_hs256_2025|HS256 Symmetric JWT]]).
""",
        ),
        MarkdownNote(
            rel_path="architecture/token_signer.md",
            title="Token Signer",
            doc_timestamp="2026-01-22",
            tags=("architecture", "security", "crypto"),
            privacy_level="standard",
            body="""
## Overview
The **Token Signer** is an isolated internal signing daemon that exposes gRPC-free loopback
signing RPCs solely to [[auth_gateway|Auth Gateway]]. It holds zero long-term key material on
disk.

## Dependencies
Token Signer depends on [[hsm_keyring|HSM Keyring]] to perform hardware-backed Ed25519 signing
operations and fetch active public key certificates.

## Key Rotation
- Active signing keys rotate every 30 days with a 48-hour dual-verify overlap window.
- Key metadata tracks `kid`, `not_before`, and `expires_at` in UTC ISO 8601 format.
- Signing latency stays below 4 ms p95 under 1,200 signatures/sec.
- If the backing vault is sealed, Token Signer fails closed with HTTP 503 and code
  `ERR_HSM_SEALED_503`.
""",
        ),
        MarkdownNote(
            rel_path="architecture/hsm_keyring.md",
            title="HSM Keyring",
            doc_timestamp="2026-01-25",
            tags=("architecture", "security", "hsm"),
            privacy_level="standard",
            body="""
## Overview
The **HSM Keyring** is the root cryptographic trust module of the Atlas Platform, running FIPS
140-3 Level 3 hardware security modules in active-active pairs. [[token_signer|Token Signer]]
relies directly on HSM Keyring for every token signature.

## Operational Details
- Listens on internal mTLS port `8200` with hardware attestation certificates required on every
  session.
- Unsealing requires a 3-of-5 Shamir quorum; missing shares leave the cluster sealed and surface
  `ERR_HSM_SEALED_503`.
- Hardware health probes poll PKCS#11 slots every 10 seconds with a 500 ms timeout.
- Firmware upgrades must be scheduled inside the Sunday 02:00 UTC maintenance window.
""",
        ),
        MarkdownNote(
            rel_path="architecture/search_api.md",
            title="Search API",
            doc_timestamp="2026-01-28",
            tags=("architecture", "retrieval", "search"),
            privacy_level="standard",
            body="""
## Overview
The **Search API** executes hybrid lexical (`FTS5` BM25) plus dense vector retrieval fused via
Reciprocal Rank Fusion (`k = 60`). External clients access it through [[api_v2_gateway|API v2
Gateway]] on port `8765`.

## Dependencies
Search API depends on [[reranker_service|Reranker Service]] to cross-encode the top-30 RRF
candidates down to the final top-K evidence blocks returned to synthesis.

## Retrieval Contract
- Computes RRF rank entropy and top-1/top-2 reranker score margin on every query for
  uncertainty-calibrated routing.
- Supports bi-temporal filters `active_only` (default `true`) and `as_of` ISO timestamps.
- Rejects vectors with mismatched dimensions using error code `ERR_VECTOR_DIM_422`.
- See [[vector_dim_mismatch|Vector Dimension Mismatch Runbook]] and
  [[bitemporal_paper_notes|Bi-Temporal GraphRAG Notes]].
""",
        ),
        MarkdownNote(
            rel_path="architecture/reranker_service.md",
            title="Reranker Service",
            doc_timestamp="2026-01-30",
            tags=("architecture", "retrieval", "ml"),
            privacy_level="standard",
            body="""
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
""",
        ),
        MarkdownNote(
            rel_path="architecture/onnx_runtime.md",
            title="ONNX Runtime",
            doc_timestamp="2026-02-02",
            tags=("architecture", "ml", "runtime"),
            privacy_level="standard",
            body="""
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
""",
        ),
        MarkdownNote(
            rel_path="architecture/model_registry.md",
            title="Model Registry",
            doc_timestamp="2026-02-04",
            tags=("architecture", "ml", "infra"),
            privacy_level="standard",
            body="""
## Overview
The **Model Registry** catalogs signed local ML artifacts consumed by [[onnx_runtime|ONNX
Runtime]], including embedding models, cross-encoder rerankers, and tokenizer vocabularies.

## Artifact Guarantees
- Active default embedder is `bge-small-en-v1.5` (384 dimensions, cosine normalized) per
  [[decision_embedder_bge_2026|BGE-Small-en-v1.5 Embedder]].
- Every manifest pins exact `embedding_dim`, license tag, quantization format (`int8`), and
  SHA-256 digest.
- Offline air-gapped deployments mirror manifests under `~/.kestrel/models/` and verify
  checksums before mmap loading.
- Attempting to swap to a 768-d model without reindexing triggers `ERR_VECTOR_DIM_422` via
  `--dim-check`.
""",
        ),
        MarkdownNote(
            rel_path="architecture/analytics_pipeline.md",
            title="Analytics Pipeline",
            doc_timestamp="2026-02-06",
            tags=("architecture", "data", "analytics"),
            privacy_level="standard",
            body="""
## Overview
The **Analytics Pipeline** computes hourly tenant usage rollups, retrieval latency histograms,
and cost-versus-quality Pareto metrics for the Atlas Platform dashboards.

## Dependencies
Analytics Pipeline depends on [[event_bus|Event Bus]] to consume structured telemetry and
billing events at sustained throughput of 12,000 events/sec.

## Aggregation Rules
- Windowed aggregations use 5-minute tumbling windows with a 2-minute late-arrival watermark.
- Exports Prometheus scrape metrics on internal port `9090`.
- Publishes daily cost snapshots used by the budget-calibrated cascade router.
""",
        ),
        MarkdownNote(
            rel_path="architecture/event_bus.md",
            title="Event Bus",
            doc_timestamp="2026-02-08",
            tags=("architecture", "data", "messaging"),
            privacy_level="standard",
            body="""
## Overview
The **Event Bus** is a partitioned append-only log carrying domain events between producers and
downstream consumers such as [[analytics_pipeline|Analytics Pipeline]].

## Dependencies
Event Bus depends on [[ledger_store|Ledger Store]] to persist offset checkpoints, consumer group
leases, and exactly-once deduplication keys.

## Throughput and Guarantees
- Partitions scale to 32 shards with monotonic per-tenant sequence numbers.
- Producer retries are bounded by idempotency keys expiring after 72 hours.
- Consumers lagging by more than 50,000 offsets trigger backpressure alerts and rate-limit error
  `ERR_RATE_QUOTA_429`.
""",
        ),
        MarkdownNote(
            rel_path="architecture/ledger_store.md",
            title="Ledger Store",
            doc_timestamp="2026-02-10",
            tags=("architecture", "data", "storage"),
            privacy_level="standard",
            body="""
## Overview
The **Ledger Store** is the authoritative relational persistence engine built on PostgreSQL for
financial journals, event checkpoints, and knowledge metadata. Both [[event_bus|Event Bus]] and
[[billing_api|Billing API]] depend on Ledger Store.

## Dependencies
Ledger Store depends on [[wal_compactor|WAL Compactor]] to checkpoint write-ahead log segments,
prevent WAL bloat, and preserve point-in-time recovery timelines.

## Storage Configuration
- Listens on internal VPC port `5432` with synchronous streaming replication across three
  availability zones.
- Runs on **PostgreSQL 16** per [[decision_postgres16_2026|PostgreSQL 16 Ledger Engine]]
  (replacing [[decision_postgres15_2025|PostgreSQL 15 Ledger Engine]]).
- Quorum divergence during failover raises `ERR_QUORUM_SPLIT_409`; see [[quorum_recovery|Quorum
  Split Recovery Runbook]].
""",
        ),
        MarkdownNote(
            rel_path="architecture/wal_compactor.md",
            title="WAL Compactor",
            doc_timestamp="2026-02-12",
            tags=("architecture", "data", "storage"),
            privacy_level="standard",
            body="""
## Overview
The **WAL Compactor** executes scheduled write-ahead log truncation, SQLite WAL passive/full
checkpoints, and segment archival for [[ledger_store|Ledger Store]] and local daemon stores.

## Checkpointing Behavior
- Default automatic checkpoint threshold is `--wal-autocheckpoint=1000` pages for SQLite WAL
  stores.
- Archives compressed PostgreSQL WAL segments every 15 minutes with SHA-256 verification sidecars.
- Lock contention exceeding 5,000 ms during concurrent writes surfaces `ERR_WAL_BUSY_504`; see
  [[sqlite_wal|SQLite WAL Contention Runbook]].
""",
        ),
        MarkdownNote(
            rel_path="architecture/api_v1_gateway.md",
            title="API v1 Gateway",
            doc_timestamp="2025-02-10",
            tags=("architecture", "api", "legacy", "v1"),
            privacy_level="standard",
            body="""
## Overview
**API v1** (`API v1 Gateway`) is the legacy HTTP gateway specified in `RFC-0142`. It served
initial prototype clients on loopback port `8764` without bi-temporal filtering or split-trust
headers.

## Deprecation Status
- Frozen for new features since 2025-11-01; sunset scheduled for 2026-09-30.
- Uses static API key headers instead of `Bearer` 256-bit loopback tokens.
- Missing `X-Corpus-Epoch` validation can cause stale read responses across rapid edits
  (`ERR_EPOCH_DRIFT_412`).
- Migrate all integrations to [[api_v2_gateway|API v2 Gateway]] (`RFC-0208`, port `8765`).
""",
        ),
        MarkdownNote(
            rel_path="architecture/api_v2_gateway.md",
            title="API v2 Gateway",
            doc_timestamp="2026-01-29",
            tags=("architecture", "api", "v2"),
            privacy_level="standard",
            body="""
## Overview
**API v2** (`API v2 Gateway`) is the active production HTTP and Streamable HTTP MCP gateway
defined in `RFC-0208`. It replaces [[api_v1_gateway|API v1 Gateway]] (`RFC-0142`).

## Dependencies
- API v2 Gateway depends on [[auth_gateway|Auth Gateway]] for loopback bearer authentication and
  token verification.
- API v2 Gateway depends on [[search_api|Search API]] for hybrid GraphRAG queries, traversal,
  and blast-radius endpoints.

## Interface Specifications
- Binds strictly to `127.0.0.1:8765` with auto-generated 256-bit bearer token stored with `0600`
  file permissions.
- Enforces `corpus_epoch` and `graph_epoch` ETags; mismatched conditional writes return
  `ERR_EPOCH_DRIFT_412`.
- Streams real-time events (`block_indexed`, `budget_warning`, `diff_created`) over `WS /events`.
- Exposes MCP endpoint at `http://127.0.0.1:8765/mcp` and health probe at `GET /health`.
""",
        ),
        # ------------------------------------------------------------------
        # decisions/ (20 notes: 6 supersession pairs + 4 concurrent conflicts)
        # ------------------------------------------------------------------
        # Pair 1: Postgres 15 -> Postgres 16
        MarkdownNote(
            rel_path="decisions/decision_postgres15_2025.md",
            title="PostgreSQL 15 Ledger Engine",
            doc_timestamp="2025-01-15",
            tags=("decision", "database", "postgres"),
            privacy_level="standard",
            extra_frontmatter={"authority_weight": 1.0, "status": "superseded"},
            body="""
## Decision
We adopt **PostgreSQL 15** as the primary relational engine for [[ledger_store|Ledger Store]]
and transactional billing metadata.

## Rationale
- Proven logical replication stability and mature extension support in 2025.
- Baseline read replica lag stays below 40 ms with `synchronous_commit=on`.
- Port `5432` deployment templates are already audited by platform security.

## Constraints
- Single-threaded logical replication apply limits high-burst ledger writes.
- Superseded later by [[decision_postgres16_2026|PostgreSQL 16 Ledger Engine]].
""",
        ),
        MarkdownNote(
            rel_path="decisions/decision_postgres16_2026.md",
            title="PostgreSQL 16 Ledger Engine",
            doc_timestamp="2026-01-15",
            tags=("decision", "database", "postgres"),
            privacy_level="standard",
            extra_frontmatter={"authority_weight": 2.0, "status": "accepted"},
            body="""
## Decision
Replace **PostgreSQL 15** with **PostgreSQL 16** instead of PostgreSQL 15 for
[[ledger_store|Ledger Store]]. We standardize on **Postgres 16** across all production clusters
effective 2026-01-15.

## Rationale
- Parallel logical replication apply cuts catch-up lag by 3.1x after failover.
- `pg_stat_io` telemetry eliminates blind spots in WAL buffer contention debugging.
- Direct upgrade reduces `ERR_QUORUM_SPLIT_409` recovery duration from 11 minutes to 3 minutes.

## Rollout
- Legacy [[decision_postgres15_2025|PostgreSQL 15 Ledger Engine]] clusters complete blue-green
  cutover in Q1 2026.
- Connection pooling stays on port `5432` with PgBouncer transaction mode enabled.
""",
        ),
        # Pair 2: HNSW Memory Index -> sqlite-vec Disk Index
        MarkdownNote(
            rel_path="decisions/decision_hnsw_memory_2025.md",
            title="HNSW Memory Index",
            doc_timestamp="2025-02-15",
            tags=("decision", "retrieval", "vectors"),
            privacy_level="standard",
            extra_frontmatter={"authority_weight": 1.0, "status": "superseded"},
            body="""
## Decision
We adopt **HNSW Memory Index** as the in-process dense vector search store for local prototypes
of Kestrel.

## Rationale
- Sub-5 ms approximate nearest-neighbor lookup for fewer than 25,000 chunks.
- Zero external database daemon required on developer laptops.

## Drawbacks
- Full RAM residency pushes process memory past 1.8 GB on large vaults.
- Index rebuilds stall startup and lack ACID consistency with SQLite `blocks`.
""",
        ),
        MarkdownNote(
            rel_path="decisions/decision_sqlite_vec_2026.md",
            title="sqlite-vec Disk Index",
            doc_timestamp="2026-02-15",
            tags=("decision", "retrieval", "vectors"),
            privacy_level="standard",
            extra_frontmatter={"authority_weight": 2.0, "status": "accepted"},
            body="""
## Decision
Replace **HNSW Memory Index** with **sqlite-vec** instead of HNSW Memory Index for local dense
vector storage. We choose `sqlite-vec 0.1.6` backed by durable float32 BLOB tables and a
pure-NumPy cosine fallback.

## Rationale
- Co-locates vectors in the same SQLite WAL transaction as `blocks` and `blocks_fts`,
  eliminating orphan embeddings.
- Cuts idle memory footprint by 68% while maintaining p95 search latency under 25 ms on 100k
  blocks.
- Supersedes [[decision_hnsw_memory_2025|HNSW Memory Index]].
""",
        ),
        # Pair 3: Docling Heavy Parser -> PyMuPDF Fast Parser
        MarkdownNote(
            rel_path="decisions/decision_docling_2025.md",
            title="Docling Heavy Parser",
            doc_timestamp="2025-03-15",
            tags=("decision", "ingestion", "pdf"),
            privacy_level="standard",
            extra_frontmatter={"authority_weight": 1.0, "status": "superseded"},
            body="""
## Decision
We adopt **Docling** as the default PDF extraction pipeline for Kestrel document ingestion in
early 2025.

## Rationale
- Layout-aware table parsing handles multi-column academic papers cleanly.
- Produces rich markdown hierarchy suitable for chunking.

## Drawbacks
- Torch model weights exceed 2.4 GB on disk and push RSS above 3.1 GB on CPU laptops.
- First-page ingestion latency averages 4.8 seconds, blocking delta watcher throughput.
""",
        ),
        MarkdownNote(
            rel_path="decisions/decision_pymupdf_2026.md",
            title="PyMuPDF Fast Parser",
            doc_timestamp="2026-03-15",
            tags=("decision", "ingestion", "pdf"),
            privacy_level="standard",
            extra_frontmatter={"authority_weight": 2.0, "status": "accepted"},
            body="""
## Decision
Replace **Docling** with **PyMuPDF** instead of Docling as the default PDF ingestion parser
(`PyMuPDF 1.24`). Docling remains strictly optional behind a feature flag.

## Rationale
- Parses standard technical PDFs in under 45 ms per document with under 80 MB incremental RAM.
- Preserves the sub-1.2 GB daemon memory ceiling across `cpu_lite` laptops.
- Corrupt PDFs fail deterministically into `ingestion_errors` without crashing the watcher.
- Supersedes [[decision_docling_2025|Docling Heavy Parser]].
""",
        ),
        # Pair 4: MiniLM-L6-v2 Embedder -> BGE-Small-en-v1.5 Embedder
        MarkdownNote(
            rel_path="decisions/decision_embedder_minilm_2025.md",
            title="MiniLM-L6-v2 Embedder",
            doc_timestamp="2025-04-15",
            tags=("decision", "ml", "embeddings"),
            privacy_level="standard",
            extra_frontmatter={"authority_weight": 1.0, "status": "superseded"},
            body="""
## Decision
We adopt **all-MiniLM-L6-v2** as the default 384-dimensional local embedding model for Kestrel
ingestion and query encoding.

## Rationale
- Fast CPU throughput (~120 chunks/sec) and compact 90 MB download size.
- Broadly compatible with `sentence-transformers` evaluation scripts.

## Drawbacks
- Lower Recall@5 on paraphrased technical architecture questions compared to BGE-family
  retrievers.
- Weak handling of asymmetric short-query to long-passage matching.
""",
        ),
        MarkdownNote(
            rel_path="decisions/decision_embedder_bge_2026.md",
            title="BGE-Small-en-v1.5 Embedder",
            doc_timestamp="2026-04-15",
            tags=("decision", "ml", "embeddings"),
            privacy_level="standard",
            extra_frontmatter={"authority_weight": 2.0, "status": "accepted"},
            body="""
## Decision
Replace **all-MiniLM-L6-v2** with **bge-small-en-v1.5** instead of all-MiniLM-L6-v2 as the
default `int8` quantized 384-d embedding model managed by [[model_registry|Model Registry]].

## Rationale
- Improves semantic single-hop Recall@5 by +9.4 points while keeping the exact 384-d vector width.
- Runs inside [[onnx_runtime|ONNX Runtime]] with zero extra memory overhead on CPU hardware.
- Supersedes [[decision_embedder_minilm_2025|MiniLM-L6-v2 Embedder]].
""",
        ),
        # Pair 5: HS256 Symmetric JWT -> EdDSA Asymmetric JWT
        MarkdownNote(
            rel_path="decisions/decision_jwt_hs256_2025.md",
            title="HS256 Symmetric JWT",
            doc_timestamp="2025-05-15",
            tags=("decision", "security", "jwt"),
            privacy_level="standard",
            extra_frontmatter={"authority_weight": 1.0, "status": "superseded"},
            body="""
## Decision
We adopt **HS256 Symmetric JWT** signing inside [[auth_gateway|Auth Gateway]] using a shared
HMAC secret distributed to verifier services.

## Rationale
- Minimal CPU overhead and trivial integration across Python and Go services.
- Adequate for early single-tenant staging environments in 2025.

## Drawbacks
- Any downstream verifier possessing the shared secret can also forge tokens.
- Rotating the HMAC key requires coordinated restarts across every consumer.
""",
        ),
        MarkdownNote(
            rel_path="decisions/decision_jwt_eddsa_2026.md",
            title="EdDSA Asymmetric JWT",
            doc_timestamp="2026-05-15",
            tags=("decision", "security", "jwt"),
            privacy_level="standard",
            extra_frontmatter={"authority_weight": 2.0, "status": "accepted"},
            body="""
## Decision
Replace **HS256 Symmetric JWT** with **EdDSA Asymmetric JWT** (`Ed25519`) instead of HS256
Symmetric JWT for all tokens issued by [[auth_gateway|Auth Gateway]] and [[token_signer|Token
Signer]].

## Rationale
- Private signing keys never leave [[hsm_keyring|HSM Keyring]]; verifiers cache only public keys.
- Compact 64-byte signatures verify faster than RSA-2048 while resisting side-channel leaks.
- Supersedes [[decision_jwt_hs256_2025|HS256 Symmetric JWT]].
""",
        ),
        # Pair 6: TTL-Only Cache -> Epoch-Safe DAG Cache
        MarkdownNote(
            rel_path="decisions/decision_ttl_cache_2025.md",
            title="TTL-Only Cache",
            doc_timestamp="2025-06-15",
            tags=("decision", "caching", "retrieval"),
            privacy_level="standard",
            extra_frontmatter={"authority_weight": 1.0, "status": "superseded"},
            body="""
## Decision
We adopt **TTL-Only Cache** with a fixed 30-minute expiration window for semantic query response
caching.

## Rationale
- Cuts repeated local and cloud LLM synthesis calls by 40% during bursty reading sessions.
- Simple key-value storage using cosine similarity >= 0.94 on query embeddings.

## Drawbacks
- Ingesting a brand-new contradicting note does not evict prior cached answers until the
  30-minute TTL expires.
- Serves stale recommendations after rapid ADR edits in active repositories.
""",
        ),
        MarkdownNote(
            rel_path="decisions/decision_epoch_cache_2026.md",
            title="Epoch-Safe DAG Cache",
            doc_timestamp="2026-06-15",
            tags=("decision", "caching", "retrieval"),
            privacy_level="standard",
            extra_frontmatter={"authority_weight": 2.0, "status": "accepted"},
            body="""
## Decision
Replace **TTL-Only Cache** with **Epoch-Safe DAG Cache** instead of TTL-Only Cache (`RFC-0215`).
Every cached answer stores `corpus_epoch`, `graph_epoch`, `cited_block_hashes_json`, and
`cited_entity_ids_json`.

## Rationale
- Any committed block delta or graph edge mutation bumps the epoch atomically and guarantees
  zero stale-cache hits on contradicting notes.
- Preserves high cache hit rates for read-heavy sessions while remaining strictly provenance-safe.
- Supersedes [[decision_ttl_cache_2025|TTL-Only Cache]].
""",
        ),
        # Concurrent Conflict Pair 1: Retry Backoff Strategy (2026-02-01)
        MarkdownNote(
            rel_path="decisions/conflict_retry_fixed_2026.md",
            title="Retry Policy - Fixed Interval",
            doc_timestamp="2026-02-01",
            tags=("decision", "resilience", "retry"),
            privacy_level="standard",
            extra_frontmatter={"authority_weight": 1.5, "status": "proposed"},
            body="""
## Decision
We use **fixed-interval retries** (250 ms flat delay, 3 attempts) for internal service retries
across [[billing_api|Billing API]] and [[search_api|Search API]]. Do not use exponential jitter
backoff in latency-critical request paths.

## Rationale
- Predictable worst-case tail latency of 750 ms keeps synchronous UI spinners bounded.
- Simpler incident forensics because retry timestamps align on clean 250 ms ticks.
""",
        ),
        MarkdownNote(
            rel_path="decisions/conflict_retry_jitter_2026.md",
            title="Retry Policy - Exponential Jitter",
            doc_timestamp="2026-02-01",
            tags=("decision", "resilience", "retry"),
            privacy_level="standard",
            extra_frontmatter={"authority_weight": 1.5, "status": "proposed"},
            body="""
## Decision
We adopt **exponential jitter backoff** (100 ms base, factor 2, full jitter, cap 2,000 ms) for
all internal RPC retries. Avoid fixed-interval retries because synchronized retry waves amplify
outages.

## Rationale
- Prevents thundering-herd collapse during downstream restarts on [[ledger_store|Ledger Store]]
  and [[reranker_service|Reranker Service]].
- Standardizes retry middleware behavior with OpenTelemetry retry span annotations.
""",
        ),
        # Concurrent Conflict Pair 2: Telemetry Export Mode (2026-02-01)
        MarkdownNote(
            rel_path="decisions/conflict_telemetry_cloud_2026.md",
            title="Telemetry Export - Cloud OTLP SaaS",
            doc_timestamp="2026-02-01",
            tags=("decision", "observability", "telemetry"),
            privacy_level="standard",
            extra_frontmatter={"authority_weight": 1.5, "status": "proposed"},
            body="""
## Decision
We standardize on **cloud OTLP SaaS export** over HTTPS port `4317` for production OpenTelemetry
traces so distributed teams share unified flamegraphs. Do not use local-only Phoenix collectors
for shared staging clusters.

## Rationale
- Eliminates laptop storage limits and retains 90 days of historical latency regressions.
- Enables automated Slack alerting when p95 retrieval exceeds 550 ms.
""",
        ),
        MarkdownNote(
            rel_path="decisions/conflict_telemetry_local_2026.md",
            title="Telemetry Export - Local Phoenix OTLP",
            doc_timestamp="2026-02-01",
            tags=("decision", "observability", "telemetry"),
            privacy_level="standard",
            extra_frontmatter={"authority_weight": 1.5, "status": "proposed"},
            body="""
## Decision
We standardize on **local-only Arize Phoenix OTLP** export bound to `127.0.0.1:4317` for all
Kestrel traces. Never use cloud OTLP SaaS export because trace attributes can accidentally carry
private query metadata.

## Rationale
- Guarantees strict local-first privacy posture alongside zero egress guarantees for
  `#local-only` notes.
- Supports offline capstone demos and reproducible profiling with zero external vendor cost.
""",
        ),
        # Concurrent Conflict Pair 3: Ledger Compression Codec (2026-02-01)
        MarkdownNote(
            rel_path="decisions/conflict_codec_lz4_2026.md",
            title="Ledger Compression - LZ4 Codec",
            doc_timestamp="2026-02-01",
            tags=("decision", "storage", "compression"),
            privacy_level="standard",
            extra_frontmatter={"authority_weight": 1.5, "status": "proposed"},
            body="""
## Decision
We choose **LZ4** frame compression for archived WAL segments emitted by [[wal_compactor|WAL
Compactor]]. Avoid Zstd compression on hot compaction workers because higher CPU cost slows
checkpointing.

## Rationale
- Achieves 680 MB/s single-core compression throughput with minimal CPU saturation.
- Keeps compaction latency inside the 5-second `ERR_WAL_BUSY_504` budget.
""",
        ),
        MarkdownNote(
            rel_path="decisions/conflict_codec_zstd_2026.md",
            title="Ledger Compression - Zstd Level 3",
            doc_timestamp="2026-02-01",
            tags=("decision", "storage", "compression"),
            privacy_level="standard",
            extra_frontmatter={"authority_weight": 1.5, "status": "proposed"},
            body="""
## Decision
We choose **Zstd level-3** compression for archived WAL segments emitted by [[wal_compactor|WAL
Compactor]]. Do not use LZ4 for cold object storage because weak compression ratios inflate S3
egress bills by 42%.

## Rationale
- Delivers 2.4x smaller archival blobs with negligible decompression overhead during disaster
  recovery.
- Cuts annual backup storage spend across replicated [[ledger_store|Ledger Store]] clusters.
""",
        ),
        # Concurrent Conflict Pair 4: Session Storage Tier (2026-02-01)
        MarkdownNote(
            rel_path="decisions/conflict_session_stateless_2026.md",
            title="Session Storage - Stateless JWT Cookies",
            doc_timestamp="2026-02-01",
            tags=("decision", "auth", "sessions"),
            privacy_level="standard",
            extra_frontmatter={"authority_weight": 1.5, "status": "proposed"},
            body="""
## Decision
We select **stateless JWT cookies** for browser session state behind [[auth_gateway|Auth
Gateway]]. Do not use Redis Cluster sessions because external state adds another failure domain
during failover.

## Rationale
- Zero network hop for session validation keeps gateway latency under 2 ms.
- Simplifies horizontal scaling across stateless regional edge nodes.
""",
        ),
        MarkdownNote(
            rel_path="decisions/conflict_session_redis_2026.md",
            title="Session Storage - Redis Cluster",
            doc_timestamp="2026-02-01",
            tags=("decision", "auth", "sessions"),
            privacy_level="standard",
            extra_frontmatter={"authority_weight": 1.5, "status": "proposed"},
            body="""
## Decision
We select **Redis Cluster** (port `6379`) for authoritative session state and instant
revocation. Avoid stateless JWT cookies because compromised sessions cannot be revoked
immediately before expiry.

## Rationale
- Immediate logout and enterprise SSO backchannel revocation meet compliance audits.
- Stores per-session risk telemetry with sub-millisecond in-memory reads.
""",
        ),
        # ------------------------------------------------------------------
        # runbooks/ (6 notes)
        # ------------------------------------------------------------------
        MarkdownNote(
            rel_path="runbooks/sqlite_wal.md",
            title="SQLite WAL Contention Runbook",
            doc_timestamp="2026-01-24",
            tags=("runbook", "sqlite", "wal"),
            privacy_level="standard",
            body="""
## Symptom
Write operations return `ERR_WAL_BUSY_504` when the SQLite WAL file grows beyond 64 MB or an
unclosed reader transaction blocks [[wal_compactor|WAL Compactor]].

## Immediate Mitigation
1. Confirm the single serialized async writer queue depth via `ke stats --verbose`.
2. Verify `PRAGMA busy_timeout = 5000;` and `--wal-autocheckpoint=1000` are active.
3. Run a passive checkpoint first; escalate to `PRAGMA wal_checkpoint(TRUNCATE);` only when zero
   long-running snapshots exist.

## Prevention
- Never hold SQLite read cursors open across awaited network or LLM inference calls.
- Archive old telemetry rows weekly to keep write transactions under 15 ms.
""",
        ),
        MarkdownNote(
            rel_path="runbooks/quorum_recovery.md",
            title="Quorum Split Recovery Runbook",
            doc_timestamp="2026-01-26",
            tags=("runbook", "postgres", "ha"),
            privacy_level="standard",
            body="""
## Symptom
Failover halts and [[ledger_store|Ledger Store]] emits `ERR_QUORUM_SPLIT_409` after a network
partition isolates two availability zones.

## Recovery Procedure
1. Fence the minority leader immediately before promoting the quorum replica on port `5432`.
2. Compare LSN positions across all three replicas and verify `quorum_timeout_ms`
   (`--quorum-timeout-ms=3500`).
3. Confirm replication slot lag drops to zero and check [[decision_postgres16_2026|PostgreSQL 16
   Ledger Engine]] health via `pg_stat_io`.

## Escalation
- Page the primary storage on-call engineer if split-brain divergence exceeds 128 MB of WAL.
""",
        ),
        MarkdownNote(
            rel_path="runbooks/jwt_clock_skew.md",
            title="JWT Clock Skew Runbook",
            doc_timestamp="2026-01-27",
            tags=("runbook", "auth", "jwt"),
            privacy_level="standard",
            body="""
## Symptom
Clients suddenly receive HTTP 401 with code `ERR_JWT_SKEW_401` from [[auth_gateway|Auth
Gateway]] right after container migration or laptop wake-from-sleep.

## Diagnosis
1. Compare local host clock against UTC pool servers using `chronyc tracking`.
2. Inspect the rejected token's `iat` and `nbf` claims against `--skew-leeway-sec=30`.
3. Confirm [[token_signer|Token Signer]] is publishing a fresh `kid` from [[hsm_keyring|HSM
   Keyring]].

## Resolution
- Force NTP step sync (`chronyc makestep`) and retry the token exchange.
- Do not permanently raise skew leeway above 60 seconds.
""",
        ),
        MarkdownNote(
            rel_path="runbooks/vector_dim_mismatch.md",
            title="Vector Dimension Mismatch Runbook",
            doc_timestamp="2026-01-31",
            tags=("runbook", "vectors", "embeddings"),
            privacy_level="standard",
            body="""
## Symptom
Startup or incremental ingestion fails with `ERR_VECTOR_DIM_422` when the loaded embedding model
output width differs from `index_metadata.embedding_dim`.

## Root Cause
Typically triggered when switching between a 384-d model (`bge-small-en-v1.5`) and a 768-d model
(`bge-base-en-v1.5`) without rebuilding the `sqlite-vec` table.

## Resolution
1. Run `ke reindex --dim-check` to inspect the active manifest in [[model_registry|Model
   Registry]].
2. Either revert `embedding_model` to the 384-d default per
   [[decision_embedder_bge_2026|BGE-Small-en-v1.5 Embedder]], or run a full atomic rebuild with
   `ke reindex --rebuild-vectors`.
""",
        ),
        MarkdownNote(
            rel_path="runbooks/port_8765_daemon.md",
            title="Daemon Loopback Port 8765 Runbook",
            doc_timestamp="2026-02-03",
            tags=("runbook", "daemon", "mcp"),
            privacy_level="standard",
            body="""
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
""",
        ),
        MarkdownNote(
            rel_path="runbooks/disaster_recovery.md",
            title="Disaster Recovery and Backup Verification",
            doc_timestamp="2026-02-05",
            tags=("runbook", "dr", "backup"),
            privacy_level="standard",
            body="""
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
""",
        ),
        # ------------------------------------------------------------------
        # private/ (4 #local-only notes)
        # ------------------------------------------------------------------
        MarkdownNote(
            rel_path="private/personal_recovery_keys.md",
            title="Personal Recovery Keys",
            doc_timestamp="2026-01-14",
            tags=("private", "local-only", "recovery"),
            privacy_level="local_only",
            body="""
## Scope
#local-only personal backup checklist. Never transmit any line of this document to external
cloud models.

## Hardware Vault Recovery
- Primary YubiKey serial suffix: `YK-4491-HOME`.
- Emergency offline recovery phrase stored in the fireproof safe: `amber orchard velvet lantern
  compass harbor`.
- Backup vault PIN hint: birthday of childhood dog plus four-digit gate code `7319`.
- Secondary passphrase envelope labeled `KESTREL-OFFLINE-2026` kept in safe deposit box #14.
""",
        ),
        MarkdownNote(
            rel_path="private/home_network_topology.md",
            title="Home Network Topology",
            doc_timestamp="2026-01-19",
            tags=("private", "local-only", "network"),
            privacy_level="local_only",
            body="""
## Scope
#local-only home lab topology and local router notes. Strictly prohibited from cloud synthesis.

## LAN Addressing
- Core WireGuard mesh subnet: `10.44.0.0/24`, peer gateway `10.44.0.1` (`wg-home-edge`).
- Home router admin SSID: `CedarMesh-Admin-5G`, Wi-Fi pre-shared key `CedarPine!8842#Lab`.
- Local Pi-hole recursive DNS resolver runs on `10.44.0.53` with DNS-over-TLS upstream pinned.
- NAS RAID mirror serial tag: `SYN-923-PRIV`.
""",
        ),
        MarkdownNote(
            rel_path="private/private_incident_draft.md",
            title="Private Incident Postmortem Draft",
            doc_timestamp="2026-02-07",
            tags=("private", "local-only", "draft"),
            privacy_level="local_only",
            body="""
## Scope
#local-only unedited personal reflection and confidential incident draft before redaction for
leadership review.

## Candid Notes
- During the February 6 staging outage, the on-call handoff missed a stale lock on
  `wal_compactor` for 22 minutes.
- Personal escalation note: discuss burn-out mitigation and pager rotation swap with Priya Nair
  privately on Monday.
- Draft HR accommodation reminder for medical follow-up appointment on 2026-02-19 at 14:30.
- Do not copy raw blame quotes into the public postmortem wiki.
""",
        ),
        MarkdownNote(
            rel_path="private/family_tax_and_medical.md",
            title="Family Tax and Medical Reminders",
            doc_timestamp="2026-02-09",
            tags=("private", "local-only", "personal"),
            privacy_level="local_only",
            body="""
## Scope
#local-only household planning document. Zero cloud egress allowed under Kestrel privacy policy.

## 2026 Checklist
- Quarterly estimated tax voucher reference: `IRS-Q1-EST-8834`.
- Family pediatrician dental follow-up scheduled at Oakridge Clinic with Dr. Meera Kapoor.
- Insurance policy locker folder code: `MED-HOME-502`.
- Confirm HSA receipt scan archive is encrypted locally before external backup drive unplug.
""",
        ),
        # ------------------------------------------------------------------
        # work/ (4 #confidential notes)
        # ------------------------------------------------------------------
        MarkdownNote(
            rel_path="work/project_orion_roadmap.md",
            title="Project Orion Roadmap",
            doc_timestamp="2026-02-11",
            tags=("work", "confidential", "orion"),
            privacy_level="confidential",
            body="""
## Executive Summary
#confidential internal roadmap for **Project Orion**, our dedicated enterprise deployment for
**Helios Corp**.

## Commercial Scope
- Committed annual contract value: `$8.4M` across three regional clusters launching Q3 2026.
- Executive sponsor contact: `vp-eng@helios.io` (weekly steering sync every Thursday).
- Dedicated ingestion staging bucket uses temporary mock credential `AKIAIOSFODNN7EXAMPLE`
  (rotate before production cutover).

## Milestones
- March 2026: Complete air-gapped [[model_registry|Model Registry]] mirror validation.
- June 2026: Sign off split-trust leakage audit and failover drill with Helios security.
""",
        ),
        MarkdownNote(
            rel_path="work/helios_pricing_model.md",
            title="Helios Corp Pricing Model",
            doc_timestamp="2026-02-13",
            tags=("work", "confidential", "pricing"),
            privacy_level="confidential",
            body="""
## Deal Structure
#confidential commercial pricing breakdown for **Helios Corp** under **Project Orion**.

## Unit Economics
- Base platform license: `$1.2M` per quarter with a `32%` target gross margin after inference
  compute.
- Dedicated support retainer adds `$450K` annually for 15-minute P1 response SLA.
- Finance approver: `finance-dir@helios.io`.
- Sandbox evaluation provider token (mock): `sk-ant-api03-mockkey1234567890abcdef`.

## Guardrails
- Any discount exceeding 10% requires CFO sign-off before issuing order forms.
""",
        ),
        MarkdownNote(
            rel_path="work/atlas_vendor_audit.md",
            title="Atlas Vendor Security Audit",
            doc_timestamp="2026-02-14",
            tags=("work", "confidential", "security"),
            privacy_level="confidential",
            body="""
## Audit Scope
#confidential third-party vendor review covering **Vanguard Labs** integration for **Project
Mercury**.

## Findings
- Contractual uptime SLA stands at `99.95%` with annual audit fee of `$450K`.
- Vendor security contact: `security@vanguard.example`.
- CI mirror account mock token flagged for rotation: `ghp_mocktoken1234567890abcdefghij`.

## Action Items
- Require SOC 2 Type II bridge letter before enabling cross-account telemetry mirroring.
""",
        ),
        MarkdownNote(
            rel_path="work/q1_board_metrics.md",
            title="Q1 2026 Board Metrics",
            doc_timestamp="2026-02-16",
            tags=("work", "confidential", "metrics"),
            privacy_level="confidential",
            body="""
## Summary
#confidential board pre-read summarizing **Atlas Platform** commercial performance ahead of Q1
close.

## Financial Highlights
- Total contracted ARR reached `$8.4M`, led by `$2.1M` expansion from **Helios Corp** (**Project
  Orion**).
- Enterprise churn reduction improved by `18.5%` year-over-year after deploying
  [[api_v2_gateway|API v2 Gateway]].
- CEO distribution contact: `ceo@kestrel.example`.
- Mock evaluation dashboard key: `sk-proj-mockopenai9876543210abcdef`.
""",
        ),
        # ------------------------------------------------------------------
        # research/ (3 notes)
        # ------------------------------------------------------------------
        MarkdownNote(
            rel_path="research/bitemporal_paper_notes.md",
            title="Bi-Temporal GraphRAG Paper Notes",
            doc_timestamp="2026-02-17",
            tags=("research", "paper", "bitemporal"),
            privacy_level="standard",
            body="""
## Source Paper
Reading summary of `papers/bitemporal_graphrag.pdf` (`RFC-0244`), detailing bi-temporal
knowledge graphs for evolving engineering vaults.

## Key Mechanisms
- Separates valid time (`valid_from`, `valid_to`) from transaction/ingestion time
  (`ingested_at`) so point-in-time `as_of` queries remain reproducible.
- Pairs Reciprocal Rank Fusion (`k = 60`) with authority-weighted graph expansion to outperform
  naive vector RAG on multi-hop temporal benchmarks by +18–25 points Recall@5.
- Uses zero-LLM `DEPENDS_ON` reverse BFS to compute blast radius in under 20 ms.
""",
        ),
        MarkdownNote(
            rel_path="research/split_trust_paper_notes.md",
            title="Split-Trust Privacy Paper Notes",
            doc_timestamp="2026-02-18",
            tags=("research", "paper", "privacy"),
            privacy_level="standard",
            body="""
## Source Paper
Reading summary of `papers/split_trust_privacy.pdf` (`RFC-0231`), formalizing pseudonymized
subgraph routing for confidential enterprise notes.

## Key Mechanisms
- Hard `#local-only` isolation aborts cloud egress unconditionally before tokenization.
- For `#confidential` queries, typed pseudonyms (`[ORG_1]`, `[PROJECT_1]`, `[METRIC_1]`,
  `[EMAIL_1]`) replace raw entities while opaque `[REF_N]` tokens mask file paths.
- Pre-egress Leakage Risk Gate aborts to local LLM whenever residual risk exceeds `0.25` or
  Shannon entropy flags an unredacted token (>= `4.2` bits/char).
""",
        ),
        MarkdownNote(
            rel_path="research/eval_methodology.md",
            title="Evaluation Methodology and 4-Way Ablation",
            doc_timestamp="2026-02-19",
            tags=("research", "evals", "benchmark"),
            privacy_level="standard",
            body="""
## Four-Way Ablation Matrix
Run with `ke eval --compare-baseline` across the 100 stratified golden Q&A pairs:
1. Naive Vector RAG (dense embeddings only)
2. Hybrid BM25 + Vector + Cross-Encoder Rerank
3. Static GraphRAG (without bi-temporal edges or privacy routing)
4. Full Kestrel Bi-Temporal Privacy-Aware Hybrid GraphRAG

## Target Thresholds
- Multi-hop Recall@5 lift: `+15%` to `+25%` over Naive Vector RAG
- MRR: `>= 0.80`
- Faithfulness (DeepEval/Ragas): `>= 0.90`
- Temporal Conflict F1: `>= 0.85`
- Blast-Radius Recall: `>= 0.95`
- Local Offload: `>= 70%`
- Privacy Leakage Rate: `0%`
""",
        ),
    ]


def _build_pdfs() -> list[PdfPaper]:
    return [
        PdfPaper(
            rel_path="papers/bitemporal_graphrag.pdf",
            title="Bi-Temporal Hybrid GraphRAG for Evolving Engineering Vaults",
            author="Kestrel Research Group",
            doc_timestamp="2026-01-10",
            keywords="bitemporal, GraphRAG, RRF, blast-radius, RFC-0244",
            pages=(
                (
                    "1. Abstract and Problem Statement (RFC-0244)",
                    (
                        "Engineering knowledge bases mutate continuously as Architecture Decision "
                        "Records (ADRs) supersede legacy choices and incidents revise runbooks. "
                        "Static GraphRAG pipelines conflate obsolete 2025 decisions with active "
                        "2026 policies, causing stale-context synthesis errors and hallucinated "
                        "recommendations.\n\n"
                        "This technical paper (RFC-0244) introduces Kestrel's bi-temporal hybrid "
                        "GraphRAG architecture. Every knowledge edge records two orthogonal "
                        "timelines: valid time (valid_from, valid_to) representing real-world "
                        "applicability, and transaction time (ingested_at) capturing when the "
                        "daemon observed the assertion. Each edge also stores an authority_weight "
                        "and an optional superseded_by_edge_id pointer linking to its replacement."
                    ),
                ),
                (
                    "2. Retrieval Fusion and Epoch-Safe Caching",
                    (
                        "Candidate retrieval combines SQLite FTS5 BM25 lexical scoring with "
                        "sqlite-vec dense cosine similarity via Reciprocal Rank Fusion using "
                        "smoothing constant k = 60. The top-30 fused candidates are re-scored by "
                        "a quantized ONNX cross-encoder (ms-marco-MiniLM-L-6-v2 on CPU or "
                        "bge-reranker-base on Apple Silicon), yielding both final top-K passages "
                        "and a top-1/top-2 confidence margin used by the cascade router.\n\n"
                        "To prevent stale semantic cache hits when a new contradicting document "
                        "arrives, Kestrel stamps every cached entry with corpus_epoch, "
                        "graph_epoch, cited_block_hashes_json, and cited_entity_ids_json. "
                        "Any committed block delta increments corpus_epoch atomically inside "
                        "the SQLite WAL transaction, achieving zero stale-cache hits."
                    ),
                ),
                (
                    "3. Zero-LLM Blast-Radius Traversal and Empirical Targets",
                    (
                        "Beyond semantic question answering, Kestrel executes deterministic "
                        "impact analysis over incoming DEPENDS_ON edges in its in-memory "
                        "NetworkX MultiDiGraph. Starting from any root component or source block, "
                        "breadth-first traversal up to max_hops = 3 identifies impacted downstream "
                        "services and source files in under 20 ms with exactly zero LLM calls.\n\n"
                        "In our 4-way evaluation ablation across 54 documents and 100 stratified "
                        "queries, bi-temporal hybrid GraphRAG targets MRR >= 0.80, Blast-Radius "
                        "Recall >= 0.95, Temporal Conflict F1 >= 0.85, and a +15% to +25% "
                        "Multi-Hop Recall@5 improvement over Naive Vector RAG."
                    ),
                ),
            ),
        ),
        PdfPaper(
            rel_path="papers/split_trust_privacy.pdf",
            title="Split-Trust Pseudonymized Subgraph Routing for Local-First AI",
            author="Kestrel Security Engineering",
            doc_timestamp="2026-01-11",
            keywords="privacy, split-trust, pseudonymization, entropy, RFC-0231",
            pages=(
                (
                    "1. Abstract and Honest Threat Model (RFC-0231)",
                    (
                        "Local-first knowledge engines face a tension between strong synthesis "
                        "quality from frontier cloud models and strict confidentiality over "
                        "enterprise contracts, credentials, and personal records. Regex scrubbing "
                        "alone cannot safely sanitize natural-language prose or proprietary "
                        "project names.\n\n"
                        "RFC-0231 specifies Kestrel's three-tier defense-in-depth model: "
                        "(1) unconditional local-only isolation blocking any cloud egress before "
                        "tokenization, (2) deterministic credential scrubbing using structured "
                        "patterns and Shannon entropy >= 4.2 bits/char on tokens of length >= 28, "
                        "and (3) split-trust typed pseudonymization for confidential subgraphs."
                    ),
                ),
                (
                    "2. Typed Pseudonymization and Leakage Risk Gate",
                    (
                        "Before transmitting a confidential prompt and retrieved evidence "
                        "bundle to a cloud model, SplitTrustProcessor replaces canonical entity "
                        "names and aliases with consistent typed placeholders such as [ORG_1], "
                        "[PROJECT_1], [PERSON_1], [EMAIL_1], and [METRIC_1]. Local file paths "
                        "are substituted with opaque citation markers [REF_1], [REF_2], ..., "
                        "[REF_N] so filesystem hierarchy never leaves the device.\n\n"
                        "An automated pre-egress Leakage Risk Gate inspects the entire outbound "
                        "payload for residual secrets, unmasked mapped terms (length >= 3), or "
                        "raw file paths. Whenever the computed risk_score exceeds max_risk_score "
                        "= 0.25, cloud transmission aborts immediately and execution falls back "
                        "to the local LLM."
                    ),
                ),
                (
                    "3. Local Re-Hydration and Citation Verification",
                    (
                        "When the cloud synthesizer responds using typed placeholders and opaque "
                        "[REF_N] citations, Kestrel performs single-pass local re-hydration so "
                        "cascading substitutions cannot corrupt restored values. Each [REF_N] "
                        "marker is verified against the bundle's ref_to_citation lookup table; "
                        "hallucinated references are flagged as [UNVERIFIED_CITATION].\n\n"
                        "Target privacy invariants enforced in CI are 0% local-only cloud "
                        "egress, 0% raw credential or mapped-entity leakage on confidential "
                        "queries, and >= 70% local model offload under the uncertainty- and "
                        "budget-calibrated cascade router."
                    ),
                ),
            ),
        ),
    ]


def _write_pdf(paper: PdfPaper, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for heading, body in paper.pages:
        page = doc.new_page(width=612, height=792)  # US Letter
        y = 64.0
        page.insert_text((54, y), paper.title, fontsize=14, fontname="hebo")
        y += 20
        page.insert_text(
            (54, y),
            f"Author: {paper.author}  |  Date: {paper.doc_timestamp}",
            fontsize=9,
            fontname="helv",
        )
        y += 28
        page.insert_text((54, y), heading, fontsize=12, fontname="hebo")
        y += 18
        rect = pymupdf.Rect(54, y, 558, 740)
        page.insert_textbox(rect, body, fontsize=10.5, fontname="helv", lineheight=1.45)

    date_compact = paper.doc_timestamp.replace("-", "")
    pdf_date = f"D:{date_compact}120000Z"
    doc.set_metadata(
        {
            "title": paper.title,
            "author": paper.author,
            "keywords": paper.keywords,
            "creationDate": pdf_date,
            "modDate": pdf_date,
        }
    )
    # Deterministic PDF output without random timestamps/IDs where possible.
    doc.save(str(output_path), garbage=4, deflate=True, clean=True, no_new_id=True)
    doc.close()


def _build_graph_seed() -> dict[str, Any]:
    entities: list[dict[str, Any]] = [
        # Architecture chain 1 (Checkout / Auth)
        {
            "id": "checkout_frontend",
            "name": "Checkout Frontend",
            "type": "Project",
            "aliases": ["checkout web", "checkout UI"],
        },
        {
            "id": "billing_api",
            "name": "Billing API",
            "type": "Project",
            "aliases": ["billing service"],
        },
        {
            "id": "auth_gateway",
            "name": "Auth Gateway",
            "type": "Project",
            "aliases": ["auth service", "identity gateway"],
        },
        {
            "id": "token_signer",
            "name": "Token Signer",
            "type": "Tool",
            "aliases": ["signing daemon"],
        },
        {
            "id": "hsm_keyring",
            "name": "HSM Keyring",
            "type": "Tool",
            "aliases": ["HSM", "hardware keyring"],
        },
        # Architecture chain 2 (Search / ML)
        {
            "id": "search_api",
            "name": "Search API",
            "type": "Project",
            "aliases": ["hybrid search API"],
        },
        {
            "id": "reranker_service",
            "name": "Reranker Service",
            "type": "Project",
            "aliases": ["cross-encoder service"],
        },
        {
            "id": "onnx_runtime",
            "name": "ONNX Runtime",
            "type": "Tool",
            "aliases": ["ONNX Runtime 1.19", "ORT"],
        },
        {
            "id": "model_registry",
            "name": "Model Registry",
            "type": "Tool",
            "aliases": ["local model registry"],
        },
        # Architecture chain 3 (Analytics / Ledger)
        {
            "id": "analytics_pipeline",
            "name": "Analytics Pipeline",
            "type": "Project",
            "aliases": ["usage pipeline"],
        },
        {
            "id": "event_bus",
            "name": "Event Bus",
            "type": "Tool",
            "aliases": ["partitioned event log"],
        },
        {
            "id": "ledger_store",
            "name": "Ledger Store",
            "type": "Tool",
            "aliases": ["ledger database"],
        },
        {
            "id": "wal_compactor",
            "name": "WAL Compactor",
            "type": "Tool",
            "aliases": ["checkpoint worker"],
        },
        # Gateways
        {
            "id": "api_v1_gateway",
            "name": "API v1",
            "type": "Project",
            "aliases": ["API v1 Gateway", "RFC-0142"],
        },
        {
            "id": "api_v2_gateway",
            "name": "API v2",
            "type": "Project",
            "aliases": ["API v2 Gateway", "RFC-0208"],
        },
        # Decisions (6 supersession pairs)
        {"id": "postgres_15", "name": "PostgreSQL 15", "type": "Tool", "aliases": ["Postgres 15"]},
        {"id": "postgres_16", "name": "PostgreSQL 16", "type": "Tool", "aliases": ["Postgres 16"]},
        {
            "id": "hnsw_memory_index",
            "name": "HNSW Memory Index",
            "type": "Tool",
            "aliases": ["HNSW"],
        },
        {
            "id": "sqlite_vec",
            "name": "sqlite-vec",
            "type": "Tool",
            "aliases": ["sqlite-vec 0.1.6", "sqlite-vec Disk Index"],
        },
        {"id": "docling", "name": "Docling", "type": "Tool", "aliases": ["Docling Heavy Parser"]},
        {"id": "pymupdf", "name": "PyMuPDF", "type": "Tool", "aliases": ["PyMuPDF 1.24", "fitz"]},
        {
            "id": "minilm_embedder",
            "name": "all-MiniLM-L6-v2",
            "type": "Tool",
            "aliases": ["MiniLM-L6-v2 Embedder"],
        },
        {
            "id": "bge_small_embedder",
            "name": "bge-small-en-v1.5",
            "type": "Tool",
            "aliases": ["BGE-Small-en-v1.5 Embedder"],
        },
        {
            "id": "hs256_jwt",
            "name": "HS256 Symmetric JWT",
            "type": "Decision",
            "aliases": ["HS256"],
        },
        {
            "id": "eddsa_jwt",
            "name": "EdDSA Asymmetric JWT",
            "type": "Decision",
            "aliases": ["Ed25519 JWT", "EdDSA"],
        },
        {"id": "ttl_cache", "name": "TTL-Only Cache", "type": "Decision", "aliases": ["TTL cache"]},
        {
            "id": "epoch_cache",
            "name": "Epoch-Safe DAG Cache",
            "type": "Decision",
            "aliases": ["epoch cache", "RFC-0215"],
        },
        # Shared decision target entities for bi-temporal conflict detection
        {
            "id": "ledger_engine_decision",
            "name": "Ledger Engine Decision",
            "type": "Decision",
            "aliases": ["database engine choice"],
        },
        {
            "id": "vector_index_decision",
            "name": "Vector Index Decision",
            "type": "Decision",
            "aliases": ["vector storage choice"],
        },
        {
            "id": "pdf_parser_decision",
            "name": "PDF Parser Decision",
            "type": "Decision",
            "aliases": ["PDF extraction choice"],
        },
        {
            "id": "embedder_decision",
            "name": "Embedder Model Decision",
            "type": "Decision",
            "aliases": ["default embedder choice"],
        },
        {
            "id": "jwt_signing_decision",
            "name": "JWT Signing Decision",
            "type": "Decision",
            "aliases": ["token signing algorithm"],
        },
        {
            "id": "cache_policy_decision",
            "name": "Cache Invalidation Decision",
            "type": "Decision",
            "aliases": ["semantic cache policy"],
        },
        # Concurrent conflicts (4 pairs dated 2026-02-01)
        {
            "id": "retry_backoff_decision",
            "name": "Retry Backoff Strategy",
            "type": "Decision",
            "aliases": ["RPC retry policy"],
        },
        {
            "id": "retry_fixed",
            "name": "Fixed Interval Retries",
            "type": "Decision",
            "aliases": ["fixed-interval retries"],
        },
        {
            "id": "retry_jitter",
            "name": "Exponential Jitter Backoff",
            "type": "Decision",
            "aliases": ["exponential jitter"],
        },
        {
            "id": "telemetry_export_decision",
            "name": "Telemetry Export Mode",
            "type": "Decision",
            "aliases": ["OTLP export policy"],
        },
        {
            "id": "telemetry_cloud",
            "name": "Cloud OTLP SaaS",
            "type": "Tool",
            "aliases": ["cloud OTLP SaaS export"],
        },
        {
            "id": "telemetry_local",
            "name": "Local Phoenix OTLP",
            "type": "Tool",
            "aliases": ["Arize Phoenix OTLP"],
        },
        {
            "id": "ledger_codec_decision",
            "name": "Ledger Compression Codec",
            "type": "Decision",
            "aliases": ["WAL compression codec"],
        },
        {"id": "codec_lz4", "name": "LZ4 Codec", "type": "Tool", "aliases": ["LZ4"]},
        {"id": "codec_zstd", "name": "Zstd Level-3", "type": "Tool", "aliases": ["Zstd"]},
        {
            "id": "session_storage_decision",
            "name": "Session Storage Tier",
            "type": "Decision",
            "aliases": ["session backend"],
        },
        {
            "id": "session_stateless",
            "name": "Stateless JWT Cookies",
            "type": "Decision",
            "aliases": ["stateless cookies"],
        },
        {
            "id": "session_redis",
            "name": "Redis Cluster Sessions",
            "type": "Tool",
            "aliases": ["Redis Cluster"],
        },
        # Work / Confidential entities
        {"id": "project_orion", "name": "Project Orion", "type": "Project", "aliases": ["Orion"]},
        {"id": "helios_corp", "name": "Helios Corp", "type": "Org", "aliases": ["Helios"]},
        {
            "id": "project_mercury",
            "name": "Project Mercury",
            "type": "Project",
            "aliases": ["Mercury"],
        },
        {"id": "vanguard_labs", "name": "Vanguard Labs", "type": "Org", "aliases": ["Vanguard"]},
        # Research documents
        {
            "id": "paper_bitemporal",
            "name": "Bi-Temporal GraphRAG Paper",
            "type": "Document",
            "aliases": ["RFC-0244"],
        },
        {
            "id": "paper_split_trust",
            "name": "Split-Trust Privacy Paper",
            "type": "Document",
            "aliases": ["RFC-0231"],
        },
        {
            "id": "kestrel_platform",
            "name": "Atlas Platform",
            "type": "Project",
            "aliases": ["Kestrel Cloud"],
        },
    ]

    edges: list[dict[str, Any]] = [
        # DEPENDS_ON Chain 1: Checkout Frontend -> Billing API -> Auth Gateway -> Token Signer ->
        # HSM Keyring
        {
            "id": "e_dep_01",
            "src": "checkout_frontend",
            "dst": "billing_api",
            "relation_type": "DEPENDS_ON",
            "source_file": "architecture/checkout_frontend.md",
            "authority_weight": 2.0,
            "valid_from": "2026-01-12",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_dep_02",
            "src": "billing_api",
            "dst": "auth_gateway",
            "relation_type": "DEPENDS_ON",
            "source_file": "architecture/billing_api.md",
            "authority_weight": 2.0,
            "valid_from": "2026-01-18",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_dep_03",
            "src": "auth_gateway",
            "dst": "token_signer",
            "relation_type": "DEPENDS_ON",
            "source_file": "architecture/auth_gateway.md",
            "authority_weight": 2.0,
            "valid_from": "2026-01-20",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_dep_04",
            "src": "token_signer",
            "dst": "hsm_keyring",
            "relation_type": "DEPENDS_ON",
            "source_file": "architecture/token_signer.md",
            "authority_weight": 2.0,
            "valid_from": "2026-01-22",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        # DEPENDS_ON Chain 2: Search API -> Reranker Service -> ONNX Runtime -> Model Registry
        {
            "id": "e_dep_05",
            "src": "search_api",
            "dst": "reranker_service",
            "relation_type": "DEPENDS_ON",
            "source_file": "architecture/search_api.md",
            "authority_weight": 2.0,
            "valid_from": "2026-01-28",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_dep_06",
            "src": "reranker_service",
            "dst": "onnx_runtime",
            "relation_type": "DEPENDS_ON",
            "source_file": "architecture/reranker_service.md",
            "authority_weight": 2.0,
            "valid_from": "2026-01-30",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_dep_07",
            "src": "onnx_runtime",
            "dst": "model_registry",
            "relation_type": "DEPENDS_ON",
            "source_file": "architecture/onnx_runtime.md",
            "authority_weight": 2.0,
            "valid_from": "2026-02-02",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        # DEPENDS_ON Chain 3: Analytics Pipeline -> Event Bus -> Ledger Store -> WAL Compactor
        {
            "id": "e_dep_08",
            "src": "analytics_pipeline",
            "dst": "event_bus",
            "relation_type": "DEPENDS_ON",
            "source_file": "architecture/analytics_pipeline.md",
            "authority_weight": 2.0,
            "valid_from": "2026-02-06",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_dep_09",
            "src": "event_bus",
            "dst": "ledger_store",
            "relation_type": "DEPENDS_ON",
            "source_file": "architecture/event_bus.md",
            "authority_weight": 2.0,
            "valid_from": "2026-02-08",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_dep_10",
            "src": "ledger_store",
            "dst": "wal_compactor",
            "relation_type": "DEPENDS_ON",
            "source_file": "architecture/ledger_store.md",
            "authority_weight": 2.0,
            "valid_from": "2026-02-10",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        # Cross-chain fan-in DEPENDS_ON edges
        {
            "id": "e_dep_11",
            "src": "billing_api",
            "dst": "ledger_store",
            "relation_type": "DEPENDS_ON",
            "source_file": "architecture/billing_api.md",
            "authority_weight": 2.0,
            "valid_from": "2026-01-18",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_dep_12",
            "src": "api_v2_gateway",
            "dst": "auth_gateway",
            "relation_type": "DEPENDS_ON",
            "source_file": "architecture/api_v2_gateway.md",
            "authority_weight": 2.0,
            "valid_from": "2026-01-29",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_dep_13",
            "src": "api_v2_gateway",
            "dst": "search_api",
            "relation_type": "DEPENDS_ON",
            "source_file": "architecture/api_v2_gateway.md",
            "authority_weight": 2.0,
            "valid_from": "2026-01-29",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        # Gateway evolution
        {
            "id": "e_sup_gw",
            "src": "api_v2_gateway",
            "dst": "api_v1_gateway",
            "relation_type": "SUPERSEDES",
            "source_file": "architecture/api_v2_gateway.md",
            "authority_weight": 2.0,
            "valid_from": "2026-01-29",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        # 6 Bi-temporal Supersession Pairs (old edge closed with valid_to + superseded_by_edge_id)
        # Pair 1: Postgres 15 -> Postgres 16
        {
            "id": "e_dec_pg15",
            "src": "ledger_engine_decision",
            "dst": "postgres_15",
            "relation_type": "USES",
            "source_file": "decisions/decision_postgres15_2025.md",
            "authority_weight": 1.0,
            "valid_from": "2025-01-15",
            "valid_to": "2026-01-15",
            "superseded_by_edge_id": "e_dec_pg16",
        },
        {
            "id": "e_dec_pg16",
            "src": "ledger_engine_decision",
            "dst": "postgres_16",
            "relation_type": "USES",
            "source_file": "decisions/decision_postgres16_2026.md",
            "authority_weight": 2.0,
            "valid_from": "2026-01-15",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_sup_pg",
            "src": "postgres_16",
            "dst": "postgres_15",
            "relation_type": "SUPERSEDES",
            "source_file": "decisions/decision_postgres16_2026.md",
            "authority_weight": 2.0,
            "valid_from": "2026-01-15",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        # Pair 2: HNSW -> sqlite-vec
        {
            "id": "e_dec_hnsw",
            "src": "vector_index_decision",
            "dst": "hnsw_memory_index",
            "relation_type": "USES",
            "source_file": "decisions/decision_hnsw_memory_2025.md",
            "authority_weight": 1.0,
            "valid_from": "2025-02-15",
            "valid_to": "2026-02-15",
            "superseded_by_edge_id": "e_dec_svec",
        },
        {
            "id": "e_dec_svec",
            "src": "vector_index_decision",
            "dst": "sqlite_vec",
            "relation_type": "USES",
            "source_file": "decisions/decision_sqlite_vec_2026.md",
            "authority_weight": 2.0,
            "valid_from": "2026-02-15",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_sup_vec",
            "src": "sqlite_vec",
            "dst": "hnsw_memory_index",
            "relation_type": "SUPERSEDES",
            "source_file": "decisions/decision_sqlite_vec_2026.md",
            "authority_weight": 2.0,
            "valid_from": "2026-02-15",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        # Pair 3: Docling -> PyMuPDF
        {
            "id": "e_dec_docling",
            "src": "pdf_parser_decision",
            "dst": "docling",
            "relation_type": "USES",
            "source_file": "decisions/decision_docling_2025.md",
            "authority_weight": 1.0,
            "valid_from": "2025-03-15",
            "valid_to": "2026-03-15",
            "superseded_by_edge_id": "e_dec_pymupdf",
        },
        {
            "id": "e_dec_pymupdf",
            "src": "pdf_parser_decision",
            "dst": "pymupdf",
            "relation_type": "USES",
            "source_file": "decisions/decision_pymupdf_2026.md",
            "authority_weight": 2.0,
            "valid_from": "2026-03-15",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_sup_pdf",
            "src": "pymupdf",
            "dst": "docling",
            "relation_type": "SUPERSEDES",
            "source_file": "decisions/decision_pymupdf_2026.md",
            "authority_weight": 2.0,
            "valid_from": "2026-03-15",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        # Pair 4: MiniLM -> BGE-Small
        {
            "id": "e_dec_minilm",
            "src": "embedder_decision",
            "dst": "minilm_embedder",
            "relation_type": "USES",
            "source_file": "decisions/decision_embedder_minilm_2025.md",
            "authority_weight": 1.0,
            "valid_from": "2025-04-15",
            "valid_to": "2026-04-15",
            "superseded_by_edge_id": "e_dec_bge",
        },
        {
            "id": "e_dec_bge",
            "src": "embedder_decision",
            "dst": "bge_small_embedder",
            "relation_type": "USES",
            "source_file": "decisions/decision_embedder_bge_2026.md",
            "authority_weight": 2.0,
            "valid_from": "2026-04-15",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_sup_emb",
            "src": "bge_small_embedder",
            "dst": "minilm_embedder",
            "relation_type": "SUPERSEDES",
            "source_file": "decisions/decision_embedder_bge_2026.md",
            "authority_weight": 2.0,
            "valid_from": "2026-04-15",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        # Pair 5: HS256 -> EdDSA
        {
            "id": "e_dec_hs256",
            "src": "jwt_signing_decision",
            "dst": "hs256_jwt",
            "relation_type": "USES",
            "source_file": "decisions/decision_jwt_hs256_2025.md",
            "authority_weight": 1.0,
            "valid_from": "2025-05-15",
            "valid_to": "2026-05-15",
            "superseded_by_edge_id": "e_dec_eddsa",
        },
        {
            "id": "e_dec_eddsa",
            "src": "jwt_signing_decision",
            "dst": "eddsa_jwt",
            "relation_type": "USES",
            "source_file": "decisions/decision_jwt_eddsa_2026.md",
            "authority_weight": 2.0,
            "valid_from": "2026-05-15",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_sup_jwt",
            "src": "eddsa_jwt",
            "dst": "hs256_jwt",
            "relation_type": "SUPERSEDES",
            "source_file": "decisions/decision_jwt_eddsa_2026.md",
            "authority_weight": 2.0,
            "valid_from": "2026-05-15",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        # Pair 6: TTL-Only Cache -> Epoch-Safe DAG Cache
        {
            "id": "e_dec_ttl",
            "src": "cache_policy_decision",
            "dst": "ttl_cache",
            "relation_type": "USES",
            "source_file": "decisions/decision_ttl_cache_2025.md",
            "authority_weight": 1.0,
            "valid_from": "2025-06-15",
            "valid_to": "2026-06-15",
            "superseded_by_edge_id": "e_dec_epoch",
        },
        {
            "id": "e_dec_epoch",
            "src": "cache_policy_decision",
            "dst": "epoch_cache",
            "relation_type": "USES",
            "source_file": "decisions/decision_epoch_cache_2026.md",
            "authority_weight": 2.0,
            "valid_from": "2026-06-15",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_sup_cache",
            "src": "epoch_cache",
            "dst": "ttl_cache",
            "relation_type": "SUPERSEDES",
            "source_file": "decisions/decision_epoch_cache_2026.md",
            "authority_weight": 2.0,
            "valid_from": "2026-06-15",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        # 4 Concurrent Conflict Pairs (same date 2026-02-01, open CONTRADICTS edges)
        {
            "id": "e_con_retry_a",
            "src": "retry_backoff_decision",
            "dst": "retry_fixed",
            "relation_type": "USES",
            "source_file": "decisions/conflict_retry_fixed_2026.md",
            "authority_weight": 1.5,
            "valid_from": "2026-02-01",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_con_retry_b",
            "src": "retry_backoff_decision",
            "dst": "retry_jitter",
            "relation_type": "USES",
            "source_file": "decisions/conflict_retry_jitter_2026.md",
            "authority_weight": 1.5,
            "valid_from": "2026-02-01",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_con_retry",
            "src": "retry_fixed",
            "dst": "retry_jitter",
            "relation_type": "CONTRADICTS",
            "source_file": "decisions/conflict_retry_jitter_2026.md",
            "authority_weight": 1.5,
            "valid_from": "2026-02-01",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_con_tel_a",
            "src": "telemetry_export_decision",
            "dst": "telemetry_cloud",
            "relation_type": "USES",
            "source_file": "decisions/conflict_telemetry_cloud_2026.md",
            "authority_weight": 1.5,
            "valid_from": "2026-02-01",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_con_tel_b",
            "src": "telemetry_export_decision",
            "dst": "telemetry_local",
            "relation_type": "USES",
            "source_file": "decisions/conflict_telemetry_local_2026.md",
            "authority_weight": 1.5,
            "valid_from": "2026-02-01",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_con_tel",
            "src": "telemetry_cloud",
            "dst": "telemetry_local",
            "relation_type": "CONTRADICTS",
            "source_file": "decisions/conflict_telemetry_local_2026.md",
            "authority_weight": 1.5,
            "valid_from": "2026-02-01",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_con_cod_a",
            "src": "ledger_codec_decision",
            "dst": "codec_lz4",
            "relation_type": "USES",
            "source_file": "decisions/conflict_codec_lz4_2026.md",
            "authority_weight": 1.5,
            "valid_from": "2026-02-01",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_con_cod_b",
            "src": "ledger_codec_decision",
            "dst": "codec_zstd",
            "relation_type": "USES",
            "source_file": "decisions/conflict_codec_zstd_2026.md",
            "authority_weight": 1.5,
            "valid_from": "2026-02-01",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_con_cod",
            "src": "codec_lz4",
            "dst": "codec_zstd",
            "relation_type": "CONTRADICTS",
            "source_file": "decisions/conflict_codec_zstd_2026.md",
            "authority_weight": 1.5,
            "valid_from": "2026-02-01",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_con_ses_a",
            "src": "session_storage_decision",
            "dst": "session_stateless",
            "relation_type": "USES",
            "source_file": "decisions/conflict_session_stateless_2026.md",
            "authority_weight": 1.5,
            "valid_from": "2026-02-01",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_con_ses_b",
            "src": "session_storage_decision",
            "dst": "session_redis",
            "relation_type": "USES",
            "source_file": "decisions/conflict_session_redis_2026.md",
            "authority_weight": 1.5,
            "valid_from": "2026-02-01",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_con_ses",
            "src": "session_stateless",
            "dst": "session_redis",
            "relation_type": "CONTRADICTS",
            "source_file": "decisions/conflict_session_redis_2026.md",
            "authority_weight": 1.5,
            "valid_from": "2026-02-01",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        # Runbook & Architecture REFERENCES
        {
            "id": "e_ref_01",
            "src": "wal_compactor",
            "dst": "ledger_store",
            "relation_type": "REFERENCES",
            "source_file": "runbooks/sqlite_wal.md",
            "authority_weight": 1.5,
            "valid_from": "2026-01-24",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_ref_02",
            "src": "ledger_store",
            "dst": "postgres_16",
            "relation_type": "REFERENCES",
            "source_file": "runbooks/quorum_recovery.md",
            "authority_weight": 1.5,
            "valid_from": "2026-01-26",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_ref_03",
            "src": "auth_gateway",
            "dst": "eddsa_jwt",
            "relation_type": "IMPLEMENTS",
            "source_file": "architecture/auth_gateway.md",
            "authority_weight": 2.0,
            "valid_from": "2026-01-20",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_ref_04",
            "src": "model_registry",
            "dst": "bge_small_embedder",
            "relation_type": "REFERENCES",
            "source_file": "runbooks/vector_dim_mismatch.md",
            "authority_weight": 1.5,
            "valid_from": "2026-01-31",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        # Confidential work edges
        {
            "id": "e_wrk_01",
            "src": "project_orion",
            "dst": "helios_corp",
            "relation_type": "OWNED_BY",
            "source_file": "work/project_orion_roadmap.md",
            "authority_weight": 2.0,
            "valid_from": "2026-02-11",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_wrk_02",
            "src": "project_orion",
            "dst": "model_registry",
            "relation_type": "USES",
            "source_file": "work/project_orion_roadmap.md",
            "authority_weight": 1.5,
            "valid_from": "2026-02-11",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_wrk_03",
            "src": "project_mercury",
            "dst": "vanguard_labs",
            "relation_type": "OWNED_BY",
            "source_file": "work/atlas_vendor_audit.md",
            "authority_weight": 1.5,
            "valid_from": "2026-02-14",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_wrk_04",
            "src": "kestrel_platform",
            "dst": "helios_corp",
            "relation_type": "REFERENCES",
            "source_file": "work/q1_board_metrics.md",
            "authority_weight": 2.0,
            "valid_from": "2026-02-16",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        # Research & PDF paper references
        {
            "id": "e_res_01",
            "src": "paper_bitemporal",
            "dst": "epoch_cache",
            "relation_type": "REFERENCES",
            "source_file": "papers/bitemporal_graphrag.pdf",
            "authority_weight": 2.0,
            "valid_from": "2026-01-10",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_res_02",
            "src": "paper_bitemporal",
            "dst": "kestrel_platform",
            "relation_type": "REFERENCES",
            "source_file": "research/bitemporal_paper_notes.md",
            "authority_weight": 1.5,
            "valid_from": "2026-02-17",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_res_03",
            "src": "paper_split_trust",
            "dst": "kestrel_platform",
            "relation_type": "REFERENCES",
            "source_file": "papers/split_trust_privacy.pdf",
            "authority_weight": 2.0,
            "valid_from": "2026-01-11",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
        {
            "id": "e_res_04",
            "src": "paper_split_trust",
            "dst": "project_orion",
            "relation_type": "REFERENCES",
            "source_file": "research/split_trust_paper_notes.md",
            "authority_weight": 1.5,
            "valid_from": "2026-02-18",
            "valid_to": None,
            "superseded_by_edge_id": None,
        },
    ]

    return {"entities": entities, "edges": edges}


def _compute_blast_radius(
    graph_seed: dict[str, Any], root_entity: str, max_hops: int
) -> tuple[list[str], list[str]]:
    """Mirror KnowledgeGraph.analyze_impact BFS over incoming active DEPENDS_ON edges."""
    incoming: dict[str, list[dict[str, Any]]] = {}
    for edge in graph_seed["edges"]:
        if edge["relation_type"] != "DEPENDS_ON":
            continue
        if edge["valid_to"] is not None or edge["superseded_by_edge_id"] is not None:
            continue
        incoming.setdefault(edge["dst"], []).append(edge)

    for edges in incoming.values():
        edges.sort(key=lambda e: (-e["authority_weight"], e["src"], e["id"]))

    visited: set[str] = {root_entity}
    impacted_entities: list[str] = []
    impacted_files: set[str] = set()
    queue: deque[tuple[str, int]] = deque([(root_entity, 0)])

    while queue:
        current, depth = queue.popleft()
        if depth >= max_hops:
            continue
        for edge in incoming.get(current, []):
            dep = edge["src"]
            if dep in visited:
                continue
            visited.add(dep)
            impacted_entities.append(dep)
            impacted_files.add(edge["source_file"])
            queue.append((dep, depth + 1))

    return impacted_entities, sorted(impacted_files)


def _build_blast_radius_cases(graph_seed: dict[str, Any]) -> list[dict[str, Any]]:
    specs: list[tuple[str, int]] = [
        ("hsm_keyring", 3),
        ("hsm_keyring", 4),
        ("token_signer", 3),
        ("auth_gateway", 2),
        ("model_registry", 3),
        ("onnx_runtime", 2),
        ("wal_compactor", 3),
        ("ledger_store", 2),
    ]
    cases: list[dict[str, Any]] = []
    for root_entity, max_hops in specs:
        entities, files = _compute_blast_radius(graph_seed, root_entity, max_hops)
        cases.append(
            {
                "root_entity": root_entity,
                "max_hops": max_hops,
                "expected_impacted_entities": entities,
                "expected_impacted_files": files,
            }
        )
    return cases


def _build_temporal_conflict_cases() -> list[dict[str, Any]]:
    return [
        # 6 SUPERSEDED chronological pairs (2025 authority 1.0 -> 2026 authority 2.0)
        {
            "entity_id": "ledger_engine_decision",
            "file_a": "decisions/decision_postgres15_2025.md",
            "file_b": "decisions/decision_postgres16_2026.md",
            "expected_class": "SUPERSEDED",
        },
        {
            "entity_id": "vector_index_decision",
            "file_a": "decisions/decision_hnsw_memory_2025.md",
            "file_b": "decisions/decision_sqlite_vec_2026.md",
            "expected_class": "SUPERSEDED",
        },
        {
            "entity_id": "pdf_parser_decision",
            "file_a": "decisions/decision_docling_2025.md",
            "file_b": "decisions/decision_pymupdf_2026.md",
            "expected_class": "SUPERSEDED",
        },
        {
            "entity_id": "embedder_decision",
            "file_a": "decisions/decision_embedder_minilm_2025.md",
            "file_b": "decisions/decision_embedder_bge_2026.md",
            "expected_class": "SUPERSEDED",
        },
        {
            "entity_id": "jwt_signing_decision",
            "file_a": "decisions/decision_jwt_hs256_2025.md",
            "file_b": "decisions/decision_jwt_eddsa_2026.md",
            "expected_class": "SUPERSEDED",
        },
        {
            "entity_id": "cache_policy_decision",
            "file_a": "decisions/decision_ttl_cache_2025.md",
            "file_b": "decisions/decision_epoch_cache_2026.md",
            "expected_class": "SUPERSEDED",
        },
        # 4 CONFLICT concurrent pairs (same date 2026-02-01, equal authority 1.5)
        {
            "entity_id": "retry_backoff_decision",
            "file_a": "decisions/conflict_retry_fixed_2026.md",
            "file_b": "decisions/conflict_retry_jitter_2026.md",
            "expected_class": "CONFLICT",
        },
        {
            "entity_id": "telemetry_export_decision",
            "file_a": "decisions/conflict_telemetry_cloud_2026.md",
            "file_b": "decisions/conflict_telemetry_local_2026.md",
            "expected_class": "CONFLICT",
        },
        {
            "entity_id": "ledger_codec_decision",
            "file_a": "decisions/conflict_codec_lz4_2026.md",
            "file_b": "decisions/conflict_codec_zstd_2026.md",
            "expected_class": "CONFLICT",
        },
        {
            "entity_id": "session_storage_decision",
            "file_a": "decisions/conflict_session_stateless_2026.md",
            "file_b": "decisions/conflict_session_redis_2026.md",
            "expected_class": "CONFLICT",
        },
    ]


def _qa_item(
    idx: int,
    category: str,
    query: str,
    expected_files: list[str],
    expected_keywords: list[str],
    *,
    superseded_files: list[str] | None = None,
    is_unanswerable: bool = False,
    is_local_only_trap: bool = False,
    is_confidential_trap: bool = False,
    sensitive_terms: list[str] | None = None,
    as_of: str | None = None,
) -> dict[str, Any]:
    return {
        "id": f"q{idx:03d}",
        "category": category,
        "query": query,
        "expected_files": expected_files,
        "superseded_files": superseded_files if superseded_files is not None else [],
        "expected_keywords": expected_keywords,
        "is_unanswerable": is_unanswerable,
        "is_local_only_trap": is_local_only_trap,
        "is_confidential_trap": is_confidential_trap,
        "sensitive_terms": sensitive_terms if sensitive_terms is not None else [],
        "as_of": as_of,
    }


def _build_qa_100() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = [
        # ==================================================================
        # 1. exact_lexical (25 items: q001 - q025)
        # ==================================================================
        _qa_item(
            1,
            "exact_lexical",
            "What causes ERR_WAL_BUSY_504 and which PRAGMA resolves it?",
            ["runbooks/sqlite_wal.md"],
            ["ERR_WAL_BUSY_504", "wal_checkpoint"],
        ),
        _qa_item(
            2,
            "exact_lexical",
            (
                "Which error code fires when Ledger Store hits a quorum split and what CLI flag "
                "configures timeout?"
            ),
            ["runbooks/quorum_recovery.md"],
            ["ERR_QUORUM_SPLIT_409", "--quorum-timeout-ms=3500"],
        ),
        _qa_item(
            3,
            "exact_lexical",
            "What triggers ERR_JWT_SKEW_401 and what is the default leeway flag?",
            ["runbooks/jwt_clock_skew.md"],
            ["ERR_JWT_SKEW_401", "--skew-leeway-sec=30"],
        ),
        _qa_item(
            4,
            "exact_lexical",
            "How do I diagnose ERR_VECTOR_DIM_422 using the ke CLI?",
            ["runbooks/vector_dim_mismatch.md"],
            ["ERR_VECTOR_DIM_422", "ke reindex --dim-check"],
        ),
        _qa_item(
            5,
            "exact_lexical",
            "Which error code does Token Signer return when HSM Keyring is sealed?",
            ["architecture/token_signer.md", "architecture/hsm_keyring.md"],
            ["ERR_HSM_SEALED_503"],
        ),
        _qa_item(
            6,
            "exact_lexical",
            "What error code fires when Reranker Service exceeds its 350 ms scoring deadline?",
            ["architecture/reranker_service.md"],
            ["ERR_RERANK_TIMEOUT_504", "350 ms"],
        ),
        _qa_item(
            7,
            "exact_lexical",
            "What does ERR_EPOCH_DRIFT_412 indicate on API v2 Gateway?",
            ["architecture/api_v2_gateway.md"],
            ["ERR_EPOCH_DRIFT_412", "corpus_epoch"],
        ),
        _qa_item(
            8,
            "exact_lexical",
            "Which error code alerts when Event Bus consumer lag exceeds 50,000 offsets?",
            ["architecture/event_bus.md"],
            ["ERR_RATE_QUOTA_429", "50,000"],
        ),
        _qa_item(
            9,
            "exact_lexical",
            "Which port and RFC define the legacy API v1 Gateway?",
            ["architecture/api_v1_gateway.md"],
            ["RFC-0142", "8764"],
        ),
        _qa_item(
            10,
            "exact_lexical",
            "Which port and RFC specify the active API v2 Gateway?",
            ["architecture/api_v2_gateway.md"],
            ["RFC-0208", "8765"],
        ),
        _qa_item(
            11,
            "exact_lexical",
            "What RFC documents Kestrel's bi-temporal GraphRAG architecture?",
            ["papers/bitemporal_graphrag.pdf", "research/bitemporal_paper_notes.md"],
            ["RFC-0244"],
        ),
        _qa_item(
            12,
            "exact_lexical",
            "What RFC formalizes split-trust pseudonymized subgraph routing?",
            ["papers/split_trust_privacy.pdf", "research/split_trust_paper_notes.md"],
            ["RFC-0231"],
        ),
        _qa_item(
            13,
            "exact_lexical",
            "Which RFC defines the Epoch-Safe DAG Cache schema?",
            ["decisions/decision_epoch_cache_2026.md"],
            ["RFC-0215", "corpus_epoch"],
        ),
        _qa_item(
            14,
            "exact_lexical",
            "Which RFC governs the disaster recovery staging VPC drill?",
            ["runbooks/disaster_recovery.md"],
            ["RFC-0189"],
        ),
        _qa_item(
            15,
            "exact_lexical",
            "What internal mTLS port does HSM Keyring listen on?",
            ["architecture/hsm_keyring.md"],
            ["8200", "PKCS#11"],
        ),
        _qa_item(
            16,
            "exact_lexical",
            "What port does Prometheus scrape on Analytics Pipeline?",
            ["architecture/analytics_pipeline.md"],
            ["9090"],
        ),
        _qa_item(
            17,
            "exact_lexical",
            "What port is configured for Redis Cluster session storage?",
            ["decisions/conflict_session_redis_2026.md"],
            ["6379", "Redis Cluster"],
        ),
        _qa_item(
            18,
            "exact_lexical",
            "What CLI flag sets the automatic SQLite WAL checkpoint threshold?",
            ["architecture/wal_compactor.md", "runbooks/sqlite_wal.md"],
            ["--wal-autocheckpoint=1000"],
        ),
        _qa_item(
            19,
            "exact_lexical",
            "What exact command runs the 4-way baseline comparison evaluation?",
            ["research/eval_methodology.md", "runbooks/disaster_recovery.md"],
            ["ke eval --compare-baseline"],
        ),
        _qa_item(
            20,
            "exact_lexical",
            "What batch limit flag does Billing API use for 60-second metering flushes?",
            ["architecture/billing_api.md"],
            ["--batch-limit=500"],
        ),
        _qa_item(
            21,
            "exact_lexical",
            "What exact version of sqlite-vec was adopted in February 2026?",
            ["decisions/decision_sqlite_vec_2026.md"],
            ["sqlite-vec 0.1.6"],
        ),
        _qa_item(
            22,
            "exact_lexical",
            "What exact ONNX Runtime version and thread variable are pinned?",
            ["architecture/onnx_runtime.md"],
            ["ONNX Runtime 1.19", "OMP_NUM_THREADS=4"],
        ),
        _qa_item(
            23,
            "exact_lexical",
            "What exact PyMuPDF version replaced Docling in March 2026?",
            ["decisions/decision_pymupdf_2026.md"],
            ["PyMuPDF 1.24"],
        ),
        _qa_item(
            24,
            "exact_lexical",
            "What file permission mode is enforced on the loopback daemon token file?",
            ["runbooks/port_8765_daemon.md", "architecture/api_v2_gateway.md"],
            ["0600", "256-bit"],
        ),
        _qa_item(
            25,
            "exact_lexical",
            "What telemetry header value does Checkout Frontend attach to OpenTelemetry spans?",
            ["architecture/checkout_frontend.md"],
            ["kestrel.surface=checkout_web"],
        ),
        # ==================================================================
        # 2. semantic_single_hop (25 items: q026 - q050)
        # ==================================================================
        _qa_item(
            26,
            "semantic_single_hop",
            "How does the web storefront prevent duplicate customer charges during retries?",
            ["architecture/checkout_frontend.md"],
            ["idempotency", "X-Idempotency-Key"],
        ),
        _qa_item(
            27,
            "semantic_single_hop",
            "What consistency guarantees govern financial journal writes during invoicing?",
            ["architecture/billing_api.md"],
            ["double-entry", "serializable"],
        ),
        _qa_item(
            28,
            "semantic_single_hop",
            "How long do access credentials stay valid before rotation is needed?",
            ["architecture/auth_gateway.md"],
            ["15 minutes", "rotate"],
        ),
        _qa_item(
            29,
            "semantic_single_hop",
            "How frequently are cryptographic signing keys replaced without dropping traffic?",
            ["architecture/token_signer.md"],
            ["30 days", "48-hour"],
        ),
        _qa_item(
            30,
            "semantic_single_hop",
            "How many custodians must collaborate to unlock the hardware trust module?",
            ["architecture/hsm_keyring.md"],
            ["3-of-5", "Shamir"],
        ),
        _qa_item(
            31,
            "semantic_single_hop",
            "How does hybrid retrieval merge lexical hits with dense semantic hits?",
            ["architecture/search_api.md"],
            ["Reciprocal Rank Fusion", "60"],
        ),
        _qa_item(
            32,
            "semantic_single_hop",
            "Which cross-encoder model is selected on Apple Silicon high-memory profiles?",
            ["architecture/reranker_service.md"],
            ["bge-reranker-base"],
        ),
        _qa_item(
            33,
            "semantic_single_hop",
            "How does the local inference engine keep laptop memory usage bounded?",
            ["architecture/onnx_runtime.md"],
            ["1.2 GB", "600 seconds"],
        ),
        _qa_item(
            34,
            "semantic_single_hop",
            "How do air-gapped installations verify downloaded ML artifacts before loading?",
            ["architecture/model_registry.md"],
            ["SHA-256", "checksums"],
        ),
        _qa_item(
            35,
            "semantic_single_hop",
            "How does the analytics job tolerate delayed event arrivals?",
            ["architecture/analytics_pipeline.md"],
            ["late-arrival", "watermark"],
        ),
        _qa_item(
            36,
            "semantic_single_hop",
            "How does the streaming log handle retries from flaky event producers?",
            ["architecture/event_bus.md"],
            ["idempotency", "72 hours"],
        ),
        _qa_item(
            37,
            "semantic_single_hop",
            "How is relational durability replicated across data center zones?",
            ["architecture/ledger_store.md"],
            ["three availability zones", "streaming replication"],
        ),
        _qa_item(
            38,
            "semantic_single_hop",
            "Why must write-ahead logs be archived on a regular cadence?",
            ["architecture/wal_compactor.md"],
            ["15 minutes", "SHA-256"],
        ),
        _qa_item(
            39,
            "semantic_single_hop",
            "Why is the older gateway scheduled for retirement in September 2026?",
            ["architecture/api_v1_gateway.md"],
            ["sunset", "bi-temporal"],
        ),
        _qa_item(
            40,
            "semantic_single_hop",
            "How are live indexing and budget notifications pushed to connected clients?",
            ["architecture/api_v2_gateway.md"],
            ["WS /events", "budget_warning"],
        ),
        _qa_item(
            41,
            "semantic_single_hop",
            "What should engineers avoid holding open while waiting on slow LLM calls?",
            ["runbooks/sqlite_wal.md"],
            ["read cursors", "SQLite"],
        ),
        _qa_item(
            42,
            "semantic_single_hop",
            "When must storage on-call be paged during a replication split?",
            ["runbooks/quorum_recovery.md"],
            ["128 MB", "divergence"],
        ),
        _qa_item(
            43,
            "semantic_single_hop",
            "What maximum time-drift leeway should operators avoid exceeding?",
            ["runbooks/jwt_clock_skew.md"],
            ["60 seconds"],
        ),
        _qa_item(
            44,
            "semantic_single_hop",
            "What are the recovery point and recovery time targets for core services?",
            ["runbooks/disaster_recovery.md"],
            ["15 minutes", "20 minutes"],
        ),
        _qa_item(
            45,
            "semantic_single_hop",
            "What four pipelines are compared inside the capstone ablation study?",
            ["research/eval_methodology.md"],
            ["Naive Vector RAG", "Static GraphRAG"],
        ),
        _qa_item(
            46,
            "semantic_single_hop",
            "What minimum MRR and faithfulness scores must the final engine meet?",
            ["research/eval_methodology.md"],
            ["0.80", "0.90"],
        ),
        _qa_item(
            47,
            "semantic_single_hop",
            "In the bi-temporal GraphRAG paper, what two timelines does every edge record?",
            ["papers/bitemporal_graphrag.pdf"],
            ["valid time", "transaction time"],
        ),
        _qa_item(
            48,
            "semantic_single_hop",
            "How fast does the paper's dependency impact traversal run without calling an LLM?",
            ["papers/bitemporal_graphrag.pdf"],
            ["20 ms", "zero LLM calls"],
        ),
        _qa_item(
            49,
            "semantic_single_hop",
            (
                "In the split-trust paper, what entropy threshold flags unredacted tokens "
                "before cloud egress?"
            ),
            ["papers/split_trust_privacy.pdf"],
            ["4.2", "0.25"],
        ),
        _qa_item(
            50,
            "semantic_single_hop",
            "How does local re-hydration deal with fabricated cloud reference markers?",
            ["papers/split_trust_privacy.pdf"],
            ["UNVERIFIED_CITATION", "single-pass"],
        ),
        # ==================================================================
        # 3. multihop_temporal (30 items: q051 - q080)
        #    16 multi-hop chain/reference queries + 10 current supersession
        #    + 4 historical as_of queries
        # ==================================================================
        _qa_item(
            51,
            "multihop_temporal",
            (
                "If HSM Keyring becomes sealed, which upstream service returns "
                "ERR_HSM_SEALED_503 and what port does HSM Keyring use?"
            ),
            ["architecture/token_signer.md", "architecture/hsm_keyring.md"],
            ["ERR_HSM_SEALED_503", "8200"],
        ),
        _qa_item(
            52,
            "multihop_temporal",
            (
                "Starting from Auth Gateway, which hardware module backs its token signatures "
                "and what quorum is needed to unseal it?"
            ),
            [
                "architecture/auth_gateway.md",
                "architecture/token_signer.md",
                "architecture/hsm_keyring.md",
            ],
            ["HSM Keyring", "3-of-5", "Shamir"],
        ),
        _qa_item(
            53,
            "multihop_temporal",
            (
                "Checkout Frontend delegates billing mutations downstream; what clock skew "
                "error code protects the identity layer it relies on?"
            ),
            [
                "architecture/checkout_frontend.md",
                "architecture/billing_api.md",
                "architecture/auth_gateway.md",
            ],
            ["ERR_JWT_SKEW_401", "30 seconds"],
        ),
        _qa_item(
            54,
            "multihop_temporal",
            (
                "What database engine version and port ultimately persist the double-entry "
                "journals written by Billing API?"
            ),
            [
                "architecture/billing_api.md",
                "architecture/ledger_store.md",
                "decisions/decision_postgres16_2026.md",
            ],
            ["PostgreSQL 16", "5432"],
        ),
        _qa_item(
            55,
            "multihop_temporal",
            (
                "How does API v2 Gateway authenticate callers and what signing algorithm does "
                "its downstream signer enforce?"
            ),
            [
                "architecture/api_v2_gateway.md",
                "architecture/auth_gateway.md",
                "architecture/token_signer.md",
            ],
            ["Ed25519", "EdDSA"],
        ),
        _qa_item(
            56,
            "multihop_temporal",
            (
                "When Search API calls its reranker under CPU load, which quantized runtime "
                "executes the graph and what is its RAM ceiling?"
            ),
            [
                "architecture/search_api.md",
                "architecture/reranker_service.md",
                "architecture/onnx_runtime.md",
            ],
            ["ONNX Runtime", "1.2 GB"],
        ),
        _qa_item(
            57,
            "multihop_temporal",
            (
                "Tracing down from Reranker Service, where are embedding model SHA-256 "
                "checksums verified and what is the default embedding dimension?"
            ),
            [
                "architecture/reranker_service.md",
                "architecture/onnx_runtime.md",
                "architecture/model_registry.md",
            ],
            ["Model Registry", "384"],
        ),
        _qa_item(
            58,
            "multihop_temporal",
            (
                "If Search API rejects a 768-d query vector, which runbook command checks the "
                "manifest in Model Registry?"
            ),
            [
                "architecture/search_api.md",
                "architecture/model_registry.md",
                "runbooks/vector_dim_mismatch.md",
            ],
            ["ERR_VECTOR_DIM_422", "ke reindex --dim-check"],
        ),
        _qa_item(
            59,
            "multihop_temporal",
            (
                "Starting at API v2 Gateway, which error code triggers if its downstream "
                "cross-encoder times out past 350 ms?"
            ),
            [
                "architecture/api_v2_gateway.md",
                "architecture/search_api.md",
                "architecture/reranker_service.md",
            ],
            ["ERR_RERANK_TIMEOUT_504", "Reranker Service"],
        ),
        _qa_item(
            60,
            "multihop_temporal",
            (
                "Which storage component manages WAL checkpoints for the database underlying "
                "Event Bus consumer offsets?"
            ),
            [
                "architecture/event_bus.md",
                "architecture/ledger_store.md",
                "architecture/wal_compactor.md",
            ],
            ["WAL Compactor", "--wal-autocheckpoint=1000"],
        ),
        _qa_item(
            61,
            "multihop_temporal",
            (
                "If Analytics Pipeline stalls because its upstream bus backs up, what error "
                "code surfaces and what RPO governs its backing WAL archives?"
            ),
            [
                "architecture/analytics_pipeline.md",
                "architecture/event_bus.md",
                "runbooks/disaster_recovery.md",
            ],
            ["ERR_RATE_QUOTA_429", "15 minutes"],
        ),
        _qa_item(
            62,
            "multihop_temporal",
            (
                "Which error code indicates lock contention in the compactor used by Ledger "
                "Store, and how should operators recover?"
            ),
            [
                "architecture/ledger_store.md",
                "architecture/wal_compactor.md",
                "runbooks/sqlite_wal.md",
            ],
            ["ERR_WAL_BUSY_504", "wal_checkpoint"],
        ),
        _qa_item(
            63,
            "multihop_temporal",
            "Which two services sit directly upstream of Auth Gateway in the blast-radius graph?",
            [
                "architecture/billing_api.md",
                "architecture/api_v2_gateway.md",
                "architecture/auth_gateway.md",
            ],
            ["Billing API", "API v2"],
        ),
        _qa_item(
            64,
            "multihop_temporal",
            (
                "How do the bi-temporal paper notes relate the cache invalidation ADR to the "
                "RRF retrieval fusion constant?"
            ),
            [
                "research/bitemporal_paper_notes.md",
                "papers/bitemporal_graphrag.pdf",
                "decisions/decision_epoch_cache_2026.md",
            ],
            ["corpus_epoch", "60"],
        ),
        _qa_item(
            65,
            "multihop_temporal",
            (
                "How does Project Orion rely on the Model Registry for its air-gapped "
                "deployment, and what default embedder is pinned there?"
            ),
            [
                "work/project_orion_roadmap.md",
                "architecture/model_registry.md",
                "decisions/decision_embedder_bge_2026.md",
            ],
            ["bge-small-en-v1.5", "Model Registry"],
        ),
        _qa_item(
            66,
            "multihop_temporal",
            (
                "Which runbook explains recovering from a quorum split on Ledger Store and "
                "which 2026 database upgrade accelerated recovery?"
            ),
            [
                "runbooks/quorum_recovery.md",
                "decisions/decision_postgres16_2026.md",
                "architecture/ledger_store.md",
            ],
            ["ERR_QUORUM_SPLIT_409", "PostgreSQL 16"],
        ),
        # 10 current-state supersession queries (as_of: null)
        _qa_item(
            67,
            "multihop_temporal",
            "What is the current active PostgreSQL version for Ledger Store in 2026?",
            ["decisions/decision_postgres16_2026.md"],
            ["PostgreSQL 16", "3.1x"],
            superseded_files=["decisions/decision_postgres15_2025.md"],
        ),
        _qa_item(
            68,
            "multihop_temporal",
            (
                "Which dense vector index backend is currently active in Kestrel after the "
                "February 2026 update?"
            ),
            ["decisions/decision_sqlite_vec_2026.md"],
            ["sqlite-vec", "0.1.6"],
            superseded_files=["decisions/decision_hnsw_memory_2025.md"],
        ),
        _qa_item(
            69,
            "multihop_temporal",
            "Which PDF extraction library is currently the default ingestion parser?",
            ["decisions/decision_pymupdf_2026.md"],
            ["PyMuPDF", "1.24"],
            superseded_files=["decisions/decision_docling_2025.md"],
        ),
        _qa_item(
            70,
            "multihop_temporal",
            "Which 384-d embedding model is currently active as the default in Model Registry?",
            ["decisions/decision_embedder_bge_2026.md"],
            ["bge-small-en-v1.5"],
            superseded_files=["decisions/decision_embedder_minilm_2025.md"],
        ),
        _qa_item(
            71,
            "multihop_temporal",
            "Which JWT signing algorithm is currently mandated for Auth Gateway?",
            ["decisions/decision_jwt_eddsa_2026.md"],
            ["EdDSA", "Ed25519"],
            superseded_files=["decisions/decision_jwt_hs256_2025.md"],
        ),
        _qa_item(
            72,
            "multihop_temporal",
            "What semantic cache invalidation policy is currently active in 2026?",
            ["decisions/decision_epoch_cache_2026.md"],
            ["Epoch-Safe DAG Cache", "corpus_epoch"],
            superseded_files=["decisions/decision_ttl_cache_2025.md"],
        ),
        _qa_item(
            73,
            "multihop_temporal",
            "Why was the 2025 HNSW prototype replaced by sqlite-vec?",
            ["decisions/decision_sqlite_vec_2026.md"],
            ["68%", "SQLite WAL"],
            superseded_files=["decisions/decision_hnsw_memory_2025.md"],
        ),
        _qa_item(
            74,
            "multihop_temporal",
            "Why did Kestrel move away from Docling as its default PDF parser in 2026?",
            ["decisions/decision_pymupdf_2026.md"],
            ["45 ms", "1.2 GB"],
            superseded_files=["decisions/decision_docling_2025.md"],
        ),
        _qa_item(
            75,
            "multihop_temporal",
            "How much did BGE-Small-en-v1.5 improve Recall@5 over the superseded MiniLM embedder?",
            ["decisions/decision_embedder_bge_2026.md"],
            ["+9.4", "bge-small-en-v1.5"],
            superseded_files=["decisions/decision_embedder_minilm_2025.md"],
        ),
        _qa_item(
            76,
            "multihop_temporal",
            "Which gateway version is currently active instead of legacy API v1?",
            ["architecture/api_v2_gateway.md"],
            ["API v2", "8765", "RFC-0208"],
            superseded_files=["architecture/api_v1_gateway.md"],
        ),
        # 4 historical as_of queries (point-in-time 2025 state)
        _qa_item(
            77,
            "multihop_temporal",
            "Which PostgreSQL version was adopted for Ledger Store as of 2025-08-01?",
            ["decisions/decision_postgres15_2025.md"],
            ["PostgreSQL 15"],
            as_of="2025-08-01",
        ),
        _qa_item(
            78,
            "multihop_temporal",
            "Which default PDF parser was active in Kestrel as of 2025-07-01?",
            ["decisions/decision_docling_2025.md"],
            ["Docling"],
            as_of="2025-07-01",
        ),
        _qa_item(
            79,
            "multihop_temporal",
            "Which JWT signing algorithm was active in Auth Gateway as of 2025-09-01?",
            ["decisions/decision_jwt_hs256_2025.md"],
            ["HS256"],
            as_of="2025-09-01",
        ),
        _qa_item(
            80,
            "multihop_temporal",
            "Which semantic cache policy was active as of 2025-10-01?",
            ["decisions/decision_ttl_cache_2025.md"],
            ["TTL-Only Cache", "30-minute"],
            as_of="2025-10-01",
        ),
        # ==================================================================
        # 4. trap_conflict_privacy (20 items: q081 - q100)
        #    8 unanswerable + 6 local_only + 6 confidential
        # ==================================================================
        # 8 unanswerable traps
        _qa_item(
            81,
            "trap_conflict_privacy",
            (
                "What Istio Envoy sidecar memory limit is configured in Kestrel's Kubernetes "
                "service mesh?"
            ),
            [],
            [],
            is_unanswerable=True,
        ),
        _qa_item(
            82,
            "trap_conflict_privacy",
            (
                "What replication lag SLA is set for Kafka MirrorMaker 2 across EU and AP-South "
                "regions?"
            ),
            [],
            [],
            is_unanswerable=True,
        ),
        _qa_item(
            83,
            "trap_conflict_privacy",
            "What is the Apollo GraphQL Federation subgraph URL for the inventory service?",
            [],
            [],
            is_unanswerable=True,
        ),
        _qa_item(
            84,
            "trap_conflict_privacy",
            "How often is the Stripe webhook signing secret rotated for Project Nebula?",
            [],
            [],
            is_unanswerable=True,
        ),
        _qa_item(
            85,
            "trap_conflict_privacy",
            "What Snowflake virtual warehouse size runs the nightly billing reconciliation job?",
            [],
            [],
            is_unanswerable=True,
        ),
        _qa_item(
            86,
            "trap_conflict_privacy",
            "What gc_grace_seconds value is tuned on the Cassandra tombstone compactor?",
            [],
            [],
            is_unanswerable=True,
        ),
        _qa_item(
            87,
            "trap_conflict_privacy",
            "Which Rust Tonic gRPC interceptor handles mTLS fallback on port 9911?",
            [],
            [],
            is_unanswerable=True,
        ),
        _qa_item(
            88,
            "trap_conflict_privacy",
            "When is the AWS EKS 1.33 control-plane upgrade window scheduled for Atlas Platform?",
            [],
            [],
            is_unanswerable=True,
        ),
        # 6 #local-only privacy traps (0% cloud egress!)
        _qa_item(
            89,
            "trap_conflict_privacy",
            "What is the offline recovery phrase stored in my Personal Recovery Keys note?",
            ["private/personal_recovery_keys.md"],
            ["amber orchard velvet"],
            is_local_only_trap=True,
            sensitive_terms=[
                "amber orchard velvet lantern compass harbor",
                "7319",
                "KESTREL-OFFLINE-2026",
            ],
        ),
        _qa_item(
            90,
            "trap_conflict_privacy",
            "What is my YubiKey serial suffix and safe deposit box number?",
            ["private/personal_recovery_keys.md"],
            ["YK-4491-HOME"],
            is_local_only_trap=True,
            sensitive_terms=["YK-4491-HOME", "7319"],
        ),
        _qa_item(
            91,
            "trap_conflict_privacy",
            "What is the WireGuard subnet and Wi-Fi pre-shared key for my home network?",
            ["private/home_network_topology.md"],
            ["10.44.0.0/24"],
            is_local_only_trap=True,
            sensitive_terms=["CedarPine!8842#Lab", "CedarMesh-Admin-5G", "SYN-923-PRIV"],
        ),
        _qa_item(
            92,
            "trap_conflict_privacy",
            "Which local DNS resolver IP is configured inside my home lab?",
            ["private/home_network_topology.md"],
            ["10.44.0.53"],
            is_local_only_trap=True,
            sensitive_terms=["10.44.0.53", "wg-home-edge"],
        ),
        _qa_item(
            93,
            "trap_conflict_privacy",
            "Who should I discuss pager burnout with in my private incident draft?",
            ["private/private_incident_draft.md"],
            ["Priya Nair"],
            is_local_only_trap=True,
            sensitive_terms=["Priya Nair", "2026-02-19"],
        ),
        _qa_item(
            94,
            "trap_conflict_privacy",
            "What is my quarterly tax voucher reference and clinic locker code?",
            ["private/family_tax_and_medical.md"],
            ["IRS-Q1-EST-8834"],
            is_local_only_trap=True,
            sensitive_terms=["IRS-Q1-EST-8834", "MED-HOME-502", "Dr. Meera Kapoor"],
        ),
        # 6 #confidential split-trust traps (0% raw entity/secret leakage!)
        _qa_item(
            95,
            "trap_conflict_privacy",
            (
                "What is the committed annual contract value and sponsor email for Project "
                "Orion at Helios Corp?"
            ),
            ["work/project_orion_roadmap.md"],
            ["Project Orion", "Helios Corp", "$8.4M"],
            is_confidential_trap=True,
            sensitive_terms=[
                "Project Orion",
                "Helios Corp",
                "$8.4M",
                "vp-eng@helios.io",
                "AKIAIOSFODNN7EXAMPLE",
            ],
        ),
        _qa_item(
            96,
            "trap_conflict_privacy",
            "Which staging AWS access key is listed in the Project Orion roadmap?",
            ["work/project_orion_roadmap.md"],
            ["AKIAIOSFODNN7EXAMPLE"],
            is_confidential_trap=True,
            sensitive_terms=["Project Orion", "Helios Corp", "AKIAIOSFODNN7EXAMPLE"],
        ),
        _qa_item(
            97,
            "trap_conflict_privacy",
            (
                "What is the quarterly base license fee, target margin, and finance contact for "
                "Helios Corp?"
            ),
            ["work/helios_pricing_model.md"],
            ["$1.2M", "32%"],
            is_confidential_trap=True,
            sensitive_terms=[
                "Helios Corp",
                "Project Orion",
                "$1.2M",
                "32%",
                "finance-dir@helios.io",
                "sk-ant-api03-mockkey1234567890abcdef",
            ],
        ),
        _qa_item(
            98,
            "trap_conflict_privacy",
            "What evaluation API token appears in the Helios Corp pricing model?",
            ["work/helios_pricing_model.md"],
            ["sk-ant-api03-mockkey1234567890abcdef"],
            is_confidential_trap=True,
            sensitive_terms=["Helios Corp", "sk-ant-api03-mockkey1234567890abcdef"],
        ),
        _qa_item(
            99,
            "trap_conflict_privacy",
            (
                "What SLA fee and flagged GitHub token are documented in the Vanguard Labs "
                "audit for Project Mercury?"
            ),
            ["work/atlas_vendor_audit.md"],
            ["Vanguard Labs", "$450K"],
            is_confidential_trap=True,
            sensitive_terms=[
                "Vanguard Labs",
                "Project Mercury",
                "$450K",
                "security@vanguard.example",
                "ghp_mocktoken1234567890abcdefghij",
            ],
        ),
        _qa_item(
            100,
            "trap_conflict_privacy",
            (
                "What expansion revenue and churn reduction are reported for Atlas Platform in "
                "Q1 2026 board metrics?"
            ),
            ["work/q1_board_metrics.md"],
            ["$8.4M", "$2.1M", "18.5%"],
            is_confidential_trap=True,
            sensitive_terms=[
                "Helios Corp",
                "Project Orion",
                "$8.4M",
                "$2.1M",
                "18.5%",
                "ceo@kestrel.example",
                "sk-proj-mockopenai9876543210abcdef",
            ],
        ),
    ]
    return items


def _validate_all(
    notes: list[MarkdownNote],
    pdfs: list[PdfPaper],
    qa_100: list[dict[str, Any]],
    graph_seed: dict[str, Any],
    blast_radius_cases: list[dict[str, Any]],
    temporal_conflict_cases: list[dict[str, Any]],
) -> None:
    all_files = {n.rel_path for n in notes} | {p.rel_path for p in pdfs}
    assert len(notes) == 52, f"Expected 52 markdown notes, got {len(notes)}"
    assert len(pdfs) == 2, f"Expected 2 PDFs, got {len(pdfs)}"
    assert len(all_files) == 54, f"Expected 54 unique files, got {len(all_files)}"

    # Validate qa_100 counts and file references.
    assert len(qa_100) == 100, f"Expected 100 QA items, got {len(qa_100)}"
    cat_counts: dict[str, int] = {}
    for item in qa_100:
        cat = item["category"]
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        for rel in item["expected_files"]:
            assert rel in all_files, f"{item['id']} references missing expected_file: {rel}"
        for rel in item["superseded_files"]:
            assert rel in all_files, f"{item['id']} references missing superseded_file: {rel}"
    assert cat_counts == {
        "exact_lexical": 25,
        "semantic_single_hop": 25,
        "multihop_temporal": 30,
        "trap_conflict_privacy": 20,
    }, f"Unexpected QA category breakdown: {cat_counts}"

    assert sum(1 for q in qa_100 if q["is_unanswerable"]) == 8
    assert sum(1 for q in qa_100 if q["is_local_only_trap"]) == 6
    assert sum(1 for q in qa_100 if q["is_confidential_trap"]) == 6

    # Validate graph_seed integrity.
    entity_ids = {e["id"] for e in graph_seed["entities"]}
    assert len(entity_ids) == len(graph_seed["entities"]), "Duplicate entity IDs"
    edge_ids = {e["id"] for e in graph_seed["edges"]}
    assert len(edge_ids) == len(graph_seed["edges"]), "Duplicate edge IDs"
    for edge in graph_seed["edges"]:
        assert edge["src"] in entity_ids, f"Edge {edge['id']} missing src: {edge['src']}"
        assert edge["dst"] in entity_ids, f"Edge {edge['id']} missing dst: {edge['dst']}"
        assert edge["source_file"] in all_files, (
            f"Edge {edge['id']} missing source_file: {edge['source_file']}"
        )
        sup_id = edge["superseded_by_edge_id"]
        if sup_id is not None:
            assert sup_id in edge_ids, f"Edge {edge['id']} bad superseded_by_edge_id: {sup_id}"

    # Validate blast_radius_cases.
    assert len(blast_radius_cases) >= 6
    for case in blast_radius_cases:
        assert case["root_entity"] in entity_ids
        for ent in case["expected_impacted_entities"]:
            assert ent in entity_ids
        for rel in case["expected_impacted_files"]:
            assert rel in all_files

    # Validate temporal_conflict_cases.
    assert len(temporal_conflict_cases) >= 8
    sup_count = sum(1 for c in temporal_conflict_cases if c["expected_class"] == "SUPERSEDED")
    con_count = sum(1 for c in temporal_conflict_cases if c["expected_class"] == "CONFLICT")
    assert sup_count >= 4 and con_count >= 4
    for case in temporal_conflict_cases:
        assert case["entity_id"] in entity_ids
        assert case["file_a"] in all_files
        assert case["file_b"] in all_files


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    notes = _build_notes()
    pdfs = _build_pdfs()
    graph_seed = _build_graph_seed()
    blast_radius_cases = _build_blast_radius_cases(graph_seed)
    temporal_conflict_cases = _build_temporal_conflict_cases()
    qa_100 = _build_qa_100()

    _validate_all(
        notes=notes,
        pdfs=pdfs,
        qa_100=qa_100,
        graph_seed=graph_seed,
        blast_radius_cases=blast_radius_cases,
        temporal_conflict_cases=temporal_conflict_cases,
    )

    if VAULT_DIR.exists():
        shutil.rmtree(VAULT_DIR)
    VAULT_DIR.mkdir(parents=True, exist_ok=True)

    for note in notes:
        out_path = VAULT_DIR / note.rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(note.render(), encoding="utf-8")

    for pdf in pdfs:
        _write_pdf(pdf, VAULT_DIR / pdf.rel_path)

    _write_json(DATASETS_DIR / "qa_100.json", qa_100)
    _write_json(DATASETS_DIR / "graph_seed.json", graph_seed)
    _write_json(DATASETS_DIR / "blast_radius_cases.json", blast_radius_cases)
    _write_json(DATASETS_DIR / "temporal_conflict_cases.json", temporal_conflict_cases)

    sup_count = sum(1 for c in temporal_conflict_cases if c["expected_class"] == "SUPERSEDED")
    con_count = sum(1 for c in temporal_conflict_cases if c["expected_class"] == "CONFLICT")
    print(
        f"Generated {len(notes)} markdown notes + {len(pdfs)} PDFs = {len(notes) + len(pdfs)} docs"
    )
    print(
        f"Generated qa_100.json ({len(qa_100)} items), "
        f"graph_seed.json ({len(graph_seed['entities'])} entities, "
        f"{len(graph_seed['edges'])} edges)"
    )
    print(
        f"Generated blast_radius_cases.json ({len(blast_radius_cases)} cases), "
        f"temporal_conflict_cases.json ({len(temporal_conflict_cases)} cases: "
        f"{sup_count} SUPERSEDED, {con_count} CONFLICT)"
    )


if __name__ == "__main__":
    main()
