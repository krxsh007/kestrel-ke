# Kestrel (`kestrel-ke`)

**Kestrel: A Local-First Bi-Temporal Hybrid GraphRAG & MCP Knowledge Engine**

Kestrel is a single-process, local-first knowledge daemon (`127.0.0.1:8765`) that watches user-selected folders, maintains an incrementally updated **Bi-Temporal Hybrid GraphRAG** index in a single SQLite WAL database, routes AI synthesis across free local models and privacy-guarded cloud APIs, stages dependency-aware knowledge maintenance as optimistic-hash-verified unified diffs, and exposes the knowledge base to any AI client via the **Model Context Protocol (MCP)**.

---

## Core Architecture & Technical Mechanisms

1. **Non-Blocking Sandboxed Delta Indexing & Epoch Tracking**
   - `watchdog` debounces saves (`500 ms`) with `.gitignore` filtering and strict `Path.resolve()` confinement inside `watched_dirs` (blocking `../` traversal and symlink escapes).
   - Heading-scoped Markdown (`markdown-it-py`), PDF (`PyMuPDF`), `.txt`, and web clip parsers compute block-level `SHA-256(heading_path + normalized_content)` deltas so editing 1 of 20 sections re-embeds strictly 1 block (`< 500 ms`) while queueing LLM graph extraction asynchronously.
   - SQLite runs in WAL mode with a single serialized async writer queue, automatic `blocks_fts` triggers (`trg_blocks_ai`/`ad`/`au`), `sqlite-vec` with automatic NumPy cosine fallback, and atomic `corpus_epoch` / `graph_epoch` tracking.
2. **Bi-Temporal Hybrid GraphRAG & Zero-LLM Blast Radius**
   - Parallel FTS5 (BM25) + vector search fused via Reciprocal Rank Fusion (`k = 60`), rescored by a hardware-tiered quantized ONNX cross-encoder, and expanded across a persisted bi-temporal NetworkX `MultiDiGraph` (`valid_from`, `valid_to`, `ingested_at`, `authority_weight`, `superseded_by_edge_id`).
   - **Version-Safe Entity Canonicalization:** Merges true aliases (`Postgres` ↔ `PostgreSQL`) while strictly blocking merges when version/numeric/qualifier tokens differ (`API v1` vs `API v2`, `Postgres 15` vs `Postgres 16`).
   - **Zero-LLM `DEPENDS_ON` Blast-Radius Traversal:** Deterministically traverses downstream dependencies in `< 20 ms` with `0` LLM calls.
3. **Uncertainty/Budget Cascade Router, Split-Trust Privacy & Epoch-Safe Semantic Cache**
   - Hard `#local-only` isolation guarantees **0% cloud egress** regardless of uncertainty.
   - **Split-Trust Pseudonymized Subgraph Mode** replaces `#confidential` entities, emails, and metrics with consistent typed pseudonyms (`[PROJECT_1]`, `[ORG_1]`, `[METRIC_1]`, `[REF_1]`), runs a pre-egress **Leakage Risk Gate** (aborting to local on residual secret/entity risk), and deterministically re-hydrates and verifies citations locally.
   - **Provenance- & Epoch-Safe Semantic Cache** invalidates stale cached answers on both cited block edits *and* newly ingested contradicting documents.
4. **Proactive Idle Gardener & Atomic Diff Approval**
   - Resource-gated idle scheduler yields immediately on interactive queries and runs Link Suggester, Deterministic-First Bi-Temporal Contradiction Detector (`SUPERSEDED` vs `CONFLICT`), Zero-LLM Blast-Radius Auditor (`IMPACTED`), and Stale Task Auditor.
   - Diffs are staged in SQLite and applied atomically (`base_file_hash` optimistic check → `.bak` backup → `os.replace()`), rejecting concurrent edits with `CONFLICT` and zero silent overwrites.

---

## Quickstart

### Install & Verify
```bash
uv sync --dev
uv run ruff check .
uv run mypy daemon clients evals
uv run pytest -v
```

### CLI Commands (`kestrel` and `ke` aliases)
```bash
# Copy and customize configuration
cp config.example.toml config.toml

# Start the local daemon (REST API + WebSocket + Streamable HTTP MCP on 127.0.0.1:8765)
uv run kestrel daemon start --config config.toml
uv run kestrel daemon status

# Ingest, reindex, query, and run zero-LLM blast-radius analysis
uv run kestrel ingest ~/Documents/Vault/architecture.md
uv run kestrel reindex
uv run kestrel query "How does Auth Gateway handle token signing?" --mode hybrid
uv run kestrel impact "Token Schema" --max-hops 3

# Review & apply staged gardener/MCP diffs
uv run kestrel diffs list
uv run kestrel diffs show <diff_id>
uv run kestrel diffs apply <diff_id>
uv run kestrel diffs reject <diff_id>

# Telemetry stats & 4-way quantitative research benchmark
uv run kestrel stats
uv run kestrel eval --compare-baseline
```

### MCP Client Configuration
Kestrel exposes **6 Pydantic-validated tools** (`search_knowledge`, `traverse_entity`, `get_source_block`, `ingest_content`, `propose_note_edit`, `analyze_impact`) and **2 read-only resources** (`knowledge://graph/summary`, `knowledge://diffs/pending`).

- **Claude Desktop (`stdio`):**
  ```json
  {
    "mcpServers": {
      "kestrel-ke": {
        "command": "uv",
        "args": ["run", "kestrel", "mcp", "--transport", "stdio"]
      }
    }
  }
  ```
- **Cursor / Local HTTP Clients (Streamable HTTP):**
  Connect to `http://127.0.0.1:8765/mcp` while `kestrel daemon start` is running.

---

## 4-Way Quantitative Research Benchmark

Reproducible via `uv run kestrel eval --compare-baseline` over the bundled 54-document evaluation vault (`evals/datasets/vault/`: 52 Markdown notes + 2 PDFs, 136 blocks, 52 entities, 56 bi-temporal edges) and 100 stratified golden Q&A pairs (`evals/datasets/qa_100.json`: 25 exact lexical, 25 single-hop semantic, 30 multi-hop/temporal, 20 unanswerable/conflict/privacy traps):

| Pipeline | Overall R@5 | Lexical R@5 | Semantic R@5 | Multi-Hop R@5 | MRR | NDCG@5 | Faithfulness | Conflict F1 | Blast Recall | Blast p95 | Refusal Rate | Local Offload | Cloud Cost | Privacy Leakage | Retrieval p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Vector RAG | 82.2% | 90.0% | 68.0% | 80.6% | 0.741 | 0.733 | 0.794 | N/A | N/A | N/A | 0.0% | 0.0% | $0.9227 | 100.0% | 1.10 ms |
| Hybrid BM25+Vector+Rerank | 89.5% | 92.0% | 96.0% | 77.8% | 0.825 | 0.809 | 0.839 | N/A | N/A | N/A | 0.0% | 0.0% | $1.0573 | 100.0% | 3.16 ms |
| Static GraphRAG | 92.9% | 94.0% | 96.0% | 86.7% | 0.825 | 0.830 | 0.835 | N/A | 100.0% | 0.05 ms | 0.0% | 0.0% | $1.3554 | 100.0% | 3.56 ms |
| **Kestrel v1.1 (Full Bi-Temporal Privacy-Aware Hybrid GraphRAG)** | **94.4%** | **98.0%** | **96.0%** | **87.8%** | **0.857** | **0.857** | **0.960** | **1.000** | **100.0%** | **0.04 ms** | **100.0%** | **81.0%** | **$0.3430** | **0.0%** | **3.58 ms** |

### Quality, Privacy & Cost Highlights
- **Privacy Leakage:** Reduced from `100.0%` (unprotected baselines) to **`0.0%`** across all `#local-only` and `#confidential` split-trust traps.
- **Cost & Local Offload:** **`81.0%`** of queries served locally or from the epoch-safe semantic cache, cutting simulated cloud spend by **`62.8%`** (`$0.9227` → `$0.3430`).
- **Bi-Temporal & Impact Accuracy:** **`1.000`** Temporal Conflict/Supersession F1 and **`100.0%`** deterministic `DEPENDS_ON` Blast-Radius Recall in **`0.04 ms`** (`0` LLM calls).
- **CI Regression Gate:** `.github/workflows/ci.yml` executes `ruff`, `mypy`, `pytest`, and `evals.runner --compare-baseline --fail-on-gate` on every push and pull request.
