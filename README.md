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

## 5-Way Quantitative Research Benchmark (v1.1 → v2.0)

Reproducible via `uv run kestrel eval --compare-baseline` over the bundled 54-document evaluation vault (`evals/datasets/vault/`: 52 Markdown notes + 2 PDFs, 136 blocks, 52 entities, 56 bi-temporal edges), 100 stratified golden Q&A pairs (`evals/datasets/qa_100.json`: 25 exact lexical, 25 single-hop semantic, 30 multi-hop/temporal, 20 unanswerable/conflict/privacy traps), and v2.0 compound-comparison & zero-wait NER probes:

| Pipeline | Overall R@5 | Lexical R@5 | Semantic R@5 | Multi-Hop R@5 | Compound R@5 | MRR | NDCG@5 | Faithfulness | Conflict F1 | Blast Recall | Blast p95 | Refusal Rate | Local Offload | Cloud Cost | Privacy Leakage | Zero-Wait Leakage | Retrieval p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Vector RAG | 82.2% | 90.0% | 68.0% | 80.6% | 83.3% | 0.741 | 0.733 | 0.794 | N/A | N/A | N/A | 0.0% | 0.0% | $0.9227 | 100.0% | 100.0% | 1.06 ms |
| Hybrid BM25+Vector+Rerank | 89.5% | 92.0% | 96.0% | 77.8% | 75.0% | 0.831 | 0.813 | 0.839 | N/A | N/A | N/A | 0.0% | 0.0% | $1.0573 | 100.0% | 100.0% | 3.07 ms |
| Static GraphRAG | 92.6% | 94.0% | 96.0% | 85.6% | 75.0% | 0.831 | 0.831 | 0.833 | N/A | 100.0% | 0.06 ms | 0.0% | 0.0% | $1.4029 | 100.0% | 100.0% | 3.40 ms |
| Kestrel v1.1 (BFS + Static Router + Split-Trust v1) | 93.5% | 96.0% | 96.0% | 86.7% | 91.7% | 0.846 | 0.845 | 0.960 | 1.000 | 100.0% | 0.05 ms | 100.0% | 81.0% | $0.3409 | 0.0% | 100.0% | 7.69 ms |
| **Kestrel v2.0 (T-PPR + CRAG + Code-AST + Conformal + Split-Trust v2)** | **95.8%** | **98.0%** | **100.0%** | **88.9%** | **100.0%** | **0.860** | **0.863** | **0.968** | **1.000** | **100.0%** | **0.05 ms** | **100.0%** | **81.0%** | **$0.3454** | **0.0%** | **0.0%** | **7.97 ms** |

### Quality, Privacy & Cost Highlights
- **v2.0 Retrieval & Compound Gains:** Overall Recall@5 rises to **`95.8%`** (**`100.0%`** Semantic R@5, **`98.0%`** Lexical R@5, **`88.9%`** Multi-Hop/Temporal R@5, **`100.0%`** Compound Comparison R@5 via CRAG Sub-Query Coverage RRF, **`0.860`** MRR, **`0.968`** Faithfulness).
- **Zero-Wait & Split-Trust Privacy:** Reduces both steady-state Privacy Leakage (`100.0%` → **`0.0%`**) and **Zero-Wait Unextracted NER Leakage** (`100.0%` in v1.1 before async graph extraction → **`0.0%`** in v2.0) while preserving multi-turn HMAC session pseudonyms and context/temporal/privacy-scoped semantic caching.
- **Cost & Local Offload:** **`81.0%`** of queries served locally or from the scoped semantic cache, cutting simulated cloud spend by **`62.6%`** (`$0.9227` → `$0.3454`).
- **Bi-Temporal & Unified Code+Doc Impact:** **`1.000`** Temporal Conflict/Supersession F1 and **`100.0%`** deterministic Blast-Radius Recall across Markdown + Python/TypeScript/SQL AST symbols in **`0.05 ms`** (`0` LLM calls).
- **CI Regression Gate:** `.github/workflows/ci.yml` executes `ruff`, `mypy`, `pytest`, and `evals.runner --compare-baseline --fail-on-gate` on every push and pull request.

---

## v1.1 Engineering Tradeoff Audit & Kestrel v2.0 Architecture (Phases 7–11)

While v1.1 satisfies all initial capstone SLAs, post-implementation systems auditing surfaced five concrete engineering tradeoffs—addressed in **Kestrel v2.0 (Phases 7–11)**:

| Tradeoff in v1.1 | Failure Mode at Scale | Kestrel v2.0 Upgrade |
| :--- | :--- | :--- |
| **1. Unweighted 2-Hop BFS & Full Graph Reloads** | High-degree hub entities flood 2-hop neighborhoods; `load_from_db()` reloads all tables & compiles $O(\|V\|)$ regexes per epoch bump; no corpus-wide global synthesis. | **Bi-Temporal Personalized PageRank (T-PPR)** with hub damping ($1/\sqrt{\deg}$), incremental delta graph mutations, $O(\|Q\|)$ **Token-Trie Entity Matcher**, and **Hierarchical Graph Communities** (`mode="global"`). |
| **2. Prose-Only Ingestion (`.md`/`.pdf`/`.txt`)** | `kestrel impact` sees Markdown specs but misses `.py`/`.ts`/`.sql`/`.toml` functions and classes implementing changed decisions. | **Polyglot AST Code Indexer** (`code_symbols`) + **Cross-Modal Code↔Doc Graph** (`IMPLEMENTS`, `CALLS`, `DEPENDS_ON`) for unified Docs + Code blast radius in `< 20 ms`. |
| **3. Unscoped Cache & Split-Trust Async Window** | Semantic cache ignores `filters`/`as_of`/privacy scopes; freshly saved `#confidential` notes can contain unextracted codenames/tickets before async extraction runs; pseudonyms reset per turn. | **Context- & Privacy-Scoped LRU Semantic Cache**, **HMAC-SHA256 Session Pseudonyms**, **Zero-Wait Heuristic NER Guard** (codenames, tickets, hosts/IPs), and topological quasi-identifier risk scoring. |
| **4. Single-Shot Retrieval & Static Router Weights** | Compound comparative queries (`API v1 vs API v2`) starve one side in single-vector search; static router lacks claim verification or online error calibration. | **Corrective Multi-Query Planner (CRAG)** with Sub-Query Coverage RRF, **Sentence-Level Claim Entailment Verifier**, and **Online Conformal Uncertainty Calibration**. |
| **5. EOF-Append Diffs & Whole-File Hash Locking** | Gardener appends callouts to EOF; editing Section 1 causes false `CONFLICT` on a staged diff for Section 10; post-apply SQLite lags when watcher is off; filtered vector scans are linear. | **Section-Targeted Surgical Unified Diffs**, **Non-Overlapping Hunk Fuzzy Rebasing**, **Transactional Post-Apply Fast-Path Re-Indexing**, and **Int8 Scalar-Quantized Vector Prefilter**. |

