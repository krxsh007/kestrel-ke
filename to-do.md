# Project Roadmap & To-Do: Kestrel (`kestrel-ke`) — Local-First Hybrid Knowledge Engine

**Aligned With:** [local_first_hybrid_graphrag_mcp_knowledge_engine_prd.md](local_first_hybrid_graphrag_mcp_knowledge_engine_prd.md) (v2.0 — v1.1 Core Complete + Architectural Tradeoff Audit & Phases 7–11 Upgrades)  
**Legend:**
* **`[Tradeoff Fix]`** — Fixes a practical engineering, performance, schema, or security flaw from v1.0.
* **`[Patent / Paper IP]`** — Novel technical mechanism added to strengthen journal publishability and IP defensibility *(do a formal prior-art check before any patent filing)*.

---

## Summary of Key Upgrades Over Original v1.0 PRD
1. **Non-Blocking Fast/Slow Indexing Split `[Tradeoff Fix]`:** Lexical (`FTS5`) + vector delta indexing run immediately (< 500 ms); heavier local LLM entity extraction runs asynchronously so file saves never stall on laptops.
2. **Hardware-Tiered Quantized ONNX Models & NumPy Fallback `[Tradeoff Fix]`:** Default `int8` quantized `bge-small-en-v1.5` (384-d) + `ms-marco-MiniLM-L-6-v2` (with `bge-base` / `bge-reranker-base` option on Apple Silicon/GPU), PyMuPDF default (Docling optional), and NumPy cosine fallback if `sqlite-vec` fails to load.
3. **Complete SQLite Integrity & Security Sandbox `[Tradeoff Fix]`:** Added `index_metadata`, `ingestion_errors`, automatic `blocks_fts` SQLite triggers, and strict `Path.resolve()` confinement inside `watched_dirs` for all reads/diffs.
4. **Version-Aware Entity Resolution `[Tradeoff Fix]`:** Blocks false merges across differing version/numeric tokens (e.g., `API v1` vs `API v2`).
5. **Provenance-DAG & Epoch-Safe Semantic Cache `[Tradeoff Fix]` `[Patent / Paper IP]`:** Fixes stale cache hits when *new* contradicting documents are added via `corpus_epoch` / `graph_epoch` + cited entity tracking.
6. **Bi-Temporal Knowledge Graph + Zero-LLM `DEPENDS_ON` Blast Radius `[Patent / Paper IP]`:** Adds `valid_from` / `valid_to` / `ingested_at` / `authority_weight` / `superseded_by_edge_id` edges, deterministic-first temporal conflict resolution, and instant (< 20 ms, 0 LLM calls) downstream impact analysis.
7. **Split-Trust Pseudonymized Subgraph Routing & Local Re-Hydration `[Patent / Paper IP]`:** Replaces confidential local entities/metrics with consistent typed pseudonyms + pre-egress Leakage Risk Gate before cloud synthesis, then re-hydrates & verifies citations locally.
8. **Uncertainty- & Budget-Calibrated Hybrid Cascade Router `[Patent / Paper IP]`:** Dynamically routes based on retrieval entropy, cross-encoder margin, graph hop count, and remaining USD budget.

---

## Phase 0 (Stage 0): Repository Foundation, Schema & CI *(Review–1: Days 8–14)*

### Changes in This Phase vs. v1.0
* **`[Tradeoff Fix]`** Added `index_metadata` (tracks `embedding_model`, `embedding_dim`, `corpus_epoch`, `graph_epoch`) and `ingestion_errors` tables (missing in v1.0 SQL).
* **`[Tradeoff Fix]`** Added SQLite triggers (`trg_blocks_ai`, `trg_blocks_ad`, `trg_blocks_au`) so `blocks_fts` never drifts out of sync with `blocks`.
* **`[Tradeoff Fix]`** Added strict `PathSandbox` utility (`Path.resolve().is_relative_to(...)`) blocking `../` traversal and symlink escapes.
* **`[Tradeoff Fix]`** Added `sqlite-vec` loader with automatic pure-NumPy cosine fallback for cross-platform reliability.

### Tasks
- [x] Initialize Python 3.11+ project with `uv` (`pyproject.toml`, `daemon/`, `clients/cli/`, `evals/`, `tests/`).
- [x] Create `config.example.toml` and Pydantic Settings loader (`daemon/config.py`) supporting hardware profiles (`cpu_lite`, `balanced`, `apple_silicon_high`).
- [x] Implement SQLite WAL manager with single serialized async writer queue (`daemon/storage/db.py`) and initial migration (`001_init.sql`) covering all tables + FTS5 triggers.
- [x] Implement `PathSandbox` security utility (`daemon/ingestion/sandbox.py`).
- [x] Build FastAPI skeleton (`daemon/api/app.py`) on `127.0.0.1:8765` with auto-generated 256-bit loopback bearer token (`0600` permissions) and `GET /health`.
- [x] Configure `ruff`, `mypy`, `pytest` (`pytest-asyncio`), and `.github/workflows/ci.yml`.

### Exit Criteria
- [x] `GET /health` returns `200 OK` with DB status and `corpus_epoch`.
- [x] Unit tests verify path-traversal/symlink rejection, bearer auth enforcement, and FTS5 trigger sync.
- [x] `ruff`, `mypy`, and `pytest` pass cleanly in CI.

---

## Phase 1 (Stage 1): Sandboxed Delta Ingestion Engine *(Review–1: Days 15–21)*

### Changes in This Phase vs. v1.0
* **`[Tradeoff Fix]`** Switched default PDF parser to **PyMuPDF (`fitz`)** (Docling made optional) to stay within < 1.2 GB RAM.
* **`[Tradeoff Fix]`** Separated **fast sync path** (parse + SHA-256 delta + ONNX embed + FTS5/vec upsert in < 500 ms) from **async slow path** (LLM entity extraction queue).
* **`[Tradeoff Fix]`** Added `privacy_level` (`standard` | `confidential` | `local_only`) and `doc_timestamp` extraction from frontmatter/headers.
* **`[Patent / Paper IP]`** Bumps `corpus_epoch` atomically on every committed block delta to drive epoch-safe cache invalidation.

### Tasks
- [x] Implement `watchdog` recursive file watcher with 500 ms debounce and `.gitignore`-style filters (`daemon/ingestion/watcher.py`).
- [x] Implement format parsers: Markdown (`markdown-it-py` + YAML frontmatter + wikilinks + dates), PDF (`PyMuPDF`), `.txt`, and `POST /ingest` web clips (`daemon/ingestion/parsers.py`).
- [x] Implement heading-scoped block chunker (512-token cap, 64-token overlap, byte offsets) + SHA-256 block delta differ (`daemon/ingestion/chunker.py`, `delta.py`).
- [x] Implement quantized ONNX embedding wrapper via `fastembed` (`daemon/retrieval/embedder.py`) with lazy loading and dimension validation against `index_metadata`.
- [x] Implement deletion/rename garbage collection + `ingestion_errors` logging for corrupt PDFs.
- [x] Add `ke ingest <path|url>` and `ke reindex` CLI commands.

### Exit Criteria
- [x] Integration test proves editing 1 of 20 Markdown sections re-embeds **strictly 1 block in < 500 ms**.
- [x] Deleting a file leaves 0 stale entries in `blocks`, `blocks_fts`, `block_vectors`, and `edges`.
- [x] Corrupt PDF logs cleanly to `ingestion_errors` without crashing the watcher.

---

## Phase 2 (Stage 2): Bi-Temporal Hybrid GraphRAG & Blast-Radius Core *(Review–1: Days 22–30 PoC)*

### Changes in This Phase vs. v1.0
* **`[Tradeoff Fix]`** Replaced single heavy reranker default with hardware-tiered quantized ONNX cross-encoders (`ms-marco-MiniLM-L-6-v2` on CPU; `bge-reranker-base` on Apple Silicon/GPU).
* **`[Tradeoff Fix]`** Upgraded Entity Resolution with `version_tokens_json` guard so `"API v1"` and `"API v2"` (or differing numeric qualifiers) never falsely merge.
* **`[Patent / Paper IP]`** Added **bi-temporal edge metadata** (`valid_from`, `valid_to`, `ingested_at`, `authority_weight`, `superseded_by_edge_id`) and `SUPERSEDES` relation type.
* **`[Patent / Paper IP]`** Added **zero-LLM deterministic `DEPENDS_ON` Blast-Radius traversal** (`< 20 ms`) over the in-memory NetworkX `DiGraph`.

### Tasks
- [x] Implement parallel FTS5 (BM25) + `sqlite-vec` (or NumPy fallback) search + Reciprocal Rank Fusion (`k = 60`) (`daemon/retrieval/hybrid.py`).
- [x] Implement quantized ONNX cross-encoder reranker (`daemon/retrieval/reranker.py`) returning top-K chunks plus top-1/top-2 score margin and RRF rank entropy.
- [x] Implement async Pydantic-enforced local LLM extractor (`daemon/retrieval/extractor.py`) for typed entities + bi-temporal edges (2 retries, pre-empted by active queries).
- [x] Implement version-safe entity canonicalizer (`daemon/retrieval/canonicalizer.py`).
- [x] Implement NetworkX `DiGraph` sync, bi-temporal 1-to-2-hop traversal (`active_only` / `as_of`), and deterministic `DEPENDS_ON` blast-radius solver (`daemon/retrieval/graph.py`).
- [x] Expose `POST /query`, `GET /graph/entity/{name}`, and `GET /graph/impact/{entity}`.

### Exit Criteria
- [x] Multi-hop retrieval tests pass across separated notes with exact `file_path#heading` provenance.
- [x] Version-collision tests pass (`"Postgres"` merges with `"PostgreSQL"`; `"API v1"` stays separate from `"API v2"`).
- [x] p95 retrieval latency < 400 ms (Apple Silicon) / < 550 ms (CPU); blast-radius traversal < 20 ms with 0 LLM calls.

---

## Phase 3 (Stage 3): Dual-Transport MCP Server & CLI *(Review–1: Days 22–30 PoC)*

### Changes in This Phase vs. v1.0
* **`[Patent / Paper IP]`** Added `analyze_impact(entity_or_block_id, max_hops=3)` MCP tool + `as_of` / `active_only` temporal parameters on `search_knowledge` and `traverse_entity`.
* **`[Tradeoff Fix]`** Enforced `PathSandbox` inside `get_source_block` and `propose_note_edit`.
* **`[Tradeoff Fix]`** Deferred the optional Obsidian TypeScript plugin and browser clipper until after the core daemon + MCP PoC is verified.

### Tasks
- [x] Build FastMCP server (`daemon/mcp_server/server.py`) supporting `stdio` and Streamable HTTP (`127.0.0.1:8765/mcp`).
- [x] Implement 6 Pydantic-validated MCP tools: `search_knowledge`, `traverse_entity`, `get_source_block`, `ingest_content`, `propose_note_edit`, and `analyze_impact`.
- [x] Implement 2 read-only MCP resources: `knowledge://graph/summary` and `knowledge://diffs/pending`.
- [x] Build full Typer CLI (`clients/cli/main.py`): `ke daemon start|stop|status`, `ke ingest`, `ke query`, `ke impact`, `ke diffs`, `ke stats`, `ke eval`.
- [x] Verify live end-to-end tool discovery and execution in Claude Desktop and Cursor.

### Exit Criteria
- [x] **Review–1 Demo Milestone:** Live Claude Desktop / Cursor MCP query over local notes/PDFs + < 500 ms delta re-index demo + preliminary Recall@5 & MRR numbers.

---

## Phase 4 (Stage 4): Uncertainty Cascade Router, Split-Trust Privacy & Epoch Cache *(Post Review–1)*

### Changes in This Phase vs. v1.0
* **`[Patent / Paper IP]`** Upgraded static routing to **Uncertainty- & Budget-Calibrated Cascade Routing** (using RRF rank entropy, reranker margin, graph hop count, and remaining USD cap).
* **`[Patent / Paper IP]`** Added **Split-Trust Pseudonymized Subgraph Mode** for `#confidential` queries: local typed pseudonymization (`[ORG_1]`, `[PROJECT_A]`, `[METRIC_2]`) -> pre-egress **Leakage Risk Gate** -> cloud synthesis -> local re-hydration + citation verification.
* **`[Tradeoff Fix]` `[Patent / Paper IP]`** Upgraded `semantic_cache` with `corpus_epoch`, `graph_epoch`, and `cited_entity_ids_json` so newly ingested contradicting notes automatically invalidate stale cached answers.
* **`[Tradeoff Fix]`** Documented explicit scope of regex/entropy secret scrubbing (credentials/tokens) vs. `#local-only` / split-trust entity protection.

### Tasks
- [x] Implement unified local/cloud LLM client (`Ollama`/`llama.cpp`/MLX + LiteLLM via `httpx`) (`daemon/routing/clients.py`).
- [x] Implement hard `#local-only` egress assertion + regex/entropy secret scrubber (`daemon/routing/privacy.py`).
- [x] Implement Split-Trust Pseudonymizer, Leakage Risk Gate (abort-to-local on high risk), and local citation-verified Re-Hydrator (`daemon/routing/split_trust.py`).
- [x] Implement Uncertainty & Budget Cascade Router + daily/monthly USD spend tracker (`daemon/routing/router.py`).
- [x] Implement Epoch- & Provenance-Safe SQLite Semantic Cache (`daemon/routing/cache.py`).
- [x] Expose `GET /stats` and `WS /events` (`budget_warning`, `block_indexed`, `diff_created`).

### Exit Criteria
- [x] Unit tests prove **0% `#local-only` egress** and **0% raw secret/mapped-entity leakage** in outbound cloud HTTP payloads.
- [x] Adding a brand-new contradicting note invalidates the previously cached answer (0 stale-cache hits).
- [x] Budget cap and simulated HTTP 429/timeout fall back cleanly to local LLM.

---

## Phase 5 (Stage 5): Idle Gardener Agents, Temporal Conflicts & Atomic Diffs *(Post Review–1)*

### Changes in This Phase vs. v1.0
* **`[Patent / Paper IP]`** Upgraded Contradiction Detector to **Deterministic-First Bi-Temporal Conflict Resolution** (separates chronological `SUPERSEDED` evolution via timestamps/authority weights from unresolved `CONFLICT`).
* **`[Patent / Paper IP]`** Added **Dependency Blast-Radius Auditor** using zero-LLM `DEPENDS_ON` traversal to stage `IMPACTED` review diffs on downstream notes whenever a root `Decision` flips.
* **`[Tradeoff Fix]`** Added `PathSandbox` verification inside the diff applier alongside `base_file_hash` check, `.bak` backup, and `os.replace()`.

### Tasks
- [x] Implement resource-gated Idle Scheduler (`daemon/agents/scheduler.py`) yielding immediately on active user queries.
- [x] Implement Gardener workflows (`daemon/agents/workflows.py`):
  - [x] Link Suggester (similarity >= 0.85 or shared entities missing `[[wikilinks]]`)
  - [x] Deterministic-First Bi-Temporal Contradiction Detector (`SUPERSEDED` vs `CONFLICT`)
  - [x] Dependency Blast-Radius Auditor (`IMPACTED` downstream diffs)
  - [x] Stale Task Auditor (unchecked `- [ ]` older than `stale_task_days`)
- [x] Implement Sandboxed Optimistic-Hash Unified Diff Applier + `.bak` rollback (`daemon/agents/diff_applier.py`).
- [x] Wire `GET /diffs`, `POST /diffs/{id}/apply`, `POST /diffs/{id}/reject`, and `ke diffs` CLI commands.

### Exit Criteria
- [x] Simulated concurrent file modification before diff approval triggers `CONFLICT` 100% of the time with 0 corrupted writes.
- [x] Temporal test suite confirms newer authoritative decisions mark older edges `SUPERSEDED` while conflicting concurrent decisions trigger `CONFLICT` + downstream `IMPACTED` diffs.

---

## Phase 6 (Stage 6): Observability, 4-Way Research Benchmark & Optional Thin Clients *(Final Review & Paper)*

### Changes in This Phase vs. v1.0
* **`[Patent / Paper IP]`** Upgraded 3-way benchmark to a **4-Way Research Ablation** (`Naive Vector RAG` vs `Hybrid BM25+Vector+Rerank` vs `Static GraphRAG` vs `Full v1.1 Bi-Temporal Privacy-Aware Hybrid GraphRAG`) adding **Temporal Conflict F1**, **Blast-Radius Recall**, **Privacy Leakage Rate**, and **Quality-vs-Cost Pareto curves**.
* **`[Tradeoff Fix]`** Scoped Obsidian thin UI plugin and browser clipper strictly as optional final polish after core benchmarks are published.

### Tasks
- [x] Instrument all pipeline spans with OpenTelemetry + OpenInference exporting via OTLP to localhost Arize Phoenix (`daemon/telemetry/tracing.py`).
- [x] Curate reproducible **50–100 note/PDF evaluation vault** (`evals/datasets/vault/`) containing evolving technical decisions, `DEPENDS_ON` chains, `#local-only` / `#confidential` files, and mock secrets.
- [x] Author **100 stratified golden Q&A pairs** (`evals/datasets/qa_100.json`): 25 exact lexical, 25 single-hop semantic, 30 multi-hop/temporal, 20 unanswerable/conflict/privacy traps.
- [x] Build 4-way automated benchmark runner (`evals/runner.py`) with DeepEval/Ragas + deterministic metrics + CI regression gate.
- [x] Publish benchmark tables, latency/RAM profiles, and Quality-vs-Cost-vs-Privacy plots in `README.md` (ready for final capstone report & journal manuscript).
- [ ] *(Optional Polish — Post-MVP)* Build thin TypeScript Obsidian plugin (`clients/obsidian/`) and Web Clipper (`clients/clipper/`).

### Exit Criteria
- [x] `ke eval --compare-baseline` reproduces all target metrics (+15–25% Multi-Hop Recall@5, MRR >= 0.80, Faithfulness >= 0.90, Temporal Conflict F1 >= 0.85, Blast-Radius Recall >= 0.95, Local Offload >= 70%, 0% Privacy Leakage, 100% Diff Safety).
- [x] CI retrieval + privacy + sandbox regression gates green on every PR.

---

# Part II — Kestrel v2.0: Deep Tradeoff Audit & Advanced Systems Upgrades (Phases 7–11)

## v1.1 Engineering Tradeoffs Identified
1. **`[Tradeoff T-1]` Unweighted BFS Hub Explosion, Full-DB Graph Reloads & Linear Regex Entity Scans:** High-degree hub nodes flood 2-hop BFS equally with critical paths; `KnowledgeGraph.load_from_db()` reloads all tables and compiles $O(|V|)$ regexes on every epoch bump; local traversal lacks corpus-wide global synthesis.
2. **`[Tradeoff T-2]` Prose-Only Blindness (No Source Code / Schema AST Graph):** v1.1 indexes `.md`/`.pdf`/`.txt` only, leaving `analyze_impact` blind to `.py`/`.ts`/`.sql`/`.toml` functions, classes, and schemas that actually implement changed RFC decisions.
3. **`[Tradeoff T-3]` Unscoped Semantic Cache Collisions & Split-Trust Async-Window / Structural Leakage:** Semantic cache lookups ignore `filters`/`as_of`/`privacy_level` scopes; Split-Trust only masks entities already extracted into `KnowledgeGraph` (missing unextracted codenames/tickets/hosts in freshly saved notes) and resets pseudonyms across multi-turn sessions.
4. **`[Tradeoff T-4]` Single-Shot Compound Query Starvation & Uncalibrated Static Router Weights:** Compound comparative queries embed poorly as a single vector, router weights are static heuristics without online conformal calibration, and local SLM answers lack sentence-level claim/citation entailment verification.
5. **`[Tradeoff T-5]` EOF-Append Gardener Diffs, False Whole-File Conflicts & Linear Filtered Vector Scans:** Gardener appends callouts to EOF instead of target sections; non-overlapping edits in unrelated sections trigger false `CONFLICT`s; applying a diff when watcher is off leaves SQLite stale; sparse filtered vector searches linearly scan float32 BLOBs.

---

## Phase 7 (Stage 7): Bi-Temporal Personalized PageRank (T-PPR), Incremental Graph, Trie Matcher & Global Communities

### Upgrades (`[Tradeoff Fix T-1]` + `[Patent / Paper IP]`)
- [x] Add SQLite migration `002_v2_extensions.sql` (`graph_communities`, `code_symbols`, `conformal_calibration`, plus `scope_key`/`privacy_level`/`last_accessed_at` support for `semantic_cache` via migration runner in `daemon/storage/db.py`).
- [x] Implement $O(|Q|)$ token-trie / automaton entity matcher (`daemon/retrieval/entity_trie.py`) and incremental delta graph updates (`apply_block_delta`) in `daemon/retrieval/graph.py`.
- [x] Implement **Bi-Temporal Personalized PageRank (T-PPR)** (`traverse_tppr` in `daemon/retrieval/graph.py`) with hub-degree damping ($1/\sqrt{\deg}$), relation conductance weights, authority weights, and recency decay, wired into `HybridRetrievalPipeline`.
- [x] Implement hierarchical graph community detection (modularity partitioning) + provenance-backed community summarizer (`daemon/retrieval/communities.py`) supporting `mode="global"` in `HybridRetrievalPipeline`, REST `POST /query`, and MCP `search_knowledge`.

### Exit Criteria
- [x] High-signal tests prove T-PPR ranks specific dependency paths strictly above noisy high-degree hub neighbors, incremental graph delta updates mutate NetworkX in `< 5 ms` without full reload, and `mode="global"` synthesizes cross-community summaries with provenance.

---

## Phase 8 (Stage 8): Polyglot Code & Schema AST Indexer + Unified Code↔Doc Blast Radius

### Upgrades (`[Tradeoff Fix T-2]` + `[Patent / Paper IP]`)
- [x] Implement polyglot AST & symbol code parser (`daemon/ingestion/code_ast.py`) supporting `.py` (Python `ast`), `.ts`/`.tsx`/`.js`, `.sql`, and `.yaml`/`.toml`, extracting symbol-scoped blocks (`function`, `class`, `method`, `interface`, `table`, `config`) with exact line spans, signatures, and imports.
- [x] Integrate `source_type = "code"` and `code_symbols` persistence + Code↔Doc deterministic linker (`IMPLEMENTS`, `CALLS`, `DEPENDS_ON` edges linking code symbols to canonical entities and imported modules) into `daemon/ingestion/parsers.py` and `daemon/ingestion/delta.py`.
- [x] Upgrade `KnowledgeGraph.analyze_impact` and MCP `analyze_impact` / `GET /graph/impact/{entity}` to return unified Docs + Code blast-radius results (including impacted `symbol_name`, `symbol_kind`, `line_start`–`line_end`).

### Exit Criteria
- [x] Editing 1 function in a multi-function `.py` file re-embeds strictly 1 symbol block; `analyze_impact` on an architecture decision deterministically surfaces both downstream `.md` specs and `.py`/`.ts` implementing functions in `< 20 ms` (`0` LLM calls).

---

## Phase 9 (Stage 9): Hardened Split-Trust v2 & Context/Privacy-Scoped LRU Semantic Cache

### Upgrades (`[Tradeoff Fix T-3]` + `[Patent / Paper IP]`)
- [x] Upgrade `EpochSafeSemanticCache` (`daemon/routing/cache.py`) with `scope_key` partitioning (`filters`, `as_of`, `privacy_ceiling`, `mode`), `#local-only` cache isolation, and bounded `max_entries` LRU + TTL eviction.
- [x] Upgrade `SplitTrustProcessor` (`daemon/routing/split_trust.py`) with:
  - [x] HMAC-SHA256 `session_id`-keyed deterministic pseudonyms for multi-turn consistency
  - [x] Zero-wait heuristic NER & pattern guard catching unextracted codenames, ticket IDs (`ENG-1234`), internal hostnames/IPs, and Slack/user handles even before async graph extraction runs
  - [x] Optional metric range bucketization (`$4.2M` -> `[METRIC_1]`) and topological quasi-identifier risk scoring in `evaluate_leakage_gate`.

### Exit Criteria
- [x] Cross-scope cache trap tests prove `0` false cache hits across differing `as_of` dates or `exclude_local_only` filters; unextracted confidential codenames/tickets/hosts have `0%` leakage in outbound cloud payloads; same `session_id` preserves identical pseudonyms across turns.

---

## Phase 10 (Stage 10): Corrective Multi-Query Decomposition (CRAG), Claim Verifier & Conformal Calibration

### Upgrades (`[Tradeoff Fix T-4]` + `[Patent / Paper IP]`)
- [x] Implement Multi-Query Planner & Corrective RAG loop (`daemon/retrieval/planner.py`): decomposes comparative (`X vs Y`), multi-entity, and temporal-evolution queries into parallel sub-queries with Sub-Query Coverage RRF, plus automatic corrective expansion retry when initial retrieval support is low.
- [x] Implement Sentence-Level Claim & Citation Entailment Verifier (`daemon/routing/verifier.py`): verifies generated claims and `[file#heading]` citations against retrieved chunks, stripping unsupported citations/claims or triggering corrective escalation.
- [x] Implement Online Conformal Uncertainty Calibrator (`daemon/routing/conformal.py`) backed by `conformal_calibration` in SQLite, dynamically calibrating `HybridCascadeRouter` escalation thresholds to bound local hallucination risk under budget constraints.

### Exit Criteria
- [x] Compound comparison queries (`API v1 vs API v2`) retrieve balanced top-K evidence for both sides; hallucinated local SLM claims/citations are flagged by `ClaimVerifier` and escalated/cleaned; conformal quantile adapts deterministically to recorded nonconformity scores.

---

## Phase 11 (Stage 11): Surgical AST Diffs, Non-Overlapping Hunk Rebase, Int8 Vector Prefilter & 5-Way Benchmark

### Upgrades (`[Tradeoff Fix T-5]` + `[Patent / Paper IP]`)
- [ ] Upgrade `SandboxedDiffApplier` (`daemon/agents/diff_applier.py`) and `GardenerWorkflows` (`daemon/agents/workflows.py`) with:
  - [ ] Section/line-targeted surgical unified diffs using block `char_start`..`char_end`
  - [ ] Non-overlapping hunk fuzzy line-offset rebasing (cleanly rebasing a diff on Section B when Section A was edited concurrently, while strictly marking overlapping edits on Section B as `CONFLICT`)
  - [ ] Synchronous post-apply fast-path delta re-indexing so SQLite/FTS5/vectors reflect approved edits immediately.
- [ ] Add `int8` scalar-quantized vector prefiltering in `daemon/storage/vector_store.py` for fast filtered cosine search at scale.
- [ ] Upgrade `evals/datasets/` and `evals/runner.py` to a **5-Way Quantitative Research Ablation** (`Naive Vector RAG` vs `Hybrid+Rerank` vs `Static GraphRAG` vs `Kestrel v1.1` vs `Kestrel v2.0`) testing compound queries, Code↔Doc blast radius, T-PPR vs BFS hub resistance, and cross-scope privacy traps, and publish updated results in `README.md`.

### Exit Criteria
- [ ] Concurrent non-overlapping section edits rebase cleanly with `.bak` backup while overlapping edits return `CONFLICT` 100% of the time; approved diffs immediately update SQLite; `kestrel eval --compare-baseline` passes all v2.0 5-way regression gates with `ruff`, `mypy`, and `pytest` 100% green.
