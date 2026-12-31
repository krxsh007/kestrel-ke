# Product Requirements Document: Local-First Hybrid Knowledge Engine (GraphRAG & MCP)

**Document Status:** v2.0 (v1.1 Core Complete + Deep Systems Tradeoff Audit & v2.0 Research Extensions)  
**Product Title:** Kestrel (`kestrel-ke`) — Local-First Hybrid Knowledge Engine  
**Target Platforms:** macOS (Apple Silicon), Windows, Linux  

---

## 1. Executive Summary & Positioning

### 1.1 Problem Statement
Technical users accumulate critical knowledge across fragmented local files—Markdown notes, PDF papers, RFCs, and clipped web articles. Existing solutions fail along at least four axes:
1. **App Lock-In:** Note-taking plugins trap context inside one editor, forcing users to manually copy-paste files into IDEs (Cursor) or desktop AI apps (Claude Desktop).
2. **Naive, Time-Blind Retrieval:** Flat chunk-based vector RAG misses exact identifiers (error codes, API names), re-indexes entire files on minor edits, cannot synthesize multi-hop relationships across separate documents, and blends outdated/superseded facts with current decisions.
3. **Cost & Privacy Trade-Offs:** Cloud-only assistants (including cloud notebook tools) leak sensitive local files and charge API fees for routine background work—while purely local small models struggle with complex multi-document synthesis.
4. **Unsafe Automation:** Autonomous note-editing agents risk silently corrupting or overwriting plain-text files without human review or dependency awareness.

### 1.2 Product Vision
Build a **single-process, local-first knowledge daemon** (`127.0.0.1:8765`) that automatically watches user-selected folders, maintains an incrementally updated **Bi-Temporal Hybrid GraphRAG** index inside one SQLite WAL file, routes AI workloads across **free local models and privacy-guarded cloud APIs** (with optional **split-trust pseudonymized subgraph reasoning**), proactively stages dependency-aware knowledge maintenance as **optimistic-hash-verified unified diffs**, and exposes the entire knowledge base to any AI client via the **Model Context Protocol (MCP)**.

### 1.3 Core Defensible Novelty (Patent & Journal Positioning)
While remaining 100% aligned with the Local-First Hybrid Knowledge Engine architecture, v1.1 introduces **four coupled technical mechanisms** designed for quantitative publication and potential IP defensibility *(subject to formal prior-art review prior to filing)*:
1. **Provenance-DAG Delta Indexing & Epoch-Safe Transitive Semantic Caching:** Links `block_hash -> entity_id -> edge_id -> cache_id` plus a `corpus_epoch` / `graph_epoch` counter so minor edits re-index strictly changed blocks *and* newly ingested contradicting documents immediately invalidate stale cached answers.
2. **Split-Trust Pseudonymized Subgraph Routing & Local Re-Hydration:** Extends binary `#local-only` isolation with an optional **split-trust mode** that replaces sensitive local entity identifiers/secrets with consistent typed pseudonyms (`[ORG_1]`, `[PROJ_A]`, `[NUM_2]`) before cloud synthesis, passes a pre-egress leakage gate, and deterministically re-hydrates and verifies citations locally against raw blocks.
3. **Uncertainty- & Budget-Calibrated Hybrid Cascade Router:** Dynamically dispatches queries between local SLMs and cloud LLMs using calibrated retrieval/generation signals (RRF rank entropy, cross-encoder top-1/top-2 margin, graph hop count) constrained by hard daily/monthly USD budget caps.
4. **Bi-Temporal Graph Edges, Deterministic-First Conflict Resolution & Zero-LLM Dependency Blast Radius:** Attaches validity intervals (`valid_from`, `valid_to`, `ingested_at`, `authority_weight`) to extracted edges, combines deterministic temporal/precedence rules with NLI contradiction checks, and propagates `DEPENDS_ON` invalidation cascades in milliseconds without LLM calls before staging minimal repair diffs.

### 1.4 Non-Goals (v1.1)
* Cloud hosting, user accounts, or multi-device real-time sync (users may sync raw Markdown folders externally via Git, iCloud, or Syncthing).
* Replacing dedicated editors (Obsidian, VS Code) as a primary writing interface.
* Executing external SaaS side effects (sending emails, modifying calendars, posting to Slack) or arbitrary shell commands from untrusted notes.

---

## 2. Tech Stack

| Layer | Technologies & Libraries | Justification / Role |
| :--- | :--- | :--- |
| **Core Language & Runtime** | **Python 3.11+**, `asyncio` | Rich AI/ML ecosystem, native async I/O for concurrent file watching, HTTP serving, and background workers. |
| **Daemon & API Framework** | **FastAPI**, **Uvicorn**, **Pydantic v2**, `httpx` | High-performance localhost REST/WebSocket API with strict schema validation and async HTTP client for LLM calls. |
| **File Watching & Parsing** | `watchdog`, `markdown-it-py`, **PyMuPDF** (`fitz`) *(optional Docling plug-in)* | Cross-platform OS file-system hooks, AST-aware Markdown block splitting, and fast, low-RAM PDF text/section extraction (keeping Docling optional so laptop RAM stays bounded). |
| **Unified Storage & Search** | **SQLite (WAL Mode)**, **FTS5**, **`sqlite-vec`** *(with NumPy cosine fallback)*, **NetworkX** | Zero-dependency, single-file local database combining relational metadata, trigger-synced BM25 lexical search, embedded vector search, and persisted bi-temporal property-graph traversal. |
| **Local Embeddings & Reranking** | **ONNX Runtime**, `fastembed` (`int8` quantized) | Fast, low-RAM local CPU/Apple Silicon inference with hardware-tier profiles: Default `BAAI/bge-small-en-v1.5` (384-d) or `BAAI/bge-base-en-v1.5` (768-d) + quantized cross-encoder (`ms-marco-MiniLM-L-6-v2` on CPU; `BAAI/bge-reranker-base` on Apple Silicon/GPU). |
| **Hybrid LLM Inference & Routing** | **Ollama** / **`llama.cpp`** / **Apple MLX** (Local), **LiteLLM** (Cloud) | Model-agnostic gateway routing routine/private tasks to local quantized models (e.g., Qwen3 8B) and high-uncertainty multi-hop synthesis to frontier cloud APIs via uncertainty/budget cascade and optional split-trust pseudonymization. |
| **Protocol & Interoperability** | **MCP Python SDK** (`mcp` / **FastMCP**) | Official Model Context Protocol implementation supporting both `stdio` (Claude Desktop) and Streamable HTTP (Cursor, local clients). |
| **Client Interfaces** | **Typer** (CLI), **TypeScript** + **Obsidian Plugin API** (Optional Post-MVP UI), **WebExtensions API** (Optional Clipper) | Headless terminal control first; thin Obsidian diff-review/search UI and browser clipper deferred until core daemon + MCP are validated. |
| **Observability & Evaluation** | **OpenTelemetry**, **OpenInference**, **Arize Phoenix**, **DeepEval** / **Ragas** | Local span tracing for latency/cost/privacy profiling and automated 4-way quantitative RAG benchmarking (Recall@5, MRR, Faithfulness, Temporal Conflict F1, Leakage Rate). |
| **Tooling, Testing & CI/CD** | **`uv`**, **`pytest`** (`pytest-asyncio`), **`ruff`**, **`mypy`**, **Docker**, **GitHub Actions** | Fast dependency management, static typing, automated unit/concurrency/security tests, and PR retrieval regression gates. |

---

## 3. Target Personas & Core User Flows

### 3.1 Personas
* **Software Engineer / Systems Architect:** Stores architecture RFCs, postmortems, and design notes in Markdown/PDF folders; queries them directly from Cursor or Claude Desktop while coding and needs alerts when a changed decision invalidates downstream specs.
* **Researcher / Technical Learner:** Maintains hundreds of PDFs and study notes; relies on multi-hop concept connections, verifiable citations, temporal evolution tracking, and contradiction checks.
* **Privacy-Conscious Practitioner:** Works with proprietary specs, credentials, or confidential notes requiring strict `#local-only` isolation or pseudonymized split-trust cloud reasoning under strict cost limits.

### 3.2 Core User Flows
1. **Zero-Touch Delta Sync (Non-Blocking):** User configures watched folders in `config.toml` -> OS file-system watcher debounces saves (500 ms) -> Sandboxed parser splits documents into heading-scoped blocks -> SHA-256 delta check skips unchanged blocks and updates **FTS5 + vectors synchronously (< 500 ms)** while queuing **LLM entity/relation extraction asynchronously** so interactive editing and querying never stall.
2. **Cross-App MCP Query & Hybrid Cascade:** User asks a question in Cursor, Claude Desktop, or CLI -> Client calls MCP tool `search_knowledge` -> Daemon checks **epoch-safe semantic cache** -> Runs BM25 + Vector RRF -> Quantized ONNX cross-encoder reranking -> Bi-temporal 2-hop NetworkX traversal (preferring active valid edges) -> Uncertainty & budget router serves locally or via split-trust/cloud API -> Returns cited answer (`file_path#heading`) with epistemic/temporal metadata.
3. **Idle Gardening, Blast-Radius Cascade & Safe Diff Approval:** System detects user inactivity -> Background agent scans recently updated blocks for missing links, bi-temporal contradictions, stale tasks, and `DEPENDS_ON` blast-radius impacts -> Generates unified diffs stored in SQLite (source files untouched) -> User reviews diffs in CLI or thin Obsidian UI -> On approval, daemon validates canonical path confinement inside `watched_dirs`, verifies `current_hash == base_file_hash`, backs up `.bak`, and applies edit atomically via `os.replace()`.

---

## 4. System Architecture

### 4.1 High-Level Component Diagram
```text
[Watched Folders: .md / .pdf / .txt]   [Browser Clipper / CLI Ingest]
                 |                                   |
                 v                                   v
      +-------------------------------------------------------------+
      |           LOCAL DAEMON (Python 3.11+ / FastAPI)             |
      |                                                             |
      |  [1. Sandboxed Ingestion & Delta Engine]                    |
      |     watchdog (500ms) -> Path Guard -> Heading Chunker       |
      |     -> SHA-256 Delta -> Sync FTS5/Vec | Async Graph Queue   |
      |                          |                                  |
      |                          v                                  |
      |  [2. Unified SQLite Store (WAL + Single Writer Queue)]      |
      |     Docs/Blocks | FTS5 (triggers) | sqlite-vec | Bi-Temp KG |
      |     Epoch Cache | Staged Diffs | Errors | Telemetry         |
      |                          |                                  |
      |           +--------------+--------------+                   |
      |           v                             v                   |
      |  [3. Bi-Temporal Hybrid GraphRAG] [4. Gardener & Blast-Rad] |
      |     RRF -> ONNX Rerank             Idle Queue -> Temporal   |
      |     -> Bi-Temporal NetworkX        Conflict + DEPENDS_ON    |
      |     -> Provenance Citations        Cascade -> Staged Diffs  |
      |           |                             |                   |
      |           +--------------+--------------+                   |
      |                          v                                  |
      |  [5. Uncertainty/Budget Router & Split-Trust Privacy Gate]  |
      |     Epoch-Safe Semantic Cache -> #local-only Hard Block     |
      |     -> Optional Pseudonymizer + Leakage Gate -> Local Rehyd.|
      |     Local (Ollama/llama.cpp/MLX) | Cloud (LiteLLM)          |
      |                          |                                  |
      |  [6. OpenTelemetry + OpenInference Instrumentation]         |
      +--------------------------+----------------------------------+
                                 |
          +----------------------+----------------------+
          v                      v                      v
  [MCP Server Layer]     [Localhost REST/WS]    [Eval Harness]
 (stdio / Stream. HTTP)   (127.0.0.1:8765)      (DeepEval/Ragas
          |                      |               + 4-Way Ablation)
          v                      v
  Claude / Cursor / CLI   Thin Obsidian UI (Post-MVP)
```

### 4.2 Concurrency & Process Model
* **Event Loop:** Single Python `asyncio` event loop running FastAPI, MCP Streamable HTTP transport, `watchdog` debounced event queue, async graph-extraction worker, and idle gardener scheduler.
* **Fast Path vs. Async Slow Path (Tradeoff Fix):** Lexical (`FTS5`) and vector (`sqlite-vec`) delta indexing execute immediately on save inside a bounded `ThreadPoolExecutor` (< 500 ms). Slower local LLM entity/relation extraction runs on a low-priority async queue (pausing immediately when interactive MCP/REST queries arrive) so file saves and search latency never degrade on CPU laptops.
* **Database Locking:** SQLite runs in `WAL` mode with a single serialized async writer queue and explicit FTS5 sync triggers to eliminate `database is locked` errors and index drift.

### 4.3 Repository Layout
```text
project-root/
├── daemon/
│   ├── api/            # FastAPI REST & WebSocket routes + bearer auth
│   ├── ingestion/      # watchdog watcher, path sandbox, parsers, SHA-256 block differ
│   ├── storage/        # SQLite migrations, FTS5 triggers, sqlite-vec (+ NumPy fallback), metadata
│   ├── retrieval/      # Hybrid RRF, quantized ONNX reranker, bi-temporal NetworkX traversal
│   ├── routing/        # Uncertainty/budget cascade router, #local-only guard, split-trust pseudonymizer, epoch cache
│   ├── agents/         # Idle scheduler, link/temporal-contradiction/blast-radius/stale-task agents, atomic diff applier
│   ├── mcp_server/     # FastMCP tools & resources (stdio + Streamable HTTP)
│   └── telemetry/      # OpenTelemetry + OpenInference exporters
├── clients/
│   ├── cli/            # Typer CLI (daemon, ingest, query, blast-radius, diffs, stats, eval)
│   ├── obsidian/       # Optional thin TypeScript UI plugin (search + diff approval modal)
│   └── clipper/        # Optional WebExtension sending cleaned Markdown to /ingest
├── evals/
│   ├── datasets/       # 50-100 note/PDF sample vault + 100 stratified golden Q&A + temporal conflict cases
│   └── runner.py       # 4-way benchmark harness (Naive RAG vs Hybrid vs GraphRAG vs Full v1.1)
├── tests/              # Unit, integration, security/sandbox, privacy-egress, concurrency, and conflict pytest suites
├── config.example.toml
├── pyproject.toml      # Managed via uv
└── .github/workflows/  # CI linting (ruff), typing (mypy), pytest, deterministic retrieval regression gate
```

---

## 5. Detailed Functional Requirements

### 5.1 Module 1: Sandboxed Multi-Source Ingestion & Delta Indexing
| ID | Requirement | Acceptance Criteria |
| :--- | :--- | :--- |
| **FR-1.1** | **Sandboxed Folder Watching:** Monitor configured `watched_dirs` recursively via `watchdog` with 500 ms debouncing and `.gitignore`-style ignore rules. Canonicalize all paths (`Path.resolve()`) and reject any path or symlink escaping `watched_dirs`. | Creating, saving, renaming, or deleting a watched file triggers 1 debounced sync job within 1 s; 100% of path-traversal / symlink-escape attempts fail with `403` / `SecurityError`. |
| **FR-1.2** | **Format Parsers & Error Logging:** Support `.md` (AST-aware via `markdown-it-py` with YAML frontmatter + wikilink + date/timestamp extraction), `.pdf` (layout-aware text/section extraction via PyMuPDF; optional Docling toggle), `.txt`, and `POST /ingest` web clips. Record corrupt/unreadable files in `ingestion_errors`. | All four input types normalize into `Document -> Block[]` with section titles and byte offsets; corrupt PDFs log to `ingestion_errors` without stalling the watcher. |
| **FR-1.3** | **Block-Level SHA-256 Delta Hashing & Epoch Bump:** Split Markdown by heading hierarchy (`#` to `####`) with max token cap (default 512 tokens, 64-token overlap). Compute `SHA-256(heading_path + normalized_content)` per block. Increment `corpus_epoch` in `index_metadata` on any committed delta. | Editing 1 paragraph in a 20-section file re-embeds and queues extraction for **strictly 1 block** in < 500 ms (fast path); unchanged blocks retain existing vectors and graph edges. |
| **FR-1.4** | **Provenance-Aware Garbage Collection:** Propagate block/file deletions and renames atomically across `blocks`, `blocks_fts` (via SQLite triggers), `block_vectors`, `edges`, and `entities` (removing degree-0 orphans) while bumping `graph_epoch`. | Deleting a file leaves zero stale chunks in search results and zero dangling edges in NetworkX/SQLite. |
| **FR-1.5** | **Privacy Classification:** Mark any document inside `private_dirs` or containing frontmatter/inline tag `#local-only` as `is_local_only = 1` (strict zero-egress), and optionally tag `#confidential` for split-trust pseudonymized routing. | Blocks with `is_local_only = 1` never enter any cloud HTTP payload under any mode (verified by pre-flight assertion and unit tests). |

### 5.2 Module 2: Bi-Temporal Hybrid GraphRAG & Retrieval Engine
| ID | Requirement | Acceptance Criteria |
| :--- | :--- | :--- |
| **FR-2.1** | **First-Stage Hybrid Retrieval:** Run SQLite FTS5 (BM25) and `sqlite-vec` (cosine similarity; automatic pure-NumPy cosine fallback if native extension fails to load) in parallel, returning top 50 candidates each. Fuse via Reciprocal Rank Fusion (`k = 60`). | Queries matching exact technical strings (error codes, APIs) and semantic paraphrases both surface in the top 25 fused set; `index_metadata` validates embedding model & dimension compatibility on startup. |
| **FR-2.2** | **Hardware-Tiered Quantized ONNX Reranking:** Rescore top-N fused candidates (default `N = 25`) using a local `int8` quantized ONNX cross-encoder (`ms-marco-MiniLM-L-6-v2` default for CPU laptops; `BAAI/bge-reranker-base` for Apple Silicon/GPU) to return top-K chunks (default `K = 6`). | Reranking completes locally in < 150 ms on Apple Silicon / < 250 ms on standard x86 CPU for 25 candidates without exceeding RAM SLA. |
| **FR-2.3** | **Async Bi-Temporal Entity & Relation Extraction:** Run a local LLM with Pydantic JSON schema enforcement on the async background queue for newly hashed blocks to extract typed entities (`Concept`, `Person`, `Project`, `Decision`, `Tool`, `Document`) and bi-temporal directed edges (`DEPENDS_ON`, `CONTRADICTS`, `REFERENCES`, `DECIDED_BY`, `PART_OF`, `SUPERSEDES`) stamped with `valid_from`, `valid_to`, `ingested_at`, and `authority_weight`. | Invalid JSON outputs retry up to 2 times before logging to `ingestion_errors` without crashing ingestion; interactive queries pre-empt background extraction. |
| **FR-2.4** | **Version-Aware Safe Entity Resolution (Tradeoff Fix):** Canonicalize entities via lowercasing + alias table + embedding similarity (>= 0.92), **strictly blocking automatic merges when numeric/version/qualifier tokens differ** (e.g., `"API v1"` vs `"API v2"`, `"Postgres 15"` vs `"Postgres 16"`, `"5000"` vs `"50000"`) and requiring LLM/NLI confirmation for similarity in `[0.88, 0.94)`. | `"Postgres"` merges with `"PostgreSQL"` while `"API v1"` and `"API v2"` remain distinct canonical entities (100% pass on version-collision test suite). |
| **FR-2.5** | **Bi-Temporal Multi-Hop Graph Traversal & Blast-Radius Query:** Maintain an in-memory NetworkX `DiGraph` synced with SQLite. Support (a) 1-to-2-hop neighborhood expansion prioritizing currently valid (`valid_to IS NULL`) high-authority edges, and (b) deterministic `DEPENDS_ON` downstream traversal returning every note/decision impacted if a node changes—in **< 20 ms with 0 LLM calls**. | Multi-hop queries return provenance-backed connected blocks; superseded facts are deprioritized or annotated `[SUPERSEDED]`; blast-radius traversal returns exact downstream dependency chains deterministically. |

### 5.3 Module 3: Uncertainty-Calibrated Hybrid Router, Split-Trust Privacy & Epoch-Safe Cache
| ID | Requirement | Acceptance Criteria |
| :--- | :--- | :--- |
| **FR-3.1** | **Uncertainty- & Budget-Calibrated Cascade Routing:** Route workloads using both task rules and calibrated retrieval confidence:<br>• **Always Local:** Embeddings, cross-encoder reranking, auto-tagging, entity extraction, single-block Q&A, all `#local-only` queries, and queries with high local retrieval confidence (low RRF entropy + high top-1/top-2 reranker margin).<br>• **Adaptive Cloud Escalation (Fallback Local):** Multi-document synthesis, multi-hop contradiction arbitration, or high-uncertainty queries (flat reranker margin / >= 2 graph hops) when within budget. | Unit tests verify 0 cloud calls for local classes and `#local-only` contexts; routing telemetry records uncertainty score, route decision, and cost savings. |
| **FR-3.2** | **Split-Trust Pseudonymized Subgraph Mode (Novel Privacy Mechanism):** For `#confidential` (non-`#local-only`) multi-hop queries that escalate to cloud, replace sensitive named entities, project identifiers, and numerical metrics with consistent per-session typed pseudonyms (`[ORG_1]`, `[PROJECT_A]`, `[METRIC_2]`) in a local `PseudonymMap`, run a pre-egress **Leakage Risk Gate** (regex + Shannon entropy + residual sensitive token check—aborting to local LLM if risk exceeds threshold), send the abstracted context to cloud, and **re-hydrate + verify block citations locally**. | 0 raw API keys, bearer tokens, SSH keys, or mapped confidential entity names appear in outbound HTTP payloads; local re-hydration restores original entity names and verified citations accurately. |
| **FR-3.3** | **Secret Scrubbing & Honest Privacy Scope:** Always run regex/entropy secret redaction (AWS/OpenAI/Anthropic keys, JWTs, SSH keys, user-defined regexes) before any cloud egress. Clearly document that default regex scrubbing targets credentials/secrets while `#local-only` + split-trust pseudonymization handle sensitive prose/entities. | Mock secret payloads are 100% scrubbed prior to egress; `#local-only` hard pre-flight assertion raises an exception if violated. |
| **FR-3.4** | **Provenance- & Epoch-Safe Semantic Cache (Tradeoff Fix):** Store `(query_embedding, cited_block_hashes_json, cited_entity_ids_json, corpus_epoch, graph_epoch)` in `semantic_cache`. Return a cached answer (cosine >= 0.96) **only if** (a) all cited `block_hash` values still exist unchanged, AND (b) `corpus_epoch` has not introduced new blocks semantically close (cosine >= 0.80) to the cached query or touching any `cited_entity_id`. | Editing a cited block **or adding a brand-new contradicting note** automatically invalidates affected cache entries on the next query (0 stale-cache false hits). |
| **FR-3.5** | **Runtime Abstraction & Budget Enforcement:** Support Ollama, `llama.cpp`, and Apple MLX locally and cloud APIs via LiteLLM (`httpx`), configurable solely via `config.toml`. Track daily/monthly estimated USD spend in `telemetry_runs` and auto-downgrade to local LLM on budget cap or HTTP 429/timeout. | Exceeding `daily_budget_usd` or simulating cloud timeout seamlessly falls back to local inference with `"fallback_reason"` metadata. |

### 5.4 Module 4: Dual-Transport MCP Server & Client Ecosystem
| ID | Requirement | Acceptance Criteria |
| :--- | :--- | :--- |
| **FR-4.1** | **MCP Server Transports:** Implement MCP using the official Python SDK (`mcp` / FastMCP) supporting `stdio` (Claude Desktop, CLI agents) and Streamable HTTP (`127.0.0.1:8765/mcp` for Cursor and local clients). | Claude Desktop and Cursor discover all tools and execute queries end-to-end. |
| **FR-4.2** | **MCP Tool Surface:** Expose the 5 core PRD tools (plus `analyze_impact` for deterministic blast-radius queries):<br>1. `search_knowledge(query, mode="hybrid"|"graph"|"lexical", top_k=6, filters=None, as_of=None)`<br>2. `traverse_entity(entity_name, hops=2, relation_types=None, active_only=True)`<br>3. `get_source_block(file_path, heading_path=None)`<br>4. `ingest_content(title, content, source_url=None, tags=[])`<br>5. `propose_note_edit(file_path, unified_diff, rationale)`<br>6. `analyze_impact(entity_or_block_id, max_hops=3)` *(zero-LLM `DEPENDS_ON` blast-radius propagation)* | Every tool returns strict Pydantic-validated JSON with source file paths, headings, validity/temporal metadata, and confidence scores; `get_source_block` and `propose_note_edit` enforce `watched_dirs` path sandboxing. |
| **FR-4.3** | **MCP Resources:** Expose read-only resources `knowledge://graph/summary` (top entities, document/block counts, `corpus_epoch`, active conflicts) and `knowledge://diffs/pending` (count and list of staged edits). | MCP clients read both resources directly without invoking LLM inference. |
| **FR-4.4** | **Typer CLI:** Provide `daemon start|stop|status`, `ingest <path|url>`, `query "<text>"`, `impact "<entity>"`, `diffs list|show|apply|reject`, `reindex`, `stats`, and `eval`. | All daemon capabilities operate headlessly from the terminal. |
| **FR-4.5** | **Thin Obsidian Plugin (Optional Post-MVP Client):** Communicate solely via localhost REST/WS API to provide a Hybrid Search sidebar, Graph/Impact viewer, and interactive Diff Review modal. | Plugin bundle contains zero embedding, graph, or direct cloud LLM logic. |

### 5.5 Module 5: Proactive Gardener Agents, Deterministic-First Conflicts & Atomic Diffs
| ID | Requirement | Acceptance Criteria |
| :--- | :--- | :--- |
| **FR-5.1** | **Resource-Gated Idle Scheduler:** Trigger background jobs only when no watcher events have fired for `idle_minutes` (default 10) and CPU/memory usage is below thresholds; yield immediately if active MCP/REST queries arrive. | Background jobs never push interactive query p95 latency beyond SLA. |
| **FR-5.2** | **Gardener Workflows:**<br>• **Link Suggester:** Find block pairs with high vector similarity (>= 0.85) or shared entities lacking explicit `[[wikilinks]]`.<br>• **Deterministic-First Bi-Temporal Contradiction Detector:** Compare newly modified `Decision`/`Fact` blocks against semantically linked historical blocks using deterministic temporal/authority rules first (separating *chronological supersession* from *unresolved contradiction*), then NLI/LLM verification.<br>• **Dependency Blast-Radius Auditor:** When a `Decision` node is superseded or contradicted, run zero-LLM traversal over `DEPENDS_ON` edges to flag every affected downstream note with a review diff.<br>• **Stale Task Auditor:** Detect unchecked Markdown checkboxes (`- [ ]`) older than `stale_task_days` (default 14). | Each workflow outputs structured proposals with confidence (0.0–1.0), citations, conflict class (`SUPERSEDED` vs `CONFLICT` vs `IMPACTED`), and rationale; proposals below `min_confidence` (0.75) are discarded. |
| **FR-5.3** | **Sandboxed Transactional Diff Staging & Atomic Apply:** Never write directly to user files during agent runs. Stage unified diffs in `staged_diffs` with `base_file_hash`. On approval: (1) verify resolved canonical path is inside `watched_dirs`, (2) re-hash file—if `current_hash != base_file_hash`, abort and mark `CONFLICT`, (3) write backup `.bak` in daemon cache, write temp file in same directory, and `os.replace()` atomically. | 100% of simulated concurrent edits fail safely with `CONFLICT`; 100% of path-escape attempts are rejected; 0 corrupted writes. |

### 5.6 Module 6: Observability & 4-Way Quantitative Evaluation Harness
| ID | Requirement | Acceptance Criteria |
| :--- | :--- | :--- |
| **FR-6.1** | **OpenTelemetry Tracing:** Instrument every stage (`ingest.parse`, `ingest.embed`, `retrieve.bm25`, `retrieve.vector`, `retrieve.rerank`, `retrieve.graph`, `route.uncertainty`, `privacy.pseudonymize`, `llm.generate`) with OpenTelemetry + OpenInference spans exported via OTLP to localhost Arize Phoenix (optional/toggleable). | Full waterfall trace with latency, token counts, uncertainty score, privacy mode, route target, and cache hit status renders in Phoenix UI. |
| **FR-6.2** | **Automated 100-Question Stratified Benchmark Suite:** Ship a reproducible sample vault (50–100 interlinked Markdown notes + sample PDFs with evolving decisions and `#local-only`/`#confidential` markers) and a 100-question evaluation set split into:<br>(a) Exact lexical lookup (25 Qs)<br>(b) Semantic single-hop (25 Qs)<br>(c) Multi-hop & temporal evolution synthesis (30 Qs)<br>(d) Unanswerable / contradiction / privacy-trap cases (20 Qs). | Running `ke eval --compare-baseline` outputs a Markdown report comparing **4 pipelines**: (1) Naive Vector RAG, (2) Hybrid BM25+Vector+Rerank, (3) Static GraphRAG, and (4) **Full Local-First Bi-Temporal Privacy-Aware Hybrid GraphRAG**. |
| **FR-6.3** | **Retrieval, Generation, Temporal & Privacy Metrics:** Compute deterministic metrics (**Recall@5, MRR, NDCG@5, Blast-Radius Recall, Latency p95, Local Offload %, Privacy Leakage Rate = 0%**) and LLM-judged metrics via DeepEval/Ragas (**Context Precision, Faithfulness, Citation Accuracy, Temporal Conflict F1**). | CI runs deterministic retrieval, privacy-egress, and conflict-detection gates on every PR and fails on regression. |

---

## 6. Data Model (SQLite WAL Schema)

```sql
CREATE TABLE index_metadata (
    key TEXT PRIMARY KEY,               -- 'embedding_model', 'embedding_dim', 'corpus_epoch', 'graph_epoch'
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE ingestion_errors (
    error_id TEXT PRIMARY KEY,
    file_path TEXT NOT NULL,
    stage TEXT NOT NULL,                -- 'parse' | 'embed' | 'extract' | 'diff'
    error_message TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE documents (
    doc_id TEXT PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    source_type TEXT NOT NULL,          -- 'markdown' | 'pdf' | 'txt' | 'web_clip'
    file_hash TEXT NOT NULL,
    title TEXT,
    frontmatter_json TEXT,
    privacy_level TEXT NOT NULL DEFAULT 'standard', -- 'standard' | 'confidential' | 'local_only'
    is_local_only INTEGER NOT NULL DEFAULT 0,
    doc_timestamp TEXT,                 -- Explicit document/frontmatter date for bi-temporal precedence
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE blocks (
    block_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    heading_path TEXT NOT NULL,         -- e.g., 'Architecture > Caching'
    block_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    block_hash TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    char_start INTEGER,
    char_end INTEGER,
    updated_at TEXT NOT NULL
);
CREATE INDEX idx_blocks_doc ON blocks(doc_id);
CREATE INDEX idx_blocks_hash ON blocks(block_hash);

-- Trigger-synchronized FTS5 table (kept strictly consistent with blocks)
CREATE VIRTUAL TABLE blocks_fts USING fts5(
    block_id UNINDEXED,
    heading_path,
    content,
    tokenize='porter unicode61'
);

CREATE TRIGGER trg_blocks_ai AFTER INSERT ON blocks BEGIN
    INSERT INTO blocks_fts(block_id, heading_path, content)
    VALUES (new.block_id, new.heading_path, new.content);
END;

CREATE TRIGGER trg_blocks_ad AFTER DELETE ON blocks BEGIN
    DELETE FROM blocks_fts WHERE block_id = old.block_id;
END;

CREATE TRIGGER trg_blocks_au AFTER UPDATE ON blocks BEGIN
    DELETE FROM blocks_fts WHERE block_id = old.block_id;
    INSERT INTO blocks_fts(block_id, heading_path, content)
    VALUES (new.block_id, new.heading_path, new.content);
END;

-- sqlite-vec virtual table (dimension synced with index_metadata.embedding_dim, e.g., 384 or 768)
CREATE VIRTUAL TABLE block_vectors USING vec0(
    block_id TEXT PRIMARY KEY,
    embedding float[384]
);

CREATE TABLE entities (
    entity_id TEXT PRIMARY KEY,
    canonical_name TEXT UNIQUE NOT NULL,
    entity_type TEXT NOT NULL,          -- Concept | Person | Project | Decision | Tool | Document
    aliases_json TEXT NOT NULL DEFAULT '[]',
    version_tokens_json TEXT NOT NULL DEFAULT '[]', -- Prevents merging 'v1' with 'v2'
    summary TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE edges (
    edge_id TEXT PRIMARY KEY,
    src_entity_id TEXT NOT NULL REFERENCES entities(entity_id) ON DELETE CASCADE,
    dst_entity_id TEXT NOT NULL REFERENCES entities(entity_id) ON DELETE CASCADE,
    relation_type TEXT NOT NULL,        -- DEPENDS_ON | CONTRADICTS | REFERENCES | DECIDED_BY | PART_OF | SUPERSEDES
    source_block_id TEXT NOT NULL REFERENCES blocks(block_id) ON DELETE CASCADE,
    weight REAL NOT NULL DEFAULT 1.0,
    authority_weight REAL NOT NULL DEFAULT 1.0,
    valid_from TEXT,                    -- Bi-temporal: when fact/decision became true
    valid_to TEXT,                      -- NULL while currently active/valid
    ingested_at TEXT NOT NULL,          -- Bi-temporal: when system recorded edge
    superseded_by_edge_id TEXT REFERENCES edges(edge_id) ON DELETE SET NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX idx_edges_src ON edges(src_entity_id);
CREATE INDEX idx_edges_dst ON edges(dst_entity_id);
CREATE INDEX idx_edges_block ON edges(source_block_id);
CREATE INDEX idx_edges_valid ON edges(valid_to);

CREATE TABLE semantic_cache (
    cache_id TEXT PRIMARY KEY,
    query_text TEXT NOT NULL,
    response_json TEXT NOT NULL,
    cited_block_hashes_json TEXT NOT NULL,
    cited_entity_ids_json TEXT NOT NULL DEFAULT '[]',
    corpus_epoch INTEGER NOT NULL,
    graph_epoch INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE VIRTUAL TABLE semantic_cache_vectors USING vec0(
    cache_id TEXT PRIMARY KEY,
    query_embedding float[384]
);

CREATE TABLE staged_diffs (
    diff_id TEXT PRIMARY KEY,
    file_path TEXT NOT NULL,
    base_file_hash TEXT NOT NULL,
    unified_diff TEXT NOT NULL,
    agent_type TEXT NOT NULL,           -- 'link_suggester' | 'contradiction' | 'blast_radius' | 'stale_task' | 'mcp_client'
    conflict_class TEXT,                -- 'SUPERSEDED' | 'CONFLICT' | 'IMPACTED' | NULL
    confidence REAL NOT NULL,
    rationale TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING', -- PENDING | APPROVED | REJECTED | CONFLICT
    created_at TEXT NOT NULL,
    resolved_at TEXT
);

CREATE TABLE telemetry_runs (
    run_id TEXT PRIMARY KEY,
    trace_id TEXT,
    operation TEXT NOT NULL,            -- 'query' | 'ingest' | 'extract' | 'gardener'
    route_target TEXT NOT NULL,         -- 'local' | 'cloud' | 'split_trust_cloud' | 'cache'
    model_name TEXT,
    uncertainty_score REAL,
    privacy_mode TEXT,                  -- 'local_only' | 'split_trust' | 'standard'
    cache_hit INTEGER NOT NULL DEFAULT 0,
    ttft_ms REAL,
    total_latency_ms REAL NOT NULL,
    tokens_in INTEGER DEFAULT 0,
    tokens_out INTEGER DEFAULT 0,
    est_cost_usd REAL DEFAULT 0.0,
    created_at TEXT NOT NULL
);
```

---

## 7. Localhost API & Configuration Contracts

### 7.1 Localhost REST & WebSocket Endpoints (`http://127.0.0.1:8765`)
All endpoints (except `/health`) require `Authorization: Bearer <local_api_token>`.

| Method & Path | Purpose |
| :--- | :--- |
| `GET /health` | Daemon liveness, local LLM reachability, DB status, `corpus_epoch`, indexed counts, recent `ingestion_errors`. |
| `POST /ingest` | Manually ingest raw Markdown/HTML clip or sandboxed file path (`{title, content, source_url, tags, privacy_level}`). |
| `POST /query` | Run Bi-Temporal Hybrid GraphRAG retrieval + uncertainty-routed synthesis (`{query, mode, top_k, synthesize, max_hops, as_of}`). |
| `GET /graph/entity/{name}` | Return canonical entity metadata, validity timeline, and N-hop subgraph JSON. |
| `GET /graph/impact/{entity}` | Run deterministic zero-LLM `DEPENDS_ON` blast-radius traversal returning all affected downstream nodes/files. |
| `GET /diffs?status=PENDING` | List staged gardener/MCP diffs. |
| `POST /diffs/{diff_id}/apply` | Verify sandbox confinement + `base_file_hash`, backup `.bak`, apply diff atomically, update status to `APPROVED`. |
| `POST /diffs/{diff_id}/reject` | Mark diff `REJECTED` (stored to avoid re-proposing identical edits). |
| `GET /stats` | Return local vs. split-trust vs. cloud call ratio, cache hit rate, p95 latency, and daily/monthly spend. |
| `WS /events` | Push real-time notifications (`block_indexed`, `conflict_detected`, `diff_created`, `budget_warning`) to clients. |

### 7.2 Configuration File (`config.toml`)
```toml
[daemon]
host = "127.0.0.1"
port = 8765
db_path = "~/.local/share/knowledge-engine/index.db"
offline_only = false

[ingestion]
watched_dirs = ["~/Documents/Vault", "~/Documents/Papers"]
ignore_patterns = [".git/**", ".obsidian/**", "**/node_modules/**"]
private_dirs = ["~/Documents/Vault/Private"]
confidential_dirs = ["~/Documents/Vault/Work"]
debounce_ms = 500
max_block_tokens = 512
pdf_parser = "pymupdf"                          # "pymupdf" (fast/low-RAM) or "docling" (optional)
async_graph_extraction = true

[retrieval]
hardware_profile = "balanced"                   # "cpu_lite" | "balanced" | "apple_silicon_high"
embedding_model = "BAAI/bge-small-en-v1.5"      # 384-d quantized ONNX (or BAAI/bge-base-en-v1.5)
reranker_model = "Xenova/ms-marco-MiniLM-L-6-v2" # Or BAAI/bge-reranker-base on Apple Silicon/GPU
rrf_k = 60
rerank_top_n = 25
default_top_k = 6
default_graph_hops = 2

[routing]
local_base_url = "http://127.0.0.1:11434/v1"
local_model = "qwen3:8b"
cloud_provider = "anthropic"                    # or openai / gemini via LiteLLM
cloud_model = "claude-sonnet-4-5"
split_trust_pseudonymization = true             # Enables abstracted subgraph cloud mode for #confidential
uncertainty_escalation_threshold = 0.55         # Escalate to cloud only when ambiguity > threshold
semantic_cache_threshold = 0.96
semantic_cache_invalidation_sim = 0.80          # Invalidate cache if new post-epoch block exceeds similarity
daily_budget_usd = 1.00
monthly_budget_usd = 15.00

[gardener]
enabled = true
idle_minutes = 10
min_confidence = 0.75
stale_task_days = 14

[observability]
otel_enabled = true
otlp_endpoint = "http://127.0.0.1:6006/v1/traces"
```

---

## 8. Non-Functional Requirements & Failure Handling

### 8.1 Realistic Performance & Resource SLAs
| Metric | Target |
| :--- | :--- |
| **Incremental Block Re-Index (Fast Path: Parse + Embed + FTS5 + Vec)** | **< 500 ms** per edited Markdown block (async graph extraction queued separately) |
| **Hybrid Retrieval + Quantized Rerank + 2-Hop Graph (p95)** | **< 400 ms** on Apple Silicon / **< 550 ms** on standard x86 CPU (5,000 docs / ~40k blocks) |
| **Deterministic `DEPENDS_ON` Blast-Radius Traversal** | **< 20 ms** (0 LLM calls) |
| **Daemon Memory Footprint** | **< 1.2 GB RAM** steady-state (`cpu_lite` / `balanced`; excluding external Ollama/`llama.cpp`) |
| **Cold Boot Time** | **< 3 seconds** (lazy-loading ONNX models asynchronously after `/health` binds) |
| **Offline Capability** | 100% of ingestion, hybrid retrieval, bi-temporal graph traversal, blast-radius, and local synthesis work offline |

### 8.2 Failure Modes & Recovery
* **Corrupt/Scanned PDFs:** Log parse failure in `ingestion_errors`, skip file without stalling the watcher queue, and surface warning in `ke daemon status`.
* **`sqlite-vec` Native Load Failure:** Automatically fall back to in-memory normalized NumPy cosine search hydrated from SQLite BLOBs and emit a startup diagnostic warning.
* **Embedding Model Change:** Detect `embedding_model` / `embedding_dim` mismatch via `index_metadata` on startup and prompt/run safe `ke reindex --vectors`.
* **Local LLM Server Unavailable:** Pause async entity extraction and gardener tasks with exponential backoff while keeping BM25 + vector search + blast-radius traversal 100% operational.
* **Cloud API Timeout / HTTP 429 / Leakage Gate Abort:** Retry twice with jitter (for network errors only—never retry a leakage abort), then fall back cleanly to the local LLM (`"fallback_reason"` recorded in telemetry).
* **Database Corruption:** Plain-text files remain the single source of truth; `ke reindex --full` deterministically reconstructs SQLite from watched folders.

### 8.3 Security & Privacy Guarantees
* HTTP/WS servers bind strictly to loopback (`127.0.0.1`) with a randomly generated 256-bit bearer token stored with `0600` permissions.
* **Path Confinement Sandbox:** All file reads, watcher updates, and diff applications validate `Path.resolve().is_relative_to(watched_dir.resolve())` to block `../` traversal and symlink escapes.
* No external telemetry leaves the machine; OpenTelemetry exports exclusively to localhost Arize Phoenix when enabled.
* Cloud egress enforces two layered gates: (1) hard pre-flight assertion verifying zero chunks with `is_local_only = 1`, and (2) secret redaction + optional split-trust pseudonymization leakage risk score check.

---

## 9. Phased Engineering Roadmap

| Stage | Milestone | Core Deliverables | Exit Criteria / Tests |
| :--- | :--- | :--- | :--- |
| **Stage 0** | **Foundation & CI** | Repo setup (`uv`), `config.toml` loader (Pydantic Settings), FastAPI skeleton + bearer auth, SQLite WAL migrations (all tables + FTS5 triggers + `index_metadata` + `ingestion_errors`), path sandbox guard, GitHub Actions (`ruff`, `mypy`, `pytest`). | Daemon boots cleanly; `/health` returns 200; path-traversal tests & CI green. |
| **Stage 1** | **Delta Ingestion Engine** | `watchdog` debouncer, `.md`/`.pdf` (PyMuPDF)/`.txt` parsers, heading-level block chunker, SHA-256 delta differ, `corpus_epoch` tracking, deletion/rename GC, CLI `ingest`. | Integration test proves editing 1 of 20 sections re-embeds strictly 1 block in < 500 ms; corrupt PDF logs to `ingestion_errors`. |
| **Stage 2** | **Bi-Temporal Hybrid GraphRAG Core** | FTS5 + `sqlite-vec` (+ NumPy fallback) parallel query + RRF, quantized ONNX cross-encoder reranker, async Pydantic bi-temporal entity/relation extractor, version-safe entity canonicalizer, NetworkX graph persistence, 2-hop traversal & zero-LLM `DEPENDS_ON` blast-radius query. | Multi-hop & version-isolation (`v1` vs `v2`) tests pass; p95 < 400 ms (Apple Silicon) / < 550 ms (CPU); blast-radius < 20 ms. |
| **Stage 3** | **Dual-Transport MCP Server & CLI** | FastMCP (`stdio` + Streamable HTTP) with 6 tools + 2 resources, full Typer CLI (`daemon`, `ingest`, `query`, `impact`, `diffs`, `stats`, `eval`). *(Thin Obsidian plugin optional post-MVP.)* | Verified end-to-end tool calls from Claude Desktop and Cursor; sandboxed `propose_note_edit`. |
| **Stage 4** | **Uncertainty Router, Split-Trust Privacy & Epoch Cache** | Uncertainty/budget cascade router, `#local-only` hard isolation, regex secret redactor, split-trust pseudonymizer + leakage gate + local re-hydrator, epoch+provenance-safe SQLite semantic cache, budget fallback. | Tests verify 0% `#local-only` egress, 0 raw entity leakage in split-trust mode, automatic cache invalidation on *both* edits and newly added contradicting docs, and budget fallback. |
| **Stage 5** | **Gardener Agents & Atomic Diffs** | Idle scheduler, Link Suggester, Deterministic-First Bi-Temporal Contradiction Detector, Blast-Radius Auditor, Stale Task Auditor, unified diff staging, sandboxed optimistic hash-check applier + `.bak` rollback. | Concurrency test proves modifying a file before approval triggers `CONFLICT` with zero data loss; temporal supersession cleanly distinguished from unresolved conflict. |
| **Stage 6** | **Observability & 4-Way Research Benchmark** | OpenTelemetry + OpenInference spans -> Arize Phoenix, 50–100 note/PDF evaluation vault + 100 stratified Q&A pairs, DeepEval/Ragas 4-way benchmark harness, CI deterministic regression gate. | Published 4-way ablation table (Recall@5, MRR, Faithfulness, Temporal Conflict F1, Blast-Radius Recall, Privacy Leakage, Cost/Latency) in `README.md` via `ke eval`. |

---

## 10. Quantitative Success Metrics (Capstone & Publication Benchmarks)

| Metric | Naive Vector RAG Baseline | Target (v1.1 Full Bi-Temporal Privacy-Aware Hybrid GraphRAG) |
| :--- | :--- | :--- |
| **Multi-Hop & Temporal Recall@5** | Baseline measurement | **+15% to +25%** absolute gain |
| **Mean Reciprocal Rank (MRR)** | Baseline measurement | **>= 0.80** overall |
| **Answer Faithfulness (DeepEval/Ragas)** | Baseline measurement | **>= 0.90** with verifiable `file_path#heading` citations |
| **Temporal Contradiction / Supersession F1** | N/A (time-blind) | **>= 0.85** distinguishing chronological evolution vs. active conflict |
| **Dependency Blast-Radius Recall** | N/A | **>= 0.95** deterministic recall in < 20 ms (0 LLM calls) |
| **Unanswerable Trap Refusal Rate** | Baseline measurement | **>= 95%** (zero hallucinated citations) |
| **Local Offload Ratio & Cost Savings** | 0% (cloud-only) | **>= 70%** local offload at $0 cloud cost via cascade + epoch cache |
| **Privacy & Secret Leakage Rate** | Unprotected | **0%** `#local-only` egress; **0%** mapped secret/entity leakage in split-trust mode |
| **Safe Write & Sandbox Reliability** | N/A | **100%** conflict detection & path-escape rejection; **0** silent overwrites |

---

## 11. Architectural Tradeoff Audit (v1.1 Post-Implementation Review)

Following completion and benchmarking of Kestrel v1.1 (Phases 0–6), a rigorous systems, algorithmic, security, and scalability audit identified **five fundamental engineering tradeoffs** in the v1.1 implementation:

| # | v1.1 Mechanism | Concrete Bottleneck / Failure Mode Discovered | v2.0 Resolution |
| :--- | :--- | :--- | :--- |
| **T-1** | **Unweighted 2-Hop BFS, Full-Table Graph Reloads & Per-Entity Regex Scans** (`graph.py`) | (a) High-degree hub entities (e.g., `"API Gateway"`, `"SQLite"`) cause **2-hop neighborhood explosion**, pulling tangential notes with equal weight to critical dependency paths.<br>(b) `load_from_db()` reloads all entities/edges ($O(\|V\|+\|E\|)$) and compiles $\|V\|$ boundary regexes ($O(\|V\|\cdot\|Q\|)$ per query) on every `graph_epoch` bump.<br>(c) Local neighborhood traversal cannot answer **corpus-wide global questions** (*"Summarize the top architectural risks across the entire repo"*). | **Incremental Delta Graph Mutations**, **Token-Trie / Automaton Entity Matcher** ($O(\|Q\|)$), **Bi-Temporal Personalized PageRank (T-PPR)** with hub-degree damping & temporal/relation conductance, and **Hierarchical Graph Community Detection + Global Map-Reduce Summaries** (`002_v2_extensions.sql`). |
| **T-2** | **Prose-Only Ingestion (`.md`, `.pdf`, `.txt`)** (`parsers.py`, `chunker.py`) | Primary engineering persona works across **both** design docs/RFCs and source code (`.py`, `.ts`, `.js`, `.sql`, `.toml`/`.yaml`). In v1.1, `kestrel impact "Token Schema"` finds impacted Markdown notes but is **blind to source code classes/functions** implementing or calling that schema. | **Polyglot AST & Symbol Code Indexer** (`source_type = 'code'`), syntax-scoped symbol chunking, and **Cross-Modal Code↔Doc Graph Edges** (`IMPLEMENTS`, `CALLS`, `DEFINED_IN`) powering unified Docs + Code blast-radius analysis in `< 20 ms`. |
| **T-3** | **Unscoped Semantic Cache & Async-Window / Structural Leakage in Split-Trust** (`cache.py`, `split_trust.py`) | (a) `EpochSafeSemanticCache.lookup` matches purely on query cosine similarity (`>= 0.96`) **without scoping by `filters`, `as_of`, or `privacy_level`**, risking cross-temporal (`as_of`) or cross-privacy (`exclude_local_only=True`) cache collisions.<br>(b) `SplitTrustProcessor` masks only entities already in `KnowledgeGraph` (leaving newly saved `#confidential` prose exposed before async graph extraction finishes), resets `PseudonymMap` every call (breaking multi-turn co-reference), and does not score structural quasi-identifier risk. | **Context- & Privacy-Scoped Cache Partitioning** (`scope_key = sha256(filters + as_of + privacy_ceiling)` + bounded LRU eviction), **HMAC-SHA256 Session-Consistent Pseudonyms**, **Zero-Wait Unextracted Proper-Noun/Codename/Ticket/Host NER Guard**, metric range generalization, and **Topological Quasi-Identifier Risk Scoring**. |
| **T-4** | **Single-Shot Vector/BM25 Querying & Heuristic Uncalibrated Router** (`pipeline.py`, `router.py`) | (a) Compound comparative or multi-hop queries (*"Compare API v1 vs API v2 rate limits and list impacted billing services"*) embed poorly as a single vector, starving one side of the comparison.<br>(b) Router uncertainty uses static linear weights without post-generation claim entailment checks or online calibration against actual local SLM failures. | **Agentic Multi-Query Decomposition & Corrective RAG (CRAG) Loop** (`planner.py`), **Sentence-Level Claim & Citation Entailment Verifier** (`verifier.py` with automatic self-correction/escalation on unsupported claims), and **Online Conformal Uncertainty Calibration** over historical verification residuals. |
| **T-5** | **Whole-File Hash Locking, Bottom-Append Gardener Diffs & Unbounded Cache/Vector Scans** (`diff_applier.py`, `workflows.py`, `vector_store.py`) | (a) Gardener workflows append callouts to EOF instead of surgical insertion at the exact section/line (`char_start`..`char_end`).<br>(b) Whole-file SHA-256 comparison rejects diffs as `CONFLICT` even when the user edited a *completely unrelated section* 200 lines away.<br>(c) Applying a diff via REST/CLI when `watcher` is off leaves SQLite stale until manual re-ingest.<br>(d) Sparse filtered vector searches scan float32 BLOBs linearly. | **Section-Targeted Surgical Unified Diffs**, **Non-Overlapping Hunk Fuzzy Rebasing** (auto-rebasing line offsets when target hunk context is untouched while still flagging true overlapping edits as `CONFLICT`), **Transactional Post-Apply Fast-Path Re-Index**, and **Int8 Scalar-Quantized Vector Prefilter**. |

---

## 12. Kestrel v2.0 Requirements & Schema Extensions (Phases 7–11)

### 12.1 Additional Functional Requirements (v2.0)

| ID | Module | Requirement | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| **FR-7.1** | **T-PPR & Incremental Graph** | Replace unweighted BFS ranking in `KnowledgeGraph` with **Bi-Temporal Personalized PageRank (T-PPR)** weighted by `authority_weight`, relation conductance (`DEPENDS_ON=1.0`, `SUPERSEDES=0.9`, `DECIDED_BY=0.8`, `PART_OF=0.7`, `REFERENCES=0.5`), recency decay, and hub-degree damping ($1/\sqrt{\deg}$). Support incremental `apply_block_delta` mutations and $O(\|Q\|)$ **Token-Trie Entity Matching**. | Hub nodes no longer dominate 2-hop expansion; incremental delta update mutates NetworkX in `< 5 ms` without full DB reload; entity matching scales in $O(\|Q\|)$. |
| **FR-7.2** | **Hierarchical Graph Communities** | Partition the active knowledge graph into hierarchical communities (greedy modularity / Louvain-style partitioning) persisted in `graph_communities`, generating provenance-backed community summaries for `mode="global"` map-reduce synthesis. | `POST /query` and `search_knowledge(..., mode="global")` synthesize corpus-wide architectural themes across community summaries with citations. |
| **FR-8.1** | **Polyglot Code AST Indexer** | Parse `.py` (via Python `ast`), `.ts`/`.tsx`/`.js`, `.sql`, and `.yaml`/`.toml` files inside `watched_dirs` into symbol-scoped blocks (`function`, `class`, `method`, `table`, `config_section`) with line/byte spans, imports, and docstrings (`source_type = "code"`). | Editing 1 function in a 20-function `.py` file re-embeds strictly 1 symbol block; syntax errors fall back cleanly to line-window chunking without crashing. |
| **FR-8.2** | **Unified Code↔Doc Blast Radius** | Extract deterministic `IMPLEMENTS`, `CALLS`, and `DEPENDS_ON` edges linking code symbols to architecture/RFC entities. Extend `analyze_impact` to return both impacted documentation notes and impacted source code symbols/files. | Modifying or conflicting an architecture decision (e.g., `Token Schema`) deterministically surfaces both downstream `.md` specs and `.py`/`.ts` symbol implementations in `< 20 ms` (0 LLM calls). |
| **FR-9.1** | **Context-Scoped & LRU-Bounded Semantic Cache** | Partition `semantic_cache` hits by `scope_key` encoding `(filters, as_of, allow_local_only, mode)` and enforce configurable `max_entries` LRU + TTL eviction. | A cached answer from `as_of="2025-03-01"` or `#local-only` scope never serves an unrestricted/`exclude_local_only=True` or current-time query (0 cross-scope leaks). |
| **FR-9.2** | **Hardened Split-Trust v2** | Add HMAC-SHA256 `session_id`-keyed deterministic pseudonyms (multi-turn consistency), zero-wait regex/heuristic NER masking for unextracted codenames, ticket IDs (`PROJ-1234`), internal hostnames/IPs, and metric bucketization, plus topological quasi-identifier risk scoring in the Leakage Gate. | Unextracted confidential codenames, internal hostnames, and ticket IDs are masked even before async graph extraction runs; multi-turn queries within the same `session_id` reuse identical `[PROJECT_k]` tokens. |
| **FR-10.1** | **Corrective Multi-Query Planner (CRAG)** | Detect comparative, multi-entity, temporal-evolution, and impact queries via `QueryPlanner`; decompose into sub-queries executed in parallel with Sub-Query Coverage RRF; trigger corrective lexical/graph expansion retry if initial retrieval support < floor. | Multi-entity comparison queries retrieve balanced evidence for **all** compared entities (`API v1` and `API v2`) rather than starving lower-norm entities. |
| **FR-10.2** | **Claim Entailment Verifier & Conformal Calibration** | Verify generated sentences and `[file#heading]` citations against retrieved blocks (`ClaimVerifier`); strip or escalate low-support local SLM answers; calibrate `uncertainty_escalation_threshold` online via conformal quantile over recent `verification_residuals` stored in SQLite. | Unsupported/hallucinated claims or citations are caught and corrected/escalated automatically; conformal threshold adapts monotonically to observed local SLM error rate. |
| **FR-11.1** | **Surgical AST Diffs, 3-Way Hunk Rebase & Post-Apply Sync** | Generate section-scoped Gardener diffs at exact block spans; support safe non-overlapping hunk line-offset rebasing when unrelated sections of a file changed (while rejecting overlapping edits as `CONFLICT`); run synchronous fast-path delta re-indexing immediately after `apply_diff`. | Concurrent edit to Section 1 rebases a pending diff on Section 10 cleanly; concurrent edit to Section 10 itself still triggers `CONFLICT` 100% of the time; SQLite reflects applied diff immediately. |
| **FR-11.2** | **Int8 Vector Prefilter & 5-Way Research Benchmark** | Add `int8` scalar-quantized vector prefiltering in `VectorStore` for fast filtered cosine search and upgrade `evals/runner.py` to a **5-Way Research Ablation** (`Naive Vector` vs `Hybrid+Rerank` vs `Static GraphRAG` vs `Kestrel v1.1` vs `Kestrel v2.0`) including compound comparison, code-to-doc blast radius, and cross-scope cache trap benchmarks. | `kestrel eval --compare-baseline` outputs the 5-way comparison table proving v2.0 gains in Multi-Hop/Compound Recall@5, Code+Doc Blast-Radius Recall, and 0% cross-scope/unextracted privacy leakage. |

### 12.2 SQLite Schema Migration (`002_v2_extensions.sql`)
```sql
CREATE TABLE IF NOT EXISTS graph_communities (
    community_id TEXT PRIMARY KEY,
    level INTEGER NOT NULL DEFAULT 0,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    member_entity_ids_json TEXT NOT NULL,
    provenance_block_ids_json TEXT NOT NULL,
    graph_epoch INTEGER NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS code_symbols (
    symbol_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    block_id TEXT NOT NULL REFERENCES blocks(block_id) ON DELETE CASCADE,
    symbol_name TEXT NOT NULL,
    qualified_name TEXT NOT NULL,
    symbol_kind TEXT NOT NULL,          -- 'function' | 'class' | 'method' | 'interface' | 'table' | 'config'
    language TEXT NOT NULL,             -- 'python' | 'typescript' | 'javascript' | 'sql' | 'yaml' | 'toml'
    signature TEXT,
    imports_json TEXT NOT NULL DEFAULT '[]',
    line_start INTEGER NOT NULL,
    line_end INTEGER NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_code_symbols_name ON code_symbols(symbol_name);
CREATE INDEX IF NOT EXISTS idx_code_symbols_doc ON code_symbols(doc_id);

CREATE TABLE IF NOT EXISTS conformal_calibration (
    sample_id TEXT PRIMARY KEY,
    uncertainty_score REAL NOT NULL,
    nonconformity_score REAL NOT NULL,  -- 1.0 - claim_support_ratio on local SLM
    route_target TEXT NOT NULL,
    created_at TEXT NOT NULL
);
```
