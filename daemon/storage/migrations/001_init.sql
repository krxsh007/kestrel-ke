-- Phase 0 initial schema for Kestrel (kestrel-ke) SQLite WAL storage layer.
-- vec0 virtual tables (block_vectors, semantic_cache_vectors) are created
-- dynamically by VectorStore when sqlite-vec is loaded so embedding_dim is
-- configurable and NumPy fallback mode works without sqlite-vec.

CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS index_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ingestion_errors (
    error_id TEXT PRIMARY KEY,
    file_path TEXT NOT NULL,
    stage TEXT NOT NULL,
    error_message TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    source_type TEXT NOT NULL,
    file_hash TEXT NOT NULL,
    title TEXT,
    frontmatter_json TEXT,
    privacy_level TEXT NOT NULL DEFAULT 'standard',
    is_local_only INTEGER NOT NULL DEFAULT 0,
    doc_timestamp TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS blocks (
    block_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    heading_path TEXT NOT NULL,
    block_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    block_hash TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    char_start INTEGER,
    char_end INTEGER,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_blocks_doc ON blocks(doc_id);
CREATE INDEX IF NOT EXISTS idx_blocks_hash ON blocks(block_hash);

-- Trigger-synchronized FTS5 table (kept strictly consistent with blocks)
CREATE VIRTUAL TABLE IF NOT EXISTS blocks_fts USING fts5(
    block_id UNINDEXED,
    heading_path,
    content,
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS trg_blocks_ai AFTER INSERT ON blocks BEGIN
    INSERT INTO blocks_fts(block_id, heading_path, content)
    VALUES (new.block_id, new.heading_path, new.content);
END;

CREATE TRIGGER IF NOT EXISTS trg_blocks_ad AFTER DELETE ON blocks BEGIN
    DELETE FROM blocks_fts WHERE block_id = old.block_id;
END;

CREATE TRIGGER IF NOT EXISTS trg_blocks_au AFTER UPDATE ON blocks BEGIN
    DELETE FROM blocks_fts WHERE block_id = old.block_id;
    INSERT INTO blocks_fts(block_id, heading_path, content)
    VALUES (new.block_id, new.heading_path, new.content);
END;

CREATE TABLE IF NOT EXISTS entities (
    entity_id TEXT PRIMARY KEY,
    canonical_name TEXT UNIQUE NOT NULL,
    entity_type TEXT NOT NULL,
    aliases_json TEXT NOT NULL DEFAULT '[]',
    version_tokens_json TEXT NOT NULL DEFAULT '[]',
    summary TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS edges (
    edge_id TEXT PRIMARY KEY,
    src_entity_id TEXT NOT NULL REFERENCES entities(entity_id) ON DELETE CASCADE,
    dst_entity_id TEXT NOT NULL REFERENCES entities(entity_id) ON DELETE CASCADE,
    relation_type TEXT NOT NULL,
    source_block_id TEXT NOT NULL REFERENCES blocks(block_id) ON DELETE CASCADE,
    weight REAL NOT NULL DEFAULT 1.0,
    authority_weight REAL NOT NULL DEFAULT 1.0,
    valid_from TEXT,
    valid_to TEXT,
    ingested_at TEXT NOT NULL,
    superseded_by_edge_id TEXT REFERENCES edges(edge_id) ON DELETE SET NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src_entity_id);
CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst_entity_id);
CREATE INDEX IF NOT EXISTS idx_edges_block ON edges(source_block_id);
CREATE INDEX IF NOT EXISTS idx_edges_valid ON edges(valid_to);

CREATE TABLE IF NOT EXISTS semantic_cache (
    cache_id TEXT PRIMARY KEY,
    query_text TEXT NOT NULL,
    response_json TEXT NOT NULL,
    cited_block_hashes_json TEXT NOT NULL,
    cited_entity_ids_json TEXT NOT NULL DEFAULT '[]',
    corpus_epoch INTEGER NOT NULL,
    graph_epoch INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS staged_diffs (
    diff_id TEXT PRIMARY KEY,
    file_path TEXT NOT NULL,
    base_file_hash TEXT NOT NULL,
    unified_diff TEXT NOT NULL,
    agent_type TEXT NOT NULL,
    conflict_class TEXT,
    confidence REAL NOT NULL,
    rationale TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING',
    created_at TEXT NOT NULL,
    resolved_at TEXT
);

CREATE TABLE IF NOT EXISTS telemetry_runs (
    run_id TEXT PRIMARY KEY,
    trace_id TEXT,
    operation TEXT NOT NULL,
    route_target TEXT NOT NULL,
    model_name TEXT,
    uncertainty_score REAL,
    privacy_mode TEXT,
    cache_hit INTEGER NOT NULL DEFAULT 0,
    ttft_ms REAL,
    total_latency_ms REAL NOT NULL,
    tokens_in INTEGER DEFAULT 0,
    tokens_out INTEGER DEFAULT 0,
    est_cost_usd REAL DEFAULT 0.0,
    created_at TEXT NOT NULL
);

-- Durable float32 BLOB vector tables (always populated for NumPy fallback & rehydration)
CREATE TABLE IF NOT EXISTS block_vectors_blob (
    block_id TEXT PRIMARY KEY REFERENCES blocks(block_id) ON DELETE CASCADE,
    embedding BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS semantic_cache_vectors_blob (
    cache_id TEXT PRIMARY KEY REFERENCES semantic_cache(cache_id) ON DELETE CASCADE,
    query_embedding BLOB NOT NULL
);
