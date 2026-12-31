-- Phase 7 / Kestrel v2.0 extensions for Kestrel (kestrel-ke) SQLite WAL storage.
-- All DDL is idempotent so the migration can be re-applied safely.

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
    symbol_kind TEXT NOT NULL,
    language TEXT NOT NULL,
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
    nonconformity_score REAL NOT NULL,
    route_target TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS block_vectors_int8 (
    block_id TEXT PRIMARY KEY REFERENCES blocks(block_id) ON DELETE CASCADE,
    qvec BLOB NOT NULL,
    scale REAL NOT NULL
);
