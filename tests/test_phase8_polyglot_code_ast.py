from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from daemon.config import DaemonConfig, EngineConfig, IngestionConfig, RetrievalConfig
from daemon.ingestion.delta import DeltaIngestionEngine
from daemon.ingestion.sandbox import PathSandbox
from daemon.retrieval.canonicalizer import VersionSafeCanonicalizer
from daemon.retrieval.embedder import DeterministicHashEmbedder
from daemon.retrieval.graph import KnowledgeGraph
from daemon.storage.db import DatabaseManager


class CountingEmbedder:
    def __init__(self, embedding_dim: int = 24) -> None:
        self._inner = DeterministicHashEmbedder(embedding_dim=embedding_dim)
        self.model_name = self._inner.model_name
        self.embedding_dim = embedding_dim
        self.batch_sizes: list[int] = []

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        self.batch_sizes.append(len(texts))
        return self._inner.embed_texts(texts)

    def embed_query(self, query: str) -> np.ndarray:
        return self._inner.embed_query(query)


async def test_python_ast_delta_edit_1_of_10_functions_reembeds_strictly_1_symbol(
    tmp_path: Path,
) -> None:
    watched = tmp_path / "repo"
    watched.mkdir()
    cfg = EngineConfig(
        daemon=DaemonConfig(db_path=tmp_path / "data" / "index.db", offline_only=True),
        ingestion=IngestionConfig(watched_dirs=[watched]),
        retrieval=RetrievalConfig(embedding_dim=24),
    )
    db = DatabaseManager(cfg.daemon.resolved_db_path, embedding_dim=24)
    await db.initialize()
    try:
        embedder = CountingEmbedder(embedding_dim=24)
        sandbox = PathSandbox([watched])
        engine = DeltaIngestionEngine(db, sandbox, embedder, cfg)

        funcs = [
            f'def handler_{i}(payload: dict[str, str]) -> str:\n'
            f'    """Process stage {i}."""\n'
            f'    return payload.get("k_{i}", "default_{i}")\n'
            for i in range(1, 11)
        ]
        py_file = watched / "handlers.py"
        py_file.write_text("from __future__ import annotations\n\n" + "\n\n".join(funcs))

        r1 = await engine.ingest_file(py_file)
        assert r1.status == "indexed"
        assert r1.blocks_total == 10
        assert r1.blocks_embedded == 10
        assert embedder.batch_sizes == [10]

        sym_rows = await db.fetch_all(
            "SELECT symbol_name, symbol_kind, language FROM code_symbols ORDER BY line_start"
        )
        assert len(sym_rows) == 10
        assert sym_rows[0]["symbol_name"] == "handler_1"
        assert sym_rows[0]["symbol_kind"] == "function"
        assert sym_rows[0]["language"] == "python"

        # Modify ONLY handler_7; the other 9 functions must NOT be re-embedded!
        funcs[6] = (
            'def handler_7(payload: dict[str, str]) -> str:\n'
            '    """Process stage 7 with strict quorum check."""\n'
            '    return payload["quorum_7"]\n'
        )
        py_file.write_text("from __future__ import annotations\n\n" + "\n\n".join(funcs))

        r2 = await engine.ingest_file(py_file)
        assert r2.status == "indexed"
        assert r2.blocks_embedded == 1
        assert r2.blocks_unchanged == 9
        assert r2.blocks_deleted == 1
        assert embedder.batch_sizes == [10, 1]
    finally:
        await db.close()


async def test_unified_code_and_doc_blast_radius_across_markdown_python_and_typescript(
    tmp_path: Path,
) -> None:
    watched = tmp_path / "workspace"
    watched.mkdir()
    cfg = EngineConfig(
        daemon=DaemonConfig(db_path=tmp_path / "data" / "index.db", offline_only=True),
        ingestion=IngestionConfig(watched_dirs=[watched]),
        retrieval=RetrievalConfig(embedding_dim=24),
    )
    db = DatabaseManager(cfg.daemon.resolved_db_path, embedding_dim=24)
    await db.initialize()
    try:
        embedder = DeterministicHashEmbedder(embedding_dim=24)
        sandbox = PathSandbox([watched])
        graph = KnowledgeGraph()
        engine = DeltaIngestionEngine(db, sandbox, embedder, cfg, graph=graph)
        canonicalizer = VersionSafeCanonicalizer(db, embedder)

        # 1. Seed canonical architecture decision entity "Token Schema" + downstream Markdown spec
        token_ent = await canonicalizer.resolve_or_create("Token Schema", "Decision")
        billing_ent = await canonicalizer.resolve_or_create("Billing Spec", "Document")

        spec_md = watched / "billing_spec.md"
        spec_md.write_text("# Billing Spec\n\nBilling Spec depends on Token Schema claims.\n")
        await engine.ingest_file(spec_md)
        md_blk = await db.fetch_one(
            "SELECT b.block_id FROM blocks b JOIN documents d ON b.doc_id = d.doc_id "
            "WHERE d.path = ?",
            (str(spec_md.resolve()),),
        )
        assert md_blk is not None
        now = "2026-02-10T00:00:00Z"
        await db.execute_write(
            "INSERT INTO edges (edge_id, src_entity_id, dst_entity_id, relation_type, "
            "source_block_id, ingested_at, created_at) VALUES (?, ?, ?, 'DEPENDS_ON', ?, ?, ?)",
            ("ed_md_dep", billing_ent.entity_id, token_ent.entity_id, md_blk["block_id"], now, now),
        )

        # 2. Ingest Python implementation referencing [[Token Schema]]
        auth_py = watched / "auth_verifier.py"
        auth_py.write_text(
            "def verify_jwt_claims(raw_token: str) -> bool:\n"
            '    """Implements: Token Schema\n'
            "    Validates Ed25519 claims defined in [[Token Schema]].\n"
            '    """\n'
            "    return len(raw_token) > 16\n"
        )
        await engine.ingest_file(auth_py)

        # 3. Ingest TypeScript caller calling verify_jwt_claims & referencing Token Schema
        client_ts = watched / "checkout_guard.ts"
        client_ts.write_text(
            "/**\n"
            " * Depends-On: Token Schema\n"
            " */\n"
            "export async function enforceCheckoutAuth(header: string): Promise<boolean> {\n"
            "  return verify_jwt_claims(header);\n"
            "}\n"
        )
        await engine.ingest_file(client_ts)

        await graph.load_from_db(db)
        impact = graph.analyze_impact("Token Schema", max_hops=3)

        assert impact.llm_calls == 0
        assert impact.elapsed_ms < 20.0
        impacted_basenames = {Path(p).name for p in impact.impacted_files}
        assert {"billing_spec.md", "auth_verifier.py", "checkout_guard.ts"}.issubset(
            impacted_basenames
        )

        code_nodes = [n for n in impact.impacted_nodes if n.symbol_kind is not None]
        assert len(code_nodes) >= 2
        assert all(n.line_start is not None and n.line_start >= 1 for n in code_nodes)
    finally:
        await db.close()
