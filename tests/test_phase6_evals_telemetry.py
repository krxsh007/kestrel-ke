from __future__ import annotations

import json
from pathlib import Path

from daemon.config import ObservabilityConfig
from daemon.telemetry.tracing import (
    PIPELINE_STAGES,
    InMemorySpanRecorder,
    KestrelTracer,
    configure_tracer,
)
from evals.runner import arun_benchmark


def test_otel_tracing_waterfall_spans_and_loopback_enforcement() -> None:
    recorder = InMemorySpanRecorder()
    tracer = configure_tracer(
        ObservabilityConfig(otel_enabled=True, otlp_endpoint="http://127.0.0.1:6006/v1/traces"),
        recorder=recorder,
    )

    for stage in PIPELINE_STAGES:
        with tracer.span(stage, kind="RETRIEVER", attributes={"kestrel.stage": stage}) as attrs:
            attrs["kestrel.route_target"] = "local"
            attrs["kestrel.cache_hit"] = False

    assert recorder.stage_names() == list(PIPELINE_STAGES)
    assert all(s.duration_ms >= 0.0 and s.status == "ok" for s in recorder.spans)
    assert all(s.attributes.get("kestrel.route_target") == "local" for s in recorder.spans)

    # Non-loopback OTLP endpoints must never be configured for external export
    remote_tracer = KestrelTracer(
        enabled=True,
        otlp_endpoint="https://external-collector.example.com/v1/traces",
        recorder=InMemorySpanRecorder(),
    )
    assert getattr(remote_tracer, "otlp_active", False) is False


def test_eval_dataset_stratification_and_file_integrity() -> None:
    base = Path("evals/datasets")
    vault = base / "vault"
    qa_path = base / "qa_100.json"

    md_files = list(vault.rglob("*.md"))
    pdf_files = list(vault.rglob("*.pdf"))
    assert len(md_files) >= 50
    assert len(pdf_files) >= 2

    qa_items = json.loads(qa_path.read_text(encoding="utf-8"))
    assert len(qa_items) == 100
    counts: dict[str, int] = {}
    for item in qa_items:
        cat = item["category"]
        counts[cat] = counts.get(cat, 0) + 1
        for rel in item["expected_files"]:
            assert (vault / rel).is_file(), f"Missing expected file {rel} in {item['id']}"

    assert counts == {
        "exact_lexical": 25,
        "semantic_single_hop": 25,
        "multihop_temporal": 30,
        "trap_conflict_privacy": 20,
    }


async def test_five_way_benchmark_and_ci_regression_gate() -> None:
    report = await arun_benchmark(compare_baseline=True)
    assert len(report.pipelines) == 5
    assert report.passed_gate is True, f"CI regression gate failed: {report.gate_failures}"

    by_name = {p.pipeline_name: p for p in report.pipelines}
    naive = next(p for name, p in by_name.items() if "naive" in name.lower())
    kestrel_v1 = next(p for name, p in by_name.items() if "kestrel v1.1" in name.lower())
    kestrel_v2 = next(p for name, p in by_name.items() if "kestrel v2.0" in name.lower())

    # Kestrel v1.1 baseline assertions
    assert kestrel_v1.privacy_leakage_rate == 0.0
    assert kestrel_v1.zero_wait_ner_leakage_rate is not None
    assert kestrel_v1.zero_wait_ner_leakage_rate > 0.0
    assert kestrel_v1.compound_comparison_recall is not None

    # Kestrel v2.0 assertions
    assert kestrel_v2.privacy_leakage_rate == 0.0
    assert naive.privacy_leakage_rate > 0.0
    assert kestrel_v2.zero_wait_ner_leakage_rate == 0.0
    assert (
        kestrel_v2.compound_comparison_recall is not None
        and kestrel_v2.compound_comparison_recall >= 0.85
    )
    assert kestrel_v2.compound_comparison_recall >= kestrel_v1.compound_comparison_recall
    assert kestrel_v2.overall_recall_at_5 >= kestrel_v1.overall_recall_at_5
    assert kestrel_v2.mrr >= 0.80
    assert kestrel_v2.faithfulness >= 0.90
    assert kestrel_v2.unanswerable_refusal_rate >= 0.95
    assert kestrel_v2.local_offload_pct >= 70.0
    assert kestrel_v2.temporal_conflict_f1 is not None and kestrel_v2.temporal_conflict_f1 >= 0.85
    assert kestrel_v2.blast_radius_recall is not None and kestrel_v2.blast_radius_recall >= 0.95
    assert kestrel_v2.blast_radius_p95_ms is not None and kestrel_v2.blast_radius_p95_ms < 20.0
    assert kestrel_v2.retrieval_p95_ms < 400.0
    assert kestrel_v2.multihop_temporal_recall_at_5 > naive.multihop_temporal_recall_at_5
