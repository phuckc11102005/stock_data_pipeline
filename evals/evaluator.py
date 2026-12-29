"""Automated AI Agent & RAG Evaluation Runner (Tool Accuracy, Grounding, Citations, Latency)."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ai.agent.graph import HOSEAgent
from ai.embeddings import LocalHashEmbedder
from ai.rag.chunker import DocumentChunker
from ai.rag.vector_store import RetrievedChunk, _keyword_overlap_score


@dataclass(slots=True)
class EvalCase:
    """Single benchmark evaluation case."""

    id: str
    category: str
    question: str
    expected_tools: list[str]
    expected_keywords: list[str]
    require_citation: bool = False


@dataclass(slots=True)
class EvalCaseResult:
    """Per-case evaluation metrics."""

    id: str
    category: str
    tool_accuracy: float
    keyword_score: float
    citation_ok: bool
    latency_ms: float
    called_tools: list[str] = field(default_factory=list)
    citations_count: int = 0


@dataclass(slots=True)
class EvalSummary:
    """Aggregated evaluation metrics across the benchmark dataset."""

    total_cases: int
    tool_selection_accuracy: float
    keyword_grounding_score: float
    citation_compliance_rate: float
    latency_p50_ms: float
    latency_p95_ms: float
    by_category: dict[str, dict[str, float]]
    cases: list[EvalCaseResult]


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((p / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


def load_eval_dataset(path: Path) -> list[EvalCase]:
    """Load benchmark cases from JSON file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [EvalCase(**item) for item in raw]


class AgentEvaluator:
    """Evaluate HOSEAgent tool selection, grounding, citation compliance, and latency."""

    def __init__(self, agent: HOSEAgent) -> None:
        self.agent = agent

    def evaluate(self, cases: list[EvalCase]) -> EvalSummary:
        """Run all benchmark cases and aggregate metrics."""
        results: list[EvalCaseResult] = []
        for case in cases:
            resp = self.agent.ask(case.question)
            called = [t.name for t in resp.tool_calls]
            expected_set = set(case.expected_tools)
            called_set = set(called)
            tool_acc = (
                len(expected_set & called_set) / len(expected_set)
                if expected_set
                else 1.0
            )

            answer_lower = resp.answer.lower()
            if case.expected_keywords:
                hits = sum(
                    1 for kw in case.expected_keywords if kw.lower() in answer_lower
                )
                kw_score = hits / len(case.expected_keywords)
            else:
                kw_score = 1.0

            citation_ok = (not case.require_citation) or (len(resp.citations) > 0)
            results.append(
                EvalCaseResult(
                    id=case.id,
                    category=case.category,
                    tool_accuracy=round(tool_acc, 4),
                    keyword_score=round(kw_score, 4),
                    citation_ok=citation_ok,
                    latency_ms=round(resp.latency_ms, 2),
                    called_tools=called,
                    citations_count=len(resp.citations),
                )
            )

        n = max(len(results), 1)
        citation_cases = [
            r for r, c in zip(results, cases, strict=True) if c.require_citation
        ]
        cite_rate = (
            sum(1 for r in citation_cases if r.citation_ok) / len(citation_cases)
            if citation_cases
            else 1.0
        )
        latencies = [r.latency_ms for r in results]

        by_cat: dict[str, dict[str, float]] = {}
        for cat in sorted({r.category for r in results}):
            cat_rows = [r for r in results if r.category == cat]
            by_cat[cat] = {
                "count": float(len(cat_rows)),
                "tool_accuracy": round(
                    sum(r.tool_accuracy for r in cat_rows) / len(cat_rows), 4
                ),
                "keyword_score": round(
                    sum(r.keyword_score for r in cat_rows) / len(cat_rows), 4
                ),
            }

        return EvalSummary(
            total_cases=len(results),
            tool_selection_accuracy=round(sum(r.tool_accuracy for r in results) / n, 4),
            keyword_grounding_score=round(sum(r.keyword_score for r in results) / n, 4),
            citation_compliance_rate=round(cite_rate, 4),
            latency_p50_ms=_percentile(latencies, 50),
            latency_p95_ms=_percentile(latencies, 95),
            by_category=by_cat,
            cases=results,
        )

    @staticmethod
    def format_markdown_report(summary: EvalSummary) -> str:
        """Render evaluation metrics as a Markdown table suitable for README.md."""
        lines = [
            "# HOSE AI Agent & RAG Evaluation Report",
            "",
            "| Metric | Score |",
            "|---|---|",
            f"| Total Benchmark Cases | {summary.total_cases} |",
            f"| Tool Selection Accuracy | {summary.tool_selection_accuracy * 100:.1f}% |",
            f"| Keyword Grounding Score | {summary.keyword_grounding_score * 100:.1f}% |",
            f"| RAG Citation Compliance | {summary.citation_compliance_rate * 100:.1f}% |",
            f"| Latency p50 / p95 | {summary.latency_p50_ms:.1f} ms / {summary.latency_p95_ms:.1f} ms |",
            "",
            "## Breakdown by Category",
            "",
            "| Category | Cases | Tool Accuracy | Grounding Score |",
            "|---|---|---|---|",
        ]
        for cat, stats in summary.by_category.items():
            lines.append(
                f"| `{cat}` | {int(stats['count'])} | "
                f"{stats['tool_accuracy'] * 100:.1f}% | {stats['keyword_score'] * 100:.1f}% |"
            )
        return "\n".join(lines) + "\n"


class _InMemoryOfflineReader:
    """Deterministic HOSE Gold reader for offline evaluation runs without PostgreSQL."""

    _SAMPLE_TECH: dict[str, dict[str, Any]] = {
        "FPT": {
            "timestamp": "2026-12-25T08:00:00+07:00",
            "symbol": "FPT",
            "close": 148500.0,
            "pct_change": 1.85,
            "rsi14": 58.4,
            "macd_hist": 420.5,
            "sma20": 145200.0,
            "sma50": 141000.0,
            "volume_ratio": 1.35,
        },
        "VCB": {
            "timestamp": "2026-12-25T08:00:00+07:00",
            "symbol": "VCB",
            "close": 94200.0,
            "pct_change": 0.42,
            "rsi14": 49.1,
            "macd_hist": 110.2,
            "sma20": 93800.0,
            "sma50": 92500.0,
            "volume_ratio": 1.08,
        },
        "HPG": {
            "timestamp": "2026-12-25T08:00:00+07:00",
            "symbol": "HPG",
            "close": 27400.0,
            "pct_change": -0.72,
            "rsi14": 28.6,
            "macd_hist": -95.4,
            "sma20": 28100.0,
            "sma50": 28600.0,
            "volume_ratio": 1.62,
        },
    }

    def get_stock_technicals(self, symbol: str, days: int = 5) -> dict[str, Any]:
        sym = symbol.upper()
        row = self._SAMPLE_TECH.get(sym)
        return {
            "symbol": sym,
            "count": 1 if row else 0,
            "latest": row,
            "history": [row] if row else [],
        }

    def screen_hose_signals(self, **kwargs: Any) -> dict[str, Any]:
        matches = list(self._SAMPLE_TECH.values())
        max_rsi = kwargs.get("max_rsi")
        if max_rsi is not None:
            matches = [m for m in matches if m["rsi14"] <= float(max_rsi)]
        return {"mode": "indicator_screen", "count": len(matches), "matches": matches}

    def get_intraday_anomalies(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "count": 1,
            "anomalies": [
                {
                    "symbol": "FPT",
                    "alert_type": "WHALE_TRADE",
                    "severity": "HIGH",
                    "price": 148500.0,
                    "message": "Lệnh cá mập 2.4 tỷ VNĐ trên sàn HOSE",
                }
            ],
        }


class _InMemoryOfflineRetriever:
    """In-memory hybrid vector + keyword retriever over data/sample_docs for offline evals."""

    def __init__(self, docs_dir: Path) -> None:
        self.embedder = LocalHashEmbedder(dim=768)
        chunker = DocumentChunker()
        self.items: list[tuple[Any, list[float]]] = []
        for path in sorted(docs_dir.glob("*.md")):
            chunks = chunker.chunk_file(path)
            vecs = self.embedder.embed_texts([c.content for c in chunks])
            self.items.extend(zip(chunks, vecs, strict=True))

    def search_financial_documents(
        self,
        query: str,
        *,
        symbol: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        qvec = self.embedder.embed_query(query)
        scored: list[RetrievedChunk] = []
        for chunk, vec in self.items:
            if symbol and (chunk.symbol or "").upper() != symbol.upper():
                continue
            v_score = max(0.0, sum(a * b for a, b in zip(qvec, vec, strict=True)))
            k_score = _keyword_overlap_score(query, chunk.content)
            combined = 0.7 * v_score + 0.3 * k_score
            scored.append(
                RetrievedChunk(
                    doc_id=chunk.doc_id,
                    symbol=chunk.symbol,
                    title=chunk.title,
                    source=chunk.source,
                    period=chunk.period,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    metadata=chunk.metadata,
                    score=round(combined, 4),
                    vector_score=round(v_score, 4),
                    keyword_score=round(k_score, 4),
                )
            )
        scored.sort(key=lambda c: c.score, reverse=True)
        top = scored[:top_k]
        passages = [
            {
                "citation": c.format_citation(),
                "symbol": c.symbol,
                "title": c.title,
                "source": c.source,
                "score": c.score,
                "content": c.content,
            }
            for c in top
        ]
        return {
            "query": query,
            "count": len(passages),
            "citations": [p["citation"] for p in passages],
            "passages": passages,
        }


def build_offline_agent(docs_dir: Path = Path("data/sample_docs")) -> HOSEAgent:
    """Construct an offline HOSEAgent backed by sample HOSE docs and mock Gold rows."""
    return HOSEAgent(
        db_reader=_InMemoryOfflineReader(),  # type: ignore[arg-type]
        retriever=_InMemoryOfflineRetriever(docs_dir),  # type: ignore[arg-type]
        llm=None,
    )


def main() -> None:
    """CLI entrypoint for running the AI evaluation benchmark."""
    parser = argparse.ArgumentParser(
        description="Run HOSE AI Agent evaluation benchmark"
    )
    parser.add_argument("--dataset", type=Path, default=Path("evals/dataset.json"))
    parser.add_argument(
        "--offline", action="store_true", help="Run offline with sample docs"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("evals/results"))
    args = parser.parse_args()

    cases = load_eval_dataset(args.dataset)
    agent = build_offline_agent() if args.offline else HOSEAgent()
    evaluator = AgentEvaluator(agent)
    summary = evaluator.evaluate(cases)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "latest_eval.json").write_text(
        json.dumps(asdict(summary), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md_report = evaluator.format_markdown_report(summary)
    (args.output_dir / "latest_eval.md").write_text(md_report, encoding="utf-8")
    print(md_report)


if __name__ == "__main__":
    main()
