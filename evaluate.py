"""Compare retrieval modes on a labelled QA set.

Metrics: Hit@k and MRR (retrieval quality). Optionally RAGAS (see README) for
faithfulness / answer relevancy once you have generated answers.

Usage:
  python evaluate.py --docs data/docs --qa data/eval_qa.json --k 5
eval_qa.json format:
  [{"question": "...", "answer_contains": "unique phrase from the right passage"}, ...]
"""
import argparse
import json
from pathlib import Path

from app.ingest import STRATEGIES
from app.pipeline import RAGPipeline


def _norm(s: str) -> str:
    """Lowercase and collapse all whitespace (PDF line breaks must not break phrase matching)."""
    return " ".join(s.lower().split())


def evaluate(pipeline: RAGPipeline, qa: list[dict], mode: str, k: int) -> dict:
    hits, rr = 0, 0.0
    for item in qa:
        results = pipeline.retriever.search(item["question"], top_k=k, mode=mode)
        needle = _norm(item["answer_contains"])
        rank = next((i for i, (c, _) in enumerate(results, 1) if needle in _norm(c.text)), None)
        if rank:
            hits += 1
            rr += 1.0 / rank
    n = len(qa)
    return {"hit@k": round(hits / n, 3), "mrr": round(rr / n, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default="data/docs")
    ap.add_argument("--qa", default="data/eval_qa.json")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--chunk-size", type=int, default=800)
    args = ap.parse_args()

    qa = json.loads(Path(args.qa).read_text(encoding="utf-8"))
    rows = []
    for strategy in STRATEGIES:
        pipe = RAGPipeline(chunk_strategy=strategy, chunk_size=args.chunk_size)
        for f in sorted(Path(args.docs).glob("*")):
            if f.suffix.lower() in {".pdf", ".txt", ".md"}:
                pipe.ingest(f)
        for mode in ["bm25", "dense", "hybrid", "hybrid_rerank"]:
            rows.append({"chunking": strategy, "mode": mode, **evaluate(pipe, qa, mode, args.k)})

    print(f"{'chunking':<10} {'mode':<15} {'hit@k':<8} {'mrr':<8}")
    for r in rows:
        print(f"{r['chunking']:<10} {r['mode']:<15} {r['hit@k']:<8} {r['mrr']:<8}")
    Path("results.json").write_text(json.dumps(rows, indent=2))
    print("\nSaved results.json")


if __name__ == "__main__":
    main()
