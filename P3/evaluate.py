"""Controlled retrieval experiments comparing BM25, unfiltered S-BERT, and filtered S-BERT."""

import argparse
import json
from pathlib import Path
import time

from P2.bm25 import BM25Retriever
from P2.data import ARTIFACTS as P2_ARTIFACTS, INVENTORY, PAIRS, fingerprint, load_inventory, load_queries, write_json
from P2.metrics import retrieval_metrics
from P4.candidate_filter import select_candidates

from .matcher import DEFAULT_MODEL, SemanticMatcher
from .pipeline import load_optional_classifier

RESULTS_DIR = Path(__file__).parent / "results"


def _run_eval(queries, step_fn):
    """Evaluate a query->(ranking, shortlist_size, in_shortlist) callable across all queries."""
    ranks, latencies_ms, shortlist_hits, per_query = [], [], [], []
    for query in queries:
        started = time.perf_counter()
        ranking, shortlist_size, in_shortlist = step_fn(query)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)

        rank = next((i for i, h in enumerate(ranking, 1) if h["item_id"] == query["relevant_item_id"]), None)
        ranks.append(rank)
        latencies_ms.append(elapsed_ms)
        if in_shortlist is not None:
            shortlist_hits.append(in_shortlist)

        entry = {
            "query_id": query["query_id"],
            "query_text": query["query_text"],
            "relevant_item_id": query["relevant_item_id"],
            "relevant_rank": rank,
            "latency_ms": elapsed_ms,
            "top3": ranking[:3],
        }
        if shortlist_size is not None:
            entry["shortlist_size"] = shortlist_size
            entry["in_shortlist"] = in_shortlist
        per_query.append(entry)

    metrics = retrieval_metrics(ranks)
    if shortlist_hits:
        metrics["filter_recall"] = sum(shortlist_hits) / len(shortlist_hits)
    metrics["avg_latency_ms"] = round(sum(latencies_ms) / len(latencies_ms), 3)
    return {"metrics": metrics, "results": per_query}


def _filtered_step(matcher, pool, classifier, max_candidates, date_window_days):
    def step(query):
        probs = classifier.predict_proba(query["query_text"]) if classifier is not None else {}
        candidate_ids = select_candidates(
            pool,
            probs,
            query_date=query.get("query_date"),
            query_location=query.get("query_location"),
            max_candidates=max_candidates,
            date_window_days=date_window_days,
        )
        ranking = matcher.search(query["query_text"], top_k=None, candidate_ids=candidate_ids)
        return ranking, len(candidate_ids), query["relevant_item_id"] in candidate_ids

    return step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    parser.add_argument("--pairs", type=Path, default=PAIRS)
    parser.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--checkpoint", type=Path, default=P2_ARTIFACTS / "classifier")
    parser.add_argument("--candidate-caps", type=int, nargs="+", default=[50, 100, 200, 500])
    parser.add_argument("--date-window-days", type=int, default=14)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    rows = load_inventory(args.inventory)
    pool = [row for row in rows if row["split"] == args.split]
    queries = load_queries(args.pairs, rows, args.split)

    bm25 = BM25Retriever(pool)
    bm25_report = _run_eval(queries, lambda q: (bm25.search(q["query_text"], top_k=None), None, None))

    started = time.perf_counter()
    matcher = SemanticMatcher(pool, model_name=args.model, device=args.device)
    sbert_index_ms = round((time.perf_counter() - started) * 1000.0, 2)
    sbert_report = _run_eval(queries, lambda q: (matcher.search(q["query_text"], top_k=None), None, None))

    classifier = load_optional_classifier(args.checkpoint, device=args.device)
    filtered = {
        f"max_candidates_{cap}": _run_eval(
            queries, _filtered_step(matcher, pool, classifier, cap, args.date_window_days)
        )
        for cap in args.candidate_caps
    }
    metadata_only = (
        {
            f"max_candidates_{cap}": _run_eval(
                queries, _filtered_step(matcher, pool, None, cap, args.date_window_days)
            )
            for cap in args.candidate_caps
        }
        if classifier is not None
        else {}
    )

    summary = {
        "split": args.split,
        "corpus_size": len(pool),
        "queries": len(queries),
        "text_field": "model_text",
        "sbert_model": args.model,
        "sbert_embedding_dim": matcher.embedding_dim,
        "sbert_index_ms": sbert_index_ms,
        "classifier_checkpoint_used": str(args.checkpoint) if classifier is not None else None,
        "date_window_days": args.date_window_days,
        "inventory_sha256": fingerprint(args.inventory),
        "pairs_sha256": fingerprint(args.pairs),
        "bm25": bm25_report,
        "sbert_unfiltered": sbert_report,
        "sbert_filtered": filtered,
        "sbert_metadata_only_filtered": metadata_only,
    }
    output = args.output or RESULTS_DIR / f"{args.split}_comparison.json"
    write_json(output, summary)

    table = {
        "bm25": bm25_report["metrics"],
        "sbert_unfiltered": sbert_report["metrics"],
        **{f"sbert_filtered_{k}": v["metrics"] for k, v in filtered.items()},
    }
    print(json.dumps(table, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
