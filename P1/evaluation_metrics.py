
"""Evaluate P1 final ranking on the development dataset."""

import json
import time
from pathlib import Path
from statistics import mean

from P2.data import (
    INVENTORY,
    PAIRS,
    load_inventory,
    load_queries,
    fingerprint,
    write_json,
)

from P2.metrics import retrieval_metrics
from P3.pipeline import LostAndFoundPipeline
from P1.final_ranking import score_candidates, final_rank


RESULTS_DIR = Path(__file__).parent / "results"

MAX_CANDIDATES = 100
DATE_WINDOW_DAYS = 14


def relevant_rank(candidates, relevant_item_id):
    """Return the rank of the designated correct item."""

    return next(
        (
            rank
            for rank, candidate in enumerate(candidates, 1)
            if candidate["item_id"] == relevant_item_id
        ),
        None,
    )


def collect_responses(pipeline, queries):
    """Run P2, P4, and P3 once for each query."""

    responses = []

    for query in queries:

        started = time.perf_counter()

        response = pipeline.run(
            query_text=query["query_text"],
            query_date=query["query_date"],
            query_location=query["query_location"],
            top_k=None,
        )

        elapsed_ms = (
            time.perf_counter() - started
        ) * 1000.0

        responses.append({
            "query": query,
            "response": response,
            "upstream_latency_ms": elapsed_ms,
        })

    return responses


def evaluate_configuration(
    responses,
    semantic_weight,
    abstention_threshold,
):
    """Evaluate one P1 ranking configuration."""

    full_ranks = []
    returned_ranks = []
    shortlist_hits = []
    abstentions = []
    incorrect_returns = []
    p1_latencies = []
    total_latencies = []
    per_query = []

    for entry in responses:

        query = entry["query"]
        response = entry["response"]
        relevant_id = query["relevant_item_id"]

        # Full ranking before abstention
        ranked = score_candidates(
            response,
            semantic_weight=semantic_weight,
            date_window_days=DATE_WINDOW_DAYS,
        )

        full_rank = relevant_rank(
            ranked, relevant_id
        )

        # Execute P1 and measure its processing time
        started = time.perf_counter()

        result = final_rank(
            response,
            semantic_weight=semantic_weight,
            abstention_threshold=abstention_threshold,
            high_confidence_threshold=0.80,
            top_k=3,
            date_window_days=DATE_WINDOW_DAYS,
        )

        p1_latency_ms = (
            time.perf_counter() - started
        ) * 1000.0

        total_latency_ms = (
            entry["upstream_latency_ms"]
            + p1_latency_ms
        )

        returned = result["candidates"]

        returned_rank = relevant_rank(
            returned, relevant_id
        )

        # Did the designated match survive P4?
        in_shortlist = any(
            candidate["item_id"] == relevant_id
            for candidate in response["candidates"]
        )

        abstained = result["abstained"]

        incorrect_return = (
            not abstained and returned_rank is None
        )

        # Store results for aggregate metrics
        full_ranks.append(full_rank)
        returned_ranks.append(returned_rank)
        shortlist_hits.append(in_shortlist)
        abstentions.append(abstained)
        incorrect_returns.append(incorrect_return)
        p1_latencies.append(p1_latency_ms)
        total_latencies.append(total_latency_ms)

        # Store individual query results
        per_query.append({
            "query_id": query["query_id"],
            "query_text": query["query_text"],
            "relevant_item_id": relevant_id,
            "in_shortlist": in_shortlist,
            "full_rank": full_rank,
            "returned_rank": returned_rank,
            "abstained": abstained,
            "incorrect_return": incorrect_return,
            "best_score": result["best_score"],
            "p1_latency_ms": p1_latency_ms,
            "total_latency_ms": total_latency_ms,
            "top3": returned,
        })

    if not per_query:
        raise ValueError("No evaluation queries found")

    metrics = {
        "full_ranking": retrieval_metrics(full_ranks),
        "returned_ranking": retrieval_metrics(returned_ranks),
        "filter_recall": mean(shortlist_hits),
        "abstention_rate": mean(abstentions),
        "coverage": 1.0 - mean(abstentions),
        "incorrect_return_rate": mean(incorrect_returns),
        "avg_p1_latency_ms": mean(p1_latencies),
        "avg_total_latency_ms": mean(total_latencies),
    }

    return {
        "semantic_weight": semantic_weight,
        "abstention_threshold": abstention_threshold,
        "metrics": metrics,
        "results": per_query,
    }


def main():

    split = "dev"

    # Load inventory and ground-truth queries
    inventory = load_inventory(INVENTORY)

    queries = load_queries(
        PAIRS,
        inventory,
        split,
    )

    print(f"Evaluation split: {split}")
    print(f"Number of queries: {len(queries)}")

    # Initialize the existing pipeline
    pipeline = LostAndFoundPipeline(
        inventory,
        split=split,
        max_candidates=MAX_CANDIDATES,
        date_window_days=DATE_WINDOW_DAYS,
        allow_missing_classifier=False,
    )

    # Cache neural network outputs
    responses = collect_responses(
        pipeline, queries
    )

    configurations = {
        "semantic_only": (1.00, 0.00),
        "weighted_ranking": (0.80, 0.00),
        "semantic_abstention": (1.00, 0.60),
        "weighted_abstention": (0.80, 0.60),
    }

    reports = {}

    for name, (alpha, threshold) in configurations.items():

        print(f"Evaluating {name}...")

        reports[name] = evaluate_configuration(
            responses,
            semantic_weight=alpha,
            abstention_threshold=threshold,
        )

    summary = {
        "split": split,
        "num_queries": len(queries),
        "max_candidates": MAX_CANDIDATES,
        "date_window_days": DATE_WINDOW_DAYS,
        "classifier_used": all(
            entry["response"]["classifier_used"]
            for entry in responses
        ),
        "inventory_sha256": fingerprint(INVENTORY),
        "pairs_sha256": fingerprint(PAIRS),
        "configurations": reports,
    }

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = RESULTS_DIR / "dev_evaluation.json"

    write_json(output, summary)

    # Print aggregate metrics
    table = {
        name: report["metrics"]
        for name, report in reports.items()
    }

    print(json.dumps(table, indent=2))
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()

