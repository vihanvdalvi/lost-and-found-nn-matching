
"""Optimize P1 ranking weights and abstention threshold."""

import json
from copy import copy
from pathlib import Path

from P2.data import (
    INVENTORY,
    PAIRS,
    load_inventory,
    load_queries,
    write_json,
)

from P3.pipeline import LostAndFoundPipeline
from P1.final_ranking import score_candidates
from P1.evaluation_metrics import (
    collect_responses,
    relevant_rank,
)


RESULTS_DIR = Path(__file__).parent / "results"

MAX_CANDIDATES = 100
DATE_WINDOW_DAYS = 14

# Provisional maximum acceptable proxy false-positive rate
MAX_PROXY_FPR = 0.25


def collect_negative_responses(pipeline, queries):
    """Remove each designated match before candidate filtering."""

    responses = []

    for query in queries:

        relevant_id = query["relevant_item_id"]

        # Reuse the trained models without modifying
        # the original pipeline's inventory.
        negative_pipeline = copy(pipeline)

        negative_pipeline.pool = [
            row for row in pipeline.pool
            if row["item_id"] != relevant_id
        ]

        response = negative_pipeline.run(
            query_text=query["query_text"],
            query_date=query["query_date"],
            query_location=query["query_location"],
            top_k=None,
        )

        # Verify that the designated match is absent.
        assert all(
            candidate["item_id"] != relevant_id
            for candidate in response["candidates"]
        )

        responses.append({
            "query": query,
            "response": response,
        })

    return responses


def accepted_candidates(ranked, threshold):
    """Apply abstention threshold and return up to 3 items."""

    return [
        candidate for candidate in ranked
        if candidate["final_score"] >= threshold
    ][:3]


def evaluate_parameters(
    positive_rankings,
    negative_rankings,
    semantic_weight,
    threshold,
):
    """Evaluate a single parameter configuration."""

    correct = 0
    reciprocal_rank = 0.0
    incorrect_returns = 0
    positive_abstentions = 0
    negative_returns = 0

    for query, ranked in positive_rankings:

        returned = accepted_candidates(
            ranked, threshold
        )

        rank = relevant_rank(
            returned,
            query["relevant_item_id"],
        )

        if rank is not None:
            correct += 1
            reciprocal_rank += 1.0 / rank

        elif returned:
            incorrect_returns += 1

        else:
            positive_abstentions += 1

    for query, ranked in negative_rankings:

        returned = accepted_candidates(
            ranked, threshold
        )

        if returned:
            negative_returns += 1

    n_positive = len(positive_rankings)
    n_negative = len(negative_rankings)

    return {
        "semantic_weight": semantic_weight,
        "abstention_threshold": threshold,
        "recall@3": correct / n_positive,
        "mrr@3": reciprocal_rank / n_positive,
        "incorrect_return_rate": (
            incorrect_returns / n_positive
        ),
        "positive_abstention_rate": (
            positive_abstentions / n_positive
        ),
        "proxy_false_positive_rate": (
            negative_returns / n_negative
        ),
        "proxy_negative_rejection_rate": (
            1.0 - negative_returns / n_negative
        ),
    }


def main():

    inventory = load_inventory(INVENTORY)

    queries = load_queries(
        PAIRS,
        inventory,
        "dev",
    )

    pipeline = LostAndFoundPipeline(
        inventory,
        split="dev",
        max_candidates=MAX_CANDIDATES,
        date_window_days=DATE_WINDOW_DAYS,
        allow_missing_classifier=False,
    )

    print("Collecting positive responses...")

    positives = collect_responses(
        pipeline, queries
    )

    print("Collecting proxy negative responses...")

    negatives = collect_negative_responses(
        pipeline, queries
    )

    if not positives or not negatives:
        raise ValueError("Evaluation queries are missing")

    weights = [i / 20 for i in range(21)]
    thresholds = [i / 20 for i in range(21)]

    results = []

    for alpha in weights:

        print(f"Evaluating semantic weight {alpha:.2f}")

        # Calculate rankings once per semantic weight.
        positive_rankings = [
            (
                entry["query"],
                score_candidates(
                    entry["response"],
                    semantic_weight=alpha,
                    date_window_days=DATE_WINDOW_DAYS,
                ),
            )
            for entry in positives
        ]

        negative_rankings = [
            (
                entry["query"],
                score_candidates(
                    entry["response"],
                    semantic_weight=alpha,
                    date_window_days=DATE_WINDOW_DAYS,
                ),
            )
            for entry in negatives
        ]

        # Reuse the rankings for every threshold.
        for threshold in thresholds:

            metrics = evaluate_parameters(
                positive_rankings,
                negative_rankings,
                alpha,
                threshold,
            )

            results.append(metrics)

    # Rank configurations by retrieval performance,
    # then rejection performance and semantic weight.
    results.sort(
        key=lambda r: (
            -r["recall@3"],
            -r["mrr@3"],
            r["proxy_false_positive_rate"],
            r["incorrect_return_rate"],
            -r["semantic_weight"],
            r["abstention_threshold"],
        )
    )

    # Require the proxy false-positive rate to be
    # below the prescribed maximum.
    feasible = [
        result for result in results
        if result["proxy_false_positive_rate"]
        <= MAX_PROXY_FPR
    ]

    best = feasible[0] if feasible else None

    summary = {
        "split": "dev",
        "positive_queries": len(positives),
        "proxy_negative_queries": len(negatives),
        "num_configurations": len(results),
        "max_proxy_false_positive_rate": MAX_PROXY_FPR,
        "best_configuration": best,
        "top_feasible_configurations": feasible[:10],
        "all_configurations": results,
    }

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = RESULTS_DIR / "dev_parameter_search.json"

    write_json(output, summary)

    print("\nBest configuration:")
    print(json.dumps(best, indent=2))

    print("\nTop 5 feasible configurations:")
    print(json.dumps(feasible[:5], indent=2))

    print(f"\nSaved results to {output}")


if __name__ == "__main__":
    main()

