
"""Held-out test evaluation using fixed development-set parameters."""

import json
from pathlib import Path

from P2.data import (
    INVENTORY,
    PAIRS,
    load_inventory,
    load_queries,
    fingerprint,
    write_json,
)

from P3.pipeline import LostAndFoundPipeline

from P1.final_ranking import score_candidates

from P1.evaluation_metrics import (
    collect_responses,
    evaluate_configuration,
)

from P1.tune_parameters import (
    collect_negative_responses,
    accepted_candidates,
)


RESULTS_DIR = Path(__file__).parent / "results"

# Parameters fixed using development data
SEMANTIC_WEIGHT = 0.75
ABSTENTION_THRESHOLD = 0.60
MAX_CANDIDATES = 100
DATE_WINDOW_DAYS = 14


def main():

    split = "test"

    inventory = load_inventory(INVENTORY)

    queries = load_queries(
        PAIRS,
        inventory,
        split,
    )

    print(f"Evaluation split: {split}")
    print(f"Number of queries: {len(queries)}")

    if not queries:
        raise ValueError("No test queries found")

    # Initialize the complete pipeline
    pipeline = LostAndFoundPipeline(
        inventory,
        split=split,
        max_candidates=MAX_CANDIDATES,
        date_window_days=DATE_WINDOW_DAYS,
        allow_missing_classifier=False,
    )

    # Collect positive query responses
    print("Collecting positive responses...")

    positives = collect_responses(
        pipeline,
        queries,
    )

    # Collect proxy negative responses
    print("Collecting proxy negative responses...")

    negatives = collect_negative_responses(
        pipeline,
        queries,
    )

    # Fixed configurations: no test-set optimization
    configurations = {
        "semantic_only": (1.00, 0.00),
        "initial_weighted_ranking": (0.80, 0.00),
        "semantic_abstention": (1.00, 0.60),
        "initial_weighted_abstention": (0.80, 0.60),
        "optimized_weighted_ranking": (
            SEMANTIC_WEIGHT,
            0.00,
        ),
        "optimized_p1": (
            SEMANTIC_WEIGHT,
            ABSTENTION_THRESHOLD,
        ),
    }

    reports = {}

    for name, (alpha, threshold) in configurations.items():

        print(f"Evaluating {name}...")

        report = evaluate_configuration(
            positives,
            semantic_weight=alpha,
            abstention_threshold=threshold,
        )

        # Evaluate rejection of proxy negative queries
        negative_returns = 0
        negative_results = []

        for entry in negatives:

            ranked = score_candidates(
                entry["response"],
                semantic_weight=alpha,
                date_window_days=DATE_WINDOW_DAYS,
            )

            returned = accepted_candidates(
                ranked,
                threshold,
            )

            if returned:
                negative_returns += 1

            negative_results.append({
                "query_id": entry["query"]["query_id"],
                "query_text": entry["query"]["query_text"],
                "removed_item_id": (
                    entry["query"]["relevant_item_id"]
                ),
                "abstained": not bool(returned),
                "best_score": (
                    ranked[0]["final_score"]
                    if ranked else None
                ),
                "top3": returned,
            })

        proxy_fpr = negative_returns / len(negatives)

        report["metrics"].update({
            "proxy_false_positive_rate": proxy_fpr,
            "proxy_negative_rejection_rate": 1.0 - proxy_fpr,
        })

        report["proxy_negative_results"] = negative_results

        reports[name] = report

    summary = {
        "split": split,
        "positive_queries": len(positives),
        "proxy_negative_queries": len(negatives),
        "max_candidates": MAX_CANDIDATES,
        "date_window_days": DATE_WINDOW_DAYS,
        "classifier_used": all(
            entry["response"]["classifier_used"]
            for entry in positives
        ),
        "inventory_sha256": fingerprint(INVENTORY),
        "pairs_sha256": fingerprint(PAIRS),
        "optimized_parameters": {
            "semantic_weight": SEMANTIC_WEIGHT,
            "abstention_threshold": ABSTENTION_THRESHOLD,
        },
        "configurations": reports,
    }

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = RESULTS_DIR / "test_evaluation.json"

    write_json(output, summary)

    table = {
        name: report["metrics"]
        for name, report in reports.items()
    }

    print(json.dumps(table, indent=2))
    print(f"\nSaved results to {output}")


if __name__ == "__main__":
    main()

