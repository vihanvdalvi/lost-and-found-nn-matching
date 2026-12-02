"""End-to-end PyTorch pipeline connecting P2 classifier, P4 filter, and P3 matcher."""

import argparse
import json
from pathlib import Path
import time

from P2.classifier import ItemClassifier
from P2.data import ARTIFACTS as P2_ARTIFACTS, INVENTORY, load_inventory
from P4.candidate_filter import select_candidates

from .matcher import DEFAULT_MODEL, SemanticMatcher


def load_optional_classifier(checkpoint=P2_ARTIFACTS / "classifier", device=None):
    """Load the trained P2 classifier if present on disk, otherwise return None."""
    checkpoint = Path(checkpoint)
    if (checkpoint / "p2_training.json").is_file():
        return ItemClassifier(checkpoint, device=device)
    return None


class LostAndFoundPipeline:
    """Orchestrates Stage 1 (P2) -> Stage 2 (P4) -> Stage 3 (P3) for Stage 4 (P1)."""

    def __init__(
        self,
        inventory,
        split="dev",
        classifier_checkpoint=P2_ARTIFACTS / "classifier",
        matcher_model=DEFAULT_MODEL,
        max_candidates=100,
        date_window_days=14,
        device=None,
        classifier=None,
        matcher=None,
        allow_missing_classifier=False,
    ):
        self.split = split
        self.pool = [row for row in inventory if row["split"] == split] if split is not None else list(inventory)
        if not self.pool:
            raise ValueError(f"No inventory rows found for split={split!r}")

        self.max_candidates = max_candidates
        self.date_window_days = date_window_days
        self.classifier = classifier if classifier is not None else load_optional_classifier(
            classifier_checkpoint, device=device
        )
        if self.classifier is None and not allow_missing_classifier:
            raise FileNotFoundError(
                f"Missing P2 classifier checkpoint at {classifier_checkpoint}. "
                "Obtain P2/artifacts/classifier or run python -m P2.train --class-weighted."
            )
        self.matcher = matcher or SemanticMatcher(self.pool, model_name=matcher_model, device=device)

    def run(
        self,
        query_text,
        query_date=None,
        query_location=None,
        top_k=3,
        use_filter=True,
        use_classifier=True,
        max_candidates=None,
        date_window_days=None,
    ):
        """Run one lost-item query through P2 -> P4 -> P3 and return P1 handoff payload."""
        if not isinstance(query_text, str) or not query_text.strip():
            raise ValueError("query_text must be nonempty text")

        cap = self.max_candidates if max_candidates is None else max_candidates
        window = self.date_window_days if date_window_days is None else date_window_days
        started = time.perf_counter()

        category_probs, predicted_category = {}, None
        if use_filter and use_classifier and self.classifier is not None:
            category_probs = self.classifier.predict_proba(query_text)
            best_id = max(category_probs, key=category_probs.get)
            predicted_category = {
                "category_id": best_id,
                "category": self.classifier.names[best_id],
                "probability": category_probs[best_id],
            }

        candidate_ids = (
            select_candidates(
                self.pool,
                category_probs,
                query_date=query_date,
                query_location=query_location,
                max_candidates=cap,
                date_window_days=window,
            )
            if use_filter
            else None
        )
        hits = self.matcher.search(query_text, top_k=top_k, candidate_ids=candidate_ids)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)

        candidates = []
        for rank, hit in enumerate(hits, 1):
            row = self.matcher.rows_by_id[hit["item_id"]]
            candidates.append({
                "rank": rank,
                "item_id": hit["item_id"],
                "semantic_score": hit["score"],
                "category_id": int(row["category_id"]),
                "category": row["category"],
                "receiving_date": row.get("receiving_date", ""),
                "receiving_time": row.get("receiving_time", ""),
                "station_name": row.get("station_name", ""),
                "item_name": row.get("item_name", ""),
                "description": row.get("description", ""),
                "model_text": row["model_text"],
                "text_source": row.get("text_source", ""),
            })

        return {
            "query_text": query_text,
            "query_date": query_date,
            "query_location": query_location,
            "split": self.split,
            "filter_enabled": use_filter,
            "classifier_used": bool(category_probs),
            "predicted_category": predicted_category,
            "category_probabilities": category_probs,
            "corpus_size": len(self.pool),
            "candidates_evaluated": len(candidate_ids) if candidate_ids is not None else len(self.pool),
            "latency_ms": latency_ms,
            "candidates": candidates,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    parser.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    parser.add_argument("--query", required=True, help="Lost-item description")
    parser.add_argument("--date", help="Approximate lost date (YYYY-MM-DD)")
    parser.add_argument("--location", help="Approximate station/campus location")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-candidates", type=int, default=100)
    parser.add_argument("--date-window-days", type=int, default=14)
    parser.add_argument("--checkpoint", type=Path, default=P2_ARTIFACTS / "classifier")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--no-filter", action="store_true", help="Skip P4 filter and score full split")
    parser.add_argument("--no-classifier", action="store_true", help="Skip P2 classifier in P4 filter")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()

    pipeline = LostAndFoundPipeline(
        load_inventory(args.inventory),
        split=args.split,
        classifier_checkpoint=args.checkpoint,
        matcher_model=args.model,
        max_candidates=args.max_candidates,
        date_window_days=args.date_window_days,
        device=args.device,
        allow_missing_classifier=args.no_filter or args.no_classifier,
    )
    print(json.dumps(pipeline.run(
        args.query,
        query_date=args.date,
        query_location=args.location,
        top_k=args.top_k,
        use_filter=not args.no_filter,
        use_classifier=not args.no_classifier,
    ), indent=2))


if __name__ == "__main__":
    main()
