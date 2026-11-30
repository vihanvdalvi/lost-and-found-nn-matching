"""Evaluate a saved checkpoint on description rows, without training."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .classifier import ItemClassifier
from .data import ARTIFACTS, INVENTORY, classifier_rows, fingerprint, load_inventory, write_json
from .metrics import classification_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    parser.add_argument("--checkpoint", type=Path, default=ARTIFACTS / "classifier")
    parser.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    import torch
    if args.threads < 1:
        parser.error("threads must be positive")
    torch.set_num_threads(args.threads)
    inventory = load_inventory(args.inventory)
    rows = classifier_rows(inventory, args.split)
    classifier = ItemClassifier(args.checkpoint, args.device)
    probabilities = classifier.predict_batch([row["description"] for row in rows], args.batch_size)
    predictions = [max(p, key=p.get) for p in probabilities]
    majority_label = Counter(int(row["category_id"]) for row in classifier_rows(inventory, "train")).most_common(1)[0][0]
    result = {"split": args.split, "inventory_sha256": fingerprint(args.inventory),
              "checkpoint": str(args.checkpoint.resolve()),
              "checkpoint_metadata": classifier.metadata,
              "metrics": classification_metrics([int(row["category_id"]) for row in rows],
                                                predictions, classifier.names),
              "training_majority_baseline": {
                  "category_id": majority_label,
                  "metrics": classification_metrics([int(row["category_id"]) for row in rows],
                                                    [majority_label] * len(rows), classifier.names)},
              "predictions": [{"item_id": row["item_id"], "category_id": int(row["category_id"]),
                               "predicted_category_id": prediction, "probabilities": probability}
                              for row, prediction, probability in zip(rows, predictions, probabilities)]}
    output = args.output or ARTIFACTS / f"classifier_{args.split}.json"
    write_json(output, result)
    print(json.dumps(result["metrics"], indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
