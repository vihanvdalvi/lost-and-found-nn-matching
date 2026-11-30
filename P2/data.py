"""Read and validate the P4 handoff without changing its split assignments."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "P4/data/inventory.csv"
PAIRS = ROOT / "P4/data/matching_pairs.csv"
CATEGORIES = ROOT / "P4/category_map.json"
ARTIFACTS = ROOT / "P2/artifacts"
SPLITS = ("train", "dev", "test")


def read_csv(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run python -m P4.prepare_data first.")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def labels():
    entries = json.loads(CATEGORIES.read_text(encoding="utf-8"))["categories"]
    result = {entry["id"]: entry["name"] for entry in entries}
    if sorted(result) != list(range(len(result))):
        raise ValueError("Category IDs must be contiguous starting at zero")
    return result


def load_inventory(path=INVENTORY):
    rows = read_csv(path)
    names = labels()
    seen, groups = set(), {}
    for row in rows:
        required = {"item_id", "group_id", "split", "description", "model_text",
                    "text_source", "category_id", "category"}
        if not required <= row.keys():
            raise ValueError(f"Inventory missing fields: {sorted(required - row.keys())}")
        if row["item_id"] in seen:
            raise ValueError(f"Duplicate item ID: {row['item_id']}")
        seen.add(row["item_id"])
        if row["split"] not in SPLITS or not row["model_text"].strip():
            raise ValueError("Invalid split or empty model_text")
        category_id = int(row["category_id"])
        if names.get(category_id) != row["category"]:
            raise ValueError(f"Category mapping mismatch for {row['item_id']}")
        if row["text_source"] not in ("description", "item_name_fallback"):
            raise ValueError("Unknown text_source")
        if row["text_source"] == "description" and not row["description"].strip():
            raise ValueError("Description source must have nonempty description")
        # Check both the declared groups and actual model text for leakage.
        for key in (("group", row["group_id"]), ("text", row["model_text"])):
            previous = groups.setdefault(key, row["split"])
            if previous != row["split"]:
                raise ValueError(f"Text group crosses splits: {row['item_id']}")
    if not rows:
        raise ValueError("Inventory is empty")
    return rows


def classifier_rows(rows, split):
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    selected = [r for r in rows if r["split"] == split and r["text_source"] == "description"]
    if not selected:
        raise ValueError(f"No description rows for {split}")
    return selected


def load_queries(path, inventory, split):
    pool = {row["item_id"] for row in inventory if row["split"] == split}
    queries = [row for row in read_csv(path) if row["split"] == split]
    seen = set()
    for query in queries:
        if query["query_id"] in seen or not query["query_text"].strip():
            raise ValueError("Duplicate query ID or empty query")
        seen.add(query["query_id"])
        if query["relevant_item_id"] not in pool:
            raise ValueError("Query relevance target is absent from its split")
    if not queries:
        raise ValueError(f"No queries for {split}")
    return queries


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def audit(rows):
    counts, samples = {}, defaultdict(list)
    for split in SPLITS:
        subset = classifier_rows(rows, split)
        counts[split] = dict(Counter(row["category"] for row in subset))
    for row in rows:
        if row["split"] == "train" and row["text_source"] == "description":
            if len(samples[row["category"]]) < 5:
                samples[row["category"]].append({key: row[key] for key in
                                                ("item_id", "item_name", "description")})
    return {"inventory_rows": len(rows), "description_class_counts": counts,
            "train_samples": dict(samples)}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    parser.add_argument("--output", type=Path, default=ARTIFACTS / "data_audit.json")
    args = parser.parse_args()
    result = audit(load_inventory(args.inventory))
    result["inventory_sha256"] = fingerprint(args.inventory)
    write_json(args.output, result)
    print(json.dumps(result["description_class_counts"], indent=2))
