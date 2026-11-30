"""BM25 lexical baseline over P4 model_text (no model dependencies)."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import unicodedata

from .data import ARTIFACTS, INVENTORY, PAIRS, fingerprint, load_inventory, load_queries, write_json
from .metrics import retrieval_metrics


def tokenize(text):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


class BM25Retriever:
    """Robertson BM25 with positive log(1 + (N-df+0.5)/(df+0.5)) IDF.

    IDF is calculated on the entire supplied split; optional candidate IDs
    restrict scoring results without refitting the corpus statistics.
    Ties, including zero-score documents, are broken by item ID.
    """

    def __init__(self, inventory, k1=1.5, b=0.75):
        if not math.isfinite(k1) or k1 <= 0 or not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("Require finite k1 > 0 and 0 <= b <= 1")
        rows = list(inventory)
        if not rows:
            raise ValueError("Cannot index an empty inventory")
        self.k1, self.b = k1, b
        self.ids = [row["item_id"] for row in rows]
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("Duplicate item IDs")
        self.id_set = set(self.ids)
        self.lengths, self.postings = {}, defaultdict(dict)
        for row in rows:
            counts = Counter(tokenize(row["model_text"]))
            self.lengths[row["item_id"]] = sum(counts.values())
            for term, count in counts.items():
                self.postings[term][row["item_id"]] = count
        self.average_length = sum(self.lengths.values()) / len(rows) or 1.0
        self.idf = {term: math.log1p((len(rows) - len(posting) + 0.5) / (len(posting) + 0.5))
                    for term, posting in self.postings.items()}

    def search(self, query, top_k=3, candidate_ids=None):
        if top_k is not None and top_k < 0:
            raise ValueError("top_k must be nonnegative or None")
        pool = self.id_set if candidate_ids is None else set(candidate_ids)
        if not pool <= self.id_set:
            raise ValueError("Candidate IDs contain items outside this index")
        if not tokenize(query) or top_k == 0:
            return []
        scores = dict.fromkeys(pool, 0.0)
        for term, query_count in Counter(tokenize(query)).items():
            for item_id, tf in self.postings.get(term, {}).items():
                if item_id in pool:
                    norm = 1 - self.b + self.b * self.lengths[item_id] / self.average_length
                    scores[item_id] += query_count * self.idf[term] * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        ranked = sorted(scores, key=lambda item_id: (-scores[item_id], item_id))
        return [{"item_id": item_id, "score": scores[item_id]} for item_id in ranked[:top_k]]


def evaluate(retriever, queries):
    results, ranks = [], []
    for query in queries:
        ranking = retriever.search(query["query_text"], top_k=None)
        rank = next((i for i, hit in enumerate(ranking, 1)
                     if hit["item_id"] == query["relevant_item_id"]), None)
        ranks.append(rank)
        results.append({**query, "relevant_rank": rank, "top3": ranking[:3]})
    return {"metrics": retrieval_metrics(ranks), "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    parser.add_argument("--pairs", type=Path, default=PAIRS)
    parser.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    parser.add_argument("--query", help="Search instead of evaluating labeled queries")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--k1", type=float, default=1.5)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = load_inventory(args.inventory)
    pool = [row for row in rows if row["split"] == args.split]
    retriever = BM25Retriever(pool, args.k1, args.b)
    if args.query is not None:
        print(json.dumps(retriever.search(args.query, args.top_k), indent=2))
        return
    result = evaluate(retriever, load_queries(args.pairs, rows, args.split))
    result.update(split=args.split, corpus_size=len(pool), text_field="model_text",
                  candidate_pool="all inventory rows in split", k1=args.k1, b=args.b,
                  inventory_sha256=fingerprint(args.inventory), pairs_sha256=fingerprint(args.pairs))
    output = args.output or ARTIFACTS / f"bm25_{args.split}.json"
    write_json(output, result)
    print(json.dumps(result["metrics"], indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
