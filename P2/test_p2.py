"""Run with python -m unittest P2.test_p2; no downloads required."""

import csv
import math
import tempfile
import unittest
from pathlib import Path

from .bm25 import BM25Retriever, evaluate, tokenize
from .data import classifier_rows, labels, load_inventory, load_queries
from .metrics import classification_metrics, retrieval_metrics


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"item_id": "a", "model_text": "red bag"},
                     {"item_id": "b", "model_text": "blue phone"},
                     {"item_id": "c", "model_text": "red red bag"}]
        self.index = BM25Retriever(self.rows)

    def test_scores_match_formula(self):
        hits = {hit["item_id"]: hit["score"] for hit in self.index.search("red", None)}
        expected = math.log1p(1.5 / 2.5) * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 2 / (7 / 3)))
        self.assertAlmostEqual(hits["a"], expected)
        self.assertGreater(hits["c"], hits["a"])
        self.assertEqual(hits["b"], 0)

    def test_ties_and_empty_queries(self):
        self.assertEqual([hit["item_id"] for hit in self.index.search("unknown", None)], ["a", "b", "c"])
        self.assertEqual(self.index.search("!?"), [])
        self.assertEqual(self.index.search("red", 0), [])
        self.assertEqual(self.index.search("red", candidate_ids=[]), [])

    def test_filter_preserves_corpus_statistics(self):
        full = self.index.search("red", None)
        filtered = self.index.search("red", candidate_ids=["a"])
        self.assertEqual(filtered, [next(hit for hit in full if hit["item_id"] == "a")])
        with self.assertRaises(ValueError):
            self.index.search("bag", candidate_ids=["missing"])

    def test_normalization_and_parameters(self):
        self.assertEqual(tokenize("ＢＬＵＥ Phone!"), ["blue", "phone"])
        for kwargs in ({"k1": 0}, {"b": 2}, {"k1": float("nan")}):
            with self.assertRaises(ValueError):
                BM25Retriever(self.rows, **kwargs)

    def test_evaluation_full_rank(self):
        report = evaluate(self.index, [{"query_id": "q", "query_text": "phone", "relevant_item_id": "b"}])
        self.assertEqual(report["metrics"]["recall@3"], 1)
        self.assertEqual(report["metrics"]["mrr"], 1)


class MetricTests(unittest.TestCase):
    def test_retrieval_missing_and_outside_top3(self):
        metrics = retrieval_metrics([1, 2, 4, None])
        self.assertEqual(metrics["recall@3"], 0.5)
        self.assertEqual(metrics["mrr"], (1 + 0.5 + 0.25) / 4)
        self.assertEqual(metrics["mrr@3"], 1.5 / 4)

    def test_classification_includes_absent_classes(self):
        report = classification_metrics([0, 0, 1], [0, 1, 1], {0: "a", 1: "b", 2: "c"})
        self.assertAlmostEqual(report["accuracy"], 2 / 3)
        self.assertAlmostEqual(report["macro_f1"], 4 / 9)
        self.assertEqual(report["confusion_matrix"], [[1, 1, 0], [0, 1, 0], [0, 0, 0]])


class DataTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "inventory.csv"
        self.rows = [dict(item_id="a", group_id="g1", split="train", description="red bag",
                          model_text="red bag", text_source="description", category_id="0",
                          category=labels()[0]),
                     dict(item_id="b", group_id="g2", split="dev", description="",
                          model_text="blue bag", text_source="item_name_fallback", category_id="0",
                          category=labels()[0])]

    def write(self):
        with self.path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)

    def test_only_descriptions_used_for_training(self):
        self.write()
        rows = load_inventory(self.path)
        self.assertEqual(len(classifier_rows(rows, "train")), 1)
        with self.assertRaises(ValueError):
            classifier_rows(rows, "dev")

    def test_cross_split_text_leakage_rejected(self):
        self.rows[1]["model_text"] = "red bag"
        self.write()
        with self.assertRaisesRegex(ValueError, "crosses splits"):
            load_inventory(self.path)

    def test_duplicate_ids_rejected(self):
        self.rows[1]["item_id"] = "a"
        self.write()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load_inventory(self.path)

    def test_query_target_must_be_in_split(self):
        path = self.path.with_name("queries.csv")
        path.write_text("query_id,split,query_text,relevant_item_id\nq,dev,bag,a\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "absent"):
            load_queries(path, self.rows, "dev")


if __name__ == "__main__":
    unittest.main()
