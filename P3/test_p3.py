"""Offline unit and integration tests for P3; no model downloads required."""

import unittest

import torch

from P3.matcher import SemanticMatcher
from P3.pipeline import LostAndFoundPipeline

SAMPLE_ROWS = [
    {
        "item_id": "item_b",
        "split": "dev",
        "category_id": "0",
        "category": "bags_and_cases",
        "receiving_date": "2024-03-20",
        "receiving_time": "10:00:00",
        "station_name": "rajiv chowk",
        "item_name": "bag",
        "description": "black backpack",
        "model_text": "black backpack",
        "text_source": "description",
    },
    {
        "item_id": "item_a",
        "split": "dev",
        "category_id": "0",
        "category": "bags_and_cases",
        "receiving_date": "2024-03-20",
        "receiving_time": "11:00:00",
        "station_name": "kashmere gate",
        "item_name": "purse",
        "description": "red purse",
        "model_text": "red purse",
        "text_source": "description",
    },
    {
        "item_id": "item_c",
        "split": "dev",
        "category_id": "4",
        "category": "food_and_drink_containers",
        "receiving_date": "2024-03-21",
        "receiving_time": "12:00:00",
        "station_name": "rajiv chowk",
        "item_name": "bottle",
        "description": "blue metal water bottle",
        "model_text": "blue metal water bottle",
        "text_source": "description",
    },
]


def _toy_encoder(texts):
    vectors = []
    for text in texts:
        lower = text.casefold()
        vec = [
            1.0 if any(w in lower for w in ("bag", "backpack", "purse")) else 0.0,
            1.0 if any(w in lower for w in ("phone", "mobile", "earbuds")) else 0.0,
            1.0 if any(w in lower for w in ("bottle", "flask", "thermos")) else 0.0,
        ]
        vectors.append(vec if any(vec) else [0.5, 0.5, 0.5])
    return torch.tensor(vectors, dtype=torch.float32)


class _FakeClassifier:
    names = {0: "bags_and_cases", 2: "electronics", 4: "food_and_drink_containers"}

    def predict_proba(self, text):
        lower = text.casefold()
        if "bottle" in lower or "flask" in lower:
            return {0: 0.05, 2: 0.05, 4: 0.90}
        if "phone" in lower:
            return {0: 0.05, 2: 0.90, 4: 0.05}
        return {0: 0.90, 2: 0.05, 4: 0.05}


class SemanticMatcherTests(unittest.TestCase):
    def setUp(self):
        self.matcher = SemanticMatcher(SAMPLE_ROWS, encoder=_toy_encoder)

    def test_cosine_ranking_and_deterministic_tie_break(self):
        hits = self.matcher.search("lost my bag", top_k=3)
        self.assertEqual([h["item_id"] for h in hits], ["item_a", "item_b", "item_c"])
        self.assertAlmostEqual(hits[0]["score"], 1.0, places=5)
        self.assertAlmostEqual(hits[2]["score"], 0.0, places=5)

    def test_semantic_synonym_match_and_candidate_subset(self):
        hits = self.matcher.search("navy hydro flask", top_k=2)
        self.assertEqual(hits[0]["item_id"], "item_c")
        self.assertAlmostEqual(hits[0]["score"], 1.0, places=5)

        filtered = self.matcher.search("navy hydro flask", top_k=3, candidate_ids=["item_b", "item_b"])
        self.assertEqual([h["item_id"] for h in filtered], ["item_b"])

    def test_edge_cases_and_validation(self):
        self.assertEqual(self.matcher.search("bag", top_k=0), [])
        self.assertEqual(self.matcher.search("bag", candidate_ids=[]), [])
        self.assertEqual(self.matcher.search("   "), [])
        with self.assertRaises(ValueError):
            self.matcher.search("bag", candidate_ids=["unknown_id"])
        with self.assertRaises(ValueError):
            SemanticMatcher([])


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = LostAndFoundPipeline(
            SAMPLE_ROWS,
            split="dev",
            max_candidates=1,
            classifier=_FakeClassifier(),
            matcher=SemanticMatcher(SAMPLE_ROWS, encoder=_toy_encoder),
        )

    def test_end_to_end_pipeline_with_p4_filter(self):
        result = self.pipeline.run(
            "lost my metal water bottle",
            query_date="2024-03-21",
            query_location="Rajiv Chowk",
            top_k=3,
            use_filter=True,
        )
        self.assertTrue(result["filter_enabled"])
        self.assertTrue(result["classifier_used"])
        self.assertEqual(result["candidates_evaluated"], 1)
        top = result["candidates"][0]
        self.assertEqual(top["item_id"], "item_c")
        self.assertEqual(top["rank"], 1)
        self.assertAlmostEqual(top["semantic_score"], 1.0, places=5)

    def test_unfiltered_mode(self):
        result = self.pipeline.run("lost my metal water bottle", use_filter=False, top_k=2)
        self.assertFalse(result["filter_enabled"])
        self.assertFalse(result["classifier_used"])
        self.assertEqual(result["candidates_evaluated"], 3)
        self.assertEqual(result["candidates"][0]["item_id"], "item_c")


if __name__ == "__main__":
    unittest.main()
