
import unittest
from copy import deepcopy

from P1.final_ranking import (
    metadata_scores,
    score_candidates,
    final_rank,
)


def make_candidate(item_id, semantic_score, **kwargs):
    """Create a synthetic candidate for testing."""

    return {
        "item_id": item_id,
        "rank": 1,
        "semantic_score": semantic_score,
        "category_id": 4,
        "receiving_date": "2024-03-20",
        "station_name": "rajiv chowk",
        **kwargs,
    }


def make_response(candidates):
    """Create a simulated P3 pipeline response."""

    return {
        "query_text": "I lost my water bottle",
        "query_date": "2024-03-20",
        "query_location": "rajiv chowk",
        "category_probabilities": {
            0: 0.20,
            4: 0.80,
        },
        "candidates": candidates,
    }


class TestFinalRanking(unittest.TestCase):

    def test_metadata_scores(self):
        """Verify category, date, and location scores."""

        candidate = make_candidate("A", 0.8)

        C, D, L = metadata_scores(
            candidate,
            {0: 0.20, 4: 0.80},
            "2024-03-20",
            "rajiv chowk",
        )

        self.assertAlmostEqual(C, 1.0)
        self.assertAlmostEqual(D, 1.0)
        self.assertAlmostEqual(L, 1.0)

    def test_missing_metadata(self):
        """Missing metadata should receive neutral scores."""

        candidate = make_candidate(
            "A",
            0.8,
            category_id=None,
            receiving_date="",
            station_name="",
        )

        C, D, L = metadata_scores(candidate, {})

        self.assertAlmostEqual(C, 0.5)
        self.assertAlmostEqual(D, 0.5)
        self.assertAlmostEqual(L, 0.5)

    def test_date_penalty(self):
        """Earlier receiving dates should be penalized."""

        candidate = make_candidate(
            "A",
            0.8,
            receiving_date="2024-03-13",
        )

        _, D, _ = metadata_scores(
            candidate,
            {},
            query_date="2024-03-20",
        )

        self.assertAlmostEqual(D, 0.25)

    def test_weighted_score(self):
        """Verify the optimized weighted score equation."""

        response = make_response([
            make_candidate("A", 0.8)
        ])

        ranked = score_candidates(
            response,
            semantic_weight=0.75,
        )

        expected = 0.75 * 0.8 + 0.25 * 1.0

        self.assertAlmostEqual(
            ranked[0]["final_score"],
            expected,
        )

    def test_metadata_reranking(self):
        """Metadata should be able to change semantic ranking."""

        response = make_response([
            make_candidate(
                "A",
                0.85,
                category_id=0,
                receiving_date="2022-01-01",
                station_name="other station",
            ),
            make_candidate("B", 0.80),
        ])

        ranked = score_candidates(
            response,
            semantic_weight=0.75,
        )

        self.assertEqual(ranked[0]["item_id"], "B")
        self.assertEqual(ranked[0]["rank"], 1)

    def test_negative_semantic_score(self):
        """Negative cosine similarity should be clipped."""

        response = make_response([
            make_candidate("A", -0.3)
        ])

        ranked = score_candidates(response)

        self.assertEqual(
            ranked[0]["normalized_semantic_score"],
            0.0,
        )

    def test_abstention(self):
        """Reject all candidates below the threshold."""

        response = make_response([
            make_candidate("A", 0.2),
            make_candidate("B", 0.3),
        ])

        result = final_rank(
            response,
            semantic_weight=0.75,
            abstention_threshold=0.60,
        )

        self.assertTrue(result["abstained"])
        self.assertEqual(result["candidates"], [])

    def test_threshold_boundary(self):
        """A candidate exactly at the threshold is accepted."""

        response = make_response([
            make_candidate("A", 0.60)
        ])

        result = final_rank(
            response,
            semantic_weight=1.0,
            abstention_threshold=0.60,
        )

        self.assertFalse(result["abstained"])
        self.assertEqual(len(result["candidates"]), 1)

    def test_top_three(self):
        """Return no more than three candidates."""

        response = make_response([
            make_candidate("A", 0.95),
            make_candidate("B", 0.90),
            make_candidate("C", 0.85),
            make_candidate("D", 0.80),
        ])

        result = final_rank(response, top_k=3)

        ids = [
            candidate["item_id"]
            for candidate in result["candidates"]
        ]

        self.assertEqual(ids, ["A", "B", "C"])

    def test_confidence_tiers(self):
        """Verify high and possible confidence labels."""

        response = make_response([
            make_candidate("A", 0.90),
            make_candidate("B", 0.70),
        ])

        result = final_rank(
            response,
            semantic_weight=1.0,
            abstention_threshold=0.60,
            high_confidence_threshold=0.80,
        )

        self.assertEqual(
            result["candidates"][0]["confidence"],
            "high",
        )

        self.assertEqual(
            result["candidates"][1]["confidence"],
            "possible",
        )

    def test_empty_candidates(self):
        """An empty candidate pool should cause abstention."""

        result = final_rank(make_response([]))

        self.assertTrue(result["abstained"])
        self.assertIsNone(result["best_score"])

    def test_tie_breaking(self):
        """Equal scores should be ordered by item ID."""

        response = make_response([
            make_candidate("B", 0.8),
            make_candidate("A", 0.8),
        ])

        ranked = score_candidates(response)

        self.assertEqual(ranked[0]["item_id"], "A")

    def test_input_preservation(self):
        """Ranking should not modify the original response."""

        response = make_response([
            make_candidate("A", 0.8)
        ])

        original = deepcopy(response)

        final_rank(response)

        self.assertEqual(response, original)

    def test_invalid_parameters(self):
        """Invalid weights and thresholds should raise errors."""

        response = make_response([
            make_candidate("A", 0.8)
        ])

        with self.assertRaises(ValueError):
            score_candidates(
                response,
                semantic_weight=1.5,
            )

        with self.assertRaises(ValueError):
            final_rank(
                response,
                abstention_threshold=0.9,
                high_confidence_threshold=0.8,
            )


if __name__ == "__main__":
    unittest.main()

