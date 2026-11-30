"""Offline neural interface checks; requires P2/requirements.txt.

These tiny random models test plumbing only, not model quality.
Run: python -m unittest P2.test_classifier -v
"""

import tempfile
import unittest
from pathlib import Path

from .classifier import ItemClassifier
from .data import labels, write_json
from P4.candidate_filter import select_candidates


class ClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import BertTokenizerFast, DistilBertConfig, DistilBertForSequenceClassification
        torch.set_num_threads(1)
        cls.directory = tempfile.TemporaryDirectory()
        cls.path = Path(cls.directory.name)
        vocab = cls.path / "vocab.txt"
        vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nblue\nbag\nphone\n", encoding="utf-8")
        tokenizer = BertTokenizerFast(vocab_file=str(vocab), model_input_names=["input_ids", "attention_mask"])
        tokenizer.save_pretrained(cls.path)
        config = DistilBertConfig(vocab_size=8, max_position_embeddings=32,
                                  n_layers=1, n_heads=2, dim=16, hidden_dim=32,
                                  num_labels=10, id2label=labels(),
                                  label2id={name: i for i, name in labels().items()})
        DistilBertForSequenceClassification(config).save_pretrained(cls.path)
        write_json(cls.path / "p2_training.json", {"max_length": 16, "smoke_test": True})
        cls.classifier = ItemClassifier(cls.path, device="cpu")

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_saved_model_probabilities_and_batch_equivalence(self):
        single = self.classifier.predict_proba("blue bag")
        batch = self.classifier.predict_batch(["blue bag", "phone"], batch_size=2)
        self.assertEqual(set(single), set(range(10)))
        self.assertAlmostEqual(sum(single.values()), 1, places=6)
        for label in single:
            self.assertAlmostEqual(single[label], batch[0][label], places=6)
            self.assertGreaterEqual(single[label], 0)
        self.assertEqual(self.classifier.predict_batch([]), [])

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            self.classifier.predict_proba(" ")
        with self.assertRaises(ValueError):
            self.classifier.predict_batch(["bag"], batch_size=0)

    def test_p4_accepts_full_probability_mapping(self):
        probabilities = self.classifier.predict_proba("phone")
        pool = [{"item_id": str(i), "category_id": str(i)} for i in range(10)]
        result = select_candidates(pool, probabilities, max_candidates=3)
        expected = sorted(pool, key=lambda row: (-probabilities[int(row["category_id"])], row["item_id"]))
        self.assertEqual(result, [row["item_id"] for row in expected[:3]])

    def test_missing_checkpoint_is_actionable(self):
        with self.assertRaisesRegex(FileNotFoundError, "P2.train"):
            ItemClassifier(self.path / "absent")


if __name__ == "__main__":
    unittest.main()
