"""Load a trained P2 checkpoint and return all category probabilities."""

import argparse
import json
from pathlib import Path

from .data import ARTIFACTS, labels


class ItemClassifier:
    def __init__(self, checkpoint=ARTIFACTS / "classifier", device=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        checkpoint = Path(checkpoint)
        metadata = checkpoint / "p2_training.json"
        if not metadata.is_file():
            raise FileNotFoundError(f"No trained P2 checkpoint at {checkpoint}; run python -m P2.train")
        self.metadata = json.loads(metadata.read_text(encoding="utf-8"))
        self.max_length = self.metadata["max_length"]
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True)
        self.names = {int(k): v for k, v in self.model.config.id2label.items()}
        if self.names != labels():
            raise ValueError("Checkpoint category mapping differs from P4/category_map.json")
        self.model.to(self.device).eval()

    def predict_proba(self, text):
        """Return {int category_id: float probability}, ready for P4.select_candidates."""
        return self.predict_batch([text])[0]

    def predict_batch(self, texts, batch_size=32):
        texts = list(texts)
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Each description must be nonempty text")
        results = []
        with self.torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                encoded = self.tokenizer(texts[start:start + batch_size], padding=True,
                                         truncation=True, max_length=self.max_length, return_tensors="pt")
                logits = self.model(**encoded.to(self.device)).logits
                results.extend({label: float(p[label]) for label in self.names}
                               for p in logits.softmax(dim=-1).cpu().tolist())
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--checkpoint", type=Path, default=ARTIFACTS / "classifier")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    classifier = ItemClassifier(args.checkpoint, args.device)
    probabilities = classifier.predict_proba(args.text)
    label = max(probabilities, key=probabilities.get)
    print(json.dumps({"category_id": label, "category": classifier.names[label],
                      "probabilities": probabilities}, indent=2))


if __name__ == "__main__":
    main()
