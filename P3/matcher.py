"""Sentence-BERT semantic matcher over P4 model_text (Component 3)."""

import argparse
import json
from pathlib import Path
import time

import torch

from P2.data import INVENTORY, load_inventory

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CACHE_DIR = Path(__file__).parent / ".cache"


def _normalize(values):
    tensor = values if isinstance(values, torch.Tensor) else torch.as_tensor(values)
    tensor = tensor.detach().to(dtype=torch.float32, device="cpu")
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    return tensor / tensor.norm(dim=-1, keepdim=True).clamp(min=1e-12)


def _load_sentence_transformer(model_name, device, batch_size, cache_dir):
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer

    cache_folder = None
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        cache_folder = str(cache_dir)

    source = model_name
    if not Path(model_name).exists():
        try:
            source = snapshot_download(model_name, cache_dir=cache_folder, local_files_only=True)
        except Exception:
            source = model_name

    model = SentenceTransformer(source, device=str(device), cache_folder=cache_folder)
    model.eval()

    def encode(texts):
        with torch.inference_mode():
            return model.encode(
                texts,
                batch_size=batch_size,
                convert_to_tensor=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

    return model, encode


class SemanticMatcher:
    """Dense Sentence-BERT bi-encoder with cosine similarity ranking."""

    def __init__(
        self,
        inventory,
        model_name=DEFAULT_MODEL,
        device=None,
        batch_size=64,
        cache_dir=CACHE_DIR,
        encoder=None,
    ):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        rows = list(inventory)
        if not rows:
            raise ValueError("Cannot index an empty inventory")

        self.ids = [row["item_id"] for row in rows]
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("Duplicate item IDs")
        self.id_to_index = {item_id: i for i, item_id in enumerate(self.ids)}
        self.id_set = set(self.ids)
        self.rows_by_id = {row["item_id"]: row for row in rows}
        self.model_name = model_name

        if encoder is not None:
            self.device = torch.device("cpu")
            self._encode = encoder
        else:
            self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
            self._model, self._encode = _load_sentence_transformer(
                model_name, self.device, batch_size, cache_dir
            )

        texts = [row["model_text"] for row in rows]
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Every inventory row must have nonempty model_text")

        self.embeddings = _normalize(self._encode(texts))
        if self.embeddings.ndim != 2 or self.embeddings.shape[0] != len(rows):
            raise ValueError("Encoder returned unexpected embedding shape")
        self.embedding_dim = int(self.embeddings.shape[1])

    def search(self, query, top_k=3, candidate_ids=None):
        """Return up to top_k matches sorted by (-cosine_similarity, item_id)."""
        if top_k is not None and top_k < 0:
            raise ValueError("top_k must be nonnegative or None")

        if candidate_ids is None:
            pool_indices = list(range(len(self.ids)))
        else:
            seen, pool_indices = set(), []
            for item_id in candidate_ids:
                if item_id not in self.id_set:
                    raise ValueError(f"Candidate ID outside index: {item_id}")
                if item_id not in seen:
                    seen.add(item_id)
                    pool_indices.append(self.id_to_index[item_id])

        if not isinstance(query, str) or not query.strip() or top_k == 0 or not pool_indices:
            return []

        query_vec = _normalize(self._encode([query]))[0]
        scores = torch.mv(self.embeddings[pool_indices], query_vec).tolist()
        ranked = sorted(
            ((self.ids[idx], float(score)) for idx, score in zip(pool_indices, scores)),
            key=lambda pair: (-pair[1], pair[0]),
        )
        return [{"item_id": item_id, "score": score} for item_id, score in ranked[:top_k]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    parser.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    parser.add_argument("--query", required=True, help="Lost-item query description")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()

    pool = [row for row in load_inventory(args.inventory) if row["split"] == args.split]
    matcher = SemanticMatcher(pool, model_name=args.model, device=args.device)
    started = time.perf_counter()
    hits = matcher.search(args.query, top_k=args.top_k)
    query_ms = round((time.perf_counter() - started) * 1000.0, 2)

    results = [{
        "item_id": hit["item_id"],
        "score": round(hit["score"], 4),
        "category": matcher.rows_by_id[hit["item_id"]]["category"],
        "receiving_date": matcher.rows_by_id[hit["item_id"]]["receiving_date"],
        "station_name": matcher.rows_by_id[hit["item_id"]]["station_name"],
        "model_text": matcher.rows_by_id[hit["item_id"]]["model_text"],
    } for hit in hits]
    print(json.dumps({"split": args.split, "corpus_size": len(pool), "query_ms": query_ms, "results": results}, indent=2))


if __name__ == "__main__":
    main()
