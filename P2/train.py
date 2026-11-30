"""Fine-tune DistilBERT on descriptions; choose the best epoch on dev macro-F1."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import time

from .data import ARTIFACTS, INVENTORY, classifier_rows, fingerprint, labels, load_inventory, write_json
from .metrics import classification_metrics

MODEL = "distilbert/distilbert-base-uncased"
REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    parser.add_argument("--output", type=Path, default=ARTIFACTS / "classifier")
    parser.add_argument("--model", default=MODEL, help="Hugging Face ID or local pretrained model")
    parser.add_argument("--revision", default=REVISION, help="Pinned base-model commit; override for another model")
    parser.add_argument("--cache-dir", type=Path, default=Path(__file__).parent / ".cache")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=539)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--class-weighted", action="store_true", help="Use inverse-frequency training weights")
    parser.add_argument("--max-train-samples", type=int, help="Smoke test only; recorded in metadata")
    parser.add_argument("--max-dev-samples", type=int, help="Smoke test only; recorded in metadata")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or not 2 <= args.max_length <= 512:
        parser.error("Require positive epochs/batch-size/threads and max-length in [2,512]")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning-rate must be finite and positive")
    if any(limit is not None and limit < 1 for limit in (args.max_train_samples, args.max_dev_samples)):
        parser.error("Sample limits must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory is nonempty; choose a new output to preserve the existing run")

    import torch
    import transformers
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    inventory, names = load_inventory(args.inventory), labels()
    train_rows, dev_rows = classifier_rows(inventory, "train"), classifier_rows(inventory, "dev")
    random.Random(args.seed).shuffle(train_rows)
    random.Random(args.seed).shuffle(dev_rows)
    train_rows, dev_rows = train_rows[:args.max_train_samples], dev_rows[:args.max_dev_samples]
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, cache_dir=args.cache_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, revision=args.revision, cache_dir=args.cache_dir, num_labels=len(names),
        id2label=names, label2id={name: label for label, name in names.items()},
        use_safetensors=True,
    ).to(device)

    def encode(rows):
        encoded = tokenizer([row["description"] for row in rows], truncation=True, max_length=args.max_length)
        return [{**{key: values[i] for key, values in encoded.items()},
                 "labels": int(row["category_id"])} for i, row in enumerate(rows)]

    collator = DataCollatorWithPadding(tokenizer)
    train_loader = DataLoader(encode(train_rows), batch_size=args.batch_size, shuffle=True,
                              collate_fn=collator, generator=torch.Generator().manual_seed(args.seed))
    dev_loader = DataLoader(encode(dev_rows), batch_size=args.batch_size, collate_fn=collator)
    counts = Counter(int(row["category_id"]) for row in train_rows)
    weights = None
    if args.class_weighted:
        weights = torch.tensor([len(train_rows) / (len(names) * counts[i]) if counts[i] else 0
                                for i in names], dtype=torch.float, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    warmup = max(1, int(total_steps * 0.1))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / warmup,
                                    max(0.0, (total_steps - step) / max(1, total_steps - warmup))))
    resolved_revision = getattr(model.config, "_commit_hash", None)
    local_download_metadata = Path(args.model) / ".cache/huggingface/download/config.json.metadata"
    if local_download_metadata.is_file():
        resolved_revision = local_download_metadata.read_text(encoding="utf-8").splitlines()[0]
    metadata = {"model": args.model, "requested_revision": args.revision,
                "resolved_revision": resolved_revision,
                "inventory_sha256": fingerprint(args.inventory), "seed": args.seed,
                "max_length": args.max_length, "batch_size": args.batch_size,
                "learning_rate": args.learning_rate, "epochs": args.epochs,
                "class_weighted": args.class_weighted, "train_examples": len(train_rows),
                "dev_examples": len(dev_rows), "text_field": "description",
                "text_source": "description", "selection_metric": "dev macro_f1 over all 10 classes",
                "smoke_test": bool(args.max_train_samples or args.max_dev_samples),
                "torch_version": torch.__version__, "transformers_version": transformers.__version__,
                "device": str(device), "threads": args.threads, "history": []}
    best, started = -1.0, time.monotonic()
    print(f"Training {len(train_rows)} descriptions; dev={len(dev_rows)}; device={device}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            batch = {key: value.to(device) for key, value in batch.items()}
            targets = batch.pop("labels")
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(**batch).logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            if step % 25 == 0 or step == len(train_loader):
                print(f"epoch={epoch} step={step}/{len(train_loader)} loss={total_loss / step:.4f}", flush=True)
        model.eval()
        truth, predictions = [], []
        with torch.inference_mode():
            for batch in dev_loader:
                truth.extend(batch.pop("labels").tolist())
                predictions.extend(model(**{k: v.to(device) for k, v in batch.items()}).logits.argmax(-1).cpu().tolist())
        metrics = classification_metrics(truth, predictions, names)
        metadata["history"].append({"epoch": epoch, "mean_batch_train_loss": total_loss / len(train_loader),
                                     "dev": metrics})
        if metrics["macro_f1"] > best:
            best = metrics["macro_f1"]
            metadata["best_epoch"] = epoch
            model.save_pretrained(args.output)
            tokenizer.save_pretrained(args.output)
            write_json(args.output / "dev_metrics.json", metrics)
        metadata["elapsed_seconds"] = time.monotonic() - started
        write_json(args.output / "p2_training.json", metadata)
        print(f"epoch={epoch} dev accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f}", flush=True)
    print(f"Saved best epoch {metadata['best_epoch']} to {args.output}", flush=True)


if __name__ == "__main__":
    main()
