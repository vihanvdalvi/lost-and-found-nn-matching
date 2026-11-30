# P2: Item classification and BM25

Parith Reddy — ECE 539, Team G21

My part covers the DistilBERT item classifier and the BM25 baseline. The classifier
predicts an item's category and passes the category probabilities to Philip's
candidate filter. BM25 gives us a keyword-based result to compare with Vihan's
Sentence-BERT matcher.

## Setup

Run these commands from the repo root. Python 3.10 or newer is required.

```powershell
python -m venv P2/.venv
P2/.venv/Scripts/python -m pip install -r P2/requirements.txt
P2/.venv/Scripts/python -m P4.prepare_data
P2/.venv/Scripts/python -m P2.data
```

On macOS or Linux, use `P2/.venv/bin/python`. The examples below use `python`, so
activate the environment first or replace it with the full interpreter path above.
The first training run downloads DistilBERT. Training works on CPU and will use
CUDA if it is available.

The data comes from P4. The classifier uses `description` as input and
`category_id` as the label, keeping only rows with `text_source=description`.
BM25 uses `model_text`, which falls back to the item name when the description is
missing. Both keep P4's original train/dev/test splits.

`python -m P2.data` checks the IDs, labels, and split separation. It also saves
class counts and sample training descriptions in `P2/artifacts/data_audit.json`.
If the raw dataset is already downloaded, use `python -m P4.prepare_data --input
path/to/delhimetrorail.csv` instead of downloading it again.

## Running the classifier

```powershell
python -m P2.train --class-weighted
python -m P2.classifier "I misplaced my black backpack"
python -m P2.evaluate_classifier --split dev
```

The training settings are:

| Setting | Value |
|---|---|
| Base model | `distilbert/distilbert-base-uncased` |
| Epochs | 3 |
| Batch size | 16 |
| Maximum input length | 96 tokens |
| Learning rate | 2e-5 |
| Optimizer | AdamW, weight decay 0.01 |
| Learning-rate schedule | 10% warmup, then linear decay |
| Gradient clipping | 1.0 |
| Seed | 539 |
| CPU threads | 4 |

All model layers are fine-tuned, and each batch is padded to its longest input.
The base model is pinned to revision `12040accade4e8a0f71eabdb258fecc2e7e948be`.
Use `python -m P2.train --help` for the other options.

The description subset has many more bags than other categories. The
`--class-weighted` option accounts for this using inverse class frequencies from
the training set. Leave it out to run with ordinary cross-entropy instead.

The script saves the epoch with the best dev macro-F1 across all ten classes.
Classes with undefined F1 count as zero. The default output folder is
`P2/artifacts/classifier`:

- `model.safetensors`, config, and tokenizer files: the saved classifier.
- `p2_training.json`: training settings, versions, data hash, and epoch results.
- `dev_metrics.json`: the best epoch's scores and confusion matrix. Rows are the
  actual labels; columns are the predictions.

Evaluation reloads that folder and saves `P2/artifacts/classifier_dev.json`. This
includes each prediction, all ten probabilities, and a baseline that always
predicts the most common training class.

Training won't overwrite an existing run. For another experiment, set a different
output folder, such as `--output P2/artifacts/classifier_unweighted`. To check that
training runs before starting a full experiment:

```powershell
python -m P2.train --epochs 1 --max-train-samples 32 --max-dev-samples 16 --output P2/artifacts/smoke
```

That small run is marked `smoke_test` in its metadata. Its scores should not be
used as project results.

## Running BM25

```powershell
python -m P2.bm25
python -m P2.bm25 --split dev --query "I lost a blue phone" --top-k 3
```

The first command evaluates the dev queries and saves `P2/artifacts/bm25_dev.json`.
It reports Recall@3, MRR over the full ranking, MRR@3, and the top three matches
for each query. BM25 only needs the Python standard library.

The defaults are `k1=1.5` and `b=0.75`. Text is normalized with Unicode NFKC,
case-folded, and split into word tokens. There is no stemming, stopword removal,
or synonym expansion. The IDF formula is
`log(1 + (N - df + 0.5) / (df + 0.5))`; repeated query terms contribute repeatedly.
Both `k1` and `b` can be changed through command-line options.

Ties are sorted by item ID. Blank queries return no matches. A query with no
words in the index returns zero-score matches, so Rob's final ranking step still
needs to decide when to return no result.

For the BM25/Sentence-BERT comparison, both methods need the same queries,
`model_text`, and all inventory rows in the same split. We can also compare them
after filtering, as long as both get the same candidate IDs. Filtering BM25's
results does not change the IDF values calculated from the full split.

## Connecting this to Vihan's pipeline

```python
from P2.classifier import ItemClassifier
from P2.bm25 import BM25Retriever
from P2.data import load_inventory
from P4.candidate_filter import select_candidates

pool = [row for row in load_inventory() if row["split"] == "dev"]
query = "I misplaced my black backpack"

# Load the saved model once and reuse it for later queries.
classifier = ItemClassifier("P2/artifacts/classifier")
probabilities = classifier.predict_proba(query)

candidate_ids = select_candidates(
    pool, probabilities,
    query_date="2024-03-20",
    query_location="BRIG. HOSHIAR SINGH",
    max_candidates=100,
)
# Look up model_text for these IDs before running Sentence-BERT.

baseline = BM25Retriever(pool)
hits = baseline.search(query, top_k=3)
filtered_hits = baseline.search(query, top_k=3, candidate_ids=candidate_ids)

# For multiple descriptions:
batch = classifier.predict_batch([query, "I lost my phone"], batch_size=16)
```

`predict_proba` returns a dictionary of all ten integer category IDs and their
probabilities. P4 accepts this directly. Batch results stay in input order.
The model checks its category mapping against P4 when it loads, and loading a
saved checkpoint does not need internet access.

BM25 returns a list of `{"item_id": ..., "score": ...}` dictionaries. Those scores
are not probabilities. The classifier's probabilities add up to about one, but
we have not calibrated them for use as confidence thresholds.

## Results so far

The full run used 3,669 training descriptions and 871 dev descriptions. Epoch
three had the best macro-F1. Reloading the saved checkpoint gave the same dev
metrics as the training run.

| Metric | Dev result |
|---|---:|
| DistilBERT accuracy | 78.87% |
| DistilBERT macro-F1 | 0.5901 |
| Majority-class baseline accuracy | 52.12% |
| BM25 Recall@3 | 0.7500 |
| BM25 MRR | 0.5529 |
| BM25 MRR@3 | 0.5417 |

BM25 searched 2,034 inventory rows for 12 synthetic dev queries. Its retrieval
scores measure a different task from classifier accuracy/F1. The comparison with
Sentence-BERT is still pending.

[dev_summary.json](results/dev_summary.json) has the full results, including
per-class scores, the confusion matrix, training history, and model/data hashes.
The test split has not been evaluated. Once the team has settled on the settings,
the final evaluation commands are:

```powershell
python -m P2.evaluate_classifier --split test
python -m P2.bm25 --split test
```

## Issues with the data

The labels come from rules applied to item names rather than manual annotation.
Some bag descriptions only list the contents, so the description might say
"clothes and charger" even though its label is a bag. This makes the classification
task ambiguous for some rows.

Rare classes are also a problem. There are only four eyewear descriptions in the
training set. Eyewear and stationery both have zero dev F1, with just one and
three dev examples respectively. The overall accuracy does not show this, so the
per-class results matter.

The matching queries are synthetic, with only one item marked relevant per query
even when several items might fit. There are only 12 queries per split, so these
results mainly help us check the pipeline. The source is Delhi Metro found-item
inventory, which may differ from actual campus lost-item reports. P4 keeps
identical text in one split, but differently worded records could still refer to
the same physical item.

## Tests

```powershell
python -m unittest P2.test_p2 -v
python -m unittest P2.test_classifier -v
```

All 15 tests passed. They check BM25 scores and ranking, metrics, duplicate IDs,
split leakage, model loading, batch predictions, and the probability format P4
expects. The classifier tests use a tiny local model and need the dependencies
installed, but do not download anything. The trained model was also checked with
P4's filter and BM25 on the real dev inventory.

## Local files and sharing the model

The current local setup has the virtual environment, P4 data, cached base model,
and trained classifier. On Windows, it can be run directly with:

```powershell
P2/.venv/Scripts/python -m P2.classifier "I lost my black backpack"
```

These generated files are ignored by Git, so a fresh clone needs the setup steps
above. To share the trained model, copy the whole `P2/artifacts/classifier` folder,
including its tokenizer and metadata files. For offline retraining on this
machine, use `--model P2/.cache/distilbert-base-uncased` with a new output folder.

## References

- [Philip's data handoff](../P4/README_P4.md) and [category mapping](../P4/category_map.json)
- [DistilBERT model card](https://huggingface.co/distilbert/distilbert-base-uncased)
- [Hugging Face classification guide](https://huggingface.co/docs/transformers/tasks/sequence_classification)
- [Stanford IR book: BM25](https://nlp.stanford.edu/IR-book/html/htmledition/okapi-bm25-a-non-binary-model-1.html)
