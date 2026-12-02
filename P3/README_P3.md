# P3: Sentence-BERT Semantic Matcher & Pipeline Integration

Vihan Vivek Dalvi — ECE 539, Team G21

This workspace implements **Component 3 (Semantic Matcher)** using frozen pretrained `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional normalized embeddings + cosine similarity) and integrates **P2 (Classifier) -> P4 (Candidate Filter) -> P3 (Semantic Matcher)** for **P1 (Final Ranking & Evaluation)**.

## Setup

Run from the repository root (Python 3.10+):

```powershell
python -m venv P3/.venv
P3/.venv/Scripts/python -m pip install -r P3/requirements.txt
P3/.venv/Scripts/python -m P4.prepare_data
```

## Running Tests

```powershell
P3/.venv/Scripts/python -m unittest P3.test_p3 -v
P3/.venv/Scripts/python -m unittest P2.test_p2 -v
```

## Running Component 3 & Controlled Experiments

Standalone semantic search on the dev split:

```powershell
P3/.venv/Scripts/python -m P3.matcher --split dev --query "black wireless earphones" --top-k 3
```

Controlled dev comparison (BM25 vs. unfiltered S-BERT vs. P4-filtered S-BERT across candidate caps):

```powershell
P3/.venv/Scripts/python -m P3.evaluate --split dev
```

End-to-end pipeline query (`P2 -> P4 -> P3`, or add `--no-classifier` if `P2/artifacts/classifier` is not present locally):

```powershell
P3/.venv/Scripts/python -m P3.pipeline --split dev --query "lost my water bottle" --date 2024-03-20 --location "rajiv chowk"
```

## Handoff to Rob (P1)

Import `LostAndFoundPipeline` from `P3.pipeline`:

```python
from P2.data import load_inventory
from P3.pipeline import LostAndFoundPipeline

inventory = load_inventory()
pipeline = LostAndFoundPipeline(inventory, split="dev", allow_missing_classifier=True)
response = pipeline.run(
    query_text="I misplaced a blue drink bottle.",
    query_date="2024-03-20",
    query_location="rajiv chowk",
    top_k=10,
)
```

Each entry in `response["candidates"]` provides `item_id`, `semantic_score`, `category_id`, `category`, `receiving_date`, `receiving_time`, `station_name`, `item_name`, `description`, `model_text`, and `text_source` for final weighted ranking, confidence tiers, and abstention thresholding.
