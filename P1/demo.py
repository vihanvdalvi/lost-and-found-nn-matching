
import json

from P2.data import load_inventory
from P3.pipeline import LostAndFoundPipeline
from P1.final_ranking import final_rank


# Load the inventory
inventory = load_inventory()

# Initialize the existing P2 -> P4 -> P3 pipeline
pipeline = LostAndFoundPipeline(
    inventory,
    split="dev",
    max_candidates=100,
    allow_missing_classifier=True,
)

# Run the first three components
response = pipeline.run(
    query_text="I misplaced a blue drink bottle.",
    query_date="2024-03-20",
    query_location="rajiv chowk",
    top_k=None,
)

# Run P1: Final ranking
results = final_rank(
    response,
    semantic_weight=0.75,
    abstention_threshold=0.60,
    high_confidence_threshold=0.80,
    top_k=3,
)

# Display results
print(json.dumps(results, indent=2))

