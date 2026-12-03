
import math

from P4.candidate_filter import read_date
from P4.prepare_data import normalize


def metadata_scores(
    candidate,
    category_probabilities,
    query_date=None,
    query_location=None,
    date_window_days=14,
):
    """Calculate category, date, and location compatibility."""

    # Category compatibility
    probabilities = {
        int(label): float(value)
        for label, value in category_probabilities.items()
    }

    peak = max(probabilities.values(), default=0.0)

    category_score = 0.5

    if peak and candidate.get("category_id") not in (None, ""):
        category_score = (
            probabilities.get(
                int(candidate["category_id"]), 0.0
            ) / peak
        )

    # Date compatibility
    query_day = read_date(query_date)
    found_day = read_date(candidate.get("receiving_date"))

    date_score = 0.5

    if query_day and found_day:
        gap = (found_day - query_day).days

        date_score = max(
            0.0, 1 - abs(gap) / date_window_days
        )

        if gap < 0:
            date_score *= 0.5

    # Location compatibility
    station = normalize(candidate.get("station_name"))
    location = normalize(query_location)

    location_score = (
        float(station == location)
        if station and location
        else 0.5
    )

    return category_score, date_score, location_score


def score_candidates(
    response,
    semantic_weight=0.75,
    date_window_days=14,
):
    """Calculate final weighted scores for all candidates."""

    if not 0 <= semantic_weight <= 1:
        raise ValueError(
            "semantic_weight must be between 0 and 1"
        )

    if date_window_days <= 0:
        raise ValueError(
            "date_window_days must be positive"
        )

    probabilities = response["category_probabilities"]
    query_date = response["query_date"]
    query_location = response["query_location"]

    ranked = []

    for candidate in response["candidates"]:

        # Semantic similarity
        raw_score = float(candidate["semantic_score"])

        if not math.isfinite(raw_score):
            raise ValueError("Invalid semantic score")

        semantic_score = min(1.0, max(0.0, raw_score))

        # Metadata compatibility
        C, D, L = metadata_scores(
            candidate,
            probabilities,
            query_date,
            query_location,
            date_window_days,
        )

        metadata_score = (
            0.50 * C
            + 0.30 * D
            + 0.20 * L
        )

        # Final weighted score
        final_score = (
            semantic_weight * semantic_score
            + (1 - semantic_weight) * metadata_score
        )

        # Preserve original candidate information
        result = candidate.copy()

        result.update({
            "semantic_rank": candidate.get("rank"),
            "normalized_semantic_score": semantic_score,
            "category_score": C,
            "date_score": D,
            "location_score": L,
            "metadata_score": metadata_score,
            "final_score": final_score,
        })

        ranked.append(result)

    # Sort AFTER scoring all candidates
    ranked.sort(
        key=lambda row: (
            -row["final_score"],
            row["item_id"]
        )
    )

    # Assign new ranks
    for rank, candidate in enumerate(ranked, start=1):
        candidate["rank"] = rank

    return ranked


def final_rank(
    response,
    semantic_weight=0.75,
    abstention_threshold=0.60,
    high_confidence_threshold=0.80,
    top_k=3,
    date_window_days=14,
):
    """Return ranked candidates or abstain."""

    if not (
        0 <= abstention_threshold
        <= high_confidence_threshold <= 1
    ):
        raise ValueError("Invalid confidence thresholds")

    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")

    ranked = score_candidates(
        response,
        semantic_weight=semantic_weight,
        date_window_days=date_window_days,
    )

    accepted = []

    for candidate in ranked:

        score = candidate["final_score"]

        if score < abstention_threshold:
            continue

        if score >= high_confidence_threshold:
            candidate["confidence"] = "high"
        else:
            candidate["confidence"] = "possible"

        accepted.append(candidate)

    matches = accepted[:top_k]

    return {
        **response,
        "semantic_weight": semantic_weight,
        "abstention_threshold": abstention_threshold,
        "high_confidence_threshold": high_confidence_threshold,
        "abstained": len(matches) == 0,
        "best_score": (
            ranked[0]["final_score"] if ranked else None
        ),
        "candidates": matches,
    }

