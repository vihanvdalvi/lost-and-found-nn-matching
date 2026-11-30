"""Small, dependency-free metrics with explicit denominators."""


def classification_metrics(targets, predictions, names):
    if not targets or len(targets) != len(predictions):
        raise ValueError("Targets and predictions must have equal, nonzero length")
    matrix = [[0 for _ in names] for _ in names]
    for actual, predicted in zip(targets, predictions):
        if actual not in names or predicted not in names:
            raise ValueError("Unknown class ID")
        matrix[actual][predicted] += 1
    per_class = {}
    for label, name in names.items():
        tp = matrix[label][label]
        support = sum(matrix[label])
        predicted_count = sum(row[label] for row in matrix)
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = dict(precision=precision, recall=recall, f1=f1, support=support)
    return {"accuracy": sum(a == b for a, b in zip(targets, predictions)) / len(targets),
            "macro_f1": sum(v["f1"] for v in per_class.values()) / len(names),
            "examples": len(targets), "per_class": per_class,
            "label_order": [names[i] for i in range(len(names))],
            "confusion_matrix": matrix}


def retrieval_metrics(ranks, k=3):
    """One relevant item per query; None means absent from the ranked pool."""
    if not ranks or k < 1 or any(rank is not None and rank < 1 for rank in ranks):
        raise ValueError("Require queries, positive k, and positive ranks")
    return {f"recall@{k}": sum(r is not None and r <= k for r in ranks) / len(ranks),
            "mrr": sum(1 / r if r is not None else 0 for r in ranks) / len(ranks),
            f"mrr@{k}": sum(1 / r if r is not None and r <= k else 0 for r in ranks) / len(ranks),
            "queries": len(ranks)}
