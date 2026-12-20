from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(slots=True)
class BinaryRankingMetrics:
    recall_at_k: float
    precision_at_k: float


def recall_precision_at_k(predicted_ids: list[str], true_ids: set[str], k: int) -> BinaryRankingMetrics:
    if k <= 0:
        raise ValueError("k must be positive")
    top = predicted_ids[:k]
    if not true_ids:
        return BinaryRankingMetrics(recall_at_k=0.0, precision_at_k=0.0)
    hits = sum(1 for item in top if item in true_ids)
    return BinaryRankingMetrics(
        recall_at_k=hits / len(true_ids),
        precision_at_k=hits / max(1, len(top)),
    )


def binary_auroc(labels: Iterable[int], scores: Iterable[float]) -> float:
    """Compute AUROC for anomaly scores without requiring sklearn."""

    pairs = [(int(label), float(score)) for label, score in zip(labels, scores)]
    pos = sum(label == 1 for label, _ in pairs)
    neg = sum(label == 0 for label, _ in pairs)
    if pos == 0 or neg == 0:
        return 0.0

    sorted_pairs = sorted(enumerate(pairs), key=lambda item: item[1][1])
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(sorted_pairs):
        j = i + 1
        while j < len(sorted_pairs) and sorted_pairs[j][1][1] == sorted_pairs[i][1][1]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[sorted_pairs[k][0]] = avg_rank
        i = j

    pos_rank_sum = sum(rank for rank, (label, _) in zip(ranks, pairs) if label == 1)
    return (pos_rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)


def binary_auprc(labels: Iterable[int], scores: Iterable[float]) -> float:
    """Average precision for binary anomaly ranking."""

    pairs = sorted(
        [(int(label), float(score)) for label, score in zip(labels, scores)],
        key=lambda item: item[1],
        reverse=True,
    )
    positives = sum(label == 1 for label, _ in pairs)
    if positives == 0:
        return 0.0

    hits = 0
    precision_sum = 0.0
    for rank, (label, _) in enumerate(pairs, start=1):
        if label == 1:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / positives


def fpr_at_tpr(labels: Iterable[int], scores: Iterable[float], target_tpr: float = 0.95) -> float:
    pairs = sorted(
        [(int(label), float(score)) for label, score in zip(labels, scores)],
        key=lambda item: item[1],
        reverse=True,
    )
    positives = sum(label == 1 for label, _ in pairs)
    negatives = sum(label == 0 for label, _ in pairs)
    if positives == 0 or negatives == 0:
        return 0.0

    tp = 0
    fp = 0
    best_fpr = 1.0
    for label, _ in pairs:
        if label == 1:
            tp += 1
        else:
            fp += 1
        tpr = tp / positives
        if tpr >= target_tpr:
            best_fpr = min(best_fpr, fp / negatives)
            break
    return best_fpr


def binary_threshold_scores(labels: Iterable[int], predictions: Iterable[int]) -> dict[str, float]:
    labels = [int(label) for label in labels]
    predictions = [int(prediction) for prediction in predictions]
    tp = sum(1 for y, p in zip(labels, predictions) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(labels, predictions) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(labels, predictions) if y == 1 and p == 0)
    tn = sum(1 for y, p in zip(labels, predictions) if y == 0 and p == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    accuracy = (tp + tn) / len(labels) if labels else 0.0
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
    }


def mean_reciprocal_rank(predicted_ids: list[str], true_ids: set[str]) -> float:
    if not true_ids:
        return 0.0
    for idx, item in enumerate(predicted_ids, start=1):
        if item in true_ids:
            return 1.0 / idx
    return 0.0


def source_set_scores(predicted: set[str], truth: set[str]) -> dict[str, float]:
    if not predicted and not truth:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "exact_match": 1.0}
    if not predicted:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "exact_match": 0.0}
    hits = len(predicted & truth)
    precision = hits / len(predicted)
    recall = hits / len(truth) if truth else 0.0
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_match": 1.0 if predicted == truth else 0.0,
    }


def agent_topk_score(edge_scores: Iterable[float], k: int = 3) -> float:
    """Agent-level score in the paper: mean of the top-k incident edge scores.

    Each edge is counted at most once per agent/trace.  If no incident edge
    exists, the score is 0.
    """

    scores = sorted((float(score) for score in edge_scores), reverse=True)
    if not scores:
        return 0.0
    k_eff = min(int(k), len(scores))
    return float(sum(scores[:k_eff]) / max(1, k_eff))


def agent_level_auroc(
    agent_scores: dict[str, float],
    attacker_agents: set[str],
) -> float:
    """Compute binary AUROC over agent-level scores."""

    if not agent_scores:
        return 0.0
    labels = [1 if agent in attacker_agents else 0 for agent in agent_scores]
    scores = [agent_scores[agent] for agent in agent_scores]
    return binary_auroc(labels, scores)
