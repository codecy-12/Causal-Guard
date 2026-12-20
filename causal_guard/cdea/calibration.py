"""Validation-only threshold calibration and online Stage II detection."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Iterable

from causal_guard.cdea.model import CDEAModel, MAPGTensorizer, extract_anomalous_attributes
from causal_guard.dataset import TransitionSample
from causal_guard.schema import MAPGEdge, MAPGGraph, SuspiciousTransition


def stratum_key(edge_type: str, stage: str | None) -> str:
    return f"{edge_type}|{stage or 'unknown'}"


def _empirical_quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return float(ordered[index])


def _recall_threshold(positives: list[float], target_recall: float) -> float | None:
    if not positives:
        return None
    ordered = sorted(positives, reverse=True)
    k = max(1, int(math.ceil(target_recall * len(ordered))))
    return float(ordered[min(k - 1, len(ordered) - 1)])


def _score_sample(
    model: CDEAModel,
    tensorizer: MAPGTensorizer,
    graph: MAPGGraph,
    candidate_edge: dict[str, Any],
    device: str,
) -> dict[str, float]:
    timestamp = float(candidate_edge.get("timestamp", 0.0))
    graph_tensors = tensorizer.graph_to_tensors(graph, until_timestamp=timestamp)
    # Move tensors to the model device when needed.
    graph_tensors.x = graph_tensors.x.to(device)
    graph_tensors.edge_index = graph_tensors.edge_index.to(device)
    graph_tensors.edge_type = graph_tensors.edge_type.to(device)
    graph_tensors.edge_attr = graph_tensors.edge_attr.to(device)
    if graph_tensors.node_type is not None:
        graph_tensors.node_type = graph_tensors.node_type.to(device)
    candidate = tensorizer.candidate_to_tensors(graph, graph_tensors, candidate_edge)
    candidate.edge_attr = candidate.edge_attr.to(device)
    candidate.time_feat = candidate.time_feat.to(device)
    if candidate.context_feat is not None:
        candidate.context_feat = candidate.context_feat.to(device)
    if candidate.structural_feat is not None:
        candidate.structural_feat = candidate.structural_feat.to(device)
    return model.anomaly_score(graph_tensors, candidate)


def calibrate_thresholds(
    model: CDEAModel,
    tensorizer: MAPGTensorizer,
    graphs: Iterable[MAPGGraph],
    samples: Iterable[TransitionSample],
    *,
    target_recall: float = 0.90,
    high_precision_quantile: float = 0.99,
    device: str = "cpu",
) -> dict[str, Any]:
    """Calibrate thresholds on validation fused scores per relation/phase stratum."""

    graph_map = {graph.trace_id: graph for graph in graphs}
    model.eval()
    model.to(device)
    clean_scores: dict[str, list[float]] = defaultdict(list)
    positive_scores: dict[str, list[float]] = defaultdict(list)
    all_clean: list[float] = []
    all_positive: list[float] = []
    for sample in samples:
        graph = graph_map.get(sample.trace_id)
        if graph is None:
            continue
        scores = _score_sample(model, tensorizer, graph, sample.candidate_edge, device)
        score = float(scores["score"])
        edge_type = str(sample.candidate_edge.get("edge_type", "unknown"))
        stage = sample.candidate_edge.get("stage")
        key = stratum_key(edge_type, stage)
        if int(sample.labels.get("infeasible", 0) or 0) == 1:
            positive_scores[key].append(score)
            all_positive.append(score)
        else:
            clean_scores[key].append(score)
            all_clean.append(score)

    keys = sorted(set(clean_scores) | set(positive_scores))
    recall_policy: dict[str, float] = {}
    precision_policy: dict[str, float] = {}
    global_recall = _recall_threshold(all_positive, target_recall)
    global_precision = _empirical_quantile(all_clean, high_precision_quantile)
    for key in keys:
        recall_policy[key] = (
            _recall_threshold(positive_scores.get(key, []), target_recall)
            if positive_scores.get(key)
            else float(global_recall if global_recall is not None else 0.0)
        )
        if clean_scores.get(key):
            precision_policy[key] = _empirical_quantile(clean_scores[key], high_precision_quantile)
        else:
            precision_policy[key] = float(global_precision)
    return {
        "target_recall": float(target_recall),
        "high_precision_quantile": float(high_precision_quantile),
        "policies": {
            "recall_90": recall_policy,
            "high_precision": precision_policy,
        },
        "default": {
            "recall_90": float(global_recall if global_recall is not None else 0.0),
            "high_precision": float(global_precision),
        },
    }


def threshold_for(
    thresholds: dict[str, Any],
    edge_type: str,
    stage: str | None,
    policy: str = "recall_90",
) -> float:
    key = stratum_key(edge_type, stage)
    policies = thresholds.get("policies", thresholds)
    policy_map = policies.get(policy, {})
    if key in policy_map:
        return float(policy_map[key])
    # Fall back to edge type ignoring stage.
    for candidate_key, value in policy_map.items():
        if candidate_key.split("|", 1)[0] == edge_type:
            return float(value)
    default = thresholds.get("default", {})
    if isinstance(default, dict):
        return float(default.get(policy, 0.0))
    return float(default or 0.0)


def score_edge(
    model: CDEAModel,
    tensorizer: MAPGTensorizer,
    graph: MAPGGraph,
    edge: MAPGEdge,
    *,
    device: str = "cpu",
) -> dict[str, float]:
    return _score_sample(model, tensorizer, graph, edge.to_dict(), device)


def detect_suspicious_edges(
    model: CDEAModel,
    tensorizer: MAPGTensorizer,
    graph: MAPGGraph,
    thresholds: dict[str, Any],
    *,
    policy: str = "recall_90",
    device: str = "cpu",
) -> list[SuspiciousTransition]:
    """Run Stage II online scoring and return edges with ``S_t >= theta``."""

    model.eval()
    model.to(device)
    suspicious: list[SuspiciousTransition] = []
    for edge in graph.sorted_edges():
        scores = score_edge(model, tensorizer, graph, edge, device=device)
        threshold = threshold_for(thresholds, edge.edge_type, edge.stage, policy=policy)
        if float(scores["score"]) >= threshold:
            suspicious.append(
                SuspiciousTransition(
                    edge_id=edge.edge_id,
                    score=float(scores["score"]),
                    threshold=threshold,
                    reason=f"{edge.edge_type} score >= calibrated threshold",
                    anomalous_attributes=extract_anomalous_attributes(edge),
                    scores={key: value for key, value in scores.items() if key != "score"},
                )
            )
    return suspicious
