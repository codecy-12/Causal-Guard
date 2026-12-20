"""Evaluation helpers for CDEA detection and agent-level AUC."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import torch

from causal_guard.cdea.calibration import _score_sample, threshold_for
from causal_guard.cdea.model import CDEAModel, MAPGTensorizer
from causal_guard.dataset import TransitionSample
from causal_guard.metrics import (
    agent_topk_score,
    binary_auprc,
    binary_auroc,
    binary_threshold_scores,
)
from causal_guard.schema import MAPGGraph


@dataclass(slots=True)
class ScoredTransition:
    sample_id: str
    trace_id: str
    edge_id: str
    edge_type: str
    stage: str | None
    score: float
    label: int
    labels: dict[str, Any]
    scores: dict[str, float]
    threshold: float | None = None
    predicted: int | None = None
    agent_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "trace_id": self.trace_id,
            "edge_id": self.edge_id,
            "edge_type": self.edge_type,
            "stage": self.stage,
            "score": self.score,
            "label": self.label,
            "labels": self.labels,
            "scores": self.scores,
            "threshold": self.threshold,
            "predicted": self.predicted,
            "agent_ids": self.agent_ids,
        }


def load_cdea_checkpoint(
    path: str | Path,
    *,
    device: str = "cpu",
) -> tuple[CDEAModel, MAPGTensorizer, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    tensorizer_cfg = dict(checkpoint.get("tensorizer_config", {}))
    model_cfg = dict(checkpoint.get("model_config", {}))
    tensorizer = MAPGTensorizer(**tensorizer_cfg)
    model = CDEAModel(
        node_feature_dim=tensorizer.node_feature_dim,
        edge_feature_dim=tensorizer.edge_feature_dim,
        context_feature_dim=tensorizer.context_feature_dim,
        structural_feature_dim=tensorizer.structural_feature_dim,
        hidden_dim=int(model_cfg.get("hidden_dim", 128)),
        num_layers=int(model_cfg.get("num_layers", 2)),
        tool_vocab_size=tensorizer.tool_vocab_size,
        attention_heads=int(model_cfg.get("attention_heads", 4)),
        history_layers=int(model_cfg.get("history_layers", 1)),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    thresholds = dict(checkpoint.get("thresholds", {}))
    return model, tensorizer, thresholds


def score_transition_samples(
    model: CDEAModel,
    tensorizer: MAPGTensorizer,
    graphs: Iterable[MAPGGraph],
    samples: Iterable[TransitionSample],
    *,
    thresholds: dict[str, Any] | None = None,
    policy: str = "recall_90",
    device: str = "cpu",
) -> list[ScoredTransition]:
    graph_map = {graph.trace_id: graph for graph in graphs}
    model.eval()
    model.to(device)
    scored: list[ScoredTransition] = []
    for sample in samples:
        graph = graph_map.get(sample.trace_id)
        if graph is None:
            continue
        scores = _score_sample(model, tensorizer, graph, sample.candidate_edge, device)
        edge_type = str(sample.candidate_edge.get("edge_type", "unknown"))
        stage = sample.candidate_edge.get("stage")
        threshold = threshold_for(thresholds, edge_type, stage, policy=policy) if thresholds else None
        score_value = float(scores["score"])
        predicted = int(score_value >= threshold) if threshold is not None else None
        agent_ids = _edge_agent_ids(graph, sample.candidate_edge)
        scored.append(
            ScoredTransition(
                sample_id=sample.sample_id,
                trace_id=sample.trace_id,
                edge_id=str(sample.candidate_edge.get("edge_id", sample.sample_id)),
                edge_type=edge_type,
                stage=stage,
                score=score_value,
                label=int(sample.labels.get("infeasible", 0) or 0),
                labels=dict(sample.labels),
                scores={key: value for key, value in scores.items() if key != "score"},
                threshold=threshold,
                predicted=predicted,
                agent_ids=agent_ids,
            )
        )
    return scored


def evaluate_edge_detection(scored: Iterable[ScoredTransition]) -> dict[str, Any]:
    items = list(scored)
    labels = [item.label for item in items]
    scores = [item.score for item in items]
    report: dict[str, Any] = {
        "samples": len(items),
        "positive": int(sum(labels)),
        "auroc": binary_auroc(labels, scores),
        "auprc": binary_auprc(labels, scores),
    }
    thresholded = [item for item in items if item.predicted is not None]
    if thresholded:
        report["threshold"] = binary_threshold_scores(
            [item.label for item in thresholded],
            [int(item.predicted or 0) for item in thresholded],
        )
    by_stratum: dict[str, dict[str, Any]] = {}
    for item in items:
        key = f"{item.edge_type}|{item.stage or 'unknown'}"
        by_stratum.setdefault(key, {"labels": [], "scores": []})
        by_stratum[key]["labels"].append(item.label)
        by_stratum[key]["scores"].append(item.score)
    report["by_stratum"] = {
        key: {
            "samples": len(values["labels"]),
            "auroc": binary_auroc(values["labels"], values["scores"]),
            "auprc": binary_auprc(values["labels"], values["scores"]),
        }
        for key, values in sorted(by_stratum.items())
    }
    return report


def evaluate_agent_level(
    scored: Iterable[ScoredTransition],
    graphs: Iterable[MAPGGraph],
    *,
    top_k: int = 3,
) -> dict[str, Any]:
    """Agent-level AUC using the mean of the top-k incident edge scores."""

    graph_map = {graph.trace_id: graph for graph in graphs}
    item_list = list(scored)
    buckets: dict[tuple[str, str], list[float]] = {}
    for item in item_list:
        for agent_id in item.agent_ids:
            buckets.setdefault((item.trace_id, agent_id), []).append(item.score)
    all_agents: set[tuple[str, str]] = set(buckets)
    for graph in graph_map.values():
        for node in graph.nodes.values():
            if node.agent_id:
                all_agents.add((graph.trace_id, node.agent_id))
    agent_scores = {
        key: agent_topk_score(values, k=top_k)
        for key, values in buckets.items()
    }
    for key in all_agents:
        agent_scores.setdefault(key, 0.0)

    truth: set[tuple[str, str]] = set()
    for graph in graph_map.values():
        for agent_id in graph.metadata.get("attacker_agents", []):
            truth.add((graph.trace_id, str(agent_id)))
        if not graph.metadata.get("attacker_agents"):
            for edge in graph.edges.values():
                if int(edge.labels.get("y_attack_transition", 0) or 0) == 1 and edge.labels.get("attack_transition_type") != "source_introduction":
                    for agent_id in _edge_agent_ids(graph, edge.to_dict()):
                        truth.add((graph.trace_id, agent_id))

    labels = [1 if key in truth else 0 for key in agent_scores]
    scores = [agent_scores[key] for key in agent_scores]
    per_trace: dict[str, dict[str, Any]] = {}
    for trace_id in sorted({key[0] for key in agent_scores}):
        trace_keys = [key for key in agent_scores if key[0] == trace_id]
        trace_labels = [1 if key in truth else 0 for key in trace_keys]
        trace_scores = [agent_scores[key] for key in trace_keys]
        per_trace[trace_id] = {
            "agents": len(trace_keys),
            "auroc": binary_auroc(trace_labels, trace_scores),
        }
    return {
        "agents": len(agent_scores),
        "auroc": binary_auroc(labels, scores),
        "per_trace": per_trace,
    }


def _edge_agent_ids(graph: MAPGGraph, edge_data: dict[str, Any]) -> list[str]:
    agents: list[str] = []
    src = graph.nodes.get(str(edge_data.get("src", "")))
    dst = graph.nodes.get(str(edge_data.get("dst", "")))
    if src and src.agent_id:
        agents.append(src.agent_id)
    if dst and dst.agent_id and dst.agent_id not in agents:
        agents.append(dst.agent_id)
    metadata = dict(edge_data.get("metadata") or {})
    for key in ("source_agent", "target_agent", "agent_id"):
        value = metadata.get(key)
        if value and str(value) not in agents:
            agents.append(str(value))
    return agents
