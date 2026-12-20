"""Lightweight training loop for CDEA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch

from causal_guard.cdea.losses import CDEALoss, HEAD_NAMES, SCORE_WEIGHTS, build_class_alphas
from causal_guard.cdea.model import CDEAModel, MAPGTensorizer
from causal_guard.dataset import TransitionSample
from causal_guard.schema import MAPGGraph


@dataclass(slots=True)
class TrainingReport:
    losses: list[float]


def _labels_to_tensors(labels: dict, device: str) -> dict[str, torch.Tensor]:
    return {
        head: torch.tensor(float(labels.get(head, 0) or 0), dtype=torch.float32, device=device).unsqueeze(0)
        for head in HEAD_NAMES
    }


def compute_label_alphas(samples: Iterable[TransitionSample]) -> dict[str, float]:
    counts: dict[str, tuple[int, int]] = {}
    labels = list(samples)
    for head in HEAD_NAMES:
        pos = sum(1 for sample in labels if int(sample.labels.get(head, 0) or 0) == 1)
        counts[head] = (pos, max(0, len(labels) - pos))
    return build_class_alphas(counts)


def train_cdea(
    graphs: Iterable[MAPGGraph],
    samples: Iterable[TransitionSample],
    *,
    epochs: int = 5,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    hidden_dim: int = 128,
    num_layers: int = 2,
    device: str = "cpu",
    text_dim: int = 128,
    max_samples: int | None = None,
) -> tuple[CDEAModel, MAPGTensorizer, TrainingReport]:
    """Train CDEA with the paper's multi-task objective.

    This compact reference loop processes one candidate edge per optimization
    step.  The full-scale implementation batches cached graph tensors and uses
    Distributed Data Parallel across two H100 GPUs.
    """

    graph_map = {graph.trace_id: graph for graph in graphs}
    sample_list = list(samples)
    if max_samples is not None:
        sample_list = sample_list[:max_samples]
    if not sample_list:
        raise ValueError("CDEA training requires at least one transition sample")
    tensorizer = MAPGTensorizer(text_dim=text_dim)
    model = CDEAModel(
        node_feature_dim=tensorizer.node_feature_dim,
        edge_feature_dim=tensorizer.edge_feature_dim,
        context_feature_dim=tensorizer.context_feature_dim,
        structural_feature_dim=tensorizer.structural_feature_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        score_weights=SCORE_WEIGHTS,
    ).to(device)
    alphas = compute_label_alphas(sample_list)
    criterion = CDEALoss(alphas=alphas)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    losses: list[float] = []

    for _ in range(max(1, epochs)):
        epoch_loss = 0.0
        used = 0
        for sample in sample_list:
            graph = graph_map.get(sample.trace_id)
            if graph is None:
                continue
            timestamp = float(sample.candidate_edge.get("timestamp", 0.0))
            graph_tensors = tensorizer.graph_to_tensors(graph, until_timestamp=timestamp)
            graph_tensors.x = graph_tensors.x.to(device)
            graph_tensors.edge_index = graph_tensors.edge_index.to(device)
            graph_tensors.edge_type = graph_tensors.edge_type.to(device)
            graph_tensors.edge_attr = graph_tensors.edge_attr.to(device)
            if graph_tensors.node_type is not None:
                graph_tensors.node_type = graph_tensors.node_type.to(device)
            candidate = tensorizer.candidate_to_tensors(graph, graph_tensors, sample.candidate_edge)
            candidate.edge_attr = candidate.edge_attr.to(device)
            candidate.time_feat = candidate.time_feat.to(device)
            if candidate.context_feat is not None:
                candidate.context_feat = candidate.context_feat.to(device)
            if candidate.structural_feat is not None:
                candidate.structural_feat = candidate.structural_feat.to(device)

            outputs = model(graph_tensors, candidate)
            labels = _labels_to_tensors(sample.labels, device)
            # Each sample forms its own single-item ranking group here.
            loss, _parts = criterion(outputs, labels, group_ids=torch.zeros(1, dtype=torch.long, device=device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.detach().item())
            used += 1
        losses.append(epoch_loss / max(1, used))
    return model, tensorizer, TrainingReport(losses=losses)
