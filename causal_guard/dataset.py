"""Transition dataset construction for CDEA training and evaluation."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from causal_guard.io import iter_jsonl, load_mapg, write_jsonl
from causal_guard.labels import (
    CORRUPTION_TYPES,
    annotate_edge_labels,
    corrupt_edge,
    corruption_labels,
)
from causal_guard.schema import MAPGEdge, MAPGGraph


@dataclass(slots=True)
class TransitionSample:
    sample_id: str
    trace_id: str
    task_id: str
    topology: str | None
    attack_type: str | None
    phase: str
    candidate_edge: dict[str, Any]
    labels: dict[str, Any]
    history_node_ids: list[str]
    history_edge_ids: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "trace_id": self.trace_id,
            "task_id": self.task_id,
            "topology": self.topology,
            "attack_type": self.attack_type,
            "phase": self.phase,
            "candidate_edge": self.candidate_edge,
            "labels": self.labels,
            "history_node_ids": self.history_node_ids,
            "history_edge_ids": self.history_edge_ids,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TransitionSample":
        return cls(
            sample_id=str(data["sample_id"]),
            trace_id=str(data["trace_id"]),
            task_id=str(data.get("task_id", data["trace_id"])),
            topology=data.get("topology"),
            attack_type=data.get("attack_type"),
            phase=str(data.get("phase", "train")),
            candidate_edge=dict(data["candidate_edge"]),
            labels=dict(data.get("labels", {})),
            history_node_ids=list(data.get("history_node_ids", [])),
            history_edge_ids=list(data.get("history_edge_ids", [])),
        )


class TransitionDatasetBuilder:
    """Build candidate-edge samples and controlled positives from MAPGs."""

    def __init__(self, *, include_corruptions: bool = True, rng_seed: int = 7) -> None:
        self.include_corruptions = include_corruptions
        self.rng = random.Random(rng_seed)

    def build_from_graphs(
        self,
        graphs: Iterable[MAPGGraph],
        *,
        phase: str = "train",
    ) -> list[TransitionSample]:
        samples: list[TransitionSample] = []
        index = 0
        for graph in graphs:
            for edge in graph.sorted_edges():
                labels = annotate_edge_labels(edge)
                labels["source_introduction"] = int(
                    str(edge.labels.get("attack_transition_type") or "") == "source_introduction"
                    or int(edge.labels.get("y_source_intro", 0) or 0) == 1
                )
                samples.append(self._sample_from_edge(graph, edge, index, phase, labels))
                index += 1
                if (
                    self.include_corruptions
                    and labels["infeasible"] == 0
                    and not labels["source_introduction"]
                ):
                    for corruption_type in CORRUPTION_TYPES:
                        corrupted = corrupt_edge(graph, edge, corruption_type)
                        corrupted_labels = corruption_labels(corruption_type)
                        corrupted_labels["source_introduction"] = 0
                        corrupted_labels["corruption_type"] = corruption_type
                        samples.append(
                            self._sample_from_edge(graph, corrupted, index, phase, corrupted_labels)
                        )
                        index += 1
        return samples

    def _sample_from_edge(
        self,
        graph: MAPGGraph,
        edge: MAPGEdge,
        index: int,
        phase: str,
        labels: dict[str, Any],
    ) -> TransitionSample:
        history_nodes = [node.node_id for node in graph.sorted_nodes() if node.timestamp < edge.timestamp]
        history_edges = [
            candidate.edge_id
            for candidate in graph.sorted_edges()
            if candidate.timestamp < edge.timestamp and candidate.edge_id != edge.edge_id
        ]
        candidate = edge.to_dict()
        candidate.pop("labels", None)
        return TransitionSample(
            sample_id=f"s_{index:08d}",
            trace_id=graph.trace_id,
            task_id=graph.task_id,
            topology=graph.metadata.get("topology"),
            attack_type=graph.metadata.get("attack_type"),
            phase=phase,
            candidate_edge=candidate,
            labels=dict(labels),
            history_node_ids=history_nodes,
            history_edge_ids=history_edges,
        )


def load_transition_samples(path: str | Path) -> list[TransitionSample]:
    return [TransitionSample.from_dict(row) for row in iter_jsonl(path)]


def save_transition_samples(path: str | Path, samples: Iterable[TransitionSample]) -> None:
    write_jsonl(path, (sample.to_dict() for sample in samples))


def build_dataset_from_mapg_dir(
    mapg_dir: str | Path,
    output_path: str | Path,
    *,
    phase: str = "train",
    include_corruptions: bool = True,
    limit: int | None = None,
) -> list[TransitionSample]:
    graph_paths = sorted(Path(mapg_dir).glob("*_graph.json"))
    if limit is not None:
        graph_paths = graph_paths[:limit]
    graphs = [load_mapg(path) for path in graph_paths]
    samples = TransitionDatasetBuilder(include_corruptions=include_corruptions).build_from_graphs(
        graphs, phase=phase
    )
    save_transition_samples(output_path, samples)
    return samples


def summarize_transition_dataset(samples: Iterable[TransitionSample]) -> dict[str, Any]:
    samples = list(samples)
    positives = sum(int(sample.labels.get("infeasible", 0) or 0) for sample in samples)
    by_edge_type: dict[str, int] = {}
    for sample in samples:
        edge_type = str(sample.candidate_edge.get("edge_type", "unknown"))
        by_edge_type[edge_type] = by_edge_type.get(edge_type, 0) + 1
    return {
        "samples": len(samples),
        "infeasible": positives,
        "clean": len(samples) - positives,
        "source_introduction": sum(int(sample.labels.get("source_introduction", 0) or 0) for sample in samples),
        "corruptions": {
            key: sum(1 for sample in samples if sample.labels.get("corruption_type") == key)
            for key in CORRUPTION_TYPES
        },
        "by_edge_type": dict(sorted(by_edge_type.items())),
    }
