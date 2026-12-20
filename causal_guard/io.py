"""JSON/JSONL serialization helpers for runtime events, MAPG graphs, and samples."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator, TypeVar

from causal_guard.schema import MAPGEdge, MAPGGraph, MAPGNode, RuntimeEvent

T = TypeVar("T")


def read_json(path: str | Path) -> object:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, data: object, *, indent: int | None = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=indent)
        handle.write("\n")


def iter_jsonl(path: str | Path) -> Iterator[dict]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")


def load_runtime_events(path: str | Path) -> list[RuntimeEvent]:
    return [RuntimeEvent.from_dict(row) for row in iter_jsonl(path)]


def save_runtime_events(path: str | Path, events: Iterable[RuntimeEvent]) -> None:
    write_jsonl(path, (event.to_dict() for event in events))


def save_mapg(graph: MAPGGraph, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(
        output_dir / f"{graph.trace_id}_nodes.jsonl",
        (node.to_dict() for node in graph.sorted_nodes()),
    )
    write_jsonl(
        output_dir / f"{graph.trace_id}_edges.jsonl",
        (edge.to_dict() for edge in graph.sorted_edges()),
    )
    write_json(
        output_dir / f"{graph.trace_id}_graph.json",
        graph.to_dict(),
        indent=None,
    )


def load_mapg(graph_path: str | Path) -> MAPGGraph:
    return MAPGGraph.from_dict(read_json(graph_path))  # type: ignore[arg-type]


def load_mapg_from_jsonl(
    trace_id: str,
    task_id: str,
    nodes_path: str | Path,
    edges_path: str | Path,
    *,
    metadata: dict | None = None,
) -> MAPGGraph:
    graph = MAPGGraph(trace_id=trace_id, task_id=task_id, metadata=metadata or {})
    for row in iter_jsonl(nodes_path):
        graph.add_node(MAPGNode.from_dict(row))
    for row in iter_jsonl(edges_path):
        graph.add_edge(MAPGEdge.from_dict(row))
    return graph
