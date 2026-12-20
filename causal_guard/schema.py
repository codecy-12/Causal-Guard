from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar


NODE_TYPES: tuple[str, ...] = (
    "task",
    "agent_system_prompt",
    "agent_input",
    "agent_state",
    "message",
    "external_chunk",
    "memory_chunk",
    "tool_observation",
    "reasoning_summary",
    "tool_parameter",
    "tool_call",
    "tool_result",
)

EDGE_TYPES: tuple[str, ...] = (
    "task_to_agent_input",
    "system_prompt_to_agent_input",
    "memory_to_agent_input",
    "observation_to_agent_input",
    "message_to_agent_input",
    "agent_input_to_state",
    "agent_state_to_message",
    "task_to_agent",
    "chunk_to_agent",
    "memory_to_agent",
    "observation_to_agent",
    "agent_to_message",
    "message_to_agent",
    "agent_to_reasoning",
    "reasoning_to_parameter",
    "agent_to_parameter",
    "parameter_to_tool",
    "tool_to_observation",
    "temporal_self",
)

SOURCE_NODE_TYPES: tuple[str, ...] = (
    "task",
    "agent_system_prompt",
    "agent_input",
    "external_chunk",
    "memory_chunk",
    "tool_observation",
    "message",
    "agent_state",
)

ATTACK_TRANSITION_TYPES: tuple[str, ...] = (
    "source_introduction",
    "propagation",
    "unsafe_operation",
)


def _require_known(value: str, known: tuple[str, ...], field_name: str) -> None:
    if value not in known:
        joined = ", ".join(known)
        raise ValueError(f"Unknown {field_name} {value!r}; expected one of: {joined}")


@dataclass(slots=True)
class RuntimeEvent:
    """A raw runtime event emitted by an LLM-MAS execution hook."""

    trace_id: str
    task_id: str
    event_type: str
    timestamp: float
    round_id: int | None = None
    agent_id: str | None = None
    source: str | None = None
    target: str | None = None
    content: str = ""
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "task_id": self.task_id,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "round_id": self.round_id,
            "agent_id": self.agent_id,
            "source": self.source,
            "target": self.target,
            "content": self.content,
            "tool_name": self.tool_name,
            "tool_args": self.tool_args,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RuntimeEvent":
        return cls(
            trace_id=str(data["trace_id"]),
            task_id=str(data.get("task_id", data["trace_id"])),
            event_type=str(data["event_type"]),
            timestamp=float(data.get("timestamp", 0.0)),
            round_id=data.get("round_id"),
            agent_id=data.get("agent_id"),
            source=data.get("source"),
            target=data.get("target"),
            content=str(data.get("content", "")),
            tool_name=data.get("tool_name"),
            tool_args=data.get("tool_args"),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(slots=True)
class MAPGNode:
    """A typed runtime entity in a Multi-Agent Provenance Graph."""

    node_id: str
    trace_id: str
    node_type: str
    content: str = ""
    timestamp: float = 0.0
    agent_id: str | None = None
    round_id: int | None = None
    embedding: list[float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    known_types: ClassVar[tuple[str, ...]] = NODE_TYPES

    def __post_init__(self) -> None:
        _require_known(self.node_type, self.known_types, "node_type")

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "trace_id": self.trace_id,
            "node_type": self.node_type,
            "content": self.content,
            "timestamp": self.timestamp,
            "agent_id": self.agent_id,
            "round_id": self.round_id,
            "embedding": self.embedding,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MAPGNode":
        return cls(
            node_id=str(data["node_id"]),
            trace_id=str(data["trace_id"]),
            node_type=str(data["node_type"]),
            content=str(data.get("content", "")),
            timestamp=float(data.get("timestamp", 0.0)),
            agent_id=data.get("agent_id"),
            round_id=data.get("round_id"),
            embedding=data.get("embedding"),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(slots=True)
class MAPGEdge:
    """A provenance transition between two MAPG nodes."""

    edge_id: str
    trace_id: str
    src: str
    dst: str
    edge_type: str
    timestamp: float = 0.0
    round_id: int | None = None
    content: str = ""
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    stage: str | None = None
    labels: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    known_types: ClassVar[tuple[str, ...]] = EDGE_TYPES

    def __post_init__(self) -> None:
        _require_known(self.edge_type, self.known_types, "edge_type")

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "trace_id": self.trace_id,
            "src": self.src,
            "dst": self.dst,
            "edge_type": self.edge_type,
            "timestamp": self.timestamp,
            "round_id": self.round_id,
            "content": self.content,
            "tool_name": self.tool_name,
            "tool_args": self.tool_args,
            "stage": self.stage,
            "labels": self.labels,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MAPGEdge":
        return cls(
            edge_id=str(data["edge_id"]),
            trace_id=str(data["trace_id"]),
            src=str(data["src"]),
            dst=str(data["dst"]),
            edge_type=str(data["edge_type"]),
            timestamp=float(data.get("timestamp", 0.0)),
            round_id=data.get("round_id"),
            content=str(data.get("content", "")),
            tool_name=data.get("tool_name"),
            tool_args=data.get("tool_args"),
            stage=data.get("stage"),
            labels=dict(data.get("labels", {})),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(slots=True)
class MAPGGraph:
    """A full trace-level MAPG."""

    trace_id: str
    task_id: str
    nodes: dict[str, MAPGNode] = field(default_factory=dict)
    edges: dict[str, MAPGEdge] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_node(self, node: MAPGNode) -> None:
        if node.node_id in self.nodes:
            raise ValueError(f"Duplicate node_id: {node.node_id}")
        self.nodes[node.node_id] = node

    def add_edge(self, edge: MAPGEdge) -> None:
        if edge.edge_id in self.edges:
            raise ValueError(f"Duplicate edge_id: {edge.edge_id}")
        if edge.src not in self.nodes:
            raise KeyError(f"Edge source not found: {edge.src}")
        if edge.dst not in self.nodes:
            raise KeyError(f"Edge destination not found: {edge.dst}")
        self.edges[edge.edge_id] = edge

    def sorted_nodes(self) -> list[MAPGNode]:
        return sorted(self.nodes.values(), key=lambda n: (n.timestamp, n.node_id))

    def sorted_edges(self) -> list[MAPGEdge]:
        return sorted(self.edges.values(), key=lambda e: (e.timestamp, e.edge_id))

    def upstream_edges(self, node_id: str) -> list[MAPGEdge]:
        return [edge for edge in self.edges.values() if edge.dst == node_id]

    def downstream_edges(self, node_id: str) -> list[MAPGEdge]:
        return [edge for edge in self.edges.values() if edge.src == node_id]

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "task_id": self.task_id,
            "nodes": [node.to_dict() for node in self.sorted_nodes()],
            "edges": [edge.to_dict() for edge in self.sorted_edges()],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MAPGGraph":
        graph = cls(
            trace_id=str(data["trace_id"]),
            task_id=str(data.get("task_id", data["trace_id"])),
            metadata=dict(data.get("metadata", {})),
        )
        for node_data in data.get("nodes", []):
            graph.add_node(MAPGNode.from_dict(node_data))
        for edge_data in data.get("edges", []):
            graph.add_edge(MAPGEdge.from_dict(edge_data))
        return graph


@dataclass(slots=True)
class SuspiciousTransition:
    edge_id: str
    score: float
    threshold: float | None = None
    reason: str | None = None
    anomalous_attributes: list[str] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "score": self.score,
            "threshold": self.threshold,
            "reason": self.reason,
            "anomalous_attributes": list(self.anomalous_attributes),
            "scores": self.scores,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SuspiciousTransition":
        return cls(
            edge_id=str(data["edge_id"]),
            score=float(data["score"]),
            threshold=data.get("threshold"),
            reason=data.get("reason"),
            anomalous_attributes=list(data.get("anomalous_attributes", [])),
            scores=dict(data.get("scores", {})),
        )
