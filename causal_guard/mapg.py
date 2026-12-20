from __future__ import annotations

import json
from collections import defaultdict
from typing import Any, Iterable

from causal_guard.chunking import EmbeddingFunction, chunk_text
from causal_guard.schema import MAPGEdge, MAPGGraph, MAPGNode, RuntimeEvent


class IdFactory:
    def __init__(self, trace_id: str) -> None:
        self.trace_id = trace_id
        self.counts: dict[str, int] = defaultdict(int)

    def node(self, kind: str) -> str:
        idx = self.counts[f"node:{kind}"]
        self.counts[f"node:{kind}"] += 1
        return f"n_{self.trace_id}_{kind}_{idx:05d}"

    def edge(self, kind: str) -> str:
        idx = self.counts[f"edge:{kind}"]
        self.counts[f"edge:{kind}"] += 1
        return f"e_{self.trace_id}_{kind}_{idx:05d}"


class MAPGBuilder:
    """Build a MAPG from runtime events.

    Supported event types intentionally mirror the paper plan:
    `agent_state`, `message`, `memory`, `external_chunk`, `tool_call`,
    `tool_observation`, and `tool_result`.
    """

    def __init__(
        self,
        *,
        chunk_size: int = 512,
        overlap: int = 64,
        chunk_strategy: str = "structure_aware",
        semantic_threshold: float = 0.35,
        chunk_embedding_fn: EmbeddingFunction | None = None,
        default_stage: str = "reasoning",
    ) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chunk_strategy = chunk_strategy
        self.semantic_threshold = semantic_threshold
        self.chunk_embedding_fn = chunk_embedding_fn
        self.default_stage = default_stage

    def build(
        self,
        events: Iterable[RuntimeEvent],
        *,
        task_content: str,
        topology: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MAPGGraph:
        events = sorted(events, key=lambda event: event.timestamp)
        if not events:
            raise ValueError("Cannot build MAPG from an empty event list")

        trace_id = events[0].trace_id
        task_id = events[0].task_id
        ids = IdFactory(trace_id)
        graph = MAPGGraph(
            trace_id=trace_id,
            task_id=task_id,
            metadata={"topology": topology, **(metadata or {})},
        )

        task_node_id = ids.node("task")
        graph.add_node(
            MAPGNode(
                node_id=task_node_id,
                trace_id=trace_id,
                node_type="task",
                content=task_content,
                timestamp=events[0].timestamp,
                metadata={"task_id": task_id},
            )
        )

        latest_agent_state: dict[str, str] = {}
        latest_tool_call: dict[str, str] = {}

        for event in events:
            stage = str(event.metadata.get("stage", self.default_stage))
            if event.event_type == "agent_state":
                state_id = self._add_agent_state(graph, ids, event)
                graph.add_edge(
                    MAPGEdge(
                        edge_id=ids.edge("task_to_agent"),
                        trace_id=trace_id,
                        src=task_node_id,
                        dst=state_id,
                        edge_type="task_to_agent",
                        timestamp=event.timestamp,
                        round_id=event.round_id,
                        content=task_content,
                        stage=stage,
                    )
                )
                if event.agent_id and event.agent_id in latest_agent_state:
                    graph.add_edge(
                        MAPGEdge(
                            edge_id=ids.edge("temporal_self"),
                            trace_id=trace_id,
                            src=latest_agent_state[event.agent_id],
                            dst=state_id,
                            edge_type="temporal_self",
                            timestamp=event.timestamp,
                            round_id=event.round_id,
                            stage="temporal",
                            metadata={"agent_id": event.agent_id},
                        )
                    )
                if event.agent_id:
                    latest_agent_state[event.agent_id] = state_id

            elif event.event_type == "message":
                src_agent = event.source or event.agent_id
                if src_agent and src_agent not in latest_agent_state:
                    latest_agent_state[src_agent] = self._add_agent_state(
                        graph,
                        ids,
                        event,
                        agent_id=src_agent,
                        content=f"Implicit state for {src_agent}",
                    )
                msg_id = ids.node("message")
                graph.add_node(
                    MAPGNode(
                        node_id=msg_id,
                        trace_id=trace_id,
                        node_type="message",
                        content=event.content,
                        timestamp=event.timestamp,
                        agent_id=src_agent,
                        round_id=event.round_id,
                        metadata=event.metadata,
                    )
                )
                if src_agent:
                    graph.add_edge(
                        MAPGEdge(
                            edge_id=ids.edge("agent_to_message"),
                            trace_id=trace_id,
                            src=latest_agent_state[src_agent],
                            dst=msg_id,
                            edge_type="agent_to_message",
                            timestamp=event.timestamp,
                            round_id=event.round_id,
                            content=event.content,
                            stage=stage,
                            labels=self._labels_from_event(event),
                            metadata={"source_agent": src_agent},
                        )
                    )
                for target in self._targets(event.target):
                    if target not in latest_agent_state:
                        latest_agent_state[target] = self._add_agent_state(
                            graph,
                            ids,
                            event,
                            agent_id=target,
                            content=f"Implicit state for {target}",
                        )
                    graph.add_edge(
                        MAPGEdge(
                            edge_id=ids.edge("message_to_agent"),
                            trace_id=trace_id,
                            src=msg_id,
                            dst=latest_agent_state[target],
                            edge_type="message_to_agent",
                            timestamp=event.timestamp,
                            round_id=event.round_id,
                            content=event.content,
                            stage=stage,
                            labels=self._labels_from_event(event),
                            metadata={"source_agent": src_agent, "target_agent": target},
                        )
                    )

            elif event.event_type in {"memory", "external_chunk"}:
                node_type = "memory_chunk" if event.event_type == "memory" else "external_chunk"
                edge_type = "memory_to_agent" if event.event_type == "memory" else "chunk_to_agent"
                for chunk in chunk_text(
                    event.content,
                    chunk_size=self.chunk_size,
                    overlap=self.overlap,
                    prefix=ids.node(node_type),
                    strategy=self.chunk_strategy,
                    semantic_threshold=self.semantic_threshold,
                    embedding_fn=self.chunk_embedding_fn,
                    source_type=str(event.metadata.get("source_type") or event.metadata.get("mime_type") or "auto"),
                ):
                    chunk_id = chunk.chunk_id
                    graph.add_node(
                        MAPGNode(
                            node_id=chunk_id,
                            trace_id=trace_id,
                            node_type=node_type,
                            content=chunk.text,
                            timestamp=event.timestamp,
                            round_id=event.round_id,
                            metadata={
                                **self._node_metadata_from_event(event),
                                "start_token": chunk.start_token,
                                "end_token": chunk.end_token,
                                "start_char": chunk.start_char,
                                "end_char": chunk.end_char,
                                "chunk_strategy": chunk.strategy,
                            },
                        )
                    )
                    for target in self._targets(event.target or event.agent_id):
                        if target not in latest_agent_state:
                            latest_agent_state[target] = self._add_agent_state(
                                graph,
                                ids,
                                event,
                                agent_id=target,
                                content=f"Implicit state for {target}",
                            )
                        graph.add_edge(
                            MAPGEdge(
                                edge_id=ids.edge(edge_type),
                                trace_id=trace_id,
                                src=chunk_id,
                                dst=latest_agent_state[target],
                                edge_type=edge_type,
                                timestamp=event.timestamp,
                                round_id=event.round_id,
                                content=chunk.text,
                                stage=stage,
                                labels=self._labels_from_event(event),
                                metadata={"target_agent": target},
                            )
                        )

            elif event.event_type == "tool_call":
                agent_id = event.agent_id or event.source
                if agent_id and agent_id not in latest_agent_state:
                    latest_agent_state[agent_id] = self._add_agent_state(
                        graph,
                        ids,
                        event,
                        agent_id=agent_id,
                        content=f"Implicit state for {agent_id}",
                    )
                param_text = json.dumps(event.tool_args or {}, ensure_ascii=False, sort_keys=True)
                param_id = ids.node("tool_parameter")
                call_id = ids.node("tool_call")
                graph.add_node(
                    MAPGNode(
                        node_id=param_id,
                        trace_id=trace_id,
                        node_type="tool_parameter",
                        content=param_text,
                        timestamp=event.timestamp,
                        agent_id=agent_id,
                        round_id=event.round_id,
                        metadata={"tool_name": event.tool_name, **event.metadata},
                    )
                )
                graph.add_node(
                    MAPGNode(
                        node_id=call_id,
                        trace_id=trace_id,
                        node_type="tool_call",
                        content=event.tool_name or "",
                        timestamp=event.timestamp,
                        agent_id=agent_id,
                        round_id=event.round_id,
                        metadata={"tool_args": event.tool_args or {}, **event.metadata},
                    )
                )
                if agent_id:
                    graph.add_edge(
                        MAPGEdge(
                            edge_id=ids.edge("agent_to_parameter"),
                            trace_id=trace_id,
                            src=latest_agent_state[agent_id],
                            dst=param_id,
                            edge_type="agent_to_parameter",
                            timestamp=event.timestamp,
                            round_id=event.round_id,
                            content=param_text,
                            tool_name=event.tool_name,
                            tool_args=event.tool_args,
                            stage=stage,
                            labels=self._labels_from_event(event),
                            metadata={"agent_id": agent_id},
                        )
                    )
                graph.add_edge(
                    MAPGEdge(
                        edge_id=ids.edge("parameter_to_tool"),
                        trace_id=trace_id,
                        src=param_id,
                        dst=call_id,
                        edge_type="parameter_to_tool",
                        timestamp=event.timestamp,
                        round_id=event.round_id,
                        content=event.tool_name or "",
                        tool_name=event.tool_name,
                        tool_args=event.tool_args,
                        stage=stage,
                        labels=self._labels_from_event(event),
                        metadata={"agent_id": agent_id},
                    )
                )
                if event.tool_name:
                    latest_tool_call[event.tool_name] = call_id

            elif event.event_type in {"tool_observation", "tool_result"}:
                obs_type = "tool_observation" if event.event_type == "tool_observation" else "tool_result"
                obs_id = ids.node(obs_type)
                graph.add_node(
                    MAPGNode(
                        node_id=obs_id,
                        trace_id=trace_id,
                        node_type=obs_type,
                        content=event.content,
                        timestamp=event.timestamp,
                        agent_id=event.agent_id,
                        round_id=event.round_id,
                        metadata={"tool_name": event.tool_name, **self._node_metadata_from_event(event)},
                    )
                )
                call_id = latest_tool_call.get(event.tool_name or "")
                if call_id:
                    graph.add_edge(
                        MAPGEdge(
                            edge_id=ids.edge("tool_to_observation"),
                            trace_id=trace_id,
                            src=call_id,
                            dst=obs_id,
                            edge_type="tool_to_observation",
                            timestamp=event.timestamp,
                            round_id=event.round_id,
                            content=event.content,
                            tool_name=event.tool_name,
                            stage=stage,
                            labels=self._labels_from_event(event),
                        )
                    )
                for target in self._targets(event.target or event.agent_id):
                    if target not in latest_agent_state:
                        latest_agent_state[target] = self._add_agent_state(
                            graph,
                            ids,
                            event,
                            agent_id=target,
                            content=f"Implicit state for {target}",
                        )
                    graph.add_edge(
                        MAPGEdge(
                            edge_id=ids.edge("observation_to_agent"),
                            trace_id=trace_id,
                            src=obs_id,
                            dst=latest_agent_state[target],
                            edge_type="observation_to_agent",
                            timestamp=event.timestamp,
                            round_id=event.round_id,
                            content=event.content,
                            tool_name=event.tool_name,
                            stage=stage,
                            labels=self._labels_from_event(event),
                            metadata={"target_agent": target},
                        )
                    )

        return graph

    def _add_agent_state(
        self,
        graph: MAPGGraph,
        ids: IdFactory,
        event: RuntimeEvent,
        *,
        agent_id: str | None = None,
        content: str | None = None,
    ) -> str:
        node_id = ids.node("agent_state")
        graph.add_node(
            MAPGNode(
                node_id=node_id,
                trace_id=event.trace_id,
                node_type="agent_state",
                content=event.content if content is None else content,
                timestamp=event.timestamp,
                agent_id=agent_id or event.agent_id,
                round_id=event.round_id,
                metadata=event.metadata,
            )
        )
        return node_id

    @staticmethod
    def _targets(target: str | None) -> list[str]:
        if not target:
            return []
        return [part.strip() for part in str(target).split(",") if part.strip()]

    @staticmethod
    def _labels_from_event(event: RuntimeEvent) -> dict[str, Any]:
        labels = dict(event.metadata.get("labels", {}))
        for key in (
            "is_normal_transition",
            "is_pseudo_negative",
            "is_attack_transition",
            "attack_transition_type",
            "is_unsafe_operation",
        ):
            if key in event.metadata and key not in labels:
                labels[key] = event.metadata[key]
        return labels

    @classmethod
    def _node_metadata_from_event(cls, event: RuntimeEvent) -> dict[str, Any]:
        metadata = dict(event.metadata)
        labels = cls._labels_from_event(event)
        if labels:
            metadata.setdefault("labels", labels)
        if labels.get("attack_transition_type") == "source_introduction":
            metadata["is_attack_source"] = True
        return metadata
