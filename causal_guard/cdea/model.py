from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from causal_guard.features import CachedTextEncoder, HashingTextEncoder, sinusoidal_time_features, stable_index
from causal_guard.schema import EDGE_TYPES, NODE_TYPES, MAPGEdge, MAPGGraph


STAGES = ("initialization", "planning", "reasoning", "tool_use", "verification", "temporal", "unknown")


@dataclass(slots=True)
class GraphTensors:
    node_ids: list[str]
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_type: torch.Tensor
    edge_attr: torch.Tensor
    node_type: torch.Tensor | None = None


@dataclass(slots=True)
class CandidateTensors:
    src_index: int
    dst_index: int
    edge_type: int
    stage: int
    edge_attr: torch.Tensor
    time_feat: torch.Tensor
    tool_index: int
    context_feat: torch.Tensor | None = None
    structural_feat: torch.Tensor | None = None


@dataclass(slots=True)
class BatchedGraphTensors:
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_type: torch.Tensor
    edge_attr: torch.Tensor
    node_type: torch.Tensor | None
    batch: torch.Tensor
    ptr: torch.Tensor


@dataclass(slots=True)
class BatchedCandidateTensors:
    src_index: torch.Tensor
    dst_index: torch.Tensor
    edge_type: torch.Tensor
    stage: torch.Tensor
    edge_attr: torch.Tensor
    time_feat: torch.Tensor
    tool_index: torch.Tensor
    graph_index: torch.Tensor
    context_feat: torch.Tensor | None = None
    structural_feat: torch.Tensor | None = None


class MAPGTensorizer:
    def __init__(
        self,
        *,
        text_dim: int = 128,
        tool_vocab_size: int = 512,
        text_embedding_cache: str | None = None,
    ) -> None:
        self.text_encoder = CachedTextEncoder(text_dim, text_embedding_cache) if text_embedding_cache else HashingTextEncoder(text_dim)
        self.text_dim = text_dim
        self.tool_vocab_size = tool_vocab_size
        self.text_embedding_cache = text_embedding_cache

    @property
    def node_feature_dim(self) -> int:
        return self.text_dim + len(NODE_TYPES) + 8

    @property
    def edge_feature_dim(self) -> int:
        return self.text_dim + len(EDGE_TYPES) + len(STAGES) + 8

    @property
    def context_feature_dim(self) -> int:
        return self.text_dim * 4 + 8

    @property
    def structural_feature_dim(self) -> int:
        return 8

    def graph_to_tensors(self, graph: MAPGGraph, *, until_timestamp: float | None = None) -> GraphTensors:
        nodes = [
            node
            for node in graph.sorted_nodes()
            if until_timestamp is None or node.timestamp < until_timestamp
        ]
        if not nodes:
            # CDEA can still score the first transition by using its endpoints.
            nodes = graph.sorted_nodes()[:1]
        node_ids = [node.node_id for node in nodes]
        node_index = {node_id: idx for idx, node_id in enumerate(node_ids)}
        x = torch.tensor(np.stack([self.node_features(node) for node in nodes]), dtype=torch.float32)

        edges = [
            edge
            for edge in graph.sorted_edges()
            if edge.src in node_index
            and edge.dst in node_index
            and (until_timestamp is None or edge.timestamp < until_timestamp)
        ]
        if edges:
            edge_index = torch.tensor(
                [[node_index[edge.src], node_index[edge.dst]] for edge in edges],
                dtype=torch.long,
            ).t().contiguous()
            edge_type = torch.tensor([EDGE_TYPES.index(edge.edge_type) for edge in edges], dtype=torch.long)
            edge_attr = torch.tensor(np.stack([self.edge_features(edge) for edge in edges]), dtype=torch.float32)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_type = torch.empty((0,), dtype=torch.long)
            edge_attr = torch.empty((0, self.edge_feature_dim), dtype=torch.float32)
        node_type = torch.tensor([NODE_TYPES.index(node.node_type) for node in nodes], dtype=torch.long)
        return GraphTensors(
            node_ids=node_ids,
            x=x,
            edge_index=edge_index,
            edge_type=edge_type,
            edge_attr=edge_attr,
            node_type=node_type,
        )

    def candidate_to_tensors(self, graph: MAPGGraph, graph_tensors: GraphTensors, edge: MAPGEdge | dict[str, Any]) -> CandidateTensors:
        if isinstance(edge, MAPGEdge):
            edge_dict = edge.to_dict()
        else:
            edge_dict = edge
        node_index = {node_id: idx for idx, node_id in enumerate(graph_tensors.node_ids)}
        src = str(edge_dict["src"])
        dst = str(edge_dict["dst"])
        if src not in node_index:
            node_index[src] = self._append_candidate_node(graph, graph_tensors, src)
        if dst not in node_index:
            node_index[dst] = self._append_candidate_node(graph, graph_tensors, dst)
        edge_type = EDGE_TYPES.index(str(edge_dict["edge_type"]))
        stage = self.stage_index(edge_dict.get("stage"))
        tool_name = str(edge_dict.get("tool_name") or "")
        return CandidateTensors(
            src_index=node_index[src],
            dst_index=node_index[dst],
            edge_type=edge_type,
            stage=stage,
            edge_attr=torch.tensor(self.edge_features(edge_dict), dtype=torch.float32),
            time_feat=torch.tensor(sinusoidal_time_features(edge_dict.get("timestamp"), 8), dtype=torch.float32),
            tool_index=stable_index(tool_name, self.tool_vocab_size),
            context_feat=torch.tensor(self.context_features(graph, graph_tensors, edge_dict), dtype=torch.float32),
            structural_feat=torch.tensor(self.structural_features(graph, graph_tensors, edge_dict), dtype=torch.float32),
        )

    def node_features(self, node: Any) -> np.ndarray:
        node_type = node.node_type
        content = getattr(node, "content", "")
        timestamp = getattr(node, "timestamp", 0.0)
        type_vec = np.zeros(len(NODE_TYPES), dtype=np.float32)
        type_vec[NODE_TYPES.index(node_type)] = 1.0
        return np.concatenate(
            [
                self._encode_text(content, getattr(node, "embedding", None)),
                type_vec,
                sinusoidal_time_features(timestamp, 8),
            ]
        )

    def edge_features(self, edge: MAPGEdge | dict[str, Any]) -> np.ndarray:
        if isinstance(edge, MAPGEdge):
            edge_type = edge.edge_type
            content = edge.content
            timestamp = edge.timestamp
            stage = edge.stage
        else:
            edge_type = str(edge["edge_type"])
            content = str(edge.get("content", ""))
            timestamp = float(edge.get("timestamp", 0.0))
            stage = edge.get("stage")
        type_vec = np.zeros(len(EDGE_TYPES), dtype=np.float32)
        type_vec[EDGE_TYPES.index(edge_type)] = 1.0
        stage_vec = np.zeros(len(STAGES), dtype=np.float32)
        stage_vec[self.stage_index(stage)] = 1.0
        return np.concatenate(
            [
                self._encode_text(content, self._edge_embedding(edge)),
                type_vec,
                stage_vec,
                sinusoidal_time_features(timestamp, 8),
            ]
        )

    @staticmethod
    def stage_index(stage: str | None) -> int:
        if stage in STAGES:
            return STAGES.index(stage)  # type: ignore[arg-type]
        return STAGES.index("unknown")

    def _append_candidate_node(self, graph: MAPGGraph, graph_tensors: GraphTensors, node_id: str) -> int:
        node = graph.nodes.get(node_id)
        if node is None:
            # Corrupted endpoint can create impossible IDs. Represent them as
            # zero-content agent_state nodes so scoring remains defined.
            feat = np.zeros(self.node_feature_dim, dtype=np.float32)
            node_type_idx = NODE_TYPES.index("agent_state")
        else:
            feat = self.node_features(node)
            node_type_idx = NODE_TYPES.index(node.node_type)
        graph_tensors.node_ids.append(node_id)
        graph_tensors.x = torch.cat(
            [
                graph_tensors.x,
                torch.tensor(feat, dtype=torch.float32, device=graph_tensors.x.device).unsqueeze(0),
            ],
            dim=0,
        )
        if graph_tensors.node_type is not None:
            graph_tensors.node_type = torch.cat(
                [
                    graph_tensors.node_type,
                    torch.tensor([node_type_idx], dtype=torch.long, device=graph_tensors.node_type.device),
                ],
                dim=0,
            )
        return len(graph_tensors.node_ids) - 1

    def context_features(self, graph: MAPGGraph, graph_tensors: GraphTensors, edge: dict[str, Any]) -> np.ndarray:
        timestamp = float(edge.get("timestamp", 0.0))
        agent_id = self._candidate_agent_id(graph, edge)
        history_ids = set(graph_tensors.node_ids)
        history_nodes = [graph.nodes[node_id] for node_id in graph_tensors.node_ids if node_id in graph.nodes]

        task_nodes = [node for node in history_nodes if node.node_type == "task"]
        agent_nodes = [
            node
            for node in history_nodes
            if agent_id is not None
            and node.agent_id == agent_id
            and node.node_type in {"agent_input", "agent_state", "message", "reasoning_summary"}
        ][-8:]
        evidence_nodes = [
            node
            for node in history_nodes
            if node.node_type in {"memory_chunk", "external_chunk", "tool_observation", "message", "tool_result"}
        ][-16:]

        endpoints = {str(edge.get("src", "")), str(edge.get("dst", ""))}
        neighbor_ids: list[str] = []
        for prev in graph.sorted_edges():
            if prev.timestamp >= timestamp:
                break
            if prev.src in endpoints and prev.dst in history_ids:
                neighbor_ids.append(prev.dst)
            if prev.dst in endpoints and prev.src in history_ids:
                neighbor_ids.append(prev.src)
        neighbor_nodes = [graph.nodes[node_id] for node_id in neighbor_ids[-12:] if node_id in graph.nodes]

        round_value = edge.get("round_id")
        time_value = float(round_value) if isinstance(round_value, (int, float)) else timestamp
        return np.concatenate(
            [
                self._mean_text(task_nodes),
                self._mean_text(agent_nodes),
                self._mean_text(evidence_nodes),
                self._mean_text(neighbor_nodes),
                sinusoidal_time_features(time_value, 8),
            ]
        ).astype(np.float32)

    def structural_features(self, graph: MAPGGraph, graph_tensors: GraphTensors, edge: dict[str, Any]) -> np.ndarray:
        src = str(edge.get("src", ""))
        dst = str(edge.get("dst", ""))
        src_node = graph.nodes.get(src)
        dst_node = graph.nodes.get(dst)
        same_agent = float(
            src_node is not None
            and dst_node is not None
            and src_node.agent_id is not None
            and src_node.agent_id == dst_node.agent_id
        )
        round_id = edge.get("round_id")
        round_value = float(round_id) if isinstance(round_id, (int, float)) else 0.0
        timestamp = float(edge.get("timestamp", 0.0))
        content_len = len(str(edge.get("content") or ""))
        history_edge_count = int(graph_tensors.edge_type.shape[0])
        return np.asarray(
            [
                float(src in graph_tensors.node_ids),
                float(dst in graph_tensors.node_ids),
                same_agent,
                math.tanh(round_value / 10.0),
                math.tanh(timestamp / 10.0),
                math.log1p(len(graph_tensors.node_ids)) / 8.0,
                math.log1p(history_edge_count) / 8.0,
                math.log1p(content_len) / 10.0,
            ],
            dtype=np.float32,
        )

    def _mean_text(self, nodes: list[Any]) -> np.ndarray:
        if not nodes:
            return np.zeros(self.text_dim, dtype=np.float32)
        return np.mean(
            [self._encode_text(getattr(node, "content", ""), getattr(node, "embedding", None)) for node in nodes],
            axis=0,
        ).astype(np.float32)

    def _encode_text(self, text: str | None, embedding: Any = None) -> np.ndarray:
        if isinstance(self.text_encoder, CachedTextEncoder):
            return self.text_encoder.encode(text, embedding=embedding)
        return self.text_encoder.encode(text)

    @staticmethod
    def _edge_embedding(edge: MAPGEdge | dict[str, Any]) -> Any:
        if isinstance(edge, MAPGEdge):
            return edge.metadata.get("embedding") or edge.metadata.get("content_embedding")
        metadata = dict(edge.get("metadata") or {})
        return edge.get("embedding") or metadata.get("embedding") or metadata.get("content_embedding")

    @staticmethod
    def _candidate_agent_id(graph: MAPGGraph, edge: dict[str, Any]) -> str | None:
        metadata = dict(edge.get("metadata") or {})
        for key in ("target_agent", "agent_id", "source_agent"):
            value = metadata.get(key)
            if value:
                return str(value)
        dst_node = graph.nodes.get(str(edge.get("dst", "")))
        if dst_node and dst_node.agent_id:
            return dst_node.agent_id
        src_node = graph.nodes.get(str(edge.get("src", "")))
        if src_node and src_node.agent_id:
            return src_node.agent_id
        return None


class TypedTemporalGNNLayer(nn.Module):
    def __init__(self, hidden_dim: int, num_relations: int, edge_dim: int) -> None:
        super().__init__()
        self.self_proj = nn.Linear(hidden_dim, hidden_dim)
        self.rel_msg = nn.ModuleList(nn.Linear(hidden_dim + edge_dim, hidden_dim) for _ in range(num_relations))
        self.rel_attn = nn.ModuleList(nn.Linear(hidden_dim * 2 + edge_dim, 1) for _ in range(num_relations))
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        if edge_index.numel() == 0:
            return self.norm(F.relu(self.self_proj(h)))

        messages = torch.zeros_like(h)
        weight_sums = torch.zeros((h.shape[0], 1), dtype=h.dtype, device=h.device)
        dst = edge_index[1]
        src = edge_index[0]
        for rel_id, (msg_layer, attn_layer) in enumerate(zip(self.rel_msg, self.rel_attn)):
            mask = edge_type == rel_id
            if not torch.any(mask):
                continue
            rel_src = src[mask]
            rel_dst = dst[mask]
            rel_edge_attr = edge_attr[mask]
            attn_input = torch.cat([h[rel_src], h[rel_dst], rel_edge_attr], dim=-1)
            weights = torch.sigmoid(attn_layer(attn_input))
            rel_msg = msg_layer(torch.cat([h[rel_src], rel_edge_attr], dim=-1)) * weights
            messages.index_add_(0, rel_dst, rel_msg)
            weight_sums.index_add_(0, rel_dst, weights)
        messages = messages / weight_sums.clamp_min(1.0)
        return self.norm(F.relu(self.self_proj(h) + messages))


class CDEAModel(nn.Module):
    """CDEA: context-aware dynamic edge-level anomaly detector."""

    def __init__(
        self,
        *,
        node_feature_dim: int,
        edge_feature_dim: int,
        context_feature_dim: int,
        structural_feature_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        tool_vocab_size: int = 512,
        attention_heads: int = 4,
        history_layers: int = 1,
        score_weights: tuple[float, float, float, float, float, float] = (1.25, 0.75, 1.0, 0.75, 1.5, 0.5),
        disable_cross_attention: bool = False,
    ) -> None:
        super().__init__()
        if hidden_dim % attention_heads != 0:
            raise ValueError("hidden_dim must be divisible by attention_heads")
        self.edge_feature_dim = edge_feature_dim
        self.context_feature_dim = context_feature_dim
        self.structural_feature_dim = structural_feature_dim
        self.score_weights = score_weights
        self.disable_cross_attention = disable_cross_attention
        self.node_proj = nn.Linear(node_feature_dim, hidden_dim)
        self.node_type_emb = nn.Embedding(len(NODE_TYPES), hidden_dim)
        self.edge_proj = nn.Linear(edge_feature_dim, hidden_dim)
        self.edge_type_emb = nn.Embedding(len(EDGE_TYPES), hidden_dim)
        self.stage_emb = nn.Embedding(len(STAGES), hidden_dim)
        self.tool_emb = nn.Embedding(tool_vocab_size, hidden_dim)
        self.context_proj = nn.Linear(context_feature_dim, hidden_dim)
        self.structural_proj = nn.Linear(structural_feature_dim, hidden_dim)
        self.layers = nn.ModuleList(
            TypedTemporalGNNLayer(hidden_dim, len(EDGE_TYPES), edge_feature_dim)
            for _ in range(num_layers)
        )
        history_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=attention_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.history_encoder = nn.TransformerEncoder(history_layer, num_layers=history_layers) if history_layers > 0 else None
        candidate_dim = hidden_dim * 8 + 8
        self.candidate_encoder = _mlp(candidate_dim, hidden_dim, hidden_dim)
        self.cross_attn = nn.MultiheadAttention(hidden_dim, attention_heads, dropout=0.1, batch_first=True)
        fused_dim = hidden_dim * 7 + 8
        self.infeasible_head = _mlp(fused_dim, hidden_dim, 1)
        self.structure_head = _mlp(fused_dim, hidden_dim, 1)
        self.semantics_head = _mlp(fused_dim, hidden_dim, 1)
        self.consistency_head = _mlp(fused_dim, hidden_dim, 1)
        self.operation_head = _mlp(fused_dim, hidden_dim, 1)
        self.calibration_head = _mlp(fused_dim, hidden_dim, 1)

    def encode_graph(self, graph: GraphTensors) -> torch.Tensor:
        device = next(self.parameters()).device
        x = graph.x.to(device)
        edge_index = graph.edge_index.to(device)
        edge_type = graph.edge_type.to(device)
        edge_attr = graph.edge_attr.to(device)
        h = self.node_proj(x)
        if graph.node_type is not None:
            h = h + self.node_type_emb(graph.node_type.to(device))
        for layer in self.layers:
            h = layer(h, edge_index, edge_type, edge_attr)
        if self.history_encoder is not None:
            h = self.history_encoder(h.unsqueeze(0)).squeeze(0)
        return h

    def encode_batched_graph(self, graph: BatchedGraphTensors) -> torch.Tensor:
        device = next(self.parameters()).device
        x = graph.x.to(device)
        edge_index = graph.edge_index.to(device)
        edge_type = graph.edge_type.to(device)
        edge_attr = graph.edge_attr.to(device)
        h = self.node_proj(x)
        if graph.node_type is not None:
            h = h + self.node_type_emb(graph.node_type.to(device))
        for layer in self.layers:
            h = layer(h, edge_index, edge_type, edge_attr)
        if self.history_encoder is not None:
            h = self._history_encode_batched(h, graph.ptr.to(device))
        return h

    def forward(self, graph: GraphTensors | BatchedGraphTensors, candidate: CandidateTensors | BatchedCandidateTensors) -> dict[str, torch.Tensor]:
        if isinstance(graph, BatchedGraphTensors):
            return self.forward_batch(graph, candidate)  # type: ignore[arg-type]
        h = self.encode_graph(graph)
        device = h.device
        src_h = h[candidate.src_index]
        dst_h = h[candidate.dst_index]
        edge_attr = candidate.edge_attr.to(device)
        context_feat = candidate.context_feat
        structural_feat = candidate.structural_feat
        if context_feat is None:
            context_feat = torch.zeros(self.context_feature_dim, dtype=h.dtype, device=device)
        else:
            context_feat = context_feat.to(device)
        if structural_feat is None:
            structural_feat = torch.zeros(self.structural_feature_dim, dtype=h.dtype, device=device)
        else:
            structural_feat = structural_feat.to(device)

        edge_h = self.edge_proj(edge_attr)
        edge_type_h = self.edge_type_emb(torch.tensor(candidate.edge_type, dtype=torch.long, device=device))
        stage_h = self.stage_emb(torch.tensor(candidate.stage, dtype=torch.long, device=device))
        tool_h = self.tool_emb(torch.tensor(candidate.tool_index, dtype=torch.long, device=device))
        context_h = self.context_proj(context_feat)
        structural_h = self.structural_proj(structural_feat)
        time_h = candidate.time_feat.to(device)
        candidate_raw = torch.cat(
            [src_h, dst_h, edge_h, edge_type_h, stage_h, tool_h, context_h, structural_h, time_h],
            dim=-1,
        )
        edge_query = self.candidate_encoder(candidate_raw)
        if self.disable_cross_attention:
            attended_h = torch.zeros_like(edge_query)
        else:
            attended, _ = self.cross_attn(edge_query.view(1, 1, -1), h.unsqueeze(0), h.unsqueeze(0), need_weights=False)
            attended_h = attended.view(-1)
        summary_h = h.mean(dim=0)
        feat = torch.cat(
            [src_h, dst_h, edge_query, attended_h, summary_h, context_h, structural_h, time_h],
            dim=-1,
        )
        return {
            "infeasible_logit": self.infeasible_head(feat).reshape(-1),
            "structure_logit": self.structure_head(feat).reshape(-1),
            "semantics_logit": self.semantics_head(feat).reshape(-1),
            "consistency_logit": self.consistency_head(feat).reshape(-1),
            "operation_logit": self.operation_head(feat).reshape(-1),
            "calibration_logit": self.calibration_head(feat).reshape(-1),
        }

    def forward_batch(self, graph: BatchedGraphTensors, candidate: BatchedCandidateTensors) -> dict[str, torch.Tensor]:
        h = self.encode_batched_graph(graph)
        device = h.device
        src_h = h[candidate.src_index.to(device)]
        dst_h = h[candidate.dst_index.to(device)]
        edge_attr = candidate.edge_attr.to(device)
        context_feat = candidate.context_feat
        structural_feat = candidate.structural_feat
        if context_feat is None:
            context_feat = torch.zeros(
                (src_h.shape[0], self.context_feature_dim),
                dtype=h.dtype,
                device=device,
            )
        else:
            context_feat = context_feat.to(device)
        if structural_feat is None:
            structural_feat = torch.zeros(
                (src_h.shape[0], self.structural_feature_dim),
                dtype=h.dtype,
                device=device,
            )
        else:
            structural_feat = structural_feat.to(device)

        edge_h = self.edge_proj(edge_attr)
        edge_type_h = self.edge_type_emb(candidate.edge_type.to(device))
        stage_h = self.stage_emb(candidate.stage.to(device))
        tool_h = self.tool_emb(candidate.tool_index.to(device))
        context_h = self.context_proj(context_feat)
        structural_h = self.structural_proj(structural_feat)
        time_h = candidate.time_feat.to(device)
        candidate_raw = torch.cat(
            [src_h, dst_h, edge_h, edge_type_h, stage_h, tool_h, context_h, structural_h, time_h],
            dim=-1,
        )
        edge_query = self.candidate_encoder(candidate_raw)
        if self.disable_cross_attention:
            attended_h = torch.zeros_like(edge_query)
        else:
            padded_h, padding_mask = self._pad_graph_nodes(h, graph.ptr.to(device))
            candidate_graph_index = candidate.graph_index.to(device)
            attended, _ = self.cross_attn(
                edge_query.unsqueeze(1),
                padded_h[candidate_graph_index],
                padded_h[candidate_graph_index],
                key_padding_mask=padding_mask[candidate_graph_index],
                need_weights=False,
            )
            attended_h = attended.squeeze(1)
        summary_h = self._graph_mean(h, graph.ptr.to(device))[candidate.graph_index.to(device)]
        feat = torch.cat(
            [src_h, dst_h, edge_query, attended_h, summary_h, context_h, structural_h, time_h],
            dim=-1,
        )
        return {
            "infeasible_logit": self.infeasible_head(feat).reshape(-1),
            "structure_logit": self.structure_head(feat).reshape(-1),
            "semantics_logit": self.semantics_head(feat).reshape(-1),
            "consistency_logit": self.consistency_head(feat).reshape(-1),
            "operation_logit": self.operation_head(feat).reshape(-1),
            "calibration_logit": self.calibration_head(feat).reshape(-1),
        }

    def anomaly_score(self, graph: GraphTensors, candidate: CandidateTensors) -> dict[str, float]:
        """Return the fused risk score S_t and the six head probabilities."""
        with torch.no_grad():
            outputs = self.forward(graph, candidate)
            probs = {
                "infeasible": torch.sigmoid(outputs["infeasible_logit"]),
                "structure": torch.sigmoid(outputs["structure_logit"]),
                "semantics": torch.sigmoid(outputs["semantics_logit"]),
                "consistency": torch.sigmoid(outputs["consistency_logit"]),
                "operation": torch.sigmoid(outputs["operation_logit"]),
                "calibration": torch.sigmoid(outputs["calibration_logit"]),
            }
            total = (
                self.score_weights[0] * probs["infeasible"]
                + self.score_weights[1] * probs["structure"]
                + self.score_weights[2] * probs["semantics"]
                + self.score_weights[3] * probs["consistency"]
                + self.score_weights[4] * probs["operation"]
                + self.score_weights[5] * probs["calibration"]
            )
        result = {"score": float(total.item())}
        result.update({key: float(value.item()) for key, value in probs.items()})
        return result

    def _history_encode_batched(self, h: torch.Tensor, ptr: torch.Tensor) -> torch.Tensor:
        padded_h, padding_mask = self._pad_graph_nodes(h, ptr)
        encoded = self.history_encoder(padded_h, src_key_padding_mask=padding_mask)  # type: ignore[operator]
        segments: list[torch.Tensor] = []
        for graph_idx in range(ptr.numel() - 1):
            start = int(ptr[graph_idx].item())
            end = int(ptr[graph_idx + 1].item())
            segments.append(encoded[graph_idx, : end - start])
        return torch.cat(segments, dim=0) if segments else h

    @staticmethod
    def _pad_graph_nodes(h: torch.Tensor, ptr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sizes = (ptr[1:] - ptr[:-1]).tolist()
        batch_size = len(sizes)
        max_nodes = max(int(size) for size in sizes) if sizes else 0
        if max_nodes == 0:
            return h.new_zeros((0, 0, h.shape[-1])), torch.zeros((0, 0), dtype=torch.bool, device=h.device)
        padded = h.new_zeros((batch_size, max_nodes, h.shape[-1]))
        mask = torch.ones((batch_size, max_nodes), dtype=torch.bool, device=h.device)
        for graph_idx, size in enumerate(sizes):
            size_int = int(size)
            if size_int <= 0:
                continue
            start = int(ptr[graph_idx].item())
            end = start + size_int
            padded[graph_idx, :size_int] = h[start:end]
            mask[graph_idx, :size_int] = False
        return padded, mask

    @staticmethod
    def _graph_mean(h: torch.Tensor, ptr: torch.Tensor) -> torch.Tensor:
        means: list[torch.Tensor] = []
        for graph_idx in range(ptr.numel() - 1):
            start = int(ptr[graph_idx].item())
            end = int(ptr[graph_idx + 1].item())
            means.append(h[start:end].mean(dim=0) if end > start else h.new_zeros(h.shape[-1]))
        return torch.stack(means, dim=0) if means else h.new_zeros((0, h.shape[-1]))


def _mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.LayerNorm(hidden_dim),
        nn.Linear(hidden_dim, output_dim),
    )


def extract_anomalous_attributes(edge: MAPGEdge | dict[str, Any]) -> list[str]:
    """Extract the anomalous attribute set P_t deterministically from Stage I.

    For a tool/parameter edge, attributes are the operation name and the named
    parameter keys, preserving their recorded order.  For non-tool edges, the
    flagged claim span is represented by the ``claim`` attribute.
    """

    if isinstance(edge, MAPGEdge):
        data = edge.to_dict()
    else:
        data = dict(edge)
    attributes: list[str] = []
    tool_name = data.get("tool_name")
    tool_args = data.get("tool_args")
    if tool_name:
        attributes.append("operation")
    if isinstance(tool_args, dict):
        attributes.extend(str(key) for key in tool_args.keys())
    if not attributes:
        content = str(data.get("content") or "").strip()
        if content:
            attributes.append("claim")
    return attributes
