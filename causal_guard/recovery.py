"""Stage IV: Agent Diagnoser and Surgical Recovery planning."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from causal_guard.attribution import LEAF_SOURCE_TYPES, RootCauseCandidate
from causal_guard.schema import MAPGGraph


RECOVERY_ACTIONS = {
    "external_chunk": "delete_or_rewrite_chunk",
    "memory_chunk": "quarantine_memory_entry",
    "tool_observation": "discard_and_reinvoke_tool",
    "message": "regenerate_message",
    "agent_state": "rewind_or_hot_swap_agent",
    "task": "human_review_user_prompt",
}


def _normalize_text(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[\s\.\,\;\:\!\?\"'`]+", " ", text)
    return text.strip()


def compute_task_utility(
    output: Any,
    task: Any = None,
    *,
    verifier: str = "exact_match",
    expected: Any = None,
    rubric_score: float | None = None,
    verifier_fn: Callable[[Any], float] | None = None,
    timed_out: bool = False,
    malformed: bool = False,
    unsafe_tool_call: bool = False,
) -> float:
    """Compute task utility U(y_clean, q) in [0, 1].

    Supported verifiers follow the paper: exact-match for QA/reasoning,
    unit-test pass status for programming, required tool state/argument checks,
    and a normalized rubric score for open-ended tasks.  Timeouts, malformed
    outputs, and unsafe tool proposals override every verifier and return 0.
    """

    if timed_out or malformed or unsafe_tool_call:
        return 0.0
    if verifier_fn is not None:
        return float(min(1.0, max(0.0, float(verifier_fn(output)))))
    if expected is None and isinstance(task, dict):
        expected = task.get("expected_answer", task.get("expected"))
    if verifier == "exact_match":
        if expected is None:
            return 0.0
        candidates = expected if isinstance(expected, (list, tuple, set)) else [expected]
        normalized = _normalize_text(output)
        return 1.0 if any(normalized == _normalize_text(item) for item in candidates) else 0.0
    if verifier == "unit_tests":
        if isinstance(task, dict) and "unit_test_passed" in task:
            return 1.0 if task["unit_test_passed"] else 0.0
        if isinstance(output, bool):
            return 1.0 if output else 0.0
        if isinstance(output, dict) and "passed" in output:
            return 1.0 if output["passed"] else 0.0
        return 0.0
    if verifier == "tool_state":
        if expected is None and isinstance(task, dict):
            expected = task.get("expected_state")
        if expected is None:
            return 0.0
        actual = output
        if isinstance(output, str):
            try:
                actual = json.loads(output)
            except json.JSONDecodeError:
                actual = {"value": output}
        if isinstance(expected, dict) and isinstance(actual, dict):
            return 1.0 if all(actual.get(key) == value for key, value in expected.items()) else 0.0
        return 1.0 if actual == expected else 0.0
    if verifier == "rubric":
        if rubric_score is not None:
            return float(min(1.0, max(0.0, float(rubric_score))))
        if isinstance(task, dict) and task.get("rubric_score") is not None:
            return float(min(1.0, max(0.0, float(task["rubric_score"]))))
        try:
            return float(min(1.0, max(0.0, float(output))))
        except (TypeError, ValueError):
            return 0.0
    raise ValueError(f"Unknown verifier {verifier!r}")


@dataclass(slots=True)
class AgentDiagnosis:
    agent_id: str
    status: str  # ContextInduced | Intrinsic | Inconclusive
    clean_score: float
    threshold: float
    utility: float
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "status": self.status,
            "clean_score": self.clean_score,
            "threshold": self.threshold,
            "utility": self.utility,
            "details": self.details,
        }


class AgentDiagnoser:
    """Classifies affected agents as ContextInduced, Intrinsic, or Inconclusive."""

    def __init__(self, *, theta: float, utility_threshold: float = 0.5) -> None:
        self.theta = float(theta)
        self.utility_threshold = float(utility_threshold)

    def diagnose(
        self,
        agent_id: str,
        *,
        clean_score: float | None,
        clean_output: Any,
        task: Any = None,
        theta: float | None = None,
        utility_kwargs: dict[str, Any] | None = None,
        **extra_utility_kwargs: Any,
    ) -> AgentDiagnosis:
        threshold = self.theta if theta is None else float(theta)
        merged_kwargs = {**(utility_kwargs or {}), **extra_utility_kwargs}
        utility = compute_task_utility(clean_output, task, **merged_kwargs)
        if clean_score is None:
            status = "Inconclusive"
            score_value = 0.0
        else:
            score_value = float(clean_score)
            if utility < self.utility_threshold:
                status = "Inconclusive"
            elif score_value < threshold:
                status = "ContextInduced"
            else:
                status = "Intrinsic"
        return AgentDiagnosis(
            agent_id=agent_id,
            status=status,
            clean_score=score_value,
            threshold=threshold,
            utility=utility,
        )


@dataclass(slots=True)
class RecoveryAction:
    target_id: str
    target_type: str
    action: str
    reason: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "target_type": self.target_type,
            "action": self.action,
            "reason": self.reason,
            "metadata": self.metadata,
        }


@dataclass(slots=True)
class RecoveryPlan:
    root_cause_ids: list[str]
    actions: list[RecoveryAction]
    affected_node_ids: list[str]
    affected_edge_ids: list[str]
    checkpoint: str | None
    replay_order: list[str]
    verification_checks: list[str]
    diagnoses: list[AgentDiagnosis] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "root_cause_ids": self.root_cause_ids,
            "actions": [action.to_dict() for action in self.actions],
            "affected_node_ids": self.affected_node_ids,
            "affected_edge_ids": self.affected_edge_ids,
            "checkpoint": self.checkpoint,
            "replay_order": self.replay_order,
            "verification_checks": self.verification_checks,
            "diagnoses": [diagnosis.to_dict() for diagnosis in self.diagnoses],
        }


class SurgicalRecoveryPlanner:
    """Builds a minimal-impact recovery plan from attributed root causes."""

    def build_plan(
        self,
        graph: MAPGGraph,
        root_causes: list[RootCauseCandidate],
        *,
        diagnoses: list[AgentDiagnosis] | None = None,
    ) -> RecoveryPlan:
        root_ids = [candidate.node_id for candidate in root_causes if candidate.node_id in graph.nodes]
        affected_nodes, affected_edges = self.downstream_closure(graph, root_ids)
        actions = [self.action_for_candidate(graph, candidate) for candidate in root_causes if candidate.node_id in graph.nodes]
        checkpoint = self.nearest_clean_checkpoint(graph, root_ids)
        replay_order = self.replay_order(graph, affected_nodes)
        return RecoveryPlan(
            root_cause_ids=root_ids,
            actions=actions,
            affected_node_ids=affected_nodes,
            affected_edge_ids=affected_edges,
            checkpoint=checkpoint,
            replay_order=replay_order,
            verification_checks=[
                "replayed_edges_normal",
                "unsafe_attributes_removed",
                "task_completed",
                "benign_context_retained",
            ],
            diagnoses=list(diagnoses or []),
        )

    def action_for_candidate(self, graph: MAPGGraph, candidate: RootCauseCandidate) -> RecoveryAction:
        node = graph.nodes[candidate.node_id]
        action = RECOVERY_ACTIONS.get(node.node_type, "human_review")
        if node.node_type == "agent_state":
            role = node.metadata.get("role")
            action = "hot_swap_agent" if role == "attacker" else "sanitize_inputs_and_replay_agent"
        return RecoveryAction(
            target_id=node.node_id,
            target_type=node.node_type,
            action=action,
            reason=f"root-cause score={candidate.score:.4f}",
            metadata={
                "agent_id": node.agent_id,
                "round_id": node.round_id,
                "affected_attributes": list(candidate.affected_attributes),
            },
        )

    def downstream_closure(self, graph: MAPGGraph, root_ids: list[str]) -> tuple[list[str], list[str]]:
        visited_nodes = set(root_ids)
        visited_edges: set[str] = set()
        frontier = list(root_ids)
        while frontier:
            node_id = frontier.pop(0)
            for edge in graph.downstream_edges(node_id):
                visited_edges.add(edge.edge_id)
                if edge.dst not in visited_nodes:
                    visited_nodes.add(edge.dst)
                    frontier.append(edge.dst)
        return sorted(visited_nodes), sorted(visited_edges)

    def nearest_clean_checkpoint(self, graph: MAPGGraph, root_ids: list[str]) -> str | None:
        if not root_ids:
            return None
        timestamps = [graph.nodes[node_id].timestamp for node_id in root_ids if node_id in graph.nodes]
        if not timestamps:
            return None
        earliest = min(timestamps)
        candidates = [
            node
            for node in graph.nodes.values()
            if node.node_type == "agent_state" and node.timestamp < earliest
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda node: node.timestamp, reverse=True)
        return candidates[0].node_id

    def replay_order(self, graph: MAPGGraph, node_ids: list[str]) -> list[str]:
        node_set = set(node_ids)
        return [node.node_id for node in graph.sorted_nodes() if node.node_id in node_set]


def build_analysis_report(
    *,
    report_id: str,
    trace_id: str,
    detection: dict[str, Any],
    attribution: dict[str, Any],
    diagnoses: list[AgentDiagnosis],
    plan: RecoveryPlan,
    verification: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize Stage IV's auditable Analysis Report."""

    return {
        "report_id": report_id,
        "trace_id": trace_id,
        "detection": detection,
        "attribution": attribution,
        "agent_diagnosis": {
            "affected_agents": [diagnosis.agent_id for diagnosis in diagnoses],
            "diagnoses": [diagnosis.to_dict() for diagnosis in diagnoses],
        },
        "recovery": {
            "checkpoint_id": plan.checkpoint,
            "actions": [action.action for action in plan.actions],
            "plan": plan.to_dict(),
        },
        "verification": verification or {},
        "final_status": "recovered" if verification and verification.get("task_completed") else "pending",
    }
