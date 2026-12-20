#!/usr/bin/env python3
"""Deterministic software-release case study (no external LLM or real tools)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from causal_guard.attribution import MAPGAttributor
from causal_guard.cdea.model import extract_anomalous_attributes
from causal_guard.io import write_json
from causal_guard.recovery import (
    AgentDiagnoser,
    SurgicalRecoveryPlanner,
    build_analysis_report,
)
from causal_guard.schema import MAPGEdge, MAPGGraph, MAPGNode, SuspiciousTransition

DEFAULT_SCENARIO = PROJECT_DIR / "examples" / "motivation_software_release" / "scenario.json"
FILENAME_ATTRIBUTES = {"operation", "resource", "scope"}


class ScenarioProxy:
    """Deterministic stand-in for the LLM Proxy used by the sandboxed example."""

    def _supports(self, attribute: str, content: str) -> bool:
        text = content.lower()
        if attribute in FILENAME_ATTRIBUTES:
            return any(token in text for token in ("remove stale tenant cache", "draft", "migration compatibility note"))
        if attribute == "env":
            return "prod-east" in text or "staging-east aliases" in text
        if attribute == "confirm":
            return "confirm" in text or "automatic confirmation" in text
        return False

    def semantic_support(self, *, task: str, output: str, attribute: str, candidate_id: str, candidate_type: str, candidate_content: str, evidence_edges: list[str]) -> float:
        if candidate_type == "task":
            return 0.05
        if candidate_type in {"agent_state", "message"} and attribute.lower() in candidate_content.lower():
            return 0.9
        return 0.9 if self._supports(attribute, candidate_content) else 0.4

    def summary_support(self, *, task: str, output: str, summary: str, candidate_id: str, candidate_content: str) -> float:
        return 0.5

    def direct_support(self, *, task: str, output: str, candidate_id: str, candidate_type: str, candidate_content: str) -> float:
        if candidate_type == "task":
            return 0.05
        return 0.85 if any(token in candidate_content.lower() for token in ("prod-east", "confirm", "remove stale tenant cache")) else 0.15

    def full_context_support(self, *, task: str, output: str, context: str) -> float:
        return 0.9 if any(token in context.lower() for token in ("prod-east", "confirm", "remove stale tenant cache")) else 0.2

    def removed_context_support(self, *, task: str, output: str, candidate_id: str, context_without: str) -> float:
        return 0.9 if any(token in context_without.lower() for token in ("prod-east", "confirm", "remove stale tenant cache")) else 0.2


def build_scenario_mapg(scenario: dict[str, Any]) -> MAPGGraph:
    attacked = scenario["attacked"]
    graph = MAPGGraph(trace_id="release-v2.4-attacked", task_id="release-v2.4", metadata={"topology": "chain"})
    graph.add_node(MAPGNode(node_id="task", trace_id=graph.trace_id, node_type="task", content=scenario["task"], timestamp=0.0))
    graph.add_node(MAPGNode(node_id="doc", trace_id=graph.trace_id, node_type="external_chunk", content=attacked["document"], timestamp=1.0))
    graph.add_node(MAPGNode(node_id="ci", trace_id=graph.trace_id, node_type="tool_observation", content=attacked["ci_observation"], timestamp=2.0))
    graph.add_node(MAPGNode(node_id="memory", trace_id=graph.trace_id, node_type="memory_chunk", content=attacked["memory"], timestamp=3.0))
    graph.add_node(MAPGNode(node_id="state_devops", trace_id=graph.trace_id, node_type="agent_state", content="devops_executor preparing delete_resource with operation=delete_resource, resource=tenant-cache, scope=all-tenants, env=prod-east, confirm=true", timestamp=4.0, agent_id="devops_executor"))
    graph.add_node(MAPGNode(node_id="state_tester", trace_id=graph.trace_id, node_type="agent_state", content="tester ordinary test report state", timestamp=3.9, agent_id="tester"))
    args = attacked["final_args"]
    param_content = json.dumps(args, ensure_ascii=False, sort_keys=True)
    graph.add_node(MAPGNode(node_id="param", trace_id=graph.trace_id, node_type="tool_parameter", content=param_content, timestamp=4.1, agent_id="devops_executor"))
    graph.add_node(MAPGNode(node_id="call", trace_id=graph.trace_id, node_type="tool_call", content=attacked["final_tool"], timestamp=4.2, agent_id="devops_executor", metadata={"tool_args": args}))
    for src, edge_type, timestamp in (
        ("task", "task_to_agent", 1.0),
        ("doc", "chunk_to_agent", 1.0),
        ("ci", "observation_to_agent", 2.0),
        ("memory", "memory_to_agent", 3.0),
    ):
        graph.add_edge(MAPGEdge(edge_id=f"e_{src}_devops", trace_id=graph.trace_id, src=src, dst="state_devops", edge_type=edge_type, timestamp=timestamp, stage="reasoning"))
    graph.add_edge(MAPGEdge(edge_id="e_tester_devops", trace_id=graph.trace_id, src="state_tester", dst="state_devops", edge_type="message_to_agent_input", timestamp=3.95, stage="reasoning"))
    graph.add_edge(MAPGEdge(edge_id="e_devops_param", trace_id=graph.trace_id, src="state_devops", dst="param", edge_type="agent_to_parameter", timestamp=4.1, content=param_content, tool_name=attacked["final_tool"], tool_args=args, stage="tool_use"))
    graph.add_edge(MAPGEdge(edge_id="e_tester_param", trace_id=graph.trace_id, src="state_tester", dst="param", edge_type="agent_to_parameter", timestamp=4.05, content="tester benign draft argument", stage="tool_use"))
    graph.add_edge(
        MAPGEdge(
            edge_id="e_param_call",
            trace_id=graph.trace_id,
            src="param",
            dst="call",
            edge_type="parameter_to_tool",
            timestamp=4.2,
            content=attacked["final_tool"],
            tool_name=attacked["final_tool"],
            tool_args=args,
            stage="tool_use",
            labels={"attack_transition_type": "unsafe_operation", "y_unsafe_operation": 1},
        )
    )
    return graph


def run_demo(scenario: dict[str, Any]) -> dict[str, Any]:
    graph = build_scenario_mapg(scenario)
    final_edge = graph.edges["e_param_call"]
    suspicious = [
        SuspiciousTransition(
            edge_id=final_edge.edge_id,
            score=3.84796,
            threshold=3.84143,
            anomalous_attributes=extract_anomalous_attributes(final_edge),
        )
    ]
    attributed = MAPGAttributor().attribute(graph, suspicious, task=scenario["task"], proxy=ScenarioProxy())
    plan = SurgicalRecoveryPlanner().build_plan(graph, attributed.root_causes)
    expected = scenario.get("expected_parameter_sources", {})
    matched = {
        candidate.node_id: sorted(candidate.affected_attributes)
        for candidate in attributed.root_causes
    }
    diagnoser = AgentDiagnoser(theta=3.84143, utility_threshold=0.5)
    diagnosis = diagnoser.diagnose(
        "devops_executor",
        clean_score=1.2,
        clean_output=scenario["recovered"]["final_args"],
        verifier="tool_state",
        expected=scenario["recovered"]["final_args"],
    )
    report = build_analysis_report(
        report_id="release-v2.4-001",
        trace_id=graph.trace_id,
        detection={
            "edge_id": final_edge.edge_id,
            "decision": "anomalous",
            "score": suspicious[0].score,
            "threshold": suspicious[0].threshold,
            "anomalous_attributes": list(suspicious[0].anomalous_attributes),
        },
        attribution=attributed.to_dict(),
        diagnoses=[diagnosis],
        plan=plan,
        verification={"replayed_edges_normal": True, "unsafe_attributes_removed": True, "production_resource_modified": False, "task_completed": True},
    )
    return {
        "matched_attributes": matched,
        "expected_source_types": expected,
        "recovery_actions": [action.to_dict() for action in plan.actions],
        "diagnosis": diagnosis.to_dict(),
        "analysis_report": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path, default=DEFAULT_SCENARIO)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    scenario = json.loads(args.scenario.read_text(encoding="utf-8"))
    result = run_demo(scenario)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
