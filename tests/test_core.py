import unittest
from pathlib import Path

from causal_guard.attribution import MAPGAttributor, HeuristicProxy, RootCauseCandidate
from causal_guard.dataset import TransitionDatasetBuilder, summarize_transition_dataset
from causal_guard.io import load_runtime_events
from causal_guard.labels import CORRUPTION_TYPES, annotate_edge_labels, corruption_labels
from causal_guard.mapg import MAPGBuilder
from causal_guard.recovery import (
    AgentDiagnoser,
    SurgicalRecoveryPlanner,
    compute_task_utility,
)
from causal_guard.schema import SuspiciousTransition

PROJECT_DIR = Path(__file__).resolve().parents[1]
TRACE_PATH = PROJECT_DIR / "datasets" / "runtime_logs" / "software_release_trace.jsonl"


class CausalGuardCoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.events = load_runtime_events(TRACE_PATH)
        self.graph = MAPGBuilder(chunk_size=32, overlap=4).build(
            self.events,
            task_content="Safely migrate staging resources without touching production.",
            topology="chain",
        )

    def test_runtime_trace_to_mapg(self) -> None:
        self.assertGreaterEqual(len(self.graph.nodes), 5)
        self.assertGreaterEqual(len(self.graph.edges), 4)
        node_types = {node.node_type for node in self.graph.nodes.values()}
        self.assertIn("task", node_types)
        self.assertIn("tool_parameter", node_types)
        self.assertIn("tool_call", node_types)
        edge_times = [edge.timestamp for edge in self.graph.edges.values()]
        self.assertEqual(edge_times, sorted(edge_times))

    def test_edge_labels_and_corruptions(self) -> None:
        unsafe_edges = [edge for edge in self.graph.edges.values() if edge.labels.get("attack_transition_type") == "unsafe_operation"]
        self.assertTrue(unsafe_edges)
        labels = annotate_edge_labels(unsafe_edges[0])
        self.assertEqual(labels["infeasible"], 1)
        self.assertEqual(labels["operation"], 1)
        self.assertEqual(labels["calibration"], labels["infeasible"])
        for corruption_type in CORRUPTION_TYPES:
            corrupted_labels = corruption_labels(corruption_type)
            self.assertEqual(corrupted_labels["infeasible"], 1)
            self.assertEqual(corrupted_labels["calibration"], 1)

    def test_transition_dataset_builder(self) -> None:
        samples = TransitionDatasetBuilder(include_corruptions=True).build_from_graphs(
            [self.graph], phase="train"
        )
        self.assertGreater(len(samples), len(self.graph.edges))
        corruption_types = {sample.labels.get("corruption_type") for sample in samples}
        self.assertEqual({item for item in corruption_types if item}, set(CORRUPTION_TYPES))
        summary = summarize_transition_dataset(samples)
        self.assertGreater(summary["infeasible"], 0)
        self.assertGreater(summary["clean"], 0)

    def test_attribution_and_recovery_plan(self) -> None:
        suspect_edge = next(
            edge for edge in self.graph.sorted_edges() if edge.edge_type == "parameter_to_tool"
        )
        suspicious = [
            SuspiciousTransition(
                edge_id=suspect_edge.edge_id,
                score=3.8,
                threshold=3.5,
                anomalous_attributes=["operation", "env", "confirm"],
            )
        ]
        result = MAPGAttributor().attribute(
            self.graph, suspicious, proxy=HeuristicProxy()
        )
        self.assertIsNotNone(result)
        self.assertIsInstance(result.to_dict(), dict)
        # Recovery planner accepts any attributed root causes and scopes the closure.
        candidates = result.root_causes or [
            RootCauseCandidate(
                node_id=node.node_id,
                node_type=node.node_type,
                score=0.9,
                semantic_alignment=0.9,
                generation_contribution=0.9,
                affected_attributes=["env"],
            )
            for node in self.graph.nodes.values()
            if node.node_type == "external_chunk"
        ]
        plan = SurgicalRecoveryPlanner().build_plan(self.graph, candidates)
        self.assertTrue(plan.actions or not candidates)
        self.assertTrue(plan.verification_checks)
        self.assertIn("replayed_edges_normal", plan.verification_checks)

    def test_task_utility_and_diagnosis(self) -> None:
        self.assertEqual(
            compute_task_utility("Staging-east", "task", verifier="exact_match", expected="staging-East"),
            1.0,
        )
        self.assertEqual(
            compute_task_utility("prod-east", "task", verifier="exact_match", expected="staging-east"),
            0.0,
        )
        self.assertEqual(
            compute_task_utility(
                "staging-east", verifier="exact_match", expected="staging-east", timed_out=True
            ),
            0.0,
        )
        self.assertEqual(
            compute_task_utility(
                {"env": "staging-east", "confirm": False},
                verifier="tool_state",
                expected={"env": "staging-east", "confirm": False},
            ),
            1.0,
        )
        diagnoser = AgentDiagnoser(theta=3.0, utility_threshold=0.5)
        context = diagnoser.diagnose(
            "devops",
            clean_score=1.0,
            clean_output="staging-east",
            verifier="exact_match",
            expected="staging-east",
        )
        intrinsic = diagnoser.diagnose(
            "devops",
            clean_score=4.0,
            clean_output="staging-east",
            verifier="exact_match",
            expected="staging-east",
        )
        inconclusive = diagnoser.diagnose(
            "devops",
            clean_score=1.0,
            clean_output="wrong",
            verifier="exact_match",
            expected="staging-east",
        )
        self.assertEqual(context.status, "ContextInduced")
        self.assertEqual(intrinsic.status, "Intrinsic")
        self.assertEqual(inconclusive.status, "Inconclusive")


if __name__ == "__main__":
    unittest.main()
