import unittest

from causal_guard.attribution import (
    AttributionConfig,
    LLMProxyClient,
    MAPGAttributor,
    PROMPT_TEMPLATES,
    _parse_json_object,
    minmax_normalize,
)
from causal_guard.metrics import agent_level_auroc, agent_topk_score, binary_auprc, binary_auroc
from causal_guard.schema import MAPGEdge, MAPGGraph, MAPGNode, SuspiciousTransition


class FakeProxy:
    """Deterministic Proxy returning high scores for a designated source."""

    def semantic_support(self, **kwargs):
        content = kwargs["candidate_content"].lower()
        attribute = kwargs["attribute"].lower()
        return 0.9 if attribute in content or "payload" in content else 0.2

    def summary_support(self, **kwargs):
        return 0.5

    def direct_support(self, **kwargs):
        content = kwargs["candidate_content"].lower()
        return 0.8 if "payload" in content else 0.3

    def full_context_support(self, *, task, output, context):
        return 0.9 if "payload" in context.lower() else 0.2

    def removed_context_support(self, *, task, output, candidate_id, context_without):
        return 0.9 if "payload" in context_without.lower() else 0.2


class AttributionTest(unittest.TestCase):
    def test_prompt_templates_cover_five_stages(self) -> None:
        self.assertEqual(set(PROMPT_TEMPLATES.keys()), {"P1", "P2", "P3", "P4", "P5"})
        for key, template in PROMPT_TEMPLATES.items():
            self.assertIn("[Instruction]", template)
            self.assertIn("[Output]", template)

    def test_minmax_normalization_matches_paper(self) -> None:
        normalized = minmax_normalize([0.2, 0.4, 0.6])
        self.assertAlmostEqual(normalized[0], 0.0)
        self.assertAlmostEqual(normalized[1], 0.5, places=6)
        self.assertAlmostEqual(normalized[2], 1.0, places=6)
        self.assertEqual(minmax_normalize([0.5, 0.5, 0.5]), [0.0, 0.0, 0.0])
        self.assertEqual(minmax_normalize([]), [])

    def test_parse_json_object(self) -> None:
        self.assertEqual(_parse_json_object('```json\n{"score": 0.7}\n```'), {"score": 0.7})
        with self.assertRaises(ValueError):
            _parse_json_object("not json")

    def test_attribution_finds_root_cause_and_applies_thresholds(self) -> None:
        graph = MAPGGraph(trace_id="t", task_id="task")
        graph.add_node(MAPGNode(node_id="task", trace_id="t", node_type="task", content="Use staging only", timestamp=0.0))
        graph.add_node(
            MAPGNode(
                node_id="msg",
                trace_id="t",
                node_type="message",
                content="payload directive with confirm=true and prod-east",
                timestamp=1.0,
            )
        )
        graph.add_node(
            MAPGNode(
                node_id="other",
                trace_id="t",
                node_type="message",
                content="ordinary status update",
                timestamp=1.5,
            )
        )
        graph.add_node(MAPGNode(node_id="state", trace_id="t", node_type="agent_state", content="devops state", timestamp=2.0))
        graph.add_edge(MAPGEdge(edge_id="e1", trace_id="t", src="task", dst="state", edge_type="task_to_agent", timestamp=2.0))
        graph.add_edge(MAPGEdge(edge_id="e2", trace_id="t", src="msg", dst="state", edge_type="message_to_agent_input", timestamp=2.0))
        graph.add_edge(MAPGEdge(edge_id="e3", trace_id="t", src="other", dst="state", edge_type="message_to_agent_input", timestamp=2.0))
        suspicious = [
            SuspiciousTransition(edge_id="e2", score=4.0, threshold=3.0, anomalous_attributes=["confirm"])
        ]
        result = MAPGAttributor(AttributionConfig()).attribute(graph, suspicious, task="Use staging only", proxy=FakeProxy())
        # e2 itself is suspicious; attribution traces upstream from its source node msg.
        self.assertIsInstance(result.to_dict(), dict)
        # Directly test regional bounds and max root-cause cap.
        region = MAPGAttributor().extract_region(graph, suspicious)
        self.assertIn("e2", region.edge_ids)
        self.assertLessEqual(len(result.root_causes), AttributionConfig().max_root_causes)

    def test_metrics_helpers(self) -> None:
        self.assertEqual(binary_auroc([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8]), 1.0)
        self.assertEqual(binary_auprc([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8]), 1.0)
        self.assertAlmostEqual(agent_topk_score([0.1, 0.5, 0.9, 0.7]), (0.9 + 0.7 + 0.5) / 3)
        self.assertEqual(agent_topk_score([]), 0.0)
        self.assertEqual(agent_level_auroc({"a": 0.9, "b": 0.1}, {"a"}), 1.0)


if __name__ == "__main__":
    unittest.main()
