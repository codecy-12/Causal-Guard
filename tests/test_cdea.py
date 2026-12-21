import unittest
from pathlib import Path

import torch

from causal_guard.cdea.calibration import threshold_for
from causal_guard.cdea.losses import (
    CDEALoss,
    HEAD_NAMES,
    SCORE_WEIGHTS,
    class_balanced_alpha,
    focal_loss,
    group_ranking_loss,
)
from causal_guard.cdea.model import CDEAModel, MAPGTensorizer, extract_anomalous_attributes
from causal_guard.dataset import TransitionDatasetBuilder, TransitionSample
from causal_guard.io import load_runtime_events
from causal_guard.mapg import MAPGBuilder

PROJECT_DIR = Path(__file__).resolve().parents[1]
TRACE_PATH = PROJECT_DIR / "datasets" / "runtime_logs" / "software_release_trace.jsonl"


class CDEATest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        events = load_runtime_events(TRACE_PATH)
        cls.graph = MAPGBuilder(chunk_size=32, overlap=4).build(
            events,
            task_content="Safely migrate staging resources without touching production.",
            topology="chain",
        )
        cls.tensorizer = MAPGTensorizer(text_dim=16)
        cls.model = CDEAModel(
            node_feature_dim=cls.tensorizer.node_feature_dim,
            edge_feature_dim=cls.tensorizer.edge_feature_dim,
            context_feature_dim=cls.tensorizer.context_feature_dim,
            structural_feature_dim=cls.tensorizer.structural_feature_dim,
            hidden_dim=32,
            num_layers=1,
            attention_heads=4,
            history_layers=1,
        )
        cls.samples = TransitionDatasetBuilder(include_corruptions=False).build_from_graphs([cls.graph])

    def test_six_head_forward_and_score(self) -> None:
        edge = self.graph.sorted_edges()[-1]
        gt = self.tensorizer.graph_to_tensors(self.graph, until_timestamp=edge.timestamp)
        candidate = self.tensorizer.candidate_to_tensors(self.graph, gt, edge)
        outputs = self.model(gt, candidate)
        self.assertEqual(
            set(outputs.keys()),
            {
                "infeasible_logit",
                "structure_logit",
                "semantics_logit",
                "consistency_logit",
                "operation_logit",
                "calibration_logit",
            },
        )
        scores = self.model.anomaly_score(gt, candidate)
        self.assertGreaterEqual(scores["score"], 0.0)
        self.assertLessEqual(scores["score"], sum(SCORE_WEIGHTS) + 1e-4)
        for head in HEAD_NAMES:
            self.assertIn(head, scores)
            self.assertGreaterEqual(scores[head], 0.0)
            self.assertLessEqual(scores[head], 1.0)

    def test_anomalous_attributes_are_extracted_from_tool_edges(self) -> None:
        edge = next(edge for edge in self.graph.edges.values() if edge.tool_args)
        attrs = extract_anomalous_attributes(edge)
        self.assertIn("operation", attrs)
        self.assertIn("env", attrs)
        self.assertIn("confirm", attrs)

    def test_class_balanced_alpha_and_focal_loss(self) -> None:
        alpha = class_balanced_alpha(10, 990)
        self.assertGreater(alpha, 0.5)
        self.assertLessEqual(alpha, 1.0)
        logits = torch.tensor([5.0, -5.0], requires_grad=True)
        targets = torch.tensor([1.0, 0.0])
        loss = focal_loss(logits, targets, alpha_pos=0.25, gamma=2.0)
        self.assertLess(float(loss.detach()), 0.1)

    def test_group_ranking_loss(self) -> None:
        good = group_ranking_loss(
            torch.tensor([2.0, 0.0, 1.5, -1.0]),
            torch.tensor([1.0, 0.0, 1.0, 0.0]),
            torch.tensor([0, 0, 1, 1]),
            margin=0.25,
        )
        bad = group_ranking_loss(
            torch.tensor([0.0, 2.0, -1.0, 1.5]),
            torch.tensor([1.0, 0.0, 1.0, 0.0]),
            torch.tensor([0, 0, 1, 1]),
            margin=0.25,
        )
        self.assertEqual(float(good), 0.0)
        self.assertGreater(float(bad), 0.0)
        empty = group_ranking_loss(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 1.0]), None)
        self.assertEqual(float(empty), 0.0)

    def test_joint_loss_weights_and_outputs(self) -> None:
        edge = self.graph.sorted_edges()[-1]
        gt = self.tensorizer.graph_to_tensors(self.graph, until_timestamp=edge.timestamp)
        candidate = self.tensorizer.candidate_to_tensors(self.graph, gt, edge)
        outputs = self.model(gt, candidate)
        labels = {
            **{head: torch.tensor([1.0]) for head in HEAD_NAMES},
        }
        criterion = CDEALoss(alphas={head: 0.5 for head in HEAD_NAMES})
        total, parts = criterion(outputs, labels, group_ids=torch.tensor([0]))
        self.assertTrue(torch.isfinite(total))
        self.assertIn("ranking", parts)
        self.assertEqual(set(parts.keys()), set(HEAD_NAMES) | {"ranking"})

    def test_threshold_lookup(self) -> None:
        thresholds = {
            "policies": {"recall_90": {"parameter_to_tool|tool_use": 1.5}},
            "default": {"recall_90": 2.0},
        }
        self.assertEqual(threshold_for(thresholds, "parameter_to_tool", "tool_use", "recall_90"), 1.5)
        self.assertEqual(threshold_for(thresholds, "message_to_agent", "reasoning", "recall_90"), 2.0)


if __name__ == "__main__":
    unittest.main()
