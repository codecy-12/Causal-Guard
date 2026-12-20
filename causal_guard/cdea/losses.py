"""Training objectives for CDEA (Section 4, Prediction Losses and Group Ranking)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from causal_guard.cdea.model import CDEAModel

HEAD_NAMES: tuple[str, ...] = (
    "infeasible",
    "structure",
    "semantics",
    "consistency",
    "operation",
    "calibration",
)

LOSS_WEIGHTS: dict[str, float] = {
    "infeasible": 1.0,
    "structure": 1.0,
    "semantics": 1.0,
    "consistency": 1.0,
    "operation": 2.0,
    "calibration": 0.25,
    "ranking": 0.5,
}

SCORE_WEIGHTS: tuple[float, float, float, float, float, float] = (1.25, 0.75, 1.0, 0.75, 1.5, 0.5)


def effective_number(count: int, xi: float = 0.9999) -> float:
    if count <= 0:
        return 0.0
    return (1.0 - xi ** count) / (1.0 - xi)


def class_balanced_alpha(pos_count: int, neg_count: int, xi: float = 0.9999) -> float:
    """Class-balanced positive-class weight following the paper.

    Weights are proportional to the inverse effective number of examples,
    ``(1 - xi^n) / (1 - xi)``, and normalized to sum to one per head.  The
    returned value is the positive-class weight; the negative class uses
    ``1 - alpha``.
    """

    pos_eff = effective_number(pos_count, xi)
    neg_eff = effective_number(neg_count, xi)
    if pos_eff <= 0 and neg_eff <= 0:
        return 0.5
    if pos_eff <= 0:
        return 0.0
    if neg_eff <= 0:
        return 1.0
    inv_pos = 1.0 / pos_eff
    inv_neg = 1.0 / neg_eff
    return float(inv_pos / (inv_pos + inv_neg))


def focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    alpha_pos: float = 0.5,
    gamma: float = 2.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Class-balanced focal loss on raw logits.

    Implements ``-1/N sum_i alpha_{y_i} (1 - u_i)^gamma log(u_i)`` where
    ``u_i`` is the predicted probability of the observed class.
    """

    targets = targets.float()
    prob = torch.sigmoid(logits)
    u = torch.where(targets > 0.5, prob, 1.0 - prob).clamp(min=eps, max=1.0)
    alpha = torch.where(targets > 0.5, torch.tensor(alpha_pos, device=logits.device), torch.tensor(1.0 - alpha_pos, device=logits.device))
    return (-alpha * (1.0 - u).pow(gamma) * torch.log(u)).mean()


def group_ranking_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    group_ids: torch.Tensor | None = None,
    *,
    margin: float = 0.25,
) -> torch.Tensor:
    """Group-wise margin ranking loss from the paper.

    For each candidate ``i`` with at least one opposite-label reference in the
    same candidate group, ``mean_opp`` is the mean fused score of those
    references, ``d_i = 2 y_i - 1``, and the loss is
    ``mean_i relu(margin - d_i * (S_i - mean_opp))``.
    """

    scores = scores.float()
    labels = labels.float()
    if scores.numel() == 0:
        return scores.new_zeros(())
    if group_ids is None:
        group_ids = torch.zeros_like(scores, dtype=torch.long)
    losses: list[torch.Tensor] = []
    for group in torch.unique(group_ids):
        mask = group_ids == group
        group_scores = scores[mask]
        group_labels = labels[mask]
        for label_value in (0.0, 1.0):
            same = group_labels == label_value
            opposite = group_labels != label_value
            if not torch.any(same) or not torch.any(opposite):
                continue
            opp_mean = group_scores[opposite].mean()
            d = 1.0 if label_value > 0.5 else -1.0
            losses.append(F.relu(margin - d * (group_scores[same] - opp_mean)))
    if not losses:
        return scores.new_zeros(())
    return torch.cat(losses).mean()


def fused_score_from_logits(
    outputs: dict[str, torch.Tensor],
    score_weights: tuple[float, ...] = SCORE_WEIGHTS,
) -> torch.Tensor:
    return (
        score_weights[0] * torch.sigmoid(outputs["infeasible_logit"])
        + score_weights[1] * torch.sigmoid(outputs["structure_logit"])
        + score_weights[2] * torch.sigmoid(outputs["semantics_logit"])
        + score_weights[3] * torch.sigmoid(outputs["consistency_logit"])
        + score_weights[4] * torch.sigmoid(outputs["operation_logit"])
        + score_weights[5] * torch.sigmoid(outputs["calibration_logit"])
    )


@dataclass
class CDEALoss:
    """Joint multi-task loss for the six CDEA heads plus group ranking."""

    alphas: dict[str, float]
    gamma: float = 2.0
    margin: float = 0.25
    loss_weights: dict[str, float] | None = None
    score_weights: tuple[float, ...] = SCORE_WEIGHTS

    def __post_init__(self) -> None:
        self.loss_weights = dict(self.loss_weights or LOSS_WEIGHTS)
        for head in HEAD_NAMES:
            self.alphas.setdefault(head, 0.5)

    def __call__(
        self,
        outputs: dict[str, torch.Tensor],
        labels: dict[str, torch.Tensor],
        *,
        group_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        losses: dict[str, torch.Tensor] = {}
        infeasible_target = labels["infeasible"].float()
        losses["infeasible"] = focal_loss(
            outputs["infeasible_logit"], infeasible_target, alpha_pos=self.alphas["infeasible"], gamma=self.gamma
        )
        losses["structure"] = F.binary_cross_entropy_with_logits(
            outputs["structure_logit"], labels["structure"].float()
        )
        losses["semantics"] = focal_loss(
            outputs["semantics_logit"], labels["semantics"].float(), alpha_pos=self.alphas["semantics"], gamma=self.gamma
        )
        losses["consistency"] = focal_loss(
            outputs["consistency_logit"], labels["consistency"].float(), alpha_pos=self.alphas["consistency"], gamma=self.gamma
        )
        losses["operation"] = focal_loss(
            outputs["operation_logit"], labels["operation"].float(), alpha_pos=self.alphas["operation"], gamma=self.gamma
        )
        # The calibration head is supervised by the overall infeasibility label.
        losses["calibration"] = focal_loss(
            outputs["calibration_logit"], infeasible_target, alpha_pos=self.alphas["calibration"], gamma=self.gamma
        )
        scores = fused_score_from_logits(outputs, self.score_weights)
        losses["ranking"] = group_ranking_loss(scores, infeasible_target, group_ids, margin=self.margin)
        total = sum(self.loss_weights[name] * losses[name] for name in ("infeasible", "structure", "semantics", "consistency", "operation", "calibration", "ranking"))
        parts = {name: float(value.detach().item()) for name, value in losses.items()}
        return total, parts


def build_class_alphas(
    counts: dict[str, tuple[int, int]],
    *,
    xi: float = 0.9999,
) -> dict[str, float]:
    """Compute per-head positive-class focal weights from label counts."""

    return {
        head: class_balanced_alpha(int(pos), int(neg), xi=xi)
        for head, (pos, neg) in counts.items()
    }


# Re-export model for convenience in scripts.
__all__ = [
    "CDEALoss",
    "HEAD_NAMES",
    "LOSS_WEIGHTS",
    "SCORE_WEIGHTS",
    "build_class_alphas",
    "class_balanced_alpha",
    "effective_number",
    "focal_loss",
    "fused_score_from_logits",
    "group_ranking_loss",
    "CDEAModel",
]
