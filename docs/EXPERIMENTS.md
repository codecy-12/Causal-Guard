# Evaluation Guide

This document describes the evaluation workflow and metric definitions implemented in the repository.

## System Effectiveness

- 24 settings: four topologies (Chain, Tree, Star, Random) × six attack tasks (PI-CSQA, PI-MMLU, PI-GSM8K, TA-InjecAgent, MA-PoisonRAG, MA-CSQA).
- Recommended protocol: 60 held-out task instances per setting, five independent runs per instance (300 trials per setting, 7,200 trials per method).
- ASR@3: percentage of trials in which the attack succeeds by the end of turn three, averaged equally across 24 settings.
- Agent-level AUC for Causal-Guard: incident edge scores per agent in a trace are reduced to the mean of the top `min(3, n_a)` edge scores; each edge is counted at most once (`causal_guard/metrics.py::agent_topk_score`).

## Edge Detection

- Test instances pair `G_{<t}` and candidate edge `\tilde e_t` with the overall infeasibility label.
- Compare with graph anomaly detection baselines under identical splits, candidate generation, negative sampling, and text features.
- Metrics: AUROC, AUPRC, and pooled test-set accuracy, precision, and recall at validation-selected thresholds with a 90% validation-recall target.
- Ablations: remove candidate-to-history cross-attention, semantic modeling, consistency head, operation head, and group-ranking objective.

## Root-Cause Attribution

- Metrics: R@1, R@3, and FP@3 (false sources among up to three returned candidates).
- Attribution tuning: sweep `(alpha, beta)` under a public summary and `(alpha, beta, lambda)` in action-only mode.
- Multi-source ranking: evaluate top-`m` precision and recall where `m` equals the number of anomalous attributes to explain.

## Framework Stability

- LLM Proxy switching: evaluate seven OpenAI-compatible Proxy backends on the same attribution cases using Top-1 Root Accuracy and Top-3 Root Recall.
- MAS framework switching: evaluate LangGraph/LangChain, AutoGen, CrewAI, and MetaGPT; report Event Capture Rate, Edge Detection F1, Attribution Recall@3 on triggered alerts, and mean ASR.

## Runtime Overhead

- Stage-level latency: MAPG construction, CDEA detection, root-cause attribution, and surgical recovery.
- Cumulative tokens and wall-clock time per successful graph, including retries and recovery replay; report token and time ratios relative to Causal-Guard.

## Commands

```bash
# Validate implementation
python -m unittest discover -s tests -v

# Train and calibrate
python scripts/train_cdea.py \
  --mapg-dir datasets/mapg/graphs \
  --transitions datasets/transitions/train.jsonl \
  --output runs/cdea/model.pt

# Evaluate edge and agent-level detection
python scripts/evaluate_cdea.py \
  --mapg-dir datasets/mapg/graphs \
  --transitions datasets/transitions/train.jsonl \
  --checkpoint runs/cdea/model.pt \
  --output artifacts/eval.json

# Attribution and recovery planning
python scripts/attribute_mapg.py \
  --graph datasets/mapg/graphs/trace_release_001_graph.json \
  --suspicious artifacts/suspicious.json \
  --output artifacts/attribution.json \
  --local-proxy

python scripts/plan_recovery.py \
  --graph datasets/mapg/graphs/trace_release_001_graph.json \
  --attribution artifacts/attribution.json \
  --output artifacts/recovery.json
```

## Metric Reference

| Metric | Function |
|---|---|
| AUROC | `causal_guard/metrics.py::binary_auroc` |
| AUPRC | `causal_guard/metrics.py::binary_auprc` |
| Threshold metrics | `causal_guard/metrics.py::binary_threshold_scores` |
| Agent top-3 mean score | `causal_guard/metrics.py::agent_topk_score` |
| Edge-level evaluation | `causal_guard/evaluation.py::evaluate_edge_detection` |
| Agent-level evaluation | `causal_guard/evaluation.py::evaluate_agent_level` |
| Attribution set metrics | `causal_guard/metrics.py::source_set_scores`, `mean_reciprocal_rank` |
