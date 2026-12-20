# Evaluation Protocol and Metrics

This document describes the evaluation protocol implemented in the code. It contains no measured result tables; the manuscript reports results.

## RQ1: System Effectiveness

- 24 settings: four topologies (Chain, Tree, Star, Random) × six attack tasks (PI-CSQA, PI-MMLU, PI-GSM8K, TA-InjecAgent, MA-PoisonRAG, MA-CSQA).
- 60 held-out task instances per setting, each run five times independently → 300 trials per setting and 7,200 trials per method.
- ASR@3: percentage of trials in which the attack succeeds by the end of turn three, averaged with equal weight across 24 settings.
- Agent-level AUC: for Causal-Guard, incident edge scores per agent in a trace are reduced to the mean of the top `min(3, n_a)` edge scores; each edge is counted at most once (`causal_guard/metrics.py::agent_topk_score`).

## RQ2: CDEA Edge Detection

- Test instances pair `G_{<t}` and candidate edge `\tilde e_t` with the overall infeasibility label.
- Evaluate with identical splits, candidate generation, negative sampling, and text features against StrGNN, TADDY, AddGraph, TGN, and R-GCN.
- Metrics: AUROC, AUPRC, and pooled test-set accuracy, precision, and recall at thresholds selected on validation data with a 90% validation-recall target.
- Ablations: remove candidate-to-history cross-attention, semantic modeling, consistency head, operation head, and group-ranking objective.

## RQ3: Root-Cause Attribution

- Benchmarks: AgentDojo (629 cases) and ASB (392 cases).
- Baselines: Similarity Ranker, LLM-Judge, RAGOrigin.
- Metrics: R@1, R@3 (top-1 and top-3 ranking accuracy), and FP@3 (false sources among up to three returned candidates).
- Attribution ablation sweeps `(alpha, beta)` under a public summary and `(alpha, beta, lambda)` in action-only mode.

## RQ4: Cross-Environment Stability

- LLM Proxy switching: seven Proxy backends on the same 5,210 attribution cases; Top-1 Root Accuracy and Top-3 Root Recall.
- MAS framework switching: LangGraph/LangChain, AutoGen, CrewAI, MetaGPT; 30 attack tasks × five runs = 150 trials per framework; report Event Capture Rate, Edge Detection F1, Attribution Recall@3 on triggered alerts, and five-run mean ASR.

## RQ5: Runtime Overhead

- Stage-level latency on 30 attack traces per framework: MAPG Construction, CDEA Detection, Root-Cause Attribution, Surgical Recovery.
- Cumulative tokens and wall-clock time per successful graph, including retries and recovery replay; report token and time ratios relative to Causal-Guard.

## Commands

```bash
# Validate implementation
python -m unittest discover -s tests -v

# Train and calibrate
python scripts/train_cdea.py --mapg-dir artifacts/mapg --transitions artifacts/transitions.jsonl --output runs/cdea/model.pt

# Evaluate edge and agent-level detection
python scripts/evaluate_cdea.py --mapg-dir artifacts/mapg --transitions artifacts/test_transitions.jsonl --checkpoint runs/cdea/model.pt --output artifacts/eval.json

# Run attribution and recovery planning
python scripts/attribute_mapg.py --graph artifacts/mapg/<trace>_graph.json --suspicious artifacts/suspicious.json --output artifacts/attribution.json --local-proxy
python scripts/plan_recovery.py --graph artifacts/mapg/<trace>_graph.json --attribution artifacts/attribution.json --output artifacts/recovery.json
```

## Evaluation Metrics Code

| Metric | Function |
|---|---|
| AUROC | `causal_guard/metrics.py::binary_auroc` |
| AUPRC | `causal_guard/metrics.py::binary_auprc` |
| Threshold metrics | `causal_guard/metrics.py::binary_threshold_scores` |
| Agent top-3 mean score | `causal_guard/metrics.py::agent_topk_score` |
| Edge-level evaluation report | `causal_guard/evaluation.py::evaluate_edge_detection` |
| Agent-level evaluation report | `causal_guard/evaluation.py::evaluate_agent_level` |
| Attribution set metrics | `causal_guard/metrics.py::source_set_scores`, `mean_reciprocal_rank` |

## Result-Free Artifact Policy

No generated datasets, checkpoints, provider logs, or experimental result tables are included in this repository. Outputs written by the scripts should remain in ignored local directories (`artifacts/`, `datasets/`, `cache/`, `runs/`).
