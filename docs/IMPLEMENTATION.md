# Implementation Notes

This document maps the paper's implementation section to the code in `causal_guard/`.

## Stage I: Runtime Monitoring and MAPG Construction

- **Runtime events:** `causal_guard/schema.py::RuntimeEvent` records trace/task IDs, event type, timestamp, turn, agent/source/target, content, tool name/arguments, and metadata.
- **Logging:** `causal_guard/logger.py::RuntimeLogger` and `causal_guard/adapters/runtime.py::FrameworkAdapter` provide a thin hook interface for framework integrations (LangGraph/LangChain, AutoGen, CrewAI, MetaGPT).
- **Chunking:** `causal_guard/chunking.py` implements six strategies: `fixed_token`, `sentence`, `paragraph`, `recursive`, `semantic`, and `structure_aware` (default). Each chunk preserves token/character offsets and provenance metadata.
- **MAPG construction:** `causal_guard/mapg.py::MAPGBuilder` converts events into typed nodes (task, agent state, message, external chunk, memory chunk, tool observation, tool parameter, tool call, tool result) and explicit provenance edges. Only observable evidence creates edges; semantic similarity is not used to invent dependencies.
- **Causal truncation:** candidate-edge scoring truncates the graph strictly before the candidate timestamp (`MAPGTensorizer.graph_to_tensors(..., until_timestamp=...)`).

## Stage II: CDEA

### Model architecture

`causal_guard/cdea/model.py::CDEAModel` implements:

- node/edge feature projection with entity-type, relation-type, stage, tool, and sinusoidal time encodings;
- two-layer `TypedTemporalGNNLayer` with relation-specific messages and temporal attention weights;
- a four-head History Transformer (`attention_heads=4`, `history_layers=1`);
- a candidate encoder producing query `q_t` from endpoints, candidate payload, relation type, phase, tool, context summary, structural features, and time features;
- multi-head candidate-to-history cross-attention and fusion into `z_t`;
- six prediction heads:
  - `infeasible` (overall infeasibility),
  - `structure`,
  - `semantics`,
  - `consistency`,
  - `operation`,
  - `calibration`.

The default model dimensions match the paper: hidden dimension 128, two GNN layers, four attention heads, one History Transformer layer.

### Fused score and anomalous attributes

The fused score is

```text
S_t = 1.25 * p_inf + 0.75 * p_str + 1.0 * p_sem
    + 0.75 * p_con + 1.5 * p_op + 0.5 * p_cal
```

where every `p_*` is a sigmoid head probability, giving an unnormalized score in `[0, 5.75]`. Stage II output is `(S_t, P_t)`; `extract_anomalous_attributes` deterministically extracts `P_t` from structured candidate records (operation name and named parameter keys).

### Prediction losses and weights

Implemented in `causal_guard/cdea/losses.py`.

- The structural head uses `binary_cross_entropy_with_logits`.
- The remaining five heads use class-balanced focal loss with `gamma = 2.0`. Class weights are proportional to the inverse effective number `(1 - xi^n) / (1 - xi)` with `xi = 0.9999` and normalized per head by `class_balanced_alpha`.
- The calibration head is supervised by the overall infeasibility label.
- Group ranking uses margin `0.25` and `d_i = 2 y_i - 1`:

```text
L_rank = (1 / |B|) sum_{i in B} relu(0.25 - d_i * (S_i - mean_opp(S_i)))
```

where `mean_opp` is the mean fused score of opposite-label references in the same candidate group; `L_rank = 0` when no such candidate exists.

Joint objective (`LOSS_WEIGHTS` in `losses.py`):

```text
L = L_inf + 1.0 L_str + 1.0 L_sem + 1.0 L_con
    + 2.0 L_op + 0.25 L_cal + 0.5 L_rank
```

### Validation-only calibration

`causal_guard/cdea/calibration.py` calibrates thresholds from validation fused scores stratified by `(relation_type, execution_phase)`:

- `recall_90`: highest threshold meeting the 90% validation recall target in each stratum;
- `high_precision`: 99th percentile of clean validation scores in each stratum;
- defaults are provided for unseen strata.

Stage II flags an edge when `S_t >= theta`; flagged edges carry `anomalous_attributes = P_t`.

### Training

`causal_guard/cdea/training.py::train_cdea` provides a compact single-process reference loop (AdamW, learning rate `1e-3`, weight decay `1e-4`). The paper's full-scale runs use cached graph tensors, batch size 64, and two H100 GPUs; `scripts/train_cdea.py` exposes the same objective and calibration workflow.

## Stage III: Root-Cause Attribution

`causal_guard/attribution.py` implements:

- `AttributionConfig`: max 16 seed edges, 5 hops, 50 candidate nodes, 32 candidates per Proxy call, `SC >= 0.35`, counterfactual top-3, `lambda = 0.5`, `alpha = 0.6`, `beta = 0.4`, `RS >= 0.30`, at most 3 root causes.
- `PROMPT_TEMPLATES`: P1–P5 prompt templates from Appendix A.
- `LLMProxyClient`: OpenAI-compatible JSON client with bounded `[0,1]` scores.
- `HeuristicProxy`: deterministic offline proxy for tests/demo.
- `minmax_normalize`: the paper's `Phi` function with `eps = 1e-8`; equal scores yield zero normalized values, preventing uncontested single inputs from being promoted.
- `MAPGAttributor`: bounded upstream backtracking from flagged edges, semantic screening, summary or direct+counterfactual support, per-attribute normalization and responsibility scoring, and multi-source aggregation into `AttributedCausalGraph(trace, root_causes, explained_attributes, unresolved_attributes, unresolved_sources)`.

## Stage IV: Surgical Recovery

`causal_guard/recovery.py` implements:

- `compute_task_utility`: verifiers for exact match, unit tests, tool state/arguments, and rubric scores; timeouts/malformed/unsafe calls override to zero.
- `AgentDiagnoser`: classifies `ContextInduced`, `Intrinsic`, or `Inconclusive` using cleaned edge score against `theta` and utility against `tau = 0.5`.
- `SurgicalRecoveryPlanner`: maps root-cause node types to remediation actions, computes downstream impact closure, nearest clean checkpoint, replay order, and verification checks.
- `RecoveryPlan` and `build_analysis_report`: serializable plan and auditable JSON report.

## Evaluation

`causal_guard/evaluation.py` and `causal_guard/metrics.py` implement:

- edge AUROC/AUPRC and thresholded accuracy, precision, recall, F1, FPR;
- per-stratum metrics;
- agent-level AUC using the mean of the top-`min(3, n_a)` incident edge scores per agent/trace (Equation 6 of the paper);
- root-cause set precision/recall/F1/MRR helpers.

## Terminology

This repository uses only the paper-facing names **MAPG** (Multi-Agent Provenance Graph) and **CDEA** (Context-Aware Dynamic Edge-Level Anomaly Detector).
