# Causal-Guard

Reference implementation of **Causal-Guard**, a provenance-guided runtime defense framework for black-box LLM-based multi-agent systems (MAS), accompanying the manuscript *Causal-Guard: A Provenance-Guided Runtime Defense Framework for Multi-Agent LLM Systems*.

The code base follows the paper terminology and implementation section:

1. **Stage I — Runtime Monitoring and MAPG Construction:** records observable runtime events and incrementally builds a Multi-Agent Provenance Graph (MAPG) with structure-aware chunking.
2. **Stage II — Dynamic Edge Anomaly Detection (CDEA):** scores each candidate edge against the preceding MAPG with a typed temporal GNN, a History Transformer, candidate-to-history cross-attention, and six feasibility heads.
3. **Stage III — Root-Cause Attribution:** performs bounded cross-agent backtracking over MAPG and uses an LLM Proxy (prompts P1–P5) to compute semantic alignment (`SC`), direct/summary and counterfactual support (`GC`), normalization (`Phi`), and responsibility scores (`RS`).
4. **Stage IV — Surgical Recovery:** diagnoses affected agents with a sandboxed replay and task-utility verifier, then builds a minimal impact recovery plan and an auditable Analysis Report.

## Repository Layout

```text
causal_guard/
  schema.py            RuntimeEvent, MAPGNode/Edge/Graph, SuspiciousTransition
  io.py, logger.py     JSON/JSONL I/O and runtime event logger
  chunking.py          Six segmentation strategies (structure-aware default) + BCR helpers
  features.py          Hashing/cached text encoders, time features, score normalization
  mapg.py              Stage I: MAPGBuilder
  labels.py            CDEA edge-label rules and five controlled corruption types
  dataset.py           Transition sample construction and summaries
  cdea/
    model.py           CDEA model, MAPG tensorizer, six heads, P_t extraction
    losses.py          Focal loss, class-balanced alpha, group ranking loss, joint objective
    calibration.py     Validation-only thresholds and online Stage II detection
    training.py        Compact CDEA training loop
  attribution.py       Stage III: prompts P1-P5, LLM Proxy client, MAPGAttributor, Phi/RS
  recovery.py          Stage IV: task utility, Agent Diagnoser, recovery planner, report
  evaluation.py        Edge-level and agent-level (top-3 mean) evaluation helpers
  adapters/runtime.py  Thin RuntimeEvent adapter for framework integrations
scripts/               Dataset, training, evaluation, attribution, recovery, demo
examples/              Result-free sandbox trace and software-release scenario
tests/                 Unit and integration tests
docs/                  Implementation notes, data/labels, experiments, proxy/recovery
figures/               Method overview and CDEA architecture diagrams
baseline/              Instructions for obtaining third-party baselines (no vendored code)
```

## Installation

Requirements: Python 3.10+ (tested with 3.11), NumPy, and PyTorch 2.x.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Optional extras:

```bash
python -m pip install -e ".[embeddings]"   # sentence-transformers
python -m pip install -e ".[plots]"        # matplotlib
```

## Quick Validation

```bash
python -m unittest discover -s tests -v
```

Run the deterministic, side-effect-free software-release case study (no external LLM calls, no real tools):

```bash
python scripts/run_software_release_demo.py
```

The demo builds the three-source MAPG for the motivating release scenario, runs Stage III attribution with a deterministic offline proxy, diagnoses the affected agent, and emits a recovery plan and Analysis Report.

## Usage Workflow

### 1. Build a MAPG from runtime logs

```bash
python scripts/trace_to_mapg.py \
  --logs examples/software_release_trace.jsonl \
  --task-content "Safely migrate staging resources without touching production." \
  --output-dir artifacts/mapg_example
```

### 2. Build labelled CDEA transition samples

```bash
python scripts/mapg_to_transitions.py \
  --mapg-dir artifacts/mapg_example \
  --output artifacts/transitions.jsonl \
  --phase train
```

Label construction follows Section 4 of the paper: `infeasible = OR(structure, semantics, consistency, operation)`, `calibration = infeasible`, attack-propagation transitions receive semantic and consistency labels, unsafe tool calls receive the operation label, and five controlled corruptions are added as synthetic positives. Source-introduction edges are marked separately and held out. See [docs/DATA_AND_LABELS.md](docs/DATA_AND_LABELS.md).

### 3. Train CDEA and calibrate validation thresholds

```bash
python scripts/train_cdea.py \
  --mapg-dir artifacts/mapg_example \
  --transitions artifacts/transitions.jsonl \
  --output runs/cdea/model.pt \
  --epochs 5 \
  --hidden-dim 128 \
  --num-layers 2
```

The six heads are `infeasible`, `structure`, `semantics`, `consistency`, `operation`, and `calibration`. The joint loss is

```text
L = L_inf + 1.0 L_str + 1.0 L_sem + 1.0 L_con
    + 2.0 L_op + 0.25 L_cal + 0.5 L_rank
```

with class-balanced focal loss (`gamma = 2.0`, effective-number weights with `xi = 0.9999`) and a group-wise margin ranking loss (`margin = 0.25`). Fused score weights are `(1.25, 0.75, 1.0, 0.75, 1.5, 0.5)` over an unnormalized range `[0, 5.75]`. Thresholds are calibrated per relation type and execution phase on validation data, with a 90% validation-recall operating point and an optional 99th-percentile clean-score high-precision threshold.

### 4. Evaluate CDEA

```bash
python scripts/evaluate_cdea.py \
  --mapg-dir artifacts/mapg_example \
  --transitions artifacts/transitions.jsonl \
  --checkpoint runs/cdea/model.pt \
  --output artifacts/evaluation.json \
  --policy recall_90
```

Evaluation reports pooled edge AUROC/AUPRC, thresholded accuracy/precision/recall, per-stratum metrics, and agent-level AUC using the paper's top-3 mean incident-edge aggregation.

### 5. Root-cause attribution and recovery planning

```bash
python scripts/attribute_mapg.py \
  --graph artifacts/mapg_example/trace_release_001_graph.json \
  --suspicious artifacts/suspicious.json \
  --output artifacts/attribution.json \
  --local-proxy

python scripts/plan_recovery.py \
  --graph artifacts/mapg_example/trace_release_001_graph.json \
  --attribution artifacts/attribution.json \
  --output artifacts/recovery_plan.json
```

`--local-proxy` uses a deterministic lexical proxy for offline tests. For live attribution, omit it and configure an OpenAI-compatible Proxy:

```bash
cp .env.example .env.local
# Edit .env.local with your private credentials, then:
set -a; source .env.local; set +a
```

The client implements prompts P1–P5 from Appendix A and enforces the paper's attribution budgets: up to 16 seed edges, 5 hops, 50 candidate nodes, 32 candidates per Proxy call, `SC >= 0.35`, top-3 counterfactual candidates, `lambda = 0.5`, `alpha = 0.6`, `beta = 0.4`, `RS >= 0.30`, and at most 3 default root causes. Normalization `Phi` is min–max over the comparison set `C_t` with epsilon `1e-8`.

### 6. Agent diagnosis and task utility

Stage IV replays affected agents in a sandbox after removing attributed sources. Task utility `U` is defined by task-specific verifiers:

- exact-match correctness for QA/reasoning tasks;
- unit-test pass status for programming tasks;
- required state/argument checks for tool tasks;
- normalized rubric score in `[0, 1]` for open-ended tasks.

Timeouts, malformed outputs, and unsafe tool calls set `U = 0`. With utility threshold `tau = 0.5` and validation-calibrated edge threshold `theta`, the Agent Diagnoser classifies each replay as `ContextInduced` (`S_clean < theta` and `U_clean >= tau`), `Intrinsic` (`S_clean >= theta` and `U_clean >= tau`), or `Inconclusive` otherwise.

After diagnosis, the Recovery Executor builds the plan `(R, I, D_A, k*, M, rho, V)` over the minimal impact region `I`, the latest clean checkpoint `k*`, remediation actions `M`, replay order `rho`, and verification checks `V`, and serializes the Analysis Report.

## Paper Configuration Summary

| Component | Configuration |
|---|---|
| MAPG builder | Typed runtime entities; explicit provenance edges; structure-aware chunking default |
| CDEA architecture | 2-layer Typed Temporal GNN, hidden dim 128, 4-head History Transformer, candidate encoder, cross-attention |
| CDEA heads | `infeasible`, `structure`, `semantics`, `consistency`, `operation`, `calibration` |
| Head fusion weights | `(1.25, 0.75, 1.0, 0.75, 1.5, 0.5)` |
| Prediction losses | Focal (`gamma=2`, class-balanced `alpha`) for five heads except BCE for `structure` |
| Joint loss weights | `1.0, 1.0, 1.0, 1.0, 2.0, 0.25`; group ranking `0.5`, margin `0.25` |
| Threshold calibration | Validation only, per relation type and execution phase; 90% recall default; 99th percentile clean high-precision option |
| Attribution budgets | `max_seed_edges=16`, `max_hops=5`, `max_nodes=50`, `max_candidates_per_call=32` |
| Attribution thresholds | `SC >= 0.35`, counterfactual top-3, `lambda=0.5`, `alpha=0.6`, `beta=0.4`, `RS >= 0.30`, up to 3 roots |
| Diagnosis utility | Task verifier; `tau=0.5`; timeout/malformed/unsafe override to `0` |

Detailed mappings are in [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md).

## Data, Baselines, and Scope

This repository contains **source code, examples, and documentation only**. It does not include generated datasets, trained checkpoints, provider logs, experimental result tables, or third-party baseline repositories. The paper's CDEA dataset uses BlindGuard's three attack categories and six settings (PI: CSQA/MMLU/GSM8K; TA: InjecAgent; MA: PoisonRAG/CSQA memory) and reports 20,640 graphs, 2,211,920 nodes, and 4,898,560 observed edges. All splits are performed at the complete-trace level.

Third-party baselines (and their official data/checkpoints) must be obtained separately; see [baseline/README.md](baseline/README.md).

## Documentation

- [Implementation notes](docs/IMPLEMENTATION.md): paper-to-code mapping, equations, thresholds, and configuration.
- [Data and labels](docs/DATA_AND_LABELS.md): dataset sources, label rules, corruptions, and splitting.
- [Experiments and metrics](docs/EXPERIMENTS.md): evaluation protocol without empirical results.
- [Attribution and recovery](docs/ATTRIBUTION_AND_RECOVERY.md): prompts, scoring formulas, utility and diagnosis.
- [Reproducibility notes](docs/REPRODUCIBILITY.md): environment, commands, and artifact policy.

## Safety and Responsible Use

The repository is a defensive research prototype. The sandbox example uses non-destructive placeholder actions and never calls real infrastructure tools. The code does not include exploit payload corpora or real user data. When integrating adapters with production frameworks, keep tool execution behind application-level authorization and sandboxing.
