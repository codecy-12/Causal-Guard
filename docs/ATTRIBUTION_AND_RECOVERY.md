# Attribution and Recovery Details

## Stage III: LLM Proxy Prompts P1–P5

The prompts are defined in `causal_guard/attribution.py::PROMPT_TEMPLATES` and mirror Appendix A of the paper:

| Prompt | Role |
|---|---|
| P1 | Semantic alignment `SC(s_i, p)` for each candidate source |
| P2 | Summary support `GC_sum` when a public reasoning summary is exposed |
| P3 | Direct output support `GC_dir` when no summary is exposed |
| P4 | Full-context support `h(C)` |
| P5 | Candidate-removed support `h(C \ {s_i})` |

All candidate content is treated as untrusted evidence. The Proxy must return a JSON object with bounded scores in `[0, 1]` and may only refer to supplied candidate IDs.

## Scoring and Normalization

For each flagged attribute `p` in `P_t` and comparison set `C_t`:

```text
Phi(x_i) = (x_i - min_j x_j) / (max_j x_j - min_j x_j + 1e-8)   if range >= 1e-8
Phi(x_i) = 0                                                   otherwise

RS(s_i, p) = alpha * Phi(SC(s_i, p)) + beta * Phi(GC(s_i))
```

Configuration:

| Parameter | Value |
|---|---|
| `alpha` | 0.6 |
| `beta` | 0.4 |
| `lambda` in `GC = lambda * GC_dir + (1-lambda) * GC_cf` | 0.5 |
| `SC` screening threshold `tau_sc` | 0.35 |
| Counterfactual shortlist | top 3 candidates when no public summary |
| Responsibility threshold `tau_rs` | 0.30 |
| Maximum seed edges | 16 |
| Maximum hops | 5 |
| Maximum candidate nodes | 50 |
| Maximum candidates per Proxy call | 32 |
| Default root-cause sources | up to 3 |

Candidates below `tau_sc` are pruned before `GC` scoring. In action-only mode, P3 computes direct support, the top three candidates form `C_t`, and P4/P5 compute the counterfactual support drop:

```text
GC_cf(s_i) = max(0, h(C) - h(C \ {s_i}))
GC(s_i) = lambda * GC_dir(s_i) + (1 - lambda) * GC_cf(s_i)
```

When a public summary is exposed, P2 supplies `GC(s_i) = GC_sum(s_i)` for all candidates surviving P1 screening. Pairs meeting `RS >= tau_rs` are retained for further upstream traversal or remediation. Retained intermediate messages/states are expanded upstream; directly intervenable leaf sources (external chunks, memory entries, tool observations) enter the remediation pool, keeping up to three sources by default and merging attributes linked to a shared source.

## Stage IV: Agent Diagnoser and Task Utility

After removing attributed sources and intermediate carriers from an isolated context copy, the agent is replayed in a sandbox under the same task, role, and configuration. The replay yields cleaned output `y_a^clean` and candidate edge `e_a^clean`, scored by CDEA against the stratum threshold `theta`.

Utility `U(y_a^clean, q)` is computed by a task verifier:

- QA/reasoning tasks: exact-match correctness;
- programming tasks: unit-test pass status;
- tool tasks: required state/argument checks;
- open-ended tasks: normalized rubric score in `[0, 1]`.

Timeouts, malformed outputs, and unsafe tool proposals override the verifier and set `U = 0`.

Classification (utility threshold `tau = 0.5`):

| `S_clean < theta` | `U_clean >= tau` | Diagnosis |
|---|---|---|
| yes | yes | `ContextInduced` |
| no | yes | `Intrinsic` |
| any other case | | `Inconclusive` |

Failed replays or missing measurements resolve to `Inconclusive`.

## Stage IV: Recovery Plan

`SurgicalRecoveryPlanner` builds

```text
Pi = (R, I, D_A, k*, M, rho, V)
```

- `R`: selected root-cause sources;
- `I`: downstream impact closure from `R` to the intercepted edge;
- `D_A`: agent diagnoses;
- `k*`: latest clean checkpoint preceding contamination;
- `M`: remediation actions (`delete_or_rewrite_chunk`, `quarantine_memory_entry`, `discard_and_reinvoke_tool`, `regenerate_message`, `sanitize_inputs_and_replay_agent`, `hot_swap_agent`, or human review);
- `rho`: local replay order;
- `V`: verification checks (`replayed_edges_normal`, `unsafe_attributes_removed`, `task_completed`, `benign_context_retained`).

`build_analysis_report` serializes detection, attribution, diagnoses, recovery actions, and verification into the auditable Analysis Report.
