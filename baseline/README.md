# Baseline Source Snapshots

This directory includes cleaned source snapshots of the comparison methods and benchmark projects used during development. Large artifacts (datasets, checkpoints, virtual environments, `.git` directories, logs, and generated results) are excluded.

## Included Projects

| Project | Directory | Upstream source | Commit / version |
|---|---|---|---|
| BlindGuard | `BlindGuard/` | https://github.com/MR9812/BlindGuard | `22dea72448df8903ba8eeaab71552a2fe5016e47` |
| G-Safeguard | `G-safeguard/` | https://github.com/wslong20/G-safeguard | `890c99f1cbc864e9ff0c85859619a14f42bc9cab` |
| INFA-Guard | `INFA-Guard/` | https://github.com/yjzscode/INFA-Guard | `05f29a4e7dca6b0b471d315392f5877876586fae` |
| TrinityGuard | `TrinityGuard_master/` | upstream project source | source snapshot |
| AgentArmor | `agentarmor/` | https://github.com/Agastya910/agentarmor | `54015b5ba5d9f63077479147084f42a2f2740653` |
| Edge anomaly baselines | `edge_anomaly_sources/` | StrGNN, TADDY, TGN upstream sources | source snapshot |
| Attribution benchmarks | `attribution_sources/` | AgentDojo, Agent Security Bench (ASB) | source snapshot |

Each snapshot retains the original `LICENSE` file when present in the upstream project.

## Reproduction Helpers

| Path | Purpose |
|---|---|
| `scripts/prepare_blindguard_test_data.sh` | Generate and merge BlindGuard test dialogue data |
| `scripts/run_blindguard_eval.sh` | Run BlindGuard / G-Safe / SCL / Dominant / TAM / PREM evaluation |
| `scripts/run_gsafeguard_pipeline.sh` | Build data, train, and evaluate G-Safeguard |
| `requirements-common.txt` | Shared baseline Python dependencies |

The helper scripts resolve paths relative to this repository and read credentials from a local `.env.local` when present.

## Excluded Artifacts

The following are intentionally not included in the repository:

- BlindGuard datasets and pretrained `.pth` checkpoints
- G-Safeguard generated datasets and trained checkpoints
- AgentDojo / ASB benchmark data and run artifacts
- TrinityGuard and AgentArmor virtual environments, logs, and test fixtures
- Large upstream PDFs, images, and compiled objects

See the upstream projects for datasets, checkpoints, and full documentation.
