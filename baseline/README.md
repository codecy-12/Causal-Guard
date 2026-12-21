# Third-Party Baselines

This repository does not redistribute third-party baseline code, datasets, or
checkpoints. Obtain them from the original projects and cite the corresponding sources:

- **BlindGuard** — `https://arxiv.org/abs/2508.08127` (dataset and benchmark settings)
- **G-Safeguard** — `https://arxiv.org/abs/2502.11127`
- **TrinityGuard** — original project repository
- **AgentArmor** — `https://arxiv.org/abs/2508.01249`
- **INFA-Guard** — original project repository
- **Llama Guard** — Meta Llama Guard model card
- **Edge anomaly baselines** — StrGNN, TADDY, AddGraph, TGN, R-GCN (original implementations)
- **Attribution baselines** — AgentDojo, ASB, RAGOrigin

Place local baseline checkouts under `baseline/<name>/`. The directory is
ignored by Git (see `.gitignore`).
