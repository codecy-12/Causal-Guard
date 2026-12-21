# Dynamic Edge Baseline Sources and MAPG Adaptation

This directory keeps research-only source snapshots used to verify the original
architectures. The executable comparison code lives in
`causal_guard/baselines/edge_anomaly.py` and does not import these legacy
repositories.

| Method | Source used for architecture verification | MAPG adaptation |
|---|---|---|
| StrGNN | `LeiCaiwsu/StrGNN` | Endpoint-centered structural context over temporal MAPG snapshots, followed by a GRU edge classifier. |
| TADDY | `yuetan031/TADDY_pytorch` | Candidate edge query plus recent structural-temporal edge tokens encoded by a Transformer. |
| AddGraph | Paper-level clean-room implementation; no author repository was confirmed. | Relation-aware snapshot graph convolution, temporal GRU, and attention pooling. |
| TGN | `twitter-research/tgn` | Event messages update node memories over ordered MAPG snapshots before candidate-edge scoring. |
| R-GCN | Standard relation-specific graph convolution. | Typed historical MAPG encoding followed by an edge classifier. |

All adapters receive only the historical graph `G_<t` and the candidate edge at
time `t`. They share the same cached node features, edge features, labels,
splits, optimizer family, validation calibration, and evaluation code. They do
not receive CDEA's candidate-to-history cross-attention or multi-head subtype
labels.

The StrGNN repository states that its code is research-only and may not be
redistributed without permission. No StrGNN code is copied into the executable
adapter; the local snapshot is for architecture verification only.
