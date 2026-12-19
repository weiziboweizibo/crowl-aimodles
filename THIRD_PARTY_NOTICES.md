# Third-party notices

This public extract builds on third-party software and models. The table below
summarises the main dependencies; full provenance and license notes are in
[`NOTICE.md`](NOTICE.md).

| Component | Used by | Upstream license / note |
|---|---|---|
| PyTorch | Crowl-WM, Crowl-0.38B inference, CED local infer | BSD-3-Clause |
| NumPy | Crowl-WM, CED local infer | BSD-3-Clause |
| Hugging Face `tokenizers` | Crowl-0.38B inference, CED local infer | Apache-2.0 |
| Three.js (`three`) | Crowl-WM environment collector | MIT |
| `requests` | Qwen deployment webchat / benchmark scripts | Apache-2.0 |
| `transformers` | Qwen long-context preparation | Apache-2.0 |
| vLLM | Qwen deployment scripts (not vendored) | Apache-2.0 |
| Qwen3.8-27B weights | Qwen deployment (not included) | upstream Qwen model license; consult official release |
| MiniMind / MiniMind-O / MiniMind-V upstream README, figures and derived code | `wzb-v1-v6-history/` | Apache-2.0; license copy in `wzb-v1-v6-history/结果与日志/LICENSE` |

Model weights, datasets and checkpoints are **not** included in this bundle.
No third-party license is replaced or supplemented by this repository's GNU GPLv3
license for original code and documentation. If you redistribute a package, retain its notices
and check the exact upstream version's license.
