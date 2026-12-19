# NOTICE — provenance, modifications and licenses

This is a curated public extract (2026-12-19) from the internal `技术储备` (technical reserve) archive of the pet_ai / Crowl project. It is not a complete dump of that archive. Internal host addresses, personal home-directory paths, debug logs and non-public working notes were removed or generalised in the public copies.

## 1. Package → source mapping

| Public directory | Source (internal archive) | Public version changes |
|---|---|---|
| `crowl-wm/` | `技术储备/02_架构实验/Crowl-WM_世界模型_2026-10/` | Kept `code/world_model/` and `code/env/threejs_env/`, plus two HTML assets; excluded the duplicate remote `code/server/` snapshot, raw logs and working history. Added a public README, requirements and a redacted research report. |
| `crowl-0.38b-infer/` | `技术储备/08_代码与脚本快照/cf_训练与推理代码/infer_package/` | Kept inference code, GUI, tokenizer, launch scripts and README; excluded the `logs/` directory. No weights were present. Added a public-version notice. |
| `ced64k-local-infer/` | `local_ced_infer/` in the project workspace (same code family as the CED research branch) | Selected `ced_train.py`, `chat_server.py`, Windows launch/stop scripts and `ui.png`; excluded old logs and session outputs. Model/tokenizer paths made relative and overridable via env vars; added README and requirements. |
| `qwen3.8-27b-deploy/` | `技术储备/12_部署_Qwen3.8-27B/` | Kept deployment scripts, benchmark scripts, reports, webchat and screenshots. Replaced private host IPs / absolute server paths with localhost/configuration placeholders; made start scripts use env vars; made the webchat proxy bind to loopback by default. Added README and requirements. |
| `Crowl技术储备全书_2026-12_v1.5_开源版.pdf` | Internal `Crowl技术储备全书_2026-12` v1.5 PDF | Open-source redacted edition rebuilt from a sanitised source copy: internal absolute paths replaced with `DATA/`/`HDD/`/`HOME/`/`USER_HOME/`; loopback addresses written as `localhost`/“所有网卡”; synthetic test marker neutralised; security-incident section generalised; figures that embedded private paths regenerated. Technical numbers and conclusions retained. No build source or DOCX is published. |
| `wzb-v1-v6-history/` | `技术储备/11_历史实验_WZB_v1-v6/` | Sanitised copy of the 643-file historical snapshot: private IPv4s, hostnames, account names, password literals, local/home/mount paths and internal storage roots replaced with `REDACTED_*`/`*_ROOT` placeholders; one IP-named script renamed to `check_legacy_server.py`; added an archive README, upstream notice and MiniMind-O Apache-2.0 license. Weights/datasets were not present and were not copied. |

The book's source/build tree `技术储备全书_2026-12/_build`, its DOCX and the rest of `技术储备/` (including 32B/54B/6-level corpora, L6/L5+L6 checkpoints, SFT branches, server manifests, raw train logs, index and personal work notes) are **not** part of this public bundle. Only the redacted v1.5 PDF is included; see table above.

## 2. Copyright and license

- **Original code and documentation in this repository** (`README.md`, `SELECTION.md`, `NOTICE.md`, `SECURITY.md`, package READMEs, `crowl-wm/docs/research-report.md`, scripts, screenshots, PDF and manifests): **GNU General Public License v3.0 only (SPDX: GPL-3.0-only)** — see [`LICENSE`](LICENSE). Copyright (C) 2026 weiziboweizibo. You may copy, modify and redistribute under the terms of that license.
- **Third-party components** (e.g. Three.js, PyTorch, tokenizers, vLLM, Qwen model weights) remain under their own licenses; see the table in section 3. Deliberately excluded model weights/datasets are not licensed by this repository.
- **Model weights / datasets**: not included. Any separately obtained weights remain subject to their original terms. Nothing in this repository grants rights to redistribute a checkpoint, corpus or third-party model.
- The internal archive was used as a factual source; public text was edited for paths, host details and packaging. Results and measured numbers in the research report are reproduced from that archive. If a number is disputed, the limitations in the report should be read before treating it as a general benchmark.

## 3. Third-party software and models

The repository includes MiniMind-O upstream materials inside `wzb-v1-v6-history/` (Apache-2.0; see below); the other components in this table are imported or interoperated with rather than vendored. Check upstream versions and licenses before redistribution.

| Component | Used by | Upstream license |
|---|---|---|
| PyTorch | Crowl-WM, Crowl-0.38B inference, CED local infer | BSD-3-Clause |
| NumPy | Crowl-WM, CED local infer | BSD-3-Clause |
| Hugging Face `tokenizers` | Crowl-0.38B inference, CED local infer | Apache-2.0 |
| Three.js (`three`) | Crowl-WM env collector / viewers | MIT |
| Python `requests` | Qwen deployment webchat / clients | Apache-2.0 |
| Hugging Face `transformers` | Qwen long-context preparation script | Apache-2.0 |
| vLLM | Qwen deployment scripts (installed separately) | Apache-2.0 |
| Qwen3.8-27B model weights | Qwen deployment (not included) | upstream Qwen model license; consult official release |
| CED / Crowl-WM / Crowl-0.38B model weights | not included | the project's own release terms; ask the maintainers before redistribution |
| MiniMind / MiniMind-O / MiniMind-V upstream README, figures and derived code | `wzb-v1-v6-history/` | Apache-2.0; copy at `wzb-v1-v6-history/结果与日志/LICENSE`; see archive `UPSTREAM_NOTICES.md` |

`crowl-wm/code/env/threejs_env/package.json` is itself licensed GPL-3.0-only and declares the dependency `three` (MIT). The tokenizer files are included as part of the inference package; they were produced by the project, not copied from a third-party model.

## 4. Security and privacy edits

- Public docs no longer contain private server IPs, root logins, personal home-directory paths or internal host aliases.
- The Qwen web UI defaults to loopback and no longer includes the original internal LAN firewalld rule. It still has **no authentication**; see [`SECURITY.md`](SECURITY.md).
- Raw train logs and working memory were excluded from the public bundle because they contain machine-local paths and unrelated development notes. If you need the underlying logs for replication, use the original private archive under its own access controls.
- Public copies contain no API keys or credential literals. The historical WZB snapshot did contain private credential literals in its originals; they were removed before publishing. This is a research extract, not a security audit of every dependency.
- `wzb-v1-v6-history/` originally contained numerous private-IP, account, password and home-path literals in historical scripts/logs. These were replaced in the public copy; its README and `PRIVACY_AUDIT.md` record the placeholders and the pre-existing syntax failures. Its upstream attribution handle `jingyaogong` is retained deliberately.
