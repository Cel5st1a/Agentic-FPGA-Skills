# Publication validation — 3-vendor RDTM unified release (2026-12-23)

This `main` release unites the three RDTM FPGA vendor skill lines while preserving exact per-vendor experiment snapshots on dedicated branches and tags:

- **AMD / Xilinx (`AX7A200B`)**: frozen at `exp-amd-ax7a200b` / `v-exp-amd-ax7a200b` (`6abefa72c82d7ebca1473537ea4748e11af327a3`, 171 unchanged shared/AMD files on `main`).
- **Intel / Altera (`DE25-Nano Rev. B`)**: frozen at `exp-intel-de25nano` / `v-exp-intel-de25nano` (from workspace `3fc9e18` / skills `a59f3df`, 54 files byte-identical to `exp-intel-de25nano` on `main`).
- **Gowin (`TangMega138K`)**: frozen at `exp-gowin-tang138k` / `v-exp-gowin-tang138k` (34 files byte-identical to `exp-gowin-tang138k` on `main`).
- **Merged shared files on `main` (6 files)**: `board-host-io/scripts/board_facts.py`, `board-host-io/scripts/make_host_board.py` (1-line `SOURCE_HASHES["host_avld_adapter.v"]` sync for Gowin's backward-compatible `STABLE_TRANSPORT_INPUT = 0` adapter), `scripts/line/workflow_verify.py`, `scripts/line/run_workflow.py`, `ORDER.md`, and `fpga-nn-deploy/SKILL.md`.

All 265 distributed source files and their exact SHA-256 digests and provenance are recorded in `SOURCE-MANIFEST.json`. Original trained models, bitstreams, run logs, licenses, caches, `runtime-altera-{server,bench}.json`, and `workflow-memory/examples/*.json` are excluded.

## Checks run on `main`

- Combined 3-vendor standalone pytest suite (Windows, Python 3.12.10, pytest 9.2.0): **194 passed, 2 skipped, 18 deselected in 17.57s** (`exit 0`).
- Ruff lint check on all 4 merged Python files (`board_facts.py`, `workflow_verify.py`, `run_workflow.py`, `make_host_board.py`): **0 findings** (`All checks passed!`).
- Documentation link & anchor integrity audit across 26 Markdown files (`ORDER.md`, `fpga-nn-deploy/SKILL.md`, `board-profiles/DE25Nano/*.md`, and all `*/SKILL.md`): **0 broken links or anchors**.
- Byte-for-byte provenance audit against `exp-amd-ax7a200b`, `exp-intel-de25nano`, and `exp-gowin-tang138k`: **259/265 files byte-identical to a frozen experiment branch**, **6/265 explicitly documented merged shared files**.
- Secret / PII / internal-IP hygiene scan (API keys, GitHub tokens, private keys, license INCREMENT lines, RFC1918 IPs, local hostname/MAC/usernames): **0 matches**.

Combined standalone command:

```powershell
python -m pytest board-host-io/tests/test_board_facts_altera.py board-host-io/tests/test_make_host_board_generic.py board-host-io/tests/test_host_geometry.py board-host-io/tests/test_protocol_geometry.py board-host-io/tests/test_attempt_persistence.py board-host-io/tests/test_cycle_metrics.py tests/test_bringup_line.py tests/test_rom_package_board.py tests/test_questa_sim.py tests/test_gowin_manager.py tests/test_gowin_board_and_program.py tests/test_gowin_workflow.py tests/test_odatix_batch.py tests/test_complete_workflow.py tests/test_workflow_audit.py tests/test_hls_scan.py tests/test_gate_feedback.py tests/test_uart_entry.py reuse-factor-resource-tuning/scripts/test_tune_reuse_factor.py -k "not runtime_agree and not unapproved_inputs and not scan_only and not scan_timeout and not sram_program and not download_stops and not g2_stops and not native_odatix_pareto" -q
```

## External dependencies not bundled in this snapshot

Other test files in `tests/` and `board-host-io/tests/` depend on workspace-external assets not distributed in this skills-only repository (frozen `starter-models/`, `models/`, `templates/`, `runtime-gowin.json`, `RDTM-EXPERIMENT-PLAYBOOK.zh-CN.md`, historical AMD run archives, `g++`, or vendor EDA simulators such as XSim/Questa). No new EDA build, JTAG programming, or live-board experiment was executed during this GitHub publication step; software tests do not substitute for hardware verification.

---

## Documentation & Workflow Experimental Dataset Update (2026-12-23)

Added the English project overview in `README.md`, five workflow figures in `docs/figures/` (`fig1_architecture.png` through `fig5_sec45_reusability.png`), and the cross-vendor workflow experimental dataset in `experiments/` (`9` consolidated CSV tables in `experiments/paper_tables/`, `33` supplement records/scripts in `experiments/supplement/{S1-S4,S5_4A,S5_4C,S6,S8}/`, `experiments/PROTOCOL_AND_PROMPTS.md`, `experiments/README.md`, `experiments/verify.py`, and `experiments/SHA256SUMS`). All **265 / 265** source files tracked in `SOURCE-MANIFEST.json` and all three frozen vendor branches/tags (`exp-*` / `v-exp-*`) remain byte-identical to `v2026.12-3vendor`.

### Checks run after update

- `python experiments/verify.py`: **Verified 45 entries in `experiments/SHA256SUMS`** and **Verified six CSV digests and all summary checks, including eleven S4c rows** (`exit 0`, Python 3.13 and Python 3.10.11).
- `ruff check experiments/verify.py`: **0 findings** (`All checks passed!`).
- Combined 3-vendor standalone pytest suite (Windows, Python 3.10.11, pytest 9.2.0): **194 passed, 2 skipped, 18 deselected** (`exit 0`).
- `SOURCE-MANIFEST.json` byte-for-byte immutability check: **265 / 265 files unchanged** (`0` diffs).
- Markdown link, anchor, and image path audit across `README.md`, `VALIDATION.md`, and all `experiments/**/*.md` (`9` files): **0 broken links, anchors, or image paths**.
- Secret / PII / internal-IP hygiene scan across `README.md`, `VALIDATION.md`, and all `experiments/` files: **0 secret, username, or RFC1918 IP matches**.

