# Publication validation — `exp-intel-de25nano` (2026-12-23)

Source: `opt4-workflow/skills` from the Intel DE25-Nano Rev. B RDTM workspace (`3fc9e18de2e183e399925ff8212292ab51a41213`, last skills commit `a59f3dfcd8d44ac2a9c09a4bf570cdd39969725f`), branched directly from `6abefa72c82d7ebca1473537ea4748e11af327a3`.

All 236 distributed files are indexed with SHA-256 digests in `SOURCE-MANIFEST.json`. All executable Python scripts, Verilog/C++ assets, `board-profiles/DE25Nano/board_profile.yaml`, and test files are preserved verbatim from the experiment tree. Only 4 files were sanitized/link-cleaned for public hygiene (`runtime-altera-local.json`, `known_issues.md`, `altera-hls-convert/SKILL.md`, `board_profile.md`), and machine-specific `runtime-altera-{server,bench}.json` plus `workflow-memory/examples/*.json` were excluded.

## Checks run on this standalone snapshot

- Standalone Intel + core regression suite (Python 3.12.10, pytest 9.2.0): **119 passed, 2 skipped in 12.86s** (`exit 0`).
- CLI smoke checks: `scripts/line/run_workflow.py --help`, `scripts/line/prepare_task.py --help`, and `scripts/line/generate_report.py --help` exited cleanly.
- Secret / PII / internal-IP hygiene scan (API keys, GitHub tokens, private keys, license INCREMENT lines, RFC1918 IPs, local hostname/MAC/usernames): **0 matches**.

Command:

```powershell
python -m pytest board-host-io/tests/test_board_facts_altera.py board-host-io/tests/test_host_geometry.py board-host-io/tests/test_protocol_geometry.py tests/test_bringup_line.py tests/test_rom_package_board.py tests/test_questa_sim.py tests/test_odatix_batch.py tests/test_complete_workflow.py tests/test_workflow_audit.py tests/test_hls_scan.py tests/test_gate_feedback.py tests/test_uart_entry.py reuse-factor-resource-tuning/scripts/test_tune_reuse_factor.py -q
```

## External dependencies not bundled in this snapshot

Tests that require files outside `opt4-workflow/skills/` in the full development workspace (frozen `starter-models/`, `templates/DE25Nano/board_profile.template.yaml`, `AGENTS.md`, or a local `g++` compiler for `tests/test_opt4_regressions.py` C++ pooling checks) are not runnable from the standalone skills-only checkout without mounting those assets. Software tests in this publication check do not substitute for hardware verification.
