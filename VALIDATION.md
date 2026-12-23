# Publication validation — `exp-gowin-tang138k` (2026-12-23)

Source: `opt4-workflow/skills` from the Gowin TangMega138K RDTM workspace, branched directly from `6abefa72c82d7ebca1473537ea4748e11af327a3`.

All 218 distributed files are copied verbatim without modification and indexed with SHA-256 digests in `SOURCE-MANIFEST.json`. Local machine `runtime-gowin.json`, models, run logs, licenses, caches, and `workflow-memory/examples/*.json` are excluded.

## Checks run on this standalone snapshot

- Standalone Gowin + core regression suite (Python 3.12.10, pytest 9.2.0): **139 passed, 2 skipped, 18 deselected in 9.50s** (`exit 0`).
- CLI smoke check: `scripts/line/run_gowin_workflow.py --help` exited `0`.
- Secret / PII / internal-IP hygiene scan (API keys, GitHub tokens, private keys, license INCREMENT lines, RFC1918 IPs, local hostname/MAC/usernames): **0 matches**.

Command:

```powershell
python -m pytest tests/test_gowin_manager.py tests/test_gowin_board_and_program.py tests/test_gowin_workflow.py board-host-io/tests/test_host_geometry.py board-host-io/tests/test_protocol_geometry.py tests/test_bringup_line.py tests/test_rom_package_board.py tests/test_odatix_batch.py tests/test_complete_workflow.py tests/test_workflow_audit.py tests/test_hls_scan.py tests/test_gate_feedback.py tests/test_uart_entry.py reuse-factor-resource-tuning/scripts/test_tune_reuse_factor.py -k "not runtime_agree and not unapproved_inputs and not scan_only and not scan_timeout and not sram_program and not download_stops and not g2_stops and not native_odatix_pareto" -q
```

## External dependencies not bundled in this snapshot

The 18 deselected cases and model-archive tests in `tests/test_gowin_convert.py` require files outside `opt4-workflow/skills/` in the full development workspace (`runtime-gowin.json`, `RDTM-EXPERIMENT-PLAYBOOK.zh-CN.md`, frozen `models/` / `starter-models/`, or local Odatix/XSim binaries). Software tests in this publication check do not substitute for hardware verification.
