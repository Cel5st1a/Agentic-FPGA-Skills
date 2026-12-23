# Workflow Experimental Dataset

This directory distributes the verified cross-vendor measurement tables, experimental protocol, and sanitized prompt templates backing the workflow evaluation summarized in the [root README](../README.md) (AMD Artix-7 `AX7A200B`, Intel Agilex 5 `DE25-Nano Rev. B`, and Gowin `Tang Mega 138K` at 100 MHz).

- **Protocol & Input Prompts:** See [PROTOCOL_AND_PROMPTS.md](PROTOCOL_AND_PROMPTS.md) for the complete experiment matrix (Exp. 1–5), canonical 15-model benchmark suite (Tiers T0–T3), verification/isolation rules, and sanitized prompt templates (With-Skills, Without-Skills, 1-hour equal-budget breakdown, Cross-Agent, English/Informal variants, and DSP-constrained switching).

## Consolidated Workflow Tables

The `paper_tables/` directory holds the 9 consolidated audit CSV files directly backing Figures 2–5 and the summary tables in [README.md](../README.md):

| File | Experiment / Figure | Contents |
| --- | --- | --- |
| [paper_tables/Exp1_paired_performance_cost.csv](paper_tables/Exp1_paired_performance_cost.csv) | Exp. 1 · Fig. 2 | Paired With-Skills vs. Without-Skills latency, deployment time, and output token counts across all 15 models and 3 platforms |
| [paper_tables/Selection_by_task.csv](paper_tables/Selection_by_task.csv) | Exp. 1 / 4A | Per-task selected operating points across models and boards |
| [paper_tables/Gowin_Exp1_report_reuse.csv](paper_tables/Gowin_Exp1_report_reuse.csv) | Exp. 1 (Gowin) | Unified schema import audit (15/15 With-Skills vs. 0/15 Without-Skills) and post-delivery DSP-priority re-selection without resynthesis |
| [paper_tables/Gowin_Exp1_reconciliation.csv](paper_tables/Gowin_Exp1_reconciliation.csv) | Exp. 1 (Gowin) | Per-model latency reconciliation across audited board medians and historical reports |
| [paper_tables/amd_15models_screening_funnel.csv](paper_tables/amd_15models_screening_funnel.csv) | Exp. 4A · Fig. 3(a) | Full 15-model AMD candidate screening funnel (70 distinct configured candidates) complementing Intel (58) and Gowin (47) |
| [paper_tables/amd_15models_candidates_detail.csv](paper_tables/amd_15models_candidates_detail.csv) | Exp. 4A · Fig. 4(a) | Full 15-model AMD candidate-level measurements and 2D latency–DSP Pareto membership (32 qualified builds) |
| [paper_tables/exp2_45models_consolidated.csv](paper_tables/exp2_45models_consolidated.csv) | Exp. 2 | Full 45 canonical model–board pairs + separate Intel ONNX deployment at 100 MHz (zero violations, `WNS ≥ 0`) |
| [paper_tables/exp3_cross_agent_consolidated.csv](paper_tables/exp3_cross_agent_consolidated.csv) | Exp. 3 · Fig. 5 | Paired `Codex CLI` (`GPT-6.2-sol`) vs. `DeepSeek Harness` (`DeepSeek V4.1 Flash`) runs on the 10–32–1 MLP across 3 boards |
| [paper_tables/exp5a_prompt_robustness_consolidated.csv](paper_tables/exp5a_prompt_robustness_consolidated.csv) | Exp. 5A · Fig. 5 | Three prompt styles (standard Chinese, English, informal Chinese) on the 10–32–1 MLP across 3 boards |

## Electronic Supplement Tables

The `supplement/` directory preserves the underlying per-table CSV records, supporting JSON verification checks, data dictionaries, and local S4 recomputation script (`S1-S4/generate.py`):

| Directory | Tables | Contents |
| --- | --- | --- |
| [supplement/S1-S4/](supplement/S1-S4/data/README.md) | S1–S3, S4a–c | AMD, Intel, and Gowin 100 MHz deployment records (`tableS1_AMD.csv`, `tableS2_Intel.csv`, `tableS3_Gowin.csv`), paired historical and 1-hour no-reuse runs (`tableS4a–b`), paired statistics (`tableS4c`), `manifest.json`, and `generate.py` |
| [supplement/S5_4A/](supplement/S5_4A/tableS5_4a_notes.md) | S5a–b | Candidate screening funnel (`tableS5_4a_funnel.csv`) and latency–DSP frontier records (`tableS5_4a_candidates.csv`) |
| [supplement/S5_4C/](supplement/S5_4C/tableS5_4c_notes.md) | S5c–d | Intel HLS/UART implementation changes (`tableS5_4c_implementation.csv`) and controlled 256-frame G2 activation-table replay (`tableS5_4c_replay.csv`, transitions, midpoint control, G4 check) |
| [supplement/S6/](supplement/S6/tableS6_notes.md) | S6a–b | Prompt wording variants (`tableS6_prompts.csv`), DSP-limit sweeps (`tableS6_dsp.csv`), spread checks, and screening records |
| [supplement/S8/](supplement/S8/tableS8_notes.md) | S8 | Ten cross-agent configuration runs (`tableS8_agent_configurations.csv`) and additional AMD checks (`tableS8_amd_checks.csv`) |

## Reading the Records

- Each deployment run may explore multiple candidate builds, and selected baseline runs are reused across experiments (for example, the standard Chinese Experiment 1 MLP runs supply Experiment 3 and Experiment 5A controls). Join records using experiment, platform/board, model, and bitstream SHA-256 identifiers.
- A missing or `NA` / empty latency field indicates an unmeasured quantity rather than zero. Latency ratios must always be read alongside their declared timing endpoints (core simulation vs. board adapter maximum vs. engine median). All on-chip board latencies exclude UART serial transfer.
- Archival path strings retained in some provenance columns identify historical local experiment directories and do not need to exist on your machine. Raw trained weights, compiled bitstreams, full EDA logs, proprietary vendor tools, and licenses are not distributed here.

## Integrity and Local Checks

Every file in `experiments/` except `SHA256SUMS` is covered by [SHA256SUMS](SHA256SUMS). Run the verifier from the repository root (Python 3.10+, standard library only):

```bash
python experiments/verify.py
```

This checks all SHA-256 digests and runs `supplement/S1-S4/generate.py` to recompute and validate the S4 paired statistics against the included CSV records.
