# Supplementary Tables S1–S4 · FPGA deployment measurements

Edition 2026-12-13.1. The six UTF-8 CSV files contain the records behind the three-board comparison and the paired deployment study. Use `model` for the article name and `model_id` to join records within an experiment. Historical run identifiers retain their original numbering. Use the table title for the experiment number.

|Table|Records|Unit of observation|
|---|---:|---|
|S1|15|Experiment 2, one selected AMD image per model|
|S2|16|Experiment 2, 15 Intel images plus an equivalent ONNX input|
|S3|15|Experiment 2, one selected Gowin image per model|
|S4a|92|Experiment 1, 45 historical pairs plus one AMD ONNX sensitivity pair|
|S4b|8|Experiment 1, two models on two boards under a one-hour limit, each with deployment skills enabled and disabled|
|S4c|11|Seven endpoint-specific analyses, two descriptive summaries and two ONNX sensitivity analyses|

**Reading the tables.** `NA` means unavailable or inapplicable. An observed zero is written as 0. The equivalent ONNX input represents the three-hidden-layer MLP and is excluded from primary counts. The T0–T3 labels group model architectures. Resource counts and percentages refer to native device units and capacity. Time suffixes denote cycles, microseconds (`us`), nanoseconds (`ns`), milliseconds (`ms`) or seconds (`s`, `sec`). Each image identifier is the full SHA-256 digest. `claim_id` and `ledger_source` locate the corresponding source row or archived summary in the authors’ evidence ledger. Newly calculated subgroups have no separate ledger entry.

## Experiment 2 · Figure 3 and Table 3

The 45 primary deployments ran at 100 MHz. A frame is one input transaction. For each scalar board output y and floating-point reference r the tolerance is |y − r| ≤ 0.001 + 0.001|r|. A maximum absolute error above 0.001 can therefore satisfy the test. Setup slack comes from routing reports. Board times exclude UART transmission.

- **S1.** The AMD adapter value is the maximum over frames. The estimated kernel latency and initiation interval (II) come from high-level synthesis. The theoretical rate bounds kernel throughput only. All 15 images have C simulation checks. Three also have RTL replays of the same builds. The 65,536 payload bits agreed, while 512 of 768 cycle fields differed. Interface style is available only for the jet-tagging CNN through a matching image digest.
- **S2.** Intel timings are adapter maxima. The programming summary links each capture to the Quartus programming file (SOF). None of the 16 captures contains a direct SOF digest.
- **S3.** The Gowin engine median includes three cycles beyond the simulated core. Each model had constant counts across its own frames. The 15 models contributed 3,528 frames. Total logic includes LUT4 and arithmetic units. DSP counts use 18 × 18 equivalents.

## Experiment 1 · Figure 2

**S4a.** Join the two arms by vendor and model ID. Paired values appear on the disabled row. The ratio R is disabled latency divided by enabled latency. R greater than one favors the enabled implementation. Forty of 45 primary pairs have both times. In historical runs only 1/15 AMD, 0/15 Intel and 15/15 Gowin enabled images match Experiment 2.

- AMD compares a disabled RTL core with an enabled HLS maximum estimate. S4c also uses the enabled adapter maximum and median with the same core numerator. All three comparisons span different timing boundaries.
- Intel has 11 archived board pairs and four core pairs. Nine enabled archived board latencies were two cycles below the corresponding adapter maximum. The separate counter columns preserve these distinctions.
- Gowin has seven historical report values with unknown boundaries, three audited board medians and five missing disabled latencies. The verified-candidate count is a separate measure. Seven disabled summaries document 14 candidates. Board records for the 8-output encoder add two, giving a minimum of 16 across eight models. The original missing summary field is retained. Seven candidate counts remain unknown.

The run verdict describes the entire assignment. Candidate counts describe board verification. A partial run can contain a verified image. The formatted-report indicator applies to Gowin. AMD prior-file access flags do not establish artifact reuse. Two Gowin matcher hits remain unadjudicated. Intel memory mode and reuse are separate fields. Session time, commands and token counts describe workload under different historical conditions.

**S4b.** Ratio fields appear on disabled rows. Both AMD arms supplied board counters. Neither disabled Intel run supplied a counter. For Intel the two available comparisons use the disabled RTL core over either the enabled board maximum or the enabled simulated core median. The encoder testbenches initialize their counters one cycle apart. Host UART round trips are listed separately. AMD reports agent thinking and an unallocated residual. Intel combines thinking and other time, so its residual is left unavailable.

**S4c.** Retained pairs count the cohort. Eligible pairs apply the stated endpoint filter. Analyzable pairs require two recorded latencies. Quartiles interpolate linearly at (n − 1)p. The two-sided exact Wilcoxon signed-rank tests use disabled minus enabled time in microseconds and, separately, ln(R). Zero differences are excluded, tied magnitudes receive midranks and all sign allocations are equally weighted. P values are unadjusted. S4a gives signed ranks for the primary endpoint in each subgroup. Mixed Intel and Gowin summaries report descriptive values only. The last two AMD rows show sensitivity to retaining the equivalent input.

## Reproducibility

Keep `generate.py` beside this `data` directory. Run `python generate.py` with Python 3.10 or later to check the six file digests, recalculate S4c from S4a and verify key manuscript totals. This portable check uses the standard library. It does not require access to the original board logs.

`manifest.json` records the file and source hashes. Within the original project tree, `python generate.py --compare` independently rebuilds the tables in memory and compares all six CSV files and the manifest byte for byte. `--write` explicitly regenerates these files. The source archive and private run logs are outside this supplement.
