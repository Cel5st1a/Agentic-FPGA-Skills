# Table S8. Board tests with two agent configurations

Experiment 3 · Figure 7b · [Ten retained runs](tableS8_agent_configurations.csv) · [AMD candidate checks](tableS8_amd_checks.csv)

## Reading the table

We paired Codex CLI with GPT-6.2-sol and DeepSeek Harness with DeepSeek V4.1 Flash on the same model and board. The five Codex comparators came from the skills-enabled arm of Experiment 1. The five DeepSeek runs came from the AMD, Intel and Gowin supplements identified as A4, I5 and G3 in the source records. Each pair includes one retained session per configuration. Neither configuration tested the 64-sample CNN encoder on Gowin in this comparison.

The two counts in Figure 7b and the printed table cover all tested candidates. The image digest, board latency, maximum absolute error, resource use and setup slack in each row refer to one displayed implementation. Elapsed time covers its full deployment session. We retain source precision in the electronic table. The figure and printed table round elapsed times to 0.1 s and latencies to 0.01 µs. NA denotes an unavailable or inapplicable field.

| Quantity | Definition | Result |
|---|---|---|
| Numerical pass | Every board output y met `abs(y − r) ≤ 0.001 + 0.001 × abs(r)` against its floating-point reference r on 256 frames. | 19 candidates |
| Both checks | A numerical pass with nonnegative post-route setup slack at 100 MHz. | 17 candidates |
| Requested pair delivered | At least two candidates in the same run met both checks. Each run requested two. | 8 of 10 runs |
| Displayed implementation | One per run, identified by `selected_candidate` and `bitstream_sha256`. | All 10 met tolerance and 9 met timing. |
| Reported verdict | The classification assigned by the source report, including its treatment of missing independent fixed-point checks. | 7 PASS and 3 PARTIAL |

The CSV retains the original `run_verdict` and `candidates_g4_verified` fields. The source counts sum to 18. Use `candidates_board_numerical_pass` and `candidates_board_numerical_and_setup_pass` to reproduce the two plotted counts. The field `numerically_passing_candidates_setup_ns` pairs each qualifying candidate ID with its setup slack. The two hardware checks do not assess every step in the deployment protocol.

## Interpreting the different outcomes

**AMD MLP.** Neither run had an independent fixed-point reference (G2) for the sigmoid activation. Codex recorded PARTIAL. The DeepSeek report treated the missing coverage as diagnostic and recorded PASS. The asterisks in Figure 7b identify this difference. Both configurations delivered two candidates meeting the numerical and timing requirements. DeepSeek also tested a third candidate. Its numerical result accounts for the difference between the source total of 18 and the reconstructed total of 19.

| AMD DeepSeek MLP candidate | Board cycles | Outputs outside tolerance | Setup slack (ns) | Both checks |
|---|---:|---:|---:|---|
| k1a, displayed | 11 | 0 of 256 | +0.114 | Yes |
| k1d | 16 | 0 of 256 | +0.145 | Yes |
| k1g | 25 | 0 of 256 | −1.357 | No |

**AMD encoder.** The DeepSeek candidate c-rf32 met tolerance for all 1,024 outputs across 256 frames. Its maximum latency of 117.85 µs describes a measurement with −3.069 ns of setup slack. Operation at 100 MHz was therefore outside the timing guarantee. Its physical build took 3,078 s. The second candidate, c-rf64, passed the initial screening but never entered physical implementation. The session ended normally after 4,744.5 s of a 5,400 s allowance.

**Intel encoder.** Five early candidates were rejected before fitting. The DeepSeek run obtained a board result for rf32 with +4.195 ns of setup slack. The session exited normally at 5,013.95 s, before its 5,400 s limit, with rf64 still in Questa simulation. The rf32 board audit records a numerical pass. The deployment report preserves `reported_hardware_verified=true` for rf32 but sets `hardware_verified=false` when a subsequent check could not locate the inputs file. The workflow remained incomplete. The table identifies the board result and preserves this discrepancy in the evidence fields.

## Board measurements and traceability

Board latency excludes host serial transfer. AMD and Intel count the adapter interval. Gowin counts from engine launch after frame validation to adapter completion. The following counts refer to the displayed implementation, in Codex and DeepSeek order.

| Board and model | Cycles, Codex | Cycles, DeepSeek | Statistic and native resource units |
|---|---:|---:|---|
| AMD Artix-7, MLP | 11 | 11 | Constant. LUT6, BRAM36 equivalents, DSP48E1. |
| AMD Artix-7, encoder | 7,217–8,330 | 10,170–11,785 | Figure 7b plots the maximum of each range. |
| Intel Agilex 5, MLP | 29 | 16 | Constant. ALM, M20K, Intel DSP blocks. |
| Intel Agilex 5, encoder | 2,884 | 5,070 | Constant. |
| Gowin GW5AST, MLP | 141 | 141 | Median. Each count was constant. Total logic including arithmetic units, BSRAM, 18 × 18 DSP equivalents. |

The name of an archive directory can reflect a different experiment number. We identified runs from their records, including the AMD paths containing `exp3` and the Intel encoder path containing `exp2`. In the Codex rows, `exp2_reference_bitstream_sha256` gives the image used in the three-platform deployment study in Section 4.2. The AMD and Intel images differ between experiments. The Gowin MLP comparator is shared.

**AMD.** For all eight candidates with board outputs, we recomputed each image digest and matched it to both the candidate report and the board summary. We counted 256 validated responses per candidate and compared the archived board and floating-point output arrays element by element. All 4,352 values met tolerance. The accompanying AMD file records the cycle ranges and SHA-256 digests of the images, event logs, summaries, reports and output arrays. These checks use archived measurements.

**Intel.** The four board audits each summarize 256 received frames, zero timeouts, zero retries and zero bad frames. Within each model, the recorded input digests matched and the floating-point reference digests matched. For each implementation, the reported minimum, median, mean and maximum adapter counts were equal. Host round-trip medians were 16 ms for the MLP and 31 ms for the encoder. Neither archive includes the full 256-frame UART event log or raw input file. Consequently we could check these summaries but could not independently reconstruct the cycle counts from the serial traffic.

| Intel archive | Numerical evidence for the two displayed images | Image evidence |
|---|---|---|
| Historical Codex | The archived floating-point and board output arrays permit elementwise recalculation. Both passed. | The build manifests list the image digests. The binaries and programming records are missing, so the link from a board audit to its programmed image cannot be independently established. |
| DeepSeek supplement | The board audits report no violations. The output arrays needed to recompute the errors are absent. | We hashed both .sof files, checked their programming records and matched each record digest to its board audit. |

The columns prefixed with `intel_` distinguish values copied from the audit from checks that could be repeated. A shared candidate status file gives a stage outcome. Its digest cannot identify an image.

**Gowin.** The two displayed MLP implementations matched in latency, resource use, setup slack and maximum absolute error. Their recorded image digests differ. Neither Gowin archive includes the .fs binaries for independent hashing.

## Session selection and limitations

The five retained DeepSeek sessions used separate working directories, disabled memory and unrestricted file access (`danger-full-access`). The logs recorded no human intervention, cross-run reuse or prohibited actions. The directories did not enforce access isolation. AMD builds also used short paths outside the project directory. The client version was 0.1.2-rc.1 on AMD and 0.2.1-rc.3 on Intel and Gowin. Each run used high reasoning effort.

The initial Intel MLP attempt used restricted write access. It took 94.91 s and 22 tool steps, including file operations. A Windows permission error prevented shell execution. The attempt produced no board data. The retained run used unrestricted access. Figure 7b excludes the initial 94.91 s from the duration of the retained session.

The earlier AMD DeepSeek campaign used separate run directories but shared a skills directory. Its records report empty initial memory, no intervention and no reuse. Prohibition checks and the complete subprocess exit audit were unavailable. We retained the designated supplementary series and excluded all three earlier AMD sessions, including the one labeled PASS. The corresponding older Intel entries were pending placeholders.

| Excluded AMD run | Recorded outcome |
|---|---|
| Single-hidden-layer MLP | Reported PASS. Both board candidates missed timing, with setup slack of −0.167 and −0.785 ns. |
| 64-sample CNN encoder, high | Timed out at 5,400.37 s with exit code 124 and no board measurement. |
| 64-sample CNN encoder, max | Timed out at 5,400.32 s with exit code 124 and no board measurement. |

The historical AMD and Intel Codex sessions had unrestricted access and medium reasoning effort. The AMD records report disabled memory and flag prior access and reuse. Both logs mention an earlier audit summary. A flag alone cannot identify a reused circuit. The Intel records confirm ephemeral sessions and clean headless launches. The memory setting was unavailable. Both Intel logs flag prior access and leave reuse unclassified.

The Gowin Codex suite reports no cross-run hits and 248 differences in the comparison against frozen files. The source does not establish their cause. The deployment report records disabled memory and no reuse. The raw client log, client version, reasoning setting, permission mode and time limit are unavailable. The two Intel Codex time limits are also unreported.

All ten retained clients exited with code zero, including the three sessions labeled PARTIAL. Action counts represent commands for Codex CLI and tool calls for DeepSeek Harness. Reasoning levels and token counts follow each client's conventions. With a single run per configuration and differences in settings and budgets, elapsed times describe these sessions only.

## Source index

The electronic table identifies the run, candidate report and fact-ledger entry for each row. Archive member names follow the exclamation mark in the evidence fields. The following filenames identify the underlying records in the project archive. The reading copy contains the two CSV files and this note.

- `rdtm-three-vendor-bundle/tables/exp3_cross_agent_stack_3vendors.json` and `paper/notes/analysis/facts_ledger_v2.json` identify the ten retained sessions.
- `rdtm-three-vendor-bundle/ISOLATED_DSH_MANIFEST.json` and `rdtm-amd-campaign/deliverables-amd-v1/exp3_cross_agent_amd.json` identify the earlier campaign.
- `rdtm-three-vendor-bundle/vendor-sources/supplemental/` contains the A4, I5 and G3 summaries.
- `Intel/rdtm-intel-de25nano-delivery-20261208.zip` and `Intel/rdtm-intel-supplemental-20261209.zip` hold the Intel evidence.
- `GOWIN/rdtm-gowin-paper-package-20261206.zip` and `GOWIN/rdtm-gowin-supplemental-20261209.zip` hold the Gowin evidence.
- `paper/scripts/build_tableS8.py` exports the run table. `paper/scripts/verify_tableS8_amd.py` reproduces the AMD checks on the archive host.
