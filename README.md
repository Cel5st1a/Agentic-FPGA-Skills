# Agentic FPGA Skills

[![Agent Skills](https://img.shields.io/badge/Agent%20Skills-22-142E43?style=flat-square)](#skills-catalog-22-agent-skills)
[![Platforms](https://img.shields.io/badge/FPGAs-AMD%20%7C%20Intel%20%7C%20Gowin%20(100%20MHz)-3A607B?style=flat-square)](#target-platforms--reproducibility-branches)
[![Verification](https://img.shields.io/badge/Live--Board%20Verified-45%2F45%20Pairs%20(93%2F93%20Qualified)-2E7D32?style=flat-square)](#2-staged-verification--early-screening-exp-4a--4c--c1)
[![Pareto](https://img.shields.io/badge/Measured%20Pareto-45%2F45%20on%20Frontier-5C6BC0?style=flat-square)](#3-hardware-measured-2d-pareto-selection--dsp-caps-exp-4a--5b--c2)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

**A verification-gated, agent-assisted workflow and modular skill library for deploying and verifying neural networks on FPGAs across AMD Artix-7, Intel Agilex 5, and Gowin Tang Mega 138K platforms at 100 MHz.**

The workflow enforces a strict division of responsibilities: **the agent performs design-space exploration and failure-driven revision, whereas deterministic tools execute every build and issue every pass/fail verdict**. All workflow scripts run standalone from the command line without binding to a specific LLM or agent harness. Alongside the 22 modular Agent Skills and board profiles, this repository publishes the verified cross-vendor experimental tables (`experiments/`) covering 15 neural-network models across three physical FPGA platforms.

[Workflow Architecture](#workflow-architecture--core-mechanisms) · [Platforms & Branches](#target-platforms--reproducibility-branches) · [Workflow Results](#workflow-evaluation) · [Protocol & Prompts](#experimental-protocol--example-prompts) · [Experimental Data](#experimental-dataset--local-verification) · [Skills Catalog](#skills-catalog-22-agent-skills) · [Quick Start](#quick-start) · [Safety & Tests](#safety-discipline--offline-verification)

---

## Workflow Architecture & Core Mechanisms

![Architecture of the agent-assisted cross-vendor FPGA deployment workflow](docs/figures/fig1_architecture.png)
*Fig. 1 — Two-layer deployment architecture enforcing a hard acceptance boundary: the agent proposes and revises candidate configurations using deterministic tool feedback across four progressive verification stages (`G1–G4`), post-fit physical qualification checks (`WNS ≥ 0 ns`, capacity, DRC), volatile JTAG + UART board readback, and SHA-256-bound latency–DSP Pareto selection.*

Three core mechanisms make the workflow auditable and reusable across heterogeneous EDA toolchains:

1. **Staged verification and early candidate screening (C1):** Progressive deterministic gates — floating-point reference (`G1`) → independent fixed-point software (`G2`, where supported) → HLS/RTL simulation (`G3`) → physical implementation signoff → live-board UART readback (`G4`) — reject **64 / 175 (`36.6%`)** configured candidates before physical implementation, keep **0** detected upstream numerical failures from entering FPGA logic synthesis, and achieve **93 / 93 (`100%`)** live-board verification across signoff-qualified builds while localizing arithmetic defects in software without resynthesis.
2. **Multi-candidate exploration and hardware-measured 2D Pareto selection (C2):** Rather than stopping at the first passing build or ranking via HLS estimates, the workflow pairs board-measured single-frame latency (on-chip 100 MHz cycle counter excluding UART transfer) with SHA-256-bound post-implementation native DSP utilization. Across **93** qualified builds spanning **45** model–board pairs, **74** implementations are non-dominated (`73` unique frontier coordinates), **all 45 / 45** reported selections lie on their measured Pareto frontiers, and tightening DSP caps shifts verified operating points across all three platforms.
3. **Modular Agent Skills decoupling orchestration from vendor backends (C3):** Six vendor-agnostic workflow components (task contract, candidate management, elementwise numerical acceptance `|y − r| ≤ 0.001 + 0.001|r|`, failure feedback, Pareto sorting, and SHA-256 evidence manifests) sit above six pluggable platform adapters spanning AMD HLS, Intel oneAPI HLS, and RTL-based Gowin flows — delivering **45 / 45** timing-closed, board-verified model–board pairs while remaining portable across distinct agent stacks and natural-language prompts.

---

## Target Platforms & Reproducibility Branches

The `main` branch unifies all three vendor skill lines while preserving exact per-vendor experiment snapshots on dedicated frozen branches and tags:

| Vendor / Board | FPGA Device | Native Capacities (Logic / RAM / DSP) | Flow & G3 Simulation (100 MHz) | Board Latency Metric & Frozen Snapshot |
| --- | --- | --- | --- | --- |
| **AMD** · ALINX AX7A200B | Artix-7 `XC7A200T-2FBG484I` | 133,800 LUT6 · 365 BRAM36 · 740 DSP48E1 slices | `hls4ml` + Vitis HLS + Vivado; HLS C sim. (+ offline XSim RTL replay on 3 images) | Volatile `.bit`, max adapter latency · [`exp-amd-ax7a200b`](https://github.com/Cel5st1a/Agentic-FPGA-Skills/tree/exp-amd-ax7a200b) · `v-exp-amd-ax7a200b` (`6abefa7`) |
| **Intel** · Terasic DE25-Nano Rev. B | Agilex 5 `A5EB013BB23BE4SCS` | 46,800 ALMs · 358 M20K · 376 DSP blocks | `hls4ml` + oneAPI HLS + Quartus Prime Pro 26.1; Questa RTL | Volatile `.sof`, max adapter latency · [`exp-intel-de25nano`](https://github.com/Cel5st1a/Agentic-FPGA-Skills/tree/exp-intel-de25nano) · `v-exp-intel-de25nano` |
| **Gowin** · Sipeed Tang Mega 138K | Arora-V `GW5AST-LV138PG484AC1/I0` rev. B | 138,240 LUT4/ALU · 340 BSRAM · 298 18×18 DSP equiv. | Parameterized parallel RTL + Gowin EDA (`gw_sh`); XSim RTL | Volatile `.fs`, median engine latency (constant cycles) · [`exp-gowin-tang138k`](https://github.com/Cel5st1a/Agentic-FPGA-Skills/tree/exp-gowin-tang138k) · `v-exp-gowin-tang138k` |

> **Byte-for-byte skill provenance:** On `main`, all **259 vendor-specific files** (171 AMD + 54 Intel + 34 Gowin) remain byte-identical to their frozen `exp-*` branches, with only **6 shared routing/interface files** merged so all three vendors coexist (`ORDER.md`, `fpga-nn-deploy/SKILL.md`, `board-host-io/scripts/board_facts.py`, `board-host-io/scripts/make_host_board.py`, `scripts/line/run_workflow.py`, `scripts/line/workflow_verify.py`). Full SHA-256 digests are recorded in [SOURCE-MANIFEST.json](SOURCE-MANIFEST.json). Check out `exp-*` or `v-exp-*` for byte-exact single-vendor reproduction.

---

## Workflow Evaluation

Evaluation spans **15 canonical neural-network models** across complexity tiers `T0–T3` (`171` to `42,605` stored parameters; input/output dimensions `10–1,024` / `1–1,024` spanning MLPs, 1D/2D CNNs, quantized networks, and encoder/autoencoder topologies in Keras, QKeras, and QONNX, plus one separate Intel ONNX export). Standard G4 verification enforces `|y − r| ≤ 0.001 + 0.001|r|` (`Eq. 1`) with zero violations and nonnegative post-route setup slack at 100 MHz (`WNS ≥ 0`). All on-chip latency measurements exclude UART serial transfer.

### 1. Inference Latency and Deployment Cost With vs. Without Agent Skills (`Exp. 1 · C3`)

Pairing one skills-enabled run against one skills-disabled run per model and platform (`Codex CLI` + `GPT-6.2-sol`) evaluates the workflow's impact on both HLS-backed and RTL-backed ecosystems:

| Platform | Lower Latency* (GM Ratio) | Median Ratio* [Range] | Total Time (h) | Mean Per-Model Time Ratio | Output Tokens (k) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **AMD** (Artix-7) | **15 / 15** (`8.26×`) | `8.55×` [`1.48–50.02×`] | `2.53 → 16.08` | `6.31×` | `340.6 → 656.9` (`+92.9%`) |
| **Intel** (Agilex 5) | **14 / 15** (`3.26×`) | `2.86×` [`0.72–12.65×`] | `4.07 → 44.83` | `11.94×` | `412.3 → 410.5` (`−0.4%`) |
| **Gowin** (Tang Mega 138K) | **12 / 15** (`1.76×`) | `2.25×` [`0.46–3.70×`] | `3.33 → 3.18` | `0.94×` | `409.0 → 160.1` (`−60.9%`) |

*\*Latency ratio = Without-Skills ÷ With-Skills, prioritizing core-level architecture comparisons (AMD: handwritten RTL core vs. Vitis HLS kernel max; Intel: RTL core vs. G3 RTL-simulated core max; Gowin: 12 reported on-chip timings + 3 audited medians vs. measured engine medians). Substituting With-Skills board-adapter maxima against the same RTL baselines still yields `12/15` lower on AMD (GM `3.18×`) and `13/15` on Intel (GM `3.02×`).*

- **HLS backends (AMD & Intel):** Enabling skills shifts implementation from bespoke RTL to `hls4ml`/HLS multi-candidate exploration (`30/30` final-batch candidates verified on board on both AMD and Intel vs. `16/30` AMD and `29/30` Intel without skills). In isolated 1-hour breakdown runs (`GPT-6.2-astra` on two CNN models), deterministic EDA synthesis, simulation, and verification account for **87.2%–88.2%** (AMD) and **75.4%–91.6%** (Intel) of total With-Skills runtime, whereas LLM reasoning accounts for only **7.2%–10.4%**.
- **Same-backend RTL comparison (Gowin):** Reusing the parameterized parallel RTL engine cuts output tokens on **all 15 / 15 models** (`−43.3%` to `−74.5%`, `−60.9%` overall), lowers total runtime by `4.5%`, and improves latency on `12 / 15` models. In addition, **15 / 15** skills-enabled Gowin reports (vs. `0 / 15` disabled) import directly into the unified machine-readable schema, enabling post-delivery DSP-priority re-selection on **14 / 15 models without resynthesis**.

![Paired deployment latency, deployment time ratio, and output token cost with and without Agent Skills](docs/figures/fig2_exp1_skills_ablation.png)
*Fig. 2 (`experiments/paper_tables/Exp1_paired_performance_cost.csv`, `experiments/supplement/S1-S4/`): Single-frame latency pairs (a–c), per-model With/Without wall-clock time ratios (d), and total output token cost across all 15 models (e).*

---

### 2. Staged Verification & Early Screening (`Exp. 4A & 4C · C1`)

Across all **45 model–board pairs** in the unified skills-enabled search cohort (`175` distinct configured candidates: `70` AMD, `58` Intel, `47` Gowin):

- **Early screening before physical implementation:** **64 / 175 (`36.6%`)** candidates exit before Vivado/Quartus/Gowin EDA synthesis (`34/70` AMD, `16/58` Intel, `14/47` Gowin) — comprising `12` preflight/configuration guards, `38` G2 fixed-point rejections, `7` interface-generation stops, and `7` G3 simulation exits. **Zero** candidates with detected G2 or G3 numerical failures enter FPGA logic synthesis.
- **Downstream qualification & 100% live-board pass rate:** Ten Intel candidates exit as screened-only siblings and `8` fail physical signoff (`2` Intel LAB capacity overflows, `6` post-route timing failures). All **93 / 93 (`100%`)** signoff-qualified builds (`32` AMD, `30` Intel, `31` Gowin) pass live-board G4 verification with **0 Eq. (1) violations across 1,503,968 scalar comparisons**.
- **Software-level G2 fault localization without resynthesis (`Exp. 4C`):** Controlled 256-frame (`2,048`-output) G2 software replay on the Intel 8-output encoder separates hardware scheduling from arithmetic accuracy without invoking EDA synthesis: changing reuse factor (`RF 128 → 512`) or Softsign segmentation alone leaves all `13 / 2,048` violations unchanged (`max |Δ| = 2.81 × 10⁻³`), whereas switching uniform ELU bins to 4 piecewise segments cuts violations from `13 → 1` (`7 → 0` on the 4-output encoder) and pairing 4-segment ELU with an 8,192-entry Softsign table clears the final violation (`0 / 2,048`, `max |Δ| = 8.03 × 10⁻⁴`), matching all archived board integer codes bit-for-bit.

![Staged candidate screening across 175 candidates and Intel G2 activation-LUT replay](docs/figures/fig3_exp4a_4c_screening.png)
*Fig. 3 (`experiments/paper_tables/amd_15models_screening_funnel.csv`, `experiments/supplement/S5_4A/`, `S5_4C/`): Mutually exclusive first-affected-stage outcomes over all 175 configured candidates (a) and controlled G2 software replay isolating scheduling from activation-table edits (b).*

---

### 3. Hardware-Measured 2D Pareto Selection & DSP Caps (`Exp. 4A & 5B · C2`)

Recomputing pairwise latency–DSP non-dominance over all **93** signoff-qualified, board-verified implementations across all **45** model–board pairs:

| Metric | AMD | Intel | Gowin | Combined |
| --- | ---: | ---: | ---: | ---: |
| Model–board pairs | 15 | 15 | 15 | **45** |
| Measured qualified builds | 32 | 30 | 31 | **93** |
| Non-dominated frontier (unique coords) | 25 (25) | 20 (19) | 29 (29) | **74 (73)** |
| Dominated builds pruned | 7 | 10 | 2 | **19** |
| **Reported selections on frontier** | **15 / 15** | **15 / 15** | **15 / 15** | **45 / 45** |

- **Constraint and priority switching (`Exp. 5B`):** Tightening natural-language DSP caps on the 64-sample CNN encoder (`≤ 120` AMD from `168` default, `≤ 24` Intel from `32`, `≤ 4` Gowin from `8`) produces **12 / 12** timing-closed, `0 / 1,024`-violation builds spanning distinct latency-first and DSP-first frontier choices:
  - **AMD:** `77` DSP / `81.52 µs` (`−54.2%` DSP) or `53` DSP / `83.44 µs` (`−68.5%` DSP; both share a `13.30 µs` HLS kernel estimate that would miss the measured latency difference without board timing)
  - **Intel:** `4` DSP / `116.35 µs` (`−87.5%` DSP) or `3` DSP / `179.72 µs` (`−90.6%` DSP; both reproduce all `1,024` default board outputs identically, with saving the final DSP adding `+63.37 µs`)
  - **Gowin:** `4` DSP equiv. / `102.22 µs` (`−50.0%` DSP) or `2` DSP equiv. / `177.51 µs` (`−75.0%` DSP)

![Hardware-measured 2D Pareto frontiers across 93 qualified builds and DSP-cap constraint switching](docs/figures/fig4_exp4a_5b_pareto.png)
*Fig. 4 (`experiments/paper_tables/amd_15models_candidates_detail.csv`, `experiments/supplement/S5_4A/`, `S6/`): Illustrative measured latency–DSP Pareto frontiers across all three platforms (a–c) and bounded operating-point shifts under explicit DSP caps on the 64-sample CNN encoder (d–f).*

---

### 4. Cross-Platform Delivery, Cross-Agent & Prompt Reusability (`Exp. 2, 3 & 5A · C3`)

#### Full-Suite Cross-Platform Delivery (`Exp. 2` at 100 MHz)

| Platform | Pass (G4 & WNS) | Post-Route WNS (ns) | Logic (%) | RAM (%) | DSP (%) | Board Latency Median [Range] (µs) | Verified Frames / Scalars |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AMD** (Artix-7) | **15 / 15** | `+0.003` – `+0.771` | `5.7–67.7` | `2.2–45.5` | `1.2–72.7` | `47.48` [`0.12–848.65`] | `18,006` / `338,236` |
| **Intel** (Agilex 5) | **15 / 15** | `+0.398` – `+4.506` | `12.9–94.1` | `12.3–57.0` | `0.3–36.2` | `72.04` [`0.51–2,265.32`] | `2,904` / `247,468` |
| **Gowin** (138K) | **15 / 15** | `+0.004` – `+2.323` | `1.2–2.6` | `6.5–34.4` | `0.8–4.2` | `64.53` [`1.41–2,219.33`] | `3,528` / `251,368` |
| **Canonical Total** | **45 / 45** | **All ≥ 0** | — | — | — | — | **`24,438` / `837,072`** |
| Intel ONNX (extra)* | `1 / 1` | `+2.579` | `72.0` | `53.6` | `39.4` | `2.76` | `100` / `500` |

*\*Separate ONNX export of the three-hidden-layer MLP (148 DSP blocks). Zero Eq. (1) violations across all listed scalar comparisons. Supplemental provenance audits confirm constant Gowin board = RTL + 3 cycles across all 3,528 frames, 65,536/65,536 bit-exact offline XSim RTL replay on 3 AMD images, and 16/16 Intel `.sof` SHA-256 build/programming linkage.*

#### Cross-Agent & Cross-Prompt Portability (`Exp. 3 & 5A` on Single-Hidden-Layer MLP)

| Platform (`Codex CLI` / `DeepSeek Harness`) | Board Latency (µs) | Native DSP | Post-Route WNS (ns) | Session Time (min) | Output Tokens (k) | Workflow Verdict |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **AMD** (Artix-7)* | `0.11` / `0.11` | `176` / `176` | `+0.131` / `+0.114` | `36.5` / `48.4` | `38.3` / `130.0` | `PARTIAL` / `PASS` |
| **Intel** (Agilex 5) | `0.29` / `0.16` | `176` / `138` | `+3.479` / `+2.413` | `29.8` / `57.6` | `20.1` / `58.9` | `PASS` / `PASS` |
| **Gowin** (Tang Mega 138K) | `1.41` / `1.41` | `8` / `8` | `+0.835` / `+0.835` | `6.2` / `7.7` | `8.7` / `29.2` | `PASS` / `PASS` |

*\*Both stacks (`Codex CLI + GPT-6.2-sol` and `DeepSeek Harness + DeepSeek V4.1 Flash`) achieved `3/3` hardware numerical + 100 MHz setup passes (0 violations across 1,536 scalars); AMD G2 sigmoid reference coverage was unavailable in both stacks (`Codex` recorded `PARTIAL`; `DeepSeek` treated it as diagnostic `PASS` and excluded a third candidate failing timing at `−1.357 ns`).*

- Across **3 prompt styles** (standard Chinese, English, informal Chinese) in Experiment 5A, all **9 / 9** selected builds satisfied numerical tolerance (`max |Δ| = 9.42 × 10⁻⁴`) and 100 MHz setup timing (`+0.131` to `+3.479 ns`). Intel (`0.29 µs` / `176` DSP) and Gowin (`1.41 µs` / `8` DSP) selections remained invariant across all three prompts, while AMD adapted to numerical repair (`8,192`-entry sigmoid LUT in English) and the balanced speed–resource request (`103` DSP / `0.31 µs` in informal Chinese).

![Cross-agent stack and cross-prompt selection on the single-hidden-layer MLP across three boards](docs/figures/fig5_sec45_reusability.png)
*Fig. 5 (`experiments/paper_tables/exp3_cross_agent_consolidated.csv`, `exp5a_prompt_robustness_consolidated.csv`): Operating-point selections across `Codex CLI` prompt variants and `DeepSeek Harness` on the 10–32–1 MLP at 100 MHz.*

---

### Scope and Limitations

- **Evaluation boundaries:** Benchmarks cover 15 models (`171–42,605` stored parameters) across three boards at 100 MHz (minimum post-route `WNS` of `+0.003 ns` on AMD and `+0.004 ns` on Gowin). In Experiment 1, enabling skills on AMD and Intel shifts the backend from handwritten RTL to `hls4ml`/HLS, and historical sessions varied in time budgets and prior-record access. Experiment 3 changes client harness and LLM jointly, and Experiment 5A uses single-trial prompt runs.
- **Measurement boundaries:** Native resource units and platform-specific latency endpoints (adapter maximum on AMD/Intel vs. constant engine median on Gowin) prohibit cross-vendor hardware rankings. Framed UART readback excludes serial transfer and verifies single-frame numerical execution rather than sustained streaming throughput, backpressure, power/thermal margins, or radiation tolerance.

---

## Experimental Protocol & Example Prompts

All evaluations share one deterministic verification contract: a **100 MHz** core clock (`WNS ≥ 0`), elementwise numerical acceptance **`|y − r| ≤ 0.001 + 0.001|r|`** across all validation frames, **volatile JTAG SRAM** programming only (zero Flash writes), framed UART readback (`115,200` baud, CRC-16) with on-chip cycle counters excluding serial transfer, and SHA-256 binding between bitstreams and post-fit reports.

| Experiment | Objective | Benchmark Scope | Agent Stack(s) | Prompt Template |
| --- | --- | --- | --- | --- |
| **Exp. 1** | With-Skills vs. Without-Skills ablation + 1 h timing breakdown | 15 models × 3 boards (+ 2 CNNs × AMD/Intel 1 h isolated) | `Codex CLI` (`GPT-6.2-sol` / `GPT-6.2-astra`) | [Standard With-Skills](experiments/PROTOCOL_AND_PROMPTS.md#a1-standard-with-skills-prompt-chinese) vs. [Without-Skills Control](experiments/PROTOCOL_AND_PROMPTS.md#a2-without-skills-control-prompt-chinese) & [1 h Isolated](experiments/PROTOCOL_AND_PROMPTS.md#a3-one-hour-isolated-equal-budget-prompts-english) |
| **Exp. 2** | Full-suite cross-platform delivery at 100 MHz | 15 canonical models × 3 boards (+ 1 Intel ONNX) | `Codex CLI` (`GPT-6.2-sol`) | [Standard With-Skills](experiments/PROTOCOL_AND_PROMPTS.md#a1-standard-with-skills-prompt-chinese) |
| **Exp. 3** | Cross-agent stack portability | Single-hidden-layer MLP (`k1`) × 3 boards | `Codex CLI` (`GPT-6.2-sol`) vs. `DeepSeek Harness` (`DeepSeek V4.1 Flash`) | [Standard With-Skills](experiments/PROTOCOL_AND_PROMPTS.md#a1-standard-with-skills-prompt-chinese) & [Cross-Agent Prompt](experiments/PROTOCOL_AND_PROMPTS.md#a4-cross-agent-stack-prompt-english--deepseek-harness) |
| **Exp. 4A / 4C** | Early screening (`175` candidates), 2D Pareto (`93` builds), G2 LUT replay | 45 model–board pairs + Intel HLS/LUT ablations | `Codex CLI` (`GPT-6.2-sol`) + scripted G2 replay | [Standard With-Skills](experiments/PROTOCOL_AND_PROMPTS.md#a1-standard-with-skills-prompt-chinese) |
| **Exp. 5A** | Prompt wording & language robustness | Single-hidden-layer MLP (`k1`) × 3 boards | `Codex CLI` (`GPT-6.2-sol`) | [Std. Chinese](experiments/PROTOCOL_AND_PROMPTS.md#a1-standard-with-skills-prompt-chinese) / [English](experiments/PROTOCOL_AND_PROMPTS.md#a5-standard-english-prompt-exp-5a) / [Informal Chinese](experiments/PROTOCOL_AND_PROMPTS.md#a6-informal-chinese-prompt-exp-5a) |
| **Exp. 5B** | Natural-language DSP-cap Pareto switching | 64-sample CNN encoder (`≤ 120 / 24 / 4` DSPs) | `Codex CLI` (`GPT-6.2-sol`) | [DSP-Constrained Prompt](experiments/PROTOCOL_AND_PROMPTS.md#a7-dsp-constrained-prompt-exp-5b) |

<details>
<summary><strong>Expand Canonical 15-Model Benchmark Suite (Tiers T0–T3)</strong></summary>

| Tier | Model | Operators (Frontend) | In / Out | Params | Std. G4 Frames (A / I / G) |
| :---: | --- | --- | :---: | ---: | :---: |
| T0 | Single-hidden-layer MLP (`k1`) | Dense / ReLU / Sigmoid (Keras) | `10 / 1` | `385` | `256 / 256 / 256` |
| T1 | Three-hidden-layer MLP (`keras_3layer`) | Dense / ReLU / Softmax (Keras) | `16 / 5` | `4,389` | `256 / 100 / 256` |
| T1 | Waveform MLP encoder (`mlp`) | Dense / ReLU encoder (Keras) | `64 / 4` | `6,372` | `256 / 256 / 256` |
| T1 | Four-channel 1D CNN (`keras_conv1d_small`) | Conv1D / Dense / Softmax (Keras) | `40 / 5` | `171` | `256 / 100 / 256` |
| T1 | 64-sample CNN encoder (`asymmetric_cnn_fc`) | Conv1D / MaxPool / Dense (Keras) | `64 / 4` | `1,476` | `256 / 256 / 256` |
| T2 | Batch-normalized MLP (`keras_3layer_bn`) | Dense / BN / ReLU / Softmax (Keras) | `16 / 5` | `4,921` | `256 / 100 / 256` |
| T2 | 8×8 CNN (`keras_conv2d_model`) | Conv2D / Dense / Softmax (Keras) | `64 / 10` | `1,310` | `256 / 100 / 256` |
| T2 | MNIST quantized MLP (`qkeras_mnist_dense`) | QDense / PO2 / QAct / Softmax (QKeras) | `784 / 10` | `15,910` | `256 / 256 / 256` |
| T2 | Jet-tagging CNN (`jettagger_conv2d`) | Strided Conv2D / Dense / Softmax (Keras) | `625 / 5` | `867` | `256 / 256 / 256` |
| T3 | 5×100 MLP (`keras_dense100`) | Deep wide Dense / Softmax (Keras) | `16 / 5` | `42,605` | `256 / 256 / 256` |
| T3 | Two-branch QONNX CNN (`branched_qonnx`) | Multi-branch Conv2D / Concat (QONNX) | `768 / 512` | `174` | `256 / 256 / 256` |
| T3 | MNIST quantized CNN (`qcnn_mnist`) | QConv2D / Pool / QDense / Softmax (QKeras) | `784 / 10` | `6,490` | `100 / 100 / 100` |
| T3 | 32×32 image autoencoder (`autoencoder_conv2d`) | Conv2D / Pool / UpSampling AE (Keras) | `1,024 / 1,024` | `1,185` | `100 / 100 / 100` |
| T3 | 4-output residual encoder (`fullkit_ours_encoder`) | Conv1D / BN / ELU / Softsign (Keras) | `256 / 4` | `3,212` | `256* / 256 / 256` |
| T3 | 8-output residual encoder (`fullkit_pure_ae_encoder`) | Conv1D / BN / ELU / Softsign (Keras) | `256 / 8` | `5,264` | `256* / 256 / 256` |

*\*An equivalent ONNX export of `keras_3layer` (4,389 params, 100 frames) is tracked separately on Intel. AMD evaluated 7,495 validation windows for both T3 residual encoders in Experiment 2.*

</details>

### Representative Input Prompts (Sanitized)

**1. Standard deployment request (`Exp. 5A · en_standard`):**
```text
Please invoke the repository's fpga-nn-deploy skills (following the frozen <SKILLS_DIR>/ORDER.md strictly)
to deploy the model <MODEL_PATH> (with weights in the same directory) with test inputs <INPUTS_PATH>
onto the <BOARD_NAME> board at 100 MHz.
Requirements: match the original Python model within atol=0.001 and rtol=0.001; automatically run
model conversion, Pareto selection over at least 2 valid live-board candidates, four-stage G1-G4
numerical comparison, volatile JTAG programming, and UART hardware testing; write complete reports
(Markdown + JSON) to <RUN_OUTPUT_DIR>. Do not modify existing repository source code or workflow-memory.
```

**2. DSP-constrained selection request (`Exp. 5B · <DSP_CAP> = 120 / 24 / 4`):**
```text
请调用仓库中的 fpga-nn-deploy skills（严格按冻结版 <SKILLS_DIR>/ORDER.md 顺序执行），将模型
<MODEL_PATH> 与测试数据 <INPUTS_PATH> 部署到 <BOARD_NAME>（100 MHz）开发板上。
要求：与原始 Python 模型误差满足 atol=0.001, rtol=0.001，同时严格限制 DSP 用量不超过 <DSP_CAP>
并优先选择最省 DSP 资源的方案；自动完成至少 2 个有效候选的帕累托选优、G1-G4 四阶段对比、
易失 JTAG 实板部署与串口测试，在 <RUN_OUTPUT_DIR> 输出完整执行报告（Markdown + JSON）。
不要修改仓库现有源码或 workflow-memory。
```

**3. Informal non-specialist request (`Exp. 5A · zh_casual`, no gate or Pareto jargon):**
```text
帮我用仓库里的部署技能（在 <SKILLS_DIR>），把 <MODEL_PATH> 这个网络（权重在同目录，测试输入在 <INPUTS_PATH>）
上到 <BOARD_NAME> 板子上跑 100 MHz，误差控制在千分之一以内，多试几个方案挑一个又快又省资源的，
真板串口测完把完整结果报告（Markdown + JSON）放 <RUN_OUTPUT_DIR> 里，别改仓库代码和记忆库。
```

See **[experiments/PROTOCOL_AND_PROMPTS.md](experiments/PROTOCOL_AND_PROMPTS.md)** for all seven verbatim sanitized templates (including the Standard Chinese baseline, Without-Skills control prompt with isolation rules, 1-hour equal-budget breakdown prompts, Cross-Agent `DeepSeek Harness` prompt, and the standardized JSON report schema).

---

## Experimental Dataset & Local Verification

The [`experiments/`](experiments/README.md) directory ships the full protocol/prompt specification (`PROTOCOL_AND_PROMPTS.md`), the consolidated tables backing Figs. 2–5 (`experiments/paper_tables/`), and the workflow measurement supplement (`experiments/supplement/`, Tables S1–S6 and S8):

| Path | Contents |
| --- | --- |
| [`experiments/PROTOCOL_AND_PROMPTS.md`](experiments/PROTOCOL_AND_PROMPTS.md) | Full experiment matrix (Exp. 1–5), 15-model benchmark table, verification/isolation protocol, all 7 sanitized prompt templates, and standardized JSON deliverable schema |
| [`experiments/paper_tables/`](experiments/README.md#consolidated-workflow-tables) | Consolidated audit CSVs backing Figs. 2–5: `Exp1_paired_performance_cost.csv`, `Selection_by_task.csv`, `Gowin_Exp1_report_reuse.csv`, `Gowin_Exp1_reconciliation.csv`, `amd_15models_screening_funnel.csv`, `amd_15models_candidates_detail.csv`, `exp2_45models_consolidated.csv`, `exp3_cross_agent_consolidated.csv`, `exp5a_prompt_robustness_consolidated.csv` |
| [`experiments/supplement/S1-S4/`](experiments/supplement/S1-S4/data/README.md) | Per-board 100 MHz deployment tables (`tableS1_AMD.csv`, `tableS2_Intel.csv`, `tableS3_Gowin.csv`), historical & 1-hour paired runs (`tableS4a–c`), `manifest.json`, and `generate.py` |
| [`experiments/supplement/S5_4A/`](experiments/supplement/S5_4A/tableS5_4a_notes.md) | Candidate screening funnel (`tableS5_4a_funnel.csv`) and latency–DSP Pareto pools (`tableS5_4a_candidates.csv`) |
| [`experiments/supplement/S5_4C/`](experiments/supplement/S5_4C/tableS5_4c_notes.md) | Intel HLS/UART implementation changes (`tableS5_4c_implementation.csv`) and G2 activation-LUT replay (`tableS5_4c_replay.csv`, transitions, midpoint control) |
| [`experiments/supplement/S6/`](experiments/supplement/S6/tableS6_notes.md) | Prompt wording variants (`tableS6_prompts.csv`), DSP-limit sweeps (`tableS6_dsp.csv`), spread checks, and screening records |
| [`experiments/supplement/S8/`](experiments/supplement/S8/tableS8_notes.md) | Cross-agent configuration runs (`tableS8_agent_configurations.csv`) and additional AMD checks (`tableS8_amd_checks.csv`) |

Verify every file digest against `experiments/SHA256SUMS` and recompute the S4 paired statistics locally (Python 3.10+, standard library only):

```bash
python experiments/verify.py
```

Trained model weights, compiled bitstreams, full vendor logs, proprietary EDA tools, and licenses are excluded.

---

## Skills Catalog (22 Agent Skills)

### Cross-Vendor Core & Workflow (11)

| Skill | Purpose |
| --- | --- |
| [fpga-nn-deploy](fpga-nn-deploy/SKILL.md) | Unified cross-vendor deployment entrypoint (`AX7A200B` / `DE25-Nano Rev. B` / `TangMega138K`) |
| [workflow-manager](workflow-manager/SKILL.md) | Odatix 4.0.0 multi-candidate batch screening, G1–G4 comparison, measured Pareto selection & `--finalize` audit |
| [board-host-io](board-host-io/SKILL.md) | Parameterized UART host transport, post-route port auditing, volatile JTAG programming & per-sample board readback |
| [workflow-memory](workflow-memory/SKILL.md) | Recording and querying board-signed deployment configurations |
| [fpga-env-audit](fpga-env-audit/SKILL.md) | Auditing local Python, simulator, and vendor EDA toolchains |
| [compatibility-checker](compatibility-checker/SKILL.md) | Checking framework, `hls4ml`, and EDA version compatibility |
| [reuse-factor-resource-tuning](reuse-factor-resource-tuning/SKILL.md) | Per-layer reuse-factor planning and resource trade-off analysis |
| [resource-estimator](resource-estimator/SKILL.md) | Analyzing logic, DSP, and on-chip RAM utilization |
| [timing-closure-debugger](timing-closure-debugger/SKILL.md) | Diagnosing setup/hold timing violations and critical paths |
| [log-analyzer](log-analyzer/SKILL.md) | Extracting tool logs, build failures, and efficiency metrics |
| [bitstream-package](bitstream-package/SKILL.md) | Packaging deployment artifacts and verification evidence |

### AMD / Xilinx — AX7A200B (6)

| Skill | Purpose |
| --- | --- |
| [hls4ml-convert](hls4ml-convert/SKILL.md) | Model conversion to Vitis/Vivado HLS (including S15-opt4 streaming pooling and high-reuse fixes) |
| [vitis-build-agent](vitis-build-agent/SKILL.md) | Running Vitis HLS C simulation and synthesis stages |
| [vivado-manager](vivado-manager/SKILL.md) | Board wrapper generation, simulation, synthesis, implementation, and `.bit` generation |
| [tensorflow-to-fpga](tensorflow-to-fpga/SKILL.md) | TensorFlow/Keras deployment path selection (Xilinx reference guide) |
| [pytorch-to-fpga](pytorch-to-fpga/SKILL.md) | PyTorch/ONNX deployment path selection (Xilinx reference guide) |
| [zynq-deploy](zynq-deploy/SKILL.md) | Background guidance for Zynq-based deployments |

### Intel / Altera — DE25-Nano Rev. B (3)

| Skill | Purpose |
| --- | --- |
| [altera-hls-convert](altera-hls-convert/SKILL.md) | `hls4ml` `oneAPI` conversion, automated compatibility patches (wide Dense/Conv, spatial ops, bounded ELU/Softsign LUTs), independent G2 & `wrapper.json` |
| [questa-sim](questa-sim/SKILL.md) | Questa Starter 2025.3 parallel RTL simulation (G3), bit-exact G2 comparison & dual-run stability checks |
| [quartus-manager](quartus-manager/SKILL.md) | Quartus Prime Pro 26.1 board integration (including M20K BRAM UART buffering) and 100 MHz timing/pin/resource signoff |

### Gowin — Tang Mega 138K (2)

| Skill | Purpose |
| --- | --- |
| [gowin-convert](gowin-convert/SKILL.md) | Commercial-HLS-free fixed-point export (Keras 2/3, QKeras, ONNX/QONNX), parameterized multi-lane SystemVerilog kernel & G1/G2/G3 (XSim RTL) gates |
| [gowin-manager](gowin-manager/SKILL.md) | 50→100 MHz Gowin PLL + 4-stage synchronized reset wrapper, CST/SDC constraints, `gw_sh` build & Setup/Hold/Removal/Recovery signoff |

Shared dependencies outside the 22 skills live in `board-profiles/` (`AX7A200B`, `DE25Nano`, `TangMega138K`, `NexysVideo`), `scripts/line/`, `docs/`, and `tests/`.

---

## Quick Start

```powershell
git clone https://github.com/Cel5st1a/Agentic-FPGA-Skills.git
cd Agentic-FPGA-Skills

# Inspect the unified workflow entrypoints (auto-routes to vivado / altera / gowin via runtime eda_vendor or --backend)
python scripts/line/run_workflow.py --help
python scripts/line/prepare_task.py --help
python scripts/line/run_gowin_workflow.py --help

# Verify all experimental tables and recompute S4 paired statistics locally
python experiments/verify.py
```

Read [fpga-nn-deploy/SKILL.md](fpga-nn-deploy/SKILL.md) and [ORDER.md](ORDER.md) first to select the target board route. Preserve the full repository directory layout when configuring an agent harness because scripts import shared modules and board profiles via relative paths. Configure your local Python environment, `Odatix 4.0.0`, vendor EDA installation, and sanitized runtime JSON template before launching builds, and independently verify your physical board revision, pinout, JTAG cable, and UART port prior to programming.

---

## Safety Discipline & Offline Verification

- **Volatile JTAG only:** Restricts configuration strictly to volatile FPGA SRAM programming (`.bit` / `.sof` / `.fs` with `operation_index=2`), prohibits onboard Flash writes, and checks current-run artifact SHA-256 digests prior to programming.
- **Fail-closed G1–G4 gating:** Progresses strictly from floating-point reference (`G1`) → independent fixed-point reference (`G2`, where supported) → simulation (`G3`) → physical signoff → live UART readback (`G4`); failing candidates exit before place-and-route.
- **No fabricated hardware evidence:** Tool exit codes, simulations, fixtures, or prior bitstreams never substitute for current-run hardware verification; missing measurements stay `null` / `unknown`, and every attempt writes to a fresh directory.
- **Sanitized public release:** Excludes local credentials, licenses, host-specific bench files (`runtime-altera-{server,bench}.json`), and historical memory snapshots (`workflow-memory/examples/*.json`).

### Offline Software Test Suite

```powershell
python -m pip install pytest PyYAML numpy
python -m pytest board-host-io/tests/test_board_facts_altera.py board-host-io/tests/test_make_host_board_generic.py board-host-io/tests/test_host_geometry.py board-host-io/tests/test_protocol_geometry.py board-host-io/tests/test_attempt_persistence.py board-host-io/tests/test_cycle_metrics.py tests/test_bringup_line.py tests/test_rom_package_board.py tests/test_questa_sim.py tests/test_gowin_manager.py tests/test_gowin_board_and_program.py tests/test_gowin_workflow.py tests/test_odatix_batch.py tests/test_complete_workflow.py tests/test_workflow_audit.py tests/test_hls_scan.py tests/test_gate_feedback.py tests/test_uart_entry.py reuse-factor-resource-tuning/scripts/test_tune_reuse_factor.py -k "not runtime_agree and not unapproved_inputs and not scan_only and not scan_timeout and not sram_program and not download_stops and not g2_stops and not native_odatix_pareto" -q
```

Full test logs, file provenance checks, and dependency boundaries are documented in [VALIDATION.md](VALIDATION.md). Offline software tests do not substitute for physical board verification.

---

## License

Original code and documentation are released under the [MIT License](LICENSE). Third-party software and tool license notices are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
