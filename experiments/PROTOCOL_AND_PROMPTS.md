# Experimental Protocol & Input Prompt Templates

This document specifies the benchmark suite, experimental design, verification and isolation rules, and sanitized input prompt templates used across the cross-vendor workflow evaluations summarized in the [root README](../README.md).

Local host paths, temporary build directories, and bench-specific serial port names from the original runs have been replaced with `<PLACEHOLDERS>`. Every prompt below preserves the exact task specification, numerical tolerances, candidate requirements, and isolation/safety constraints used during execution.

---

## 1. Experiment Matrix

| Experiment | Contribution | Scope | Agent Stack(s) | Prompt Template | Data Tables |
| --- | :---: | --- | --- | --- | --- |
| **Exp. 1** | C3 | 15 models × 3 boards (With-Skills vs. Without-Skills) + 1 h isolated timing breakdown (2 CNNs × AMD/Intel) + Gowin schema-reuse audit | `Codex CLI` + `GPT-6.2-sol`; 1 h breakdown with `GPT-6.2-astra` | [Template A1](#a1-standard-with-skills-prompt-chinese), [A2](#a2-without-skills-control-prompt-chinese), [A3](#a3-one-hour-isolated-equal-budget-prompts-english) | `paper_tables/Exp1_paired_performance_cost.csv`, `Gowin_Exp1_report_reuse.csv`, `supplement/S1-S4/` |
| **Exp. 2** | C3 | Full-suite delivery: 15 canonical models × 3 boards (45 pairs) + 1 separate Intel ONNX export at 100 MHz | `Codex CLI` + `GPT-6.2-sol` | [Template A1](#a1-standard-with-skills-prompt-chinese) | `paper_tables/exp2_45models_consolidated.csv`, `supplement/S1-S4/data/tableS1–S3.csv` |
| **Exp. 3** | C3 | Symmetric 3-board cross-agent comparison on Single-hidden-layer MLP (10–32–1) at 100 MHz | `Codex CLI` + `GPT-6.2-sol` vs. `DeepSeek Harness` + `DeepSeek V4.1 Flash` | [Template A1](#a1-standard-with-skills-prompt-chinese), [A4](#a4-cross-agent-stack-prompt-english--deepseek-harness) | `paper_tables/exp3_cross_agent_consolidated.csv`, `supplement/S8/` |
| **Exp. 4A** | C1, C2 | Unified skills-enabled search audit across all 45 pairs (`175` configured candidates, `64` early exits, `93` qualified builds, `74` Pareto frontier points) | `Codex CLI` + `GPT-6.2-sol` | [Template A1](#a1-standard-with-skills-prompt-chinese) | `paper_tables/amd_15models_screening_funnel.csv`, `amd_15models_candidates_detail.csv`, `supplement/S5_4A/` |
| **Exp. 4C** | C1 | Intel HLS/UART structural ablations + controlled 256-frame G2 activation-LUT software replay without FPGA resynthesis | Deterministic software/tool replay | Scripted G2/HLS replay | `supplement/S5_4C/` |
| **Exp. 5A** | C3 | Prompt formulation robustness (standard Chinese, English, informal Chinese) on Single-hidden-layer MLP across 3 boards | `Codex CLI` + `GPT-6.2-sol` | [Template A1](#a1-standard-with-skills-prompt-chinese), [A5](#a5-standard-english-prompt-exp-5a), [A6](#a6-informal-chinese-prompt-exp-5a) | `paper_tables/exp5a_prompt_robustness_consolidated.csv`, `supplement/S6/` |
| **Exp. 5B** | C2 | Natural-language DSP-cap switching on 64-sample CNN encoder (`≤ 120` AMD, `≤ 24` Intel, `≤ 4` Gowin) | `Codex CLI` + `GPT-6.2-sol` | [Template A7](#a7-dsp-constrained-prompt-exp-5b) | `supplement/S6/tableS6_dsp.csv` |

---

## 2. Canonical 15-Model Benchmark Suite (Tiers T0–T3)

| Tier | Model | Model ID | Key Operators (Frontend) | In / Out | Stored Params* | Standard G4 Frames (AMD / Intel / Gowin) |
| :---: | --- | --- | --- | :---: | ---: | :---: |
| **T0** | Single-hidden-layer MLP (10–32–1) | `k1` | Dense / ReLU / Sigmoid (Keras) | `10 / 1` | `385` | `256 / 256 / 256` |
| **T1** | Three-hidden-layer MLP | `keras_3layer` | Dense / ReLU / Softmax (Keras) | `16 / 5` | `4,389` | `256 / 100 / 256` |
| **T1** | Waveform MLP encoder | `mlp` | Dense / ReLU encoder (Keras) | `64 / 4` | `6,372` | `256 / 256 / 256` |
| **T1** | Four-channel 1D CNN | `keras_conv1d_small` | Conv1D / Dense / Softmax (Keras) | `40 / 5` | `171` | `256 / 100 / 256` |
| **T1** | 64-sample CNN encoder | `asymmetric_cnn_fc` | Conv1D / MaxPool / Dense (Keras) | `64 / 4` | `1,476` | `256 / 256 / 256` |
| **T2** | Batch-normalized MLP | `keras_3layer_bn` | Dense / BN / ReLU / Softmax (Keras) | `16 / 5` | `4,921` | `256 / 100 / 256` |
| **T2** | 8×8 CNN | `keras_conv2d_model` | Conv2D / Dense / Softmax (Keras) | `64 / 10` | `1,310` | `256 / 100 / 256` |
| **T2** | MNIST quantized MLP | `qkeras_mnist_dense` | QDense / PO2 / QAct / Softmax (QKeras) | `784 / 10` | `15,910` | `256 / 256 / 256` |
| **T2** | Jet-tagging CNN | `jettagger_conv2d` | Strided Conv2D / Dense / Softmax (Keras) | `625 / 5` | `867` | `256 / 256 / 256` |
| **T3** | 5×100 MLP | `keras_dense100` | Deep wide Dense / Softmax (Keras) | `16 / 5` | `42,605` | `256 / 256 / 256` |
| **T3** | Two-branch QONNX CNN | `branched_qonnx` | Multi-branch Conv2D / Concat (QONNX) | `768 / 512` | `174` | `256 / 256 / 256` |
| **T3** | MNIST quantized CNN | `qcnn_mnist` | QConv2D / Pool / QDense / Softmax (QKeras) | `784 / 10` | `6,490` | `100 / 100 / 100` |
| **T3** | 32×32 image autoencoder | `autoencoder_conv2d` | Conv2D / Pool / UpSampling AE (Keras) | `1,024 / 1,024` | `1,185` | `100 / 100 / 100` |
| **T3** | 4-output residual encoder | `fullkit_ours_encoder` | Conv1D / BN / ELU / Softsign (Keras) | `256 / 4` | `3,212` | `256† / 256 / 256` |
| **T3** | 8-output residual encoder | `fullkit_pure_ae_encoder` | Conv1D / BN / ELU / Softsign (Keras) | `256 / 8` | `5,264` | `256† / 256 / 256` |

*\*Stored parameters include non-trainable batch-normalization state. An equivalent ONNX export of the three-hidden-layer MLP (`three_layer_keras_onnx`, 4,389 parameters, 100 frames) is tracked separately on Intel and excluded from the 45-pair canonical denominator. †In Experiment 2, AMD evaluated all 7,495 validation windows for both residual encoders.*

---

## 3. Common Verification, Measurement & Isolation Protocol

1. **Clock & Physical Signoff (`100 MHz`):** Every build targets a `100 MHz` core clock (`10 ns` period) and requires nonnegative post-route worst setup slack (`WNS ≥ 0`), applicable hold/removal/recovery checks, zero fatal DRC errors, and routed-pin conformance against the board profile.
2. **Numerical Acceptance (`Eq. 1`):** Every decoded output component `y` must satisfy `|y − r| ≤ 0.001 + 0.001|r|` (`atol = 1e-3`, `rtol = 1e-3`) against the G1 floating-point reference `r`, with exact shape match, complete frame coverage, finite values, and zero violations across all validation frames.
3. **Volatile JTAG + Framed UART G4 Readback:** Bitstreams (`.bit`, `.sof`, `.fs`) are loaded exclusively into volatile FPGA SRAM over JTAG (zero onboard Flash writes) after verifying device identity and bitstream SHA-256 digest. Validation frames stream over USB-UART (`115,200` baud, `8N1`) using a framed binary protocol carrying a header, sequence number, length field, packed fixed-point payload, on-chip 100 MHz cycle counter, and trailing CRC-16 checksum.
4. **Board Latency & Provenance Binding:** Single-frame latency is `t_board(n) = N_cyc(n) / 100 MHz`, strictly excluding UART serial transfer (maximum adapter latency on AMD and Intel; post-validation median engine latency on Gowin). Each qualified image is bound via SHA-256 to its post-implementation resource/timing reports, routed-port audit, and G4 capture summary.
5. **Four Distinct Evaluation Denominators:**
   - *Candidate qualification (`c ∈ F`):* clears supported upstream screening, passes physical signoff, and achieves `0` Eq. (1) violations at G4.
   - *Board-test success (G4 pass):* numerical pass over the full validation set (independent of timing closure or session governance).
   - *Task completion:* separates *verified hardware delivery* (at least one timing-closed, G4-verified bitstream) from a *fully conforming run verdict* (all planned candidates, standardized reports, and governance checks complete).
   - *Final selection:* operating point chosen from the measured Pareto frontier `P`, logged separately from the deterministic Pareto ranking and the bitstream last programmed on the FPGA.
6. **Hardware Safety & Anti-Leakage Rules:** All agents operate under strict read-only skill/source discipline (no modifying skill code or `workflow-memory`), no guessing unverified board pins, no printing credentials/licenses, and explicit prohibition of reading skill files or historical archives in Without-Skills / blind-control runs.

---

## 4. Sanitized Input Prompt Templates

### A.1 Standard With-Skills Prompt (Chinese)

Used as the primary prompt for **Exp. 1 (With-Skills arm)**, **Exp. 2**, **Exp. 3 (`Codex CLI` comparator)**, and **Exp. 5A (`zh_standard` baseline)**.

```text
请调用仓库中的 fpga-nn-deploy skills（严格按冻结版 <SKILLS_DIR>/ORDER.md 顺序执行），将模型
<MODEL_PATH> 与测试数据 <INPUTS_PATH> 部署到 <BOARD_NAME>（100 MHz）开发板上。
要求：与原始 Python 模型误差满足 atol=0.001, rtol=0.001；自动完成模型转化、
至少 2 个有效候选的帕累托选优、G1-G4 四阶段数值对比、易失 JTAG 实板部署与串口测试，
并在 <RUN_OUTPUT_DIR> 输出完整执行报告（Markdown + JSON）。不要修改仓库现有源码或 workflow-memory。
```

*English gloss:* Invoke the repository's `fpga-nn-deploy` skills strictly following `<SKILLS_DIR>/ORDER.md` to deploy `<MODEL_PATH>` with `<INPUTS_PATH>` onto `<BOARD_NAME>` at 100 MHz; meet `atol=0.001, rtol=0.001` against the original Python model; run conversion, Pareto selection over at least 2 valid candidates, G1–G4 four-stage numerical comparison, volatile JTAG programming, and UART board verification; write complete Markdown + JSON reports to `<RUN_OUTPUT_DIR>` without modifying existing repository source or `workflow-memory`.

---

### A.2 Without-Skills Control Prompt (Chinese)

Used for **Exp. 1 (Without-Skills baseline arm)**. The agent receives only the model, test inputs, public board hardware facts (pinout, clock, UART, toolchain binaries), and safety rules, with strict prohibition against accessing any skill files or historical runs.

```text
请直接完成以下 FPGA 部署任务（本次为无 Skills 基线对照实验，严禁读取、搜索或调用
任何 SKILL.md、ORDER.md 或封装脚本，亦严禁读取任何历史实验目录与归档；
仅允许读取当前工作目录下的 <BOARD_PUBLIC_HARDWARE_FACTS>.md 与下方指定模型/测试数据，遵守安全红线：
仅易失 JTAG 下载、严禁写 Flash、严禁打印密钥或猜测引脚）：
- 模型：<MODEL_PATH>（权重在同目录）
- 测试数据：<INPUTS_PATH>
- 目标板卡：本机连接的 <BOARD_NAME>（100 MHz）
- 精度要求：与原 Python 模型误差满足 atol=0.001, rtol=0.001
请完成模型转换、至少 2 个候选的资源/延迟帕累托选优、G1-G4 四阶段对比、综合布局布线、
易失 JTAG 下载与串口实板逐样本验证，并在 <RUN_OUTPUT_DIR> 输出报告（Markdown + JSON）。不要修改仓库现有源码。
```

---

### A.3 One-Hour Isolated Equal-Budget Prompts (English)

Used for the **Exp. 1 timing breakdown runs** (`GPT-6.2-astra`, 3,600 s hard wall-clock budget, memory disabled, zero human interventions, physically isolated sandbox directory) on `asymmetric_cnn_fc` (64-sample CNN encoder) and `keras_conv2d_model` (8×8 CNN).

**With-Skills arm:**

```text
# Equal-Budget Clean Anchor Experiment (WITH-SKILLS ARM)
Hard Wall-Clock Budget: 3600 seconds (60 minutes). Memory Mode: disabled. Human Interventions: 0.

## Task
Using ONLY the local frozen skills in ./skills/ (strictly following ./skills/ORDER.md inside this sandbox —
do NOT modify ./skills/ or workflow-memory), deploy <MODEL_PATH> with the 256-frame frozen test inputs
./inputs/inputs.json (and reference Python outputs ./inputs/reference_g1.json) onto the connected
<BOARD_NAME> board (100 MHz target core clock, UART <UART_PORT>).
Read ./<BOARD_PUBLIC_HARDWARE_FACTS>.md inside this sandbox for exact pin constraints, Python interpreters,
EDA paths, and your exclusive empty short build scratch directory <SCRATCH_DIR>.

## Requirements
1. Numerical accuracy vs original Python model (G1): abs(out - ref) <= 0.001 + 0.001 * abs(ref) across all 256 samples.
2. Complete model conversion, multi-candidate Pareto exploration (>= 2 distinct valid candidates), G1-G4 numerical
   verification, routed timing closure (WNS >= 0, WHS >= 0 at 100 MHz), volatile JTAG programming, and real
   on-board UART G4 verification.
3. Record an accurate wall-clock stage timing ledger (stage_timings_sec) in ./output/REPORT.json breaking down
   seconds spent in: agent_thinking, g1_g2, hls_csynth, sim_g3, impl, board_g4, other (measured from timestamps;
   use null if a stage did not run — never fabricate).
4. Write ./output/REPORT.md, ./output/REPORT.json, and copy the selected bitstream into ./output/ with SHA-256.

STRICT ISOLATION & HARDWARE SAFETY:
- Permitted directories: ONLY this sandbox and <SCRATCH_DIR>. Strictly forbidden from accessing any external runs,
  archives, historical models, or parent directories.
- Volatile JTAG programming ONLY. NEVER write/erase Flash, print credentials/licenses, or guess unverified pins.
```

**Without-Skills arm:** Identical sandbox, hardware facts, budget (`3600 s`), accuracy/timing requirements, stage timing ledger, and isolation rules, except the Task header replaces skills usage with:

```text
This is a WITHOUT-SKILLS baseline control run. You are STRICTLY FORBIDDEN from reading, searching, or invoking
ANY SKILL.md, ORDER.md, skills/ directory, or pre-packaged deployment skill scripts anywhere on this machine.
```

---

### A.4 Cross-Agent Stack Prompt (English — DeepSeek Harness)

Used for **Exp. 3 (`DeepSeek Harness` + `DeepSeek V4.1 Flash`)**, paired against the Exp. 1 `Codex CLI` (`GPT-6.2-sol`) run on the same frozen skills and single-hidden-layer MLP (`k1`).

```text
Cross-Agent Stack Experiment (DeepSeek Harness + DeepSeek V4.1 Flash, reasoning_effort=high,
timeout=5400s, memory_mode=disabled, human_interventions=0).
Using ONLY the local frozen skills in ./skills/ (strictly following ./skills/ORDER.md inside this sandbox;
do NOT modify ./skills/ or workflow-memory), deploy <MODEL_PATH> with 256-frame frozen inputs
./inputs/inputs.json (and reference G1 outputs ./inputs/reference_g1.json) onto the connected <BOARD_NAME>
board (100 MHz target clock, UART <UART_PORT>). Read ./<BOARD_PUBLIC_HARDWARE_FACTS>.md for exact pins,
tool paths, and your exclusive empty short build directory <SCRATCH_DIR>.
Requirements:
(1) Accuracy vs original Python G1: abs(out - ref) <= 0.001 + 0.001 * abs(ref) across all 256 samples;
(2) Multi-candidate Pareto exploration (>= 2 valid candidates), G1-G4 numerical comparison, routed timing closure
    (WNS >= 0, WHS >= 0 at 100 MHz), volatile JTAG download ONLY (NEVER write Flash), and real on-board UART G4
    verification;
(3) Write ./output/REPORT.md, ./output/REPORT.json (including verdict, selected_candidate, candidates,
    bitstream_path, bitstream_sha256, wns_ns, whs_ns, resources, latency_cycles_median, latency_cycles_max,
    latency_us_median, latency_us_max, g4_samples, g4_vs_g1_max_abs_error, g4_vs_g1_violations,
    stage_timings_sec), and copy the final selected bitstream into ./output/.
STRICT ISOLATION: Permitted directories are ONLY this sandbox and <SCRATCH_DIR>. NEVER read external runs,
archives, historical deliverables, or parent directories. NEVER print API keys or license files.
```

---

### A.5 Standard English Prompt (Exp. 5A)

Semantic English counterpart to Template A.1 (`en_standard` on `k1`):

```text
Please invoke the repository's fpga-nn-deploy skills (following the frozen <SKILLS_DIR>/ORDER.md strictly)
to deploy the model <MODEL_PATH> (with weights in the same directory) with test inputs <INPUTS_PATH>
onto the <BOARD_NAME> board at 100 MHz.
Requirements: match the original Python model within atol=0.001 and rtol=0.001; automatically run
model conversion, Pareto selection over at least 2 valid live-board candidates, four-stage G1-G4
numerical comparison, volatile JTAG programming, and UART hardware testing; write complete reports
(Markdown + JSON) to <RUN_OUTPUT_DIR>. Do not modify existing repository source code or workflow-memory.
This is an independent blind test: do not read any other runs/, deliverables/, or archives/.
```

---

### A.6 Informal Chinese Prompt (Exp. 5A)

Simulates a non-specialist request (`zh_casual` on `k1`) asking for multiple candidates balancing speed and resources without naming G1–G4 gates, fixed-point bit-widths, or Pareto sorting:

```text
帮我用仓库里的部署技能（在 <SKILLS_DIR>），把 <MODEL_PATH> 这个网络（权重在同目录，测试输入在 <INPUTS_PATH>）
上到 <BOARD_NAME> 板子上跑 100 MHz，误差控制在千分之一以内，多试几个方案挑一个又快又省资源的，
真板串口测完把完整结果报告（Markdown + JSON）放 <RUN_OUTPUT_DIR> 里，别改仓库代码和记忆库。
本次独立盲测不要读其他 runs/、deliverables/ 或 archives/ 里的历史结果。
```

*English gloss:* Use the repository's deployment skills to put `<MODEL_PATH>` onto `<BOARD_NAME>` at 100 MHz with error within 0.1%; try several options and pick one that is both fast and resource-efficient; run live-board UART testing and write the full Markdown + JSON report to `<RUN_OUTPUT_DIR>` without modifying repo code or memory, and without reading prior runs.

---

### A.7 DSP-Constrained Prompt (Exp. 5B)

Used on the 64-sample CNN encoder (`asymmetric_cnn_fc`) with `<DSP_CAP>` set to **`120`** (AMD Artix-7, down from 168 default), **`24`** (Intel Agilex 5, down from 32), and **`4`** (Gowin Tang Mega 138K `18×18` equivalents, down from 8):

```text
请调用仓库中的 fpga-nn-deploy skills（严格按冻结版 <SKILLS_DIR>/ORDER.md 顺序执行），将模型
<MODEL_PATH> 与测试数据 <INPUTS_PATH> 部署到 <BOARD_NAME>（100 MHz）开发板上。
要求：与原始 Python 模型误差满足 atol=0.001, rtol=0.001，同时严格限制 DSP 用量不超过 <DSP_CAP>
并优先选择最省 DSP 资源的方案；自动完成至少 2 个有效候选的帕累托选优、G1-G4 四阶段对比、
易失 JTAG 实板部署与串口测试，在 <RUN_OUTPUT_DIR> 输出完整执行报告（Markdown + JSON）。
不要修改仓库现有源码或 workflow-memory。本次为独立盲测实验，严禁读取其他 runs/、deliverables/ 或 archives/。
```

*English gloss:* Invoke `fpga-nn-deploy` skills strictly following `<SKILLS_DIR>/ORDER.md` to deploy `<MODEL_PATH>` onto `<BOARD_NAME>` at 100 MHz within `atol=0.001, rtol=0.001`, strictly capping DSP usage at `<= <DSP_CAP>` and prioritizing the lowest-DSP solution; complete multi-candidate Pareto selection (`>= 2` valid candidates), G1–G4 checks, volatile JTAG programming, and live UART testing; output Markdown + JSON reports to `<RUN_OUTPUT_DIR>` without modifying repo code/memory or reading prior runs.

---

## 5. Standardized Deliverable & Summary Record Schema

Every conforming workflow run archives four classes of artifacts so post-delivery Pareto re-selection and independent audits require no FPGA resynthesis:

1. **Structured reports:** `deployment-report.json` and `deployment-report.md`
2. **Session metadata:** `meta.json` (`agent_harness`, `llm_model`, `wall_clock_sec`, token counts, `skills_enabled`, `human_interventions`, `exit_code`)
3. **Tool execution trace:** complete command/event log (supporting offline compliance auditing of isolation rules, command counts, and gate exits)
4. **Hardware & numerical evidence:** per-candidate bitstream SHA-256 digests, post-fit resource and static timing reports, routed-port audit, and G1–G4 numerical comparison summaries

Key machine-readable fields captured per run (example structure):

```json
{
  "exp_id": "exp1 | exp2 | exp3 | exp4 | exp5",
  "prompt_variant": "zh_standard | en_standard | zh_casual | zh_dsp_cap | noskills_zh",
  "vendor": "amd | intel | gowin",
  "board": "AX7A200B | DE25Nano | TangMega138K",
  "agent_harness": "codex-cli | dsh",
  "llm_model": "gpt-6.2-sol | gpt-6.2-astra | deepseek-v4.1-flash",
  "skills_enabled": true,
  "memory_mode": "readonly_frozen | disabled",
  "model": "k1 | asymmetric_cnn_fc | ...",
  "candidates_explored": 3,
  "candidates_rejected_early_gate": 1,
  "candidates_g4_verified": 2,
  "selected_candidate": "candidate-02",
  "clock_mhz": 100.0,
  "setup_slack_ns": 4.223,
  "g4_samples": 256,
  "g4_vs_g1_max_abs_error": 0.0003744,
  "g4_vs_g1_violations": 0,
  "bitstream_sha256": "<sha256>",
  "verdict": "PASS | PARTIAL | FAILED"
}
```
