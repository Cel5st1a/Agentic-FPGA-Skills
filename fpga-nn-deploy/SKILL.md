---
name: fpga-nn-deploy
description: >-
  Deploy neural networks to FPGA (DE25-Nano / DE25Nano, Agilex 5, AX7A200B) from a model path and test data with accuracy, timing and resource requirements. Route hls4ml conversion, Pareto selection, four-stage G1-G2-G3-G4 verification, volatile JTAG, UART board testing and execution reports. 用于神经网络 FPGA 部署，接收模型路径、测试数据和精度、时序、资源约束，执行 hls4ml 转换、Pareto 优选、四级验证、JTAG 下载、UART 实板测试与执行报告。
---

# FPGA neural network deployment

Read [AGENTS.md](../../../AGENTS.md) for safety rules and follow [ORDER.md](../ORDER.md) in strict order. Execute from the repository root.

## Prompt input parsing

- Resolve the model path and any companion H5 weights. JSON graph formats require one weight companion. Pass `--weights` when provided or when automatic lookup is ambiguous.
- Resolve test inputs in JSON, NPY, or NPZ. The leading dimension is the sample axis. JSON objects and NPZ use `inputs` by default. Pass `--inputs-key` for a different key.
- Optionally pass `--reference` and `--reference-key` (default `reference`). Preparation cross-checks supplied values against fresh G1 with absolute tolerance `1e-4` before freezing the fresh output. Keep fresh G1 enabled for deployment.
- Resolve `DE25Nano` or `AX7A200B`, clock MHz, and nonnegative `atol` and `rtol`. Preserve explicit zero. DE25-Nano Rev. B supports only 100 MHz in this flow.
- Pass requested `--max-resource-fraction`, `--dsp-cap` (Altera Fitter units), and `--max-cycles`. DE25-Nano defaults to fraction `1.0` with no separate DSP or cycle cap. An explicit cycle cap applies to worst measured core and adapter cycles.
- Use all original inputs by default. Pass `--samples` only for an explicitly requested nonempty prefix. Allocate a fresh `runs/<task-id>`.

## Six-step execution contract

### 1. Preflight and route by board

`DE25Nano` uses Windows and local WSL2 for Linux-only Altera tools. Read the [Rev. B profile](../board-profiles/DE25Nano/board_profile.md) and [local runtime](../board-profiles/DE25Nano/runtime-altera-local.json). Check the selected interpreter, backend, tool availability and native WSL staging. Verify bench availability and revalidate current JTAG and UART identity before loading the board.

`AX7A200B` uses Vivado/Vitis and the [Xilinx orders and commands](../ORDER.md#ax7a200b-xilinx). Use its original-model UART path or explicit four-level workflow as requested. For the latter use `run_workflow.py --backend vivado` with a verified local Vivado runtime, then `--finalize` and the existing Vivado report and [memory path](../workflow-memory/SKILL.md). Use the commands below for DE25Nano.

Populate the variables from the prompt. The tolerance values shown are examples.

```powershell
$py = 'framework/.venv/Scripts/python.exe'
$runtime = 'opt4-workflow/skills/board-profiles/DE25Nano/runtime-altera-local.json'
$model = 'D:/path/to/model.keras'
$inputs = 'D:/path/to/test-data.npz'
$clockMHz = 100
$atol = 0.001
$rtol = 0.001
$task = "runs/de25-$([guid]::NewGuid().ToString('N'))"
$extra = @()
```

### 2. Prepare the task

Append supplied options to `$extra` as argument pairs, for example `$extra += @('--reference', 'D:/path/to/reference.npy', '--dsp-cap', '200')`. Use `--max-candidates` to set the candidate budget (default 3, minimum 2).

```powershell
& $py opt4-workflow/skills/scripts/line/prepare_task.py --model $model --inputs $inputs --board DE25Nano --clock-mhz $clockMHz --atol $atol --rtol $rtol --runtime $runtime --output "$task/prepared" @extra
```

Check `$LASTEXITCODE` after each command. Prepare writes normalized `inputs.json`, fresh G1 in `original-python-output.json`, `prepared-meta.json`, `deployment.yaml`, and plan-validated, memory-informed `cases.json`.

### 3. Validate the plan

```powershell
& $py opt4-workflow/skills/scripts/line/run_altera_candidate.py --deployment "$task/prepared/deployment.yaml" --runtime $runtime --run-dir "$task/preflight" --plan-only --plan-out "$task/plan.json"
```

Inspect the backend, selected interpreter, stage commands, constraints and expected files. Plan-only writes the optional plan file without invoking tools or probing the live board.

### 4. Execute the Pareto workflow

```powershell
& $py opt4-workflow/skills/scripts/line/run_workflow.py --backend altera --deployment "$task/prepared/deployment.yaml" --cases "$task/prepared/cases.json" --runtime $runtime --output "$task/workflow" --execute
```

Screen `g1,convert,patch,g2` before EDA, then run `ahls,wrapper,board,g3,quartus,program,g4`. G3 uses four parallel Questa jobs and two repeats. Quartus Pro 26.1 signs off 100 MHz timing, pins, and resource limits (100% by default). Eligible wide scalar streams use an M20K-backed UART wrapper. The exclusive bench phase loads the current hash-verified volatile `.sof` and captures all samples on the validated COM7 bridge. Apply the [numerical and coverage gates in ORDER.md](../ORDER.md#de25-nano-altera).

The runner preserves failures and skips duplicate effective firmware. It proceeds until at least two distinct candidates pass live G4 and independent verification or the case list is exhausted. Odatix 4.0.0 ranks measured worst adapter cycles and Fitter DSP. The first-front tie-break uses cycles, DSP, ALM, then ID.

### 5. Independently finalize passing evidence

```powershell
& $py opt4-workflow/skills/scripts/line/run_workflow.py --finalize "$task/workflow"
```

Run after workflow exit 0 and saved `status: PASS`. Finalization re-reads numerical sources, programming and UART provenance, Quartus evidence, firmware identities, and native ranking.

### 6. Report and record memory

On successful finalization, generate the reports and record audited memory.

```powershell
& $py opt4-workflow/skills/scripts/line/generate_report.py --run "$task/workflow" --output "$task/report" --record-memory
```

For a failed or partial execution with `workflow.json`, run the following command. For a standalone candidate, point `--run` to the directory with `candidate-result.json`.

```powershell
& $py opt4-workflow/skills/scripts/line/generate_report.py --run "$task/workflow" --output "$task/report"
```

If the workflow archive was never created, report the failing command, exit code, and available preparation evidence. Read `deployment-report.json` and bilingual `deployment-report.md`. Claim hardware success only when the report has `verdict: PASS`, `finalized: true`, and `hardware_verified: true`. Use a fresh report output directory for any subsequent report attempt.

## Exit codes

| CLI | 0 | 1 | 2 | Other structured exits |
| --- | --- | --- | --- | --- |
| `prepare_task.py` | Prepared | | Invalid or failed preparation/usage | |
| `run_altera_candidate.py` | Valid plan or requested stages completed | | Handled failure or invalid usage | |
| `run_workflow.py` | Workflow PASS or finalize succeeded | Workflow incomplete/failed or finalize error | Usage | |
| `generate_report.py` | Report written and requested recording succeeded | | Invalid input, report error, or memory refusal | Forwards memory writer exit |
| Quartus `run_quartus.py` | Signoff passed | | Invalid | 4 compile or signoff failed |
| Conversion, Questa, programmer and Altera UART | Ready/pass for requested mode | | Invalid | 3 blocked, 4 failed |

Use saved evidence to determine coverage and the live verdict.

## Seven supported Altera model formats and automatic routing

| Model | Contract frontend | Runtime key |
| --- | --- | --- |
| Keras 2 JSON + H5 weights | `keras_json_weights` | `python_k1` |
| Keras 2 standalone `.h5` | `keras_h5` | `python_k1` |
| Keras 3 `.keras` archive | `keras_archive` | `python_mlp` |
| Keras 3 standalone `.h5` | `keras_h5` | `python_mlp` |
| ONNX `.onnx` | `onnx` | `python_onnx` |
| QONNX `.onnx` | `onnx` | `python_onnx` |
| QKeras JSON + H5 weights | `qkeras_json_weights` | `python_qkeras` |

Standalone H5 uses `keras_version` metadata and rejects missing or unsupported versions. JSON graph layer classes identify QKeras. See [conversion coverage](../altera-hls-convert/SKILL.md).

## Failure recovery

| Failure | Evidence and bounded action |
| --- | --- |
| LAB overflow | Compare core and wrapper usage. Check M20K buffering for wide scalar UART and inspect effective reuse and generated array expansion for a core bottleneck. |
| Questa `vopt-14408` | Confirm whether Questa Starter reached its instance limit. Inspect the first optimizer error, generated instance expansion, effective reuse, and wide-Dense/Conv/spatial patch records. Check source and ROM coverage if the transcript points to a missing dependency. |
| M20K overflow | Inspect workspace/FIFO, weight ROM, LUT tables, and UART RAM. Screen the smallest justified banking, reuse, or table-depth change through G2. |
| G2 accuracy | Locate the first failing sample/output and inspect effective precision, rounding, quantizers, and LUT range. Keep the graph, weights, samples, and tolerances fixed. |
| Questa timeout | Distinguish compilation, license liveness, and long simulation from the logs. Try `verification.questa_batch_size: 8` for long spatial cases, keeping four jobs, two repeats, and full coverage. |

Preserve failed evidence. Changed configurations get fresh attempts. Stop when the agreed candidate budget runs out and report the actual incomplete result.

## Hard red-lines

- Program only the current run's volatile JTAG `.sof` after checking its SHA-256 against the archive's `SHA256SUMS.txt`. Never write Flash.
- Keep secrets, credentials and license contents out of logs, reports and commits.
- Use sourced hardware facts. Leave unknowns `TBD` and block dependent work until verified.
- Record observed metrics and verdicts. Missing values are `null` or `unknown`. Fixtures and historical bitstreams cannot establish this run's hardware verification.
- Use a fresh `runs/<task-id>` for each independent attempt. The default DE25-Nano resource cap is 100% of each reported Fitter capacity.
