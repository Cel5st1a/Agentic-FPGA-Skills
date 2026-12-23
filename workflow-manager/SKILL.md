---
name: workflow-manager
description: Use when the user requests complete original, fixed-reference, vendor simulation and FPGA numerical comparisons, multiple design candidates, Odatix optimization, or an audited deployment report.
---

# Complete FPGA verification and candidate selection

## DE25-Nano Altera workflow

Follow [ORDER.md](../ORDER.md#de25-nano-altera) and the [canonical PowerShell commands](../fpga-nn-deploy/SKILL.md#six-step-execution-contract).

1. `opt4-workflow/skills/scripts/line/prepare_task.py` freezes the prompt inputs, computes fresh G1, and writes `deployment.yaml` and bounded, memory-informed `cases.json`. Validate the plan before execution.
2. `opt4-workflow/skills/scripts/line/run_workflow.py --backend altera --execute` first screens `g1,convert,patch,g2` for all proposed cases. It records candidate-local failures, skips identical effective firmware, and tries the remaining eligible candidates until two distinct candidates have independently verified live G4 or the budget is exhausted. Omit `run_dir` in fresh cases so the runner creates `<output>/candidates/<id>`. Without `--execute`, the Altera path audits supplied archived candidates.
3. Each candidate uses Questa RTL for G3 and live UART for G4. The bench lock covers programming and capture. Native Odatix 4.0.0 ranks worst adapter cycles and Fitter DSP. `run_workflow.py --finalize` re-audits a passing archive and recomputes ranking from saved evidence.
4. `opt4-workflow/skills/scripts/line/generate_report.py` writes the JSON and Markdown reports. Add `--record-memory` only after a finalized live PASS. Preserve `workflow.json`, `candidate-result.json`, raw logs and all failures.

`run_workflow.py` exits 0 on PASS or successful finalize, 1 on incomplete/failed execution or a finalization exception, and 2 for CLI usage errors. `prepare_task.py`, `run_altera_candidate.py`, and `generate_report.py` return 0 for success in the requested mode or 2 for handled errors or invalid usage. The report helper forwards the memory writer's exit when recording. Read the structured verdict even when the report command succeeds.

Use this workflow for four-level verification and multi-candidate selection. Read the run contract and current workflow status. The contract supplies the model, weights, samples, arithmetic settings and board identity.

## AX7A200B Xilinx workflow

### Required outcome

The completed result contains G1 original-model outputs, G2 independently evaluated fixed arithmetic, G3 vendor C simulation and G4 independently decoded real FPGA outputs. Each level covers every original input and output. Six pairwise comparisons, raw source identities and first differing indices appear in the report. Missing or unsupported levels leave the task incomplete.

Invoke Odatix Workflow with at least two distinct configurations. Preserve all proposed candidates, failed stages and returned errors. At least two candidates must complete all four levels and the shared physical requirements. Invoke native Odatix non-dominated sorting on measured adapter cycles and DSP. The report records the front, tie-breaking rule and selected candidate.

### Operations

Use `workflow_inspect` to read the current contract, requirements, status and actual candidate failures. Submit multiple candidates using `workflow_submit`. Each candidate contains its ID, precision, reuse factor and optional named layer overrides. Submit arithmetic hypotheses based on the supplied contract and current feedback.

The `changes` keys are complete contract paths. For a reuse override use `hls_config.LayerName.<observed_layer_name>.ReuseFactor` with an integer value. The corresponding table fields end in `ExpTableSize` and `InvTableSize`. The tool validates this syntax before starting a batch.

For an initial batch, preserve the declared arithmetic and include the baseline and one higher reuse choice. Higher reuse usually reduces concurrent multipliers. Consider lower reuse after inspecting resource headroom. Conversion may report that a requested layer reuse factor was adjusted. Use the exact observed layer name and emitted value to correct the declaration, then submit a new batch. A numerical mismatch requires reading its level and first differing sample before choosing a precision change. Resource or timing failures require reading actual estimates or routed reports. Keep the model, weights, sample count and acceptance tolerances fixed.

The executable entry point is `scripts/line/run_workflow.py`. It runs the full Odatix batch, evaluates the independent reference, obtains vendor and board results, invokes native Odatix selection, and writes a report. Use a fresh output directory. Runtime paths and confirmed board connection are supplied separately from the model task.

```powershell
& <control-python> opt4-workflow/skills/scripts/line/run_workflow.py --backend vivado --deployment <deployment.yaml> --cases <candidates.json> --runtime <runtime.json> --output <new-output>
```

The Vivado batch audits a 100 MHz board clock and uses the built-in `atol=rtol=0.001` for its six comparisons. Explicit physical ceilings belong in the Vivado runtime `caps` object as absolute `lut`, `ff`, `dsp`, or `bram` counts. Check user-specific tolerances, resource fractions and latency limits against the saved numerical arrays and routed/capture evidence before claiming compliance. If the built-in gate fails under a different contract, report both outcomes.

### Failure and completion

If a batch returns incomplete, inspect its actual errors and submit a justified revision within the shared candidate budget. Preserve the failed batch. Long RTL diagnostics are optional and require a bounded diagnostic purpose. The four numerical levels use vendor C simulation and actual board execution.

Call `workflow_finalize` for the successful attempt. It re-reads original numerical sources, programming and raw UART evidence, model and configuration hashes, physical reports, and Odatix ranking inputs. A single candidate or an incomplete fourth level fails completion. A free-text declaration of success cannot complete the workflow.

The final answer identifies the selected configuration and report, states the sample/output coverage at each level, summarizes observed failures and repairs, and gives the actual selection criteria. Scope any portability claim to the models and operators actually validated.


### Claude Code CLI entry

When workflow_inspect/workflow_submit/workflow_finalize are not registered tools,
use the available terminal and file tools. Read the contract and saved workflow.json,
write candidate JSON, invoke scripts/line/run_workflow.py with deployment, cases,
runtime and a fresh output directory, then invoke --finalize on the completed run.
Do not invent calls to tools that are not registered. Success requires the executable
audit, complete numerical evidence and real Odatix selection.

For large parallel convolution graphs, inspect actual HLS feedback and consider
streaming/resource scheduling while preserving numerical checks. Verify activation
repairs apply to the emitted stream header as well as the scalar header. Independent
reference coverage must include repacking/padding operations that conversion emits.
