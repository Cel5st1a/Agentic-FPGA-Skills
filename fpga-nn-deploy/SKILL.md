---
name: fpga-nn-deploy
description: Deploy neural networks to TangMega138K (Gowin) or AX7A200B (Xilinx) with accuracy, timing and resource constraints, four-stage G1-G4 verification, Pareto selection, volatile JTAG and UART reports.
---

# FPGA neural network deployment

Read [AGENTS.md](../../../AGENTS.md) and follow [ORDER.md](../ORDER.md) from the repository root.

- **TangMega138K** uses the [verified hardware facts](../../../reference/board-manuals/TangMega138K-verified-facts.md), [local runtime](../../../runtime-gowin.json) and the workflow below.
- **AX7A200B** uses the existing [Xilinx P1–P5 route](../ORDER.md#ax7a200b-上板流程) and [workflow manager](../workflow-manager/SKILL.md) for the explicit four-level workflow.

## TangMega138K

The TangMega138K route has completed 100 MHz board verification for the 15-model suite. The supported graphs in that suite cover Keras 2/3, QKeras and ONNX/QONNX, with Conv1D, Conv2D, MaxPool, UpSampling, BatchNormalization, ELU, Softsign, LeakyReLU and Concat among the supported operators. See [gowin-convert](../gowin-convert/SKILL.md) for frontend and operator limits.

1. Resolve the model, any companion H5 weights, and the frozen JSON inputs. A directory with one supported model and standard input layout can be passed directly. Use `--weights` if discovery is ambiguous. The workflow scores every finite sample supplied in the JSON, including the suite's 256- and 100-sample sets. Supply the encoder-boundary residual inputs for a waveform model and record their provenance.
2. Check local control/model Python, XSim tools, Gowin `gw_sh`, Programmer CLI and Odatix 4.0.0. Use a free bench and confirm the Gowin EDA lock is absent. The hardware stage checks the live bridge and JTAG target against the verified profile before SRAM programming.
3. Run the workflow in its assigned fresh directory. The G1 range probe and graph geometry choose the precision, MAC sweep and input loader before G2. The matrix includes a narrow G2 screen and two higher-precision lane configurations by default. Qualifying G2 candidates run G3 before Gowin builds. Timing, pin and resource signoff gates UART capture. The workflow keeps the two probe samples and all scored UART responses per qualifying build, and ranks board adapter-cycle medians against DSP18×18 equivalents.

```powershell
$fpgaPython = 'framework/.venv/Scripts/python.exe'
$fpgaWorkflow = 'opt4-workflow/skills/scripts/line/run_gowin_workflow.py'
$fpgaRun = 'runs/<RUN_ID>'
& $fpgaPython $fpgaWorkflow --model starter-models/k1 --inputs starter-models/k1/verification/inputs.json --board TangMega138K --clock-mhz 100 --atol 0.001 --rtol 0.001 --min-candidates 2 --output $fpgaRun
```

Use `--dsp-cap N` to enforce a strict resource limit and prefer lower DSP usage on the first Pareto front. The default selects the lowest median adapter latency on that front. `--dry-run` runs the G1 probe and prints the resulting plan. `--skip-board` archives G1–G3 and leaves physical timing and board metrics unmeasured. `--runtime` selects the local runtime record. The shared `run_workflow.py --runtime runtime-gowin.json` entry also routes Gowin CLI arguments.

After the workflow finishes, rerun the independent review from archived evidence.

```powershell
& $fpgaPython $fpgaWorkflow --finalize $fpgaRun
```

Require `verdict: PASS`, `finalized: true` and `hardware_verified: true` in `report/deployment-report.json`. The JSON includes Appendix B.3 fields, the six comparisons, candidate metrics and the native Odatix fronts. The Markdown report and `SHA256SUMS.txt` accompany it. Use the archived command exits, routed reports, programming receipt and raw UART events to diagnose failures. Keep workflow memory frozen.

The workflow holds large inputs stable during inference and automatically selects on-chip RAM UART receive and transmit paths for qualifying frame widths. Each timing-qualified candidate completes its full UART capture before the next board build. A single measured candidate yields PARTIAL when the plan requires two.
