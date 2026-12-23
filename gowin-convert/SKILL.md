---
name: gowin-convert
description: Convert linear Keras models and single-input, single-output ONNX DAGs to fixed-point RTL for Tang Mega 138K, with native inference, integer reference and XSim checks.
---

From the checkout root, invoke the control interpreter with a fresh candidate directory.

```powershell
framework/.venv/Scripts/python.exe opt4-workflow/skills/gowin-convert/scripts/convert_gowin.py --model starter-models/k1/original/KERAS_1layer.json --weights starter-models/k1/original/KERAS_1layer_weights.h5 --inputs starter-models/k1/verification/inputs.json --out 'runs/<RUN_ID>/convert' --mac-lanes 4 --synthesis
```

Keras 2 JSON uses its companion H5 weights and `python_k1`. Quantized JSON uses `python_qkeras` and its companion H5. Pass a standalone `.keras` or full-model `.h5` to load it with `python_mlp` or the optional `python_keras_h5` runtime entry for H5. The native loader recomputes every supplied input row, including the suite's 256- and 100-sample sets. The exporter evaluates QDense and QConv2D weight and bias quantizers with native QKeras and records deterministic activation transitions on the candidate grid. Give each precision or lane count its own output directory. Exit 0 means PASS, 2 means numerical rejection before XSim, and 3 means RTL gate rejection. The optional synthesis stage targets the configured part and revision using `run syn`.

Use the [deployment workflow](../fpga-nn-deploy/SKILL.md) for automatic candidates. Its G1 probe measures input, coefficient and per-layer peaks across the supplied rows, including pre-activation peaks in Keras. The planner adds 12.5% range headroom and keeps a minimum of eight integer bits. At standard tolerance it starts with sixteen fractional bits and adds one fractional bit per input magnitude octave starting at 512. Its automatic ROM budget is 4096 entries at the standard tolerance and can reach 8192 for tighter tolerances. It sweeps 1 and 4 MAC lanes for smaller programs and 1 and 2 for large activation buffers, wide samples or wider arithmetic. It screens a 12-bit candidate before the two higher-precision configurations. The full archived plan and G2 verdicts show how the calibration and selection worked.

## Arithmetic

Set `--total-bits W --int-bits I --lut-entries N --mac-lanes P`. Defaults are 24, 8, 4096 and 1. The supported grid is signed, with 1 ≤ I ≤ W ≤ 52. Host inputs use floor and saturation. Coefficients and biases use nearest-even rounding and saturation. Each dot product accumulates full products in a signed accumulator wide enough for its entire reduction. The core arithmetic-shifts once at the output, adds the bias and saturates to W bits. Batch normalization uses a quantized scale and offset. Flatten and reshape retain C-order, and softmax groups along the last dimension.

The sigmoid ROM samples the uniform grid starting at −8 with step 16/N. The exponential ROM samples exp(−x) starting at zero with the same step. Both use nearest-bin indices with endpoint clamping. Softmax subtracts the group maximum, sums unsigned exponential codes, and uses a restoring integer divider with floor rounding. G2 uses tensor operations directly on the IR. G3 consumes independently compiled lane instructions.

## Hardware and evidence

Each MAC lane has a synchronous coefficient/address ROM, an activation RAM read port, a signed registered multiplier and a wide accumulator. A registered adder tree combines lane partial sums. Boundary bubbles drain pending writes before the next layer reads its input. Code ROM capacity scales with the number of scheduled MAC groups, including spatial positions of convolutions. Check the synthesis report for large graphs.

Stage every file under `rtl/` together. Simulator and synthesis working directories must contain the ROM files referenced by basename in `$readmemh`. The source `wrapper.json` binds the packed parallel interface, original model contract, and core hash. The validated `host_geometry.json` records byte padding and transport widths. Drive a stable packed input and input-valid with start, sample results on done, and release start before the next request. Element 0 occupies the least significant field. The existing `host_avld_adapter.v` provides this handshake for the UART transport.

Use `g1/reference.npy` for native values, `g2/fixed_raw_int.npy` and `g3/rtl_raw_int.npy` for signed output codes, and `g3/summary.json` for per-sample compute cycles and protocol checks. Compare `arithmetic_identity.json` digests when ranking candidate hardware. Numerical tolerances default to `--atol 0.001 --rtol 0.001`. Inspect all G2 violations in its summary and tool failures in the corresponding console logs. Synthesis primitive counts are available in `synthesis/summary.json`. Timing sign-off requires a later board implementation.


Channels-last Conv2D accepts independent height and width strides, SAME or VALID padding, and optional bias. G2 uses padded image patches. The scheduler omits off-image products and partitions each reduction over the configured lanes.

ELU and Softsign use interpolated magnitude ROMs covering the signed grid, including its most negative code. ELU passes nonnegative inputs through and stores the configured alpha in its negative-branch table. Softsign restores the sign after interpolation. The table budget controls the intervals per octave. Repeated interior Conv1D windows can share instructions using incremental source and destination addresses.

For a standalone model requiring a different installed Keras backend, set the run-specific runtime's `python_mlp` and `keras_backend` together, or set `python_keras_h5` and `keras_h5_backend` for H5. The G1 summary records the interpreter, Keras version and backend.

The deployment workflow selects the stable-input loader and on-chip UART receive RAM from 4096 input bits. The direct converter's `--stable-input` selects the same loader. Hold the input stable from start through done. The direct converter's default core snapshots the input on start.
The stable-input loader registers a full word-address decode and reduces the selected words through a pipelined OR tree. Folded convolution schedules reuse interior instructions and ping-pong large activation buffers.
Large stable-input programs store repeated pipeline drain bubbles as counted idle loops. This preserves cycle timing while reducing instruction ROM depth.
With stable input, readout holds each result RAM address through a separate capture clock and writes the corresponding result field directly.

Pass an ONNX file as `--model` and register its interpreter under `python_onnx`. The CPU reference uses ONNX Runtime. QONNX channels-last convolutions expand to standard transpose and convolution nodes for this execution. The fixed-point compiler follows named tensor edges, including shared branch inputs, elementwise addition, layout transposes, LeakyReLU and concatenation. Constant quantized convolution weights can come from initializers, DequantizeLinear, or supported QONNX weight quantizers.

Keras spatial layers include valid max pooling, nearest-neighbor upsampling and transposed convolution with unit dilation and implicit output padding. For at least 512 outputs of eight or more bits, the board samples each result word and address into RAM. The UART serializer packs the words least-significant bit first, including across unaligned byte boundaries, and computes the CRC over the transmitted frame.
