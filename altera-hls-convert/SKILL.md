---
name: altera-hls-convert
description: >
  Intel/Altera（DE25-Nano / Agilex 5）定点转换技能：把支持的 Keras、ONNX/QONNX 或 QKeras 模型经
  hls4ml Altera/SYCL 后端转换成定点 C++，审计请求与有效精度及 Sigmoid LUT 深度/表精度，
  从 HLS IP Gen 导出的真实端口/握手/几何生成符合 host_geometry.py 契约的 wrapper.json，
  并生成独立 Python 定点 G2 参考。工具或后端缺失时 fail-closed 返回
  UNSUPPORTED/BLOCKED，绝不静默降级或伪造工具输出。
allowed-tools: Bash, Read, Write, Edit, Grep, Glob
---

# altera-hls-convert（Intel/Altera 定点转换）

本技能是 Intel/Altera 产线 Phase 1 的转换层，与 `hls4ml-convert`（AX7A200B/Vitis 路径）
平行。按 [ORDER.md](../ORDER.md#de25-nano-altera) 执行。

## 硬事实（必须尊重，不得包装成已实现）

1. 本机已验证 hls4ml 1.3.1 的 `oneAPI` 后端，deployment 使用 `backend: oneAPI`。
   后端缺失仍返回 UNSUPPORTED 并列出已安装后端，禁止静默切换到 Vivado/Vitis。
2. 已验证 HLS IP Gen Beta 2026.1、Quartus Pro 26.1、Questa Starter 2025.3 与真实 RTL 许可门禁。
   目标 DE25-Nano Rev. B `A5EB013BB23BE4SCS`，硬件事实以 board profile 和 provenance 为准。
3. 全程 Windows 本机 + WSL2 Ubuntu-24.04。HLS 经 Apptainer `ahls-sh` 执行，容器仅挂载
   `/home/<user>`，看不到 `/mnt/d`；工程、兼容头和 stub 必须复制到 native WSL2 ext4。
   精确路径读取 `board-profiles/DE25Nano/runtime-altera-local.json`，不使用远程服务器。
4. 任何字段（版本、backend、端口、精度、TableSize、周期）只写**观测到的实际值**；
   观测不到就是 `null` / `NOT_OBSERVED`，绝不填猜测值。

## 触发条件

- 需要把冻结模型转换成 Intel/Altera Agilex 5 的定点 C++；
- 需要生成/核对 G2 独立定点参考；
- 需要核对 hls4ml 转换的“请求 vs 有效”精度、Sigmoid LUT 深度与表精度；
- 需要把 HLS IP Gen 实际导出端口/握手/几何物化为 `wrapper.json`；
- 用户说“Altera 转换”“SYCL 定点 C++”“G2 参考”“wrapper.json”。

## 不适用

- AX7A200B/Vitis 路径（用 `hls4ml-convert` + `vitis-build-agent`）；
- HLS 综合/Quartus 板级编译（`quartus-manager`，本阶段不实现）；
- Questa 仿真与 G3（用 `questa-sim`）；
- 训练、剪枝、自动搜索“最优精度”：本技能只做显式请求的转换与审计。

## 输入

| 输入 | 必需 | 说明 |
| --- | --- | --- |
| `deployment.yaml` | 是 | 冻结部署契约：`model.path/associated_files/frontend`、`precision`、`reuse_factor`、`strategy`、`io_type`、`clock_period_ns`，可选 `hls_config`（含 `LayerName.*.TableSize/Precision`）、`verification` |
| 模型与权重 | 是 | JSON 模型必须有一个 H5 权重文件。独立 H5、Keras archive 和 ONNX/QONNX 从模型文件加载。 |
| `inputs.json` | 是（G2） | 覆盖全部契约样本，一行为一个样本 |
| HLS IP Gen 端口记录 | 是（wrapper） | 从真实导出捕获的 `hls-ip-ports.json`（schema 见下） |
| `original-python-output.json` | 是（部署 G2 门禁） | 每个 G2 输出必须通过 G1 容差 |

目标器件 OPN **只允许**来自 `deployment.part` / `deployment.target_part` /
`deployment.fpga.part` 或 `board_profile.fpga.part`；任何含 `TBD` 的值一律
`TARGET_PART_UNRESOLVED`（BLOCKED），不得猜器件、不得复制其它板卡。

## 输出

| 产物 | 路径（由调用方指定） | 内容 |
| --- | --- | --- |
| hls4ml 定点 C++ 工程 | `--output` | `firmware/*.cpp/.h`、`hls4ml_config.yml`、weight 文件 |
| 转换证据 | `--evidence`（默认 `output` 同级 `convert-evidence.json`） | status/error_code/missing_evidence、backend 探测、请求配置、日志与文件 SHA-256 |
| 有效配置清单 | `--effective-config`（默认 `output` 同级 `effective-config.json`） | 请求 vs 有效精度、逐层 Precision、Sigmoid `TableSize`/表精度、生成 typedef/表宏、`status: MATCH/DIFFERS/INCOMPLETE` |
| G2 参考 | `--output`（`fixed-reference.json`） | 每样本 float 输出 + 有符号定点码、量化规则、LUT 规则与表哈希、G1 容差对照 |
| G2 码表 | `--output/g2-codes.json` | `format{total_bits,integer_bits,rounding}` + `codes`，供 `questa-sim` 逐位比较 |
| wrapper.json | `--output` | 符合 `board-host-io/scripts/host_geometry.py` 契约的核心接口/几何记录 |

**不输出、也不声称**：真实转换成功（除非真实 hls4ml 后端可用）、真实 HLS IP Gen 导出、
真实 RTL/板端数值结论。`numerical_verdict` 固定为
`NOT_EVALUATED_BY_THIS_SCRIPT` / `NOT_A_BOARD_OR_ACCEPTANCE_CLAIM`。

## 执行

从 Windows 控制端运行 [canonical entry](../fpga-nn-deploy/SKILL.md#six-step-execution-contract)。oneAPI 转换使用本地 WSL2 模型环境。底层 WSL 脚本使用 WSL 可见路径，ahls 容器的工程输入存放于 native ext4。独立 G2 在对应模型环境运行，QKeras 的 NumPy/h5py 路径可使用 Windows 控制端。

| 模型格式 | 契约 frontend | runtime key |
| --- | --- | --- |
| Keras 2 JSON+H5 | `keras_json_weights` | `python_k1` |
| Keras 2 独立 H5 | `keras_h5` | `python_k1` |
| Keras 3 archive | `keras_archive` | `python_mlp` |
| Keras 3 独立 H5 | `keras_h5` | `python_mlp` |
| ONNX / QONNX（两种） | `onnx` | `python_onnx` |
| QKeras JSON+H5 | `qkeras_json_weights` | `python_qkeras` |

已验证 Dense、Conv1D/2D、BatchNorm 折叠、推理期 Dropout、ELU、Softsign、PO2 和 QActivation，以及 QONNX channels-last 分支 DAG（Transpose、Concat、LeakyReLU）和空间张量（MaxPooling2D、nearest UpSampling2D）。按已验证的算子和布局检查新模型。

### `hls-ip-ports.json`（HLS IP Gen 端口记录）最小 schema

`make_wrapper_json.py` **不解析 Verilog、不猜端口**；它消费的是从真实导出中捕获的端口记录：

```json
{
  "schema_version": 1,
  "source": {"tool": "HLS IP Gen Beta 2026.1", "tool_version": "2026.1",
             "export_path": "D:/intel-de25nano-dev/runs/<run-id>/p2-convert/k1-ip", "extracted_at": "2026-11-26T10:00:00+08:00"},
  "top": "myproject", "part": "<exact Agilex 5 OPN>",
  "clock": {"name": "ap_clk", "period_ns": 10.0},
  "reset": {"name": "ap_rst", "polarity": "active_high"},
  "handshake": {"protocol": "ap_ctrl_hs", "start": "ap_start",
                "done": "ap_done", "idle": "ap_idle"},
  "interface": {"style": "ap_vld_array_with_ap_ctrl_hs",
                "input_port": "input_1", "input_vld": "input_1_ap_vld",
                "input_bits": 240, "result_outputs": ["layer5_out"],
                "output_bits": {"layer5_out": 24}},
  "input_layout": {"elements": 10, "flatten": "c_order"},
  "output_layout": {"elements": 1, "flatten": "c_order"},
  "grids": {"input": {"total_bits": 24, "integer_bits": 8, "signed": true,
                      "source": "model_default_t"},
            "output": {"total_bits": 24, "integer_bits": 8, "signed": true,
                       "source": "result_t"}}
}
```

AXIS 核心使用 `interface.style: axis_stream_with_ap_ctrl_hs` +
`input_port/output_port/input_lanes_per_beat/output_lanes_per_beat/lane_bits`。
`--core-verilog` + `--geometry-source NAME=PATH` 可把生成的 header/defines/bridge
哈希绑定进 wrapper，`host_geometry` 会重读这些文件核对栅格与元素数；
未提供时 `geometry_binding.mode=manifest_only`、`status=NOT_RUN`，
**不得**把它当成已绑定真实源码。

## Fail-closed 规则（必须逐条实现并测试）

| 条件 | `error_code` | `status` | 退出码 |
| --- | --- | --- | --- |
| 契约缺字段/类型错误/精度冲突 | `CONFIG_INVALID` / `CONFIG_CONFLICT` | `CONFIG_INVALID` | 2 |
| hls4ml 不可导入 | `HLS4ML_IMPORT_FAILED` | `UNSUPPORTED` | 3 |
| 请求 backend 未安装 | `HLS4ML_BACKEND_UNAVAILABLE`（带 `available_backends`） | `UNSUPPORTED` | 3 |
| port record 缺字段 | `MISSING_FIELD`（带字段路径与期望规则） | `BLOCKED` | 3 |
| 器件 OPN 缺失或仍是 `TBD` | `TARGET_PART_MISSING` / `TARGET_PART_UNRESOLVED` | `BLOCKED` | 3 |
| 未安装 TensorFlow/Keras | `TENSORFLOW_MISSING` | `BLOCKED` | 3 |
| 未知接口 style | `UNSUPPORTED_INTERFACE_STYLE` | `CONFIG_INVALID` | 2 |
| 端口位宽/元素数/栅格矛盾 | `GEOMETRY_CONFLICT` | `CONFIG_INVALID` | 2 |
| 共享 `host_geometry.py` 拒绝 | `GEOMETRY_VALIDATION_FAILED` | `CONFIG_INVALID` | 2 |
| hls4ml 转换异常 | `CONVERSION_FAILED` | `FAILED` | 4 |
| 报告成功但没有生成 C++ | `NO_FIRMWARE_OUTPUT` | `FAILED` | 4 |
| G2 缺 numpy/h5py | `DEPENDENCY_MISSING` | `BLOCKED` | 3 |
| G2 不支持的层/激活 | `UNSUPPORTED_LAYER` / `UNSUPPORTED_ACTIVATION` | `CONFIG_INVALID` | 2 |
| 输出目录已存在且非空 | `OUTPUT_NOT_EMPTY` / `OUTPUT_EXISTS` | `CONFIG_INVALID` | 2 |

所有失败也会写出证据 JSON（含 `missing_evidence`），失败时不写 `wrapper.json`、
不写 G2 码表、不覆盖已有产物。

## 量化与 G2 语义（独立实现，显式记录）

- `ap_fixed<W,I>`：缩放 `2**(W-I)`；`--rounding trunc`（默认，等价已验证主机打包的
  floor/AP_TRN 规则）或 `round`（half-up）；溢出**饱和**到
  `[-(2**(W-1)), 2**(W-1)-1]`。
- Dense：权重、bias、输入都量化到该层栅格；整数乘积累加（bias 左移 F 位）后**每层只
  rescale/饱和一次**；跨层精度不同时显式重投影到下一层栅格。
- ReLU：`max(0, code)`；Sigmoid：深度 `TableSize`、表精度与输入范围可配的显式 LUT。
  默认按部署契约 `hls_config.LayerName.*.TableSize` 取深度；表值默认解析式 bin-center。
  **只有**用 `--lut-table` 提供从真实生成工程观测到的表时，才可与该表比较；
  解析式表不声称与任何厂商生成器逐位一致。
- 部署候选在 EDA 前强制 G2 对 G1 的逐值容差 `abs(err) <= atol + rtol*abs(G1)`。使用契约值并保留显式零值。任何超差拒绝该候选。G2 定点码用于 Questa G3 的逐位门禁。

## 离线/真实模式边界

| 模式 | 可做 | 不可做/不可声称 |
| --- | --- | --- |
| 离线测试（不调用 EDA/hls4ml） | 契约校验、backend 探测与 `UNSUPPORTED` 报告、纯量化/LUT/配置审计单测、G2 参考（numpy/h5py）、wrapper 生成与 `host_geometry` 校验 | 真实 hls4ml 转换、真实 IP 导出、任何 G2/G3 “通过”结论 |
| 真实（本机/本机 WSL2 + 已安装 oneAPI + HLS IP Gen） | 真实转换与有效配置审计、真实端口记录物化 wrapper、G2 参考 | 未完成 Task 0（器件档案零 TBD）前不得用猜测器件；不得伪造端口 |

## 测试

离线单测在 `../tests/test_altera_hls_convert.py`（与 `questa-sim` 共用同一测试目录）：

```powershell
& $py -m pytest "opt4-workflow\skills\tests\test_altera_hls_convert.py" -q
& $py -m ruff check "opt4-workflow\skills\altera-hls-convert"
```

覆盖：量化舍入/饱和、LUT 边界与截断、请求 vs 有效配置审计（MATCH/DIFFERS/
NOT_OBSERVED）、无 hls4ml 时 `UNSUPPORTED`、缺字段/`TBD`/几何矛盾的 fail-closed。

## 已验证兼容流程

端到端入口见 [Altera 顺序](../ORDER.md#de25-nano-altera)。转换后执行：

```text
python opt4-workflow/skills/altera-hls-convert/scripts/patch_oneapi_project.py --project-dir <project> --report <run>/evidence/patch.json
```

该 stdlib 脚本支持 src/firmware 与 firmware，按已识别的模板执行幂等处理：ReuseLoop 后的 `#pragma unroll 1`；
dense_rf_gt 动态寄存器索引改为静态索引 mux；移除权重头的 `intel::numbanks` 以自动 banking，
避免 M20K 过量分配。通用 passes 还包括宽 Dense 调度、Conv/池化与空间算子内存循环、标量空间 pipe、Softmax ROM 读取调度、ELU/Softsign 有界 LUT 和 PO2 乘积位宽修复。报告含逐文件 before/after SHA-256、patches_applied，以及 defines.h 的
accum 类型、Sigmoid 表和 dense_rescale 建议。缺 firmware 或未知需改写模板时退出 2，成功退出 0。

`assets/compat_inc` 将旧 Intel include 转发到 Altera 头，`assets/ip_export_stub.cpp` 提供导出入口。
ahls 前两者复制到 native ext4，使用 `-I<native>/compat_inc`、`<native>/ip_export_stub.cpp`、
`-o <native>/export/myproject_ip`，不能传 /mnt/d，也不能添加 .a 后缀。

G2 支持 `fixed_reference.py --keras-archive <encoder.keras>`（与 JSON/H5 参数互斥）。
线性有符号输出在 ac_fixed 默认 AC_TRN 下用 `--dense-rescale floor`；Sigmoid 或已观测为
向零截断的模型用 `--dense-rescale trunc_zero`，记录原因。编排器的 auto 模式按输出激活选择。
K1 Sigmoid 使用 `--sigmoid-mode oneapi_symmetric --sigmoid-range=0,8`，LUT 深度/精度须核对生成工程。
manifest_only 不是源码绑定验收；新模型须逐轮完成 G2/G3、静态签核和真实 G4，不能继承历史 PASS。