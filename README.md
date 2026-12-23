# Agentic FPGA Skills

面向神经网络跨厂商 FPGA 部署的 **22 个 Agent Skills**、板卡硬件档案、确定性四级验证（G1–G4）与多候选帕累托优选（Odatix 4.0.0）工作流脚本及离线单测。脚本可直接通过命令行调用，无需绑定特定 LLM 或 Harness。

当前版本为 **RDTM 三厂商统一发布版（2026-12-23）**，同时覆盖三大 FPGA 厂商实验线：

| 厂商 / 实验线 | 目标开发板与器件 | 工具链路线（100 MHz） | 原样冻结实验分支 / Tag（逐字节可复现） |
| --- | --- | --- | --- |
| **AMD / Xilinx** | ALINX AX7A200B (`xc7a200tfbg484-2`, Artix-7) | hls4ml + Vitis HLS (CSim) + Vivado + 易失 JTAG `.bit` + UART | [`exp-amd-ax7a200b`](https://github.com/Cel5st1a/Agentic-FPGA-Skills/tree/exp-amd-ax7a200b) · `v-exp-amd-ax7a200b` (`6abefa7`) |
| **Intel / Altera** | Terasic DE25-Nano Rev. B (`A5EB013BB23BE4SCS`, Agilex 5) | hls4ml `oneAPI` + HLS IP Gen + Questa Starter (RTL G3) + Quartus Pro 26.1 + 易失 JTAG `.sof` + UART | [`exp-intel-de25nano`](https://github.com/Cel5st1a/Agentic-FPGA-Skills/tree/exp-intel-de25nano) · `v-exp-intel-de25nano` |
| **Gowin** | Sipeed Tang Mega 138K Dock (`GW5AST-LV138PG484AC1/I0` rev B, Arora-V) | 无商业 HLS 自研定点导出 & 参数化 SV 核 + XSim (RTL G3) + Gowin EDA (`gw_sh`) + 易失 SRAM JTAG `.fs` + UART | [`exp-gowin-tang138k`](https://github.com/Cel5st1a/Agentic-FPGA-Skills/tree/exp-gowin-tang138k) · `v-exp-gowin-tang138k` |

> **与论文实验严格一致说明**：`main` 分支保留了全部三条线专有文件与各自冻结分支的**逐字节一致**（171 个 AMD 文件 + 54 个 Intel 文件 + 34 个 Gowin 文件），仅在 6 个跨厂商公共路由/接口文件（`ORDER.md`、`fpga-nn-deploy/SKILL.md`、`board-host-io/scripts/board_facts.py`、`board-host-io/scripts/make_host_board.py`、`scripts/line/run_workflow.py`、`scripts/line/workflow_verify.py`）上进行统一合并以实现三厂商共存。如需逐字节复现单条实验线，请直接检出对应的 `exp-*` 分支或 `v-exp-*` 标签；完整 SHA-256 映射记录在 [SOURCE-MANIFEST.json](SOURCE-MANIFEST.json)。

## 技能目录（22 个 Skills）

### 跨厂商统一入口与通用工作流

| Skill | 用途 |
| --- | --- |
| [fpga-nn-deploy](fpga-nn-deploy/SKILL.md) | 跨厂商统一部署入口（AX7A200B / DE25-Nano Rev. B / TangMega138K） |
| [workflow-manager](workflow-manager/SKILL.md) | Odatix 4.0.0 多候选批处理、G1–G4 四级数值对比、实测帕累托选优与 `--finalize` 独立审核 |
| [board-host-io](board-host-io/SKILL.md) | 参数化 UART 主机通路、布线后端口审计、易失 JTAG 下载（Vivado / Quartus / Gowin）与实板逐样本校验 |
| [workflow-memory](workflow-memory/SKILL.md) | 记录和查询经实板签核的部署配置 |
| [fpga-env-audit](fpga-env-audit/SKILL.md) | 检查开发环境与工具链 |
| [compatibility-checker](compatibility-checker/SKILL.md) | 检查版本兼容性 |
| [reuse-factor-resource-tuning](reuse-factor-resource-tuning/SKILL.md) | 分析逐层 reuse factor 与资源开销 |
| [resource-estimator](resource-estimator/SKILL.md) | 分析资源使用 |
| [timing-closure-debugger](timing-closure-debugger/SKILL.md) | 定位时序问题 |
| [log-analyzer](log-analyzer/SKILL.md) | 分析工具日志与效率指标 |
| [bitstream-package](bitstream-package/SKILL.md) | 打包构建产物与证据 |

### AMD / Xilinx（AX7A200B）专用技能

| Skill | 用途 |
| --- | --- |
| [tensorflow-to-fpga](tensorflow-to-fpga/SKILL.md) | 选择 TensorFlow/Keras 部署路径（Xilinx 历史指南） |
| [pytorch-to-fpga](pytorch-to-fpga/SKILL.md) | 选择 PyTorch/ONNX 部署路径（Xilinx 历史指南） |
| [hls4ml-convert](hls4ml-convert/SKILL.md) | 转换模型并生成 Vitis/Vivado HLS 工程（含 S15-opt4 流式池化与高复用修复） |
| [vitis-build-agent](vitis-build-agent/SKILL.md) | 执行 Vitis HLS 仿真与综合 |
| [vivado-manager](vivado-manager/SKILL.md) | 生成板级包装、仿真、综合、实现和 `.bit` 位流 |
| [zynq-deploy](zynq-deploy/SKILL.md) | Zynq 部署背景材料 |

### Intel / Altera（DE25-Nano Rev. B）专用技能

| Skill | 用途 |
| --- | --- |
| [altera-hls-convert](altera-hls-convert/SKILL.md) | hls4ml `oneAPI` 转换、oneAPI 兼容性自动补丁（宽 Dense / Conv / 空间算子 / ELU & Softsign 有界 LUT / PO2）、独立 G2 与 `wrapper.json` |
| [questa-sim](questa-sim/SKILL.md) | Questa Starter 2025.3 多路并行 RTL 仿真（G3）、逐位对拍 G2 与双次重复稳定性检查 |
| [quartus-manager](quartus-manager/SKILL.md) | Quartus Prime Pro 26.1 板级封装（含宽标量流 M20K BRAM 串口封装）、100 MHz 时序/引脚/资源签核 |

### Gowin（TangMega138K）专用技能

| Skill | 用途 |
| --- | --- |
| [gowin-convert](gowin-convert/SKILL.md) | 无商业 HLS 路线：Keras 2/3、QKeras、ONNX/QONNX 定点导出、参数化多 MAC 通道 SystemVerilog 核与 G1/G2/G3（XSim RTL）门禁 |
| [gowin-manager](gowin-manager/SKILL.md) | 50→100 MHz Gowin PLL + 100 MHz 下降沿 `LOCK` 四级同步复位封装、CST/SDC、`gw_sh` 构建与 Setup/Hold/Removal/Recovery 签核 |

`board-profiles/`（`AX7A200B`、`DE25Nano`、`TangMega138K`、`NexysVideo`）、`scripts/line/`、`docs/` 与 `tests/` 为公共依赖与测试，不计入 22 个 Skills。

## 使用

```powershell
git clone https://github.com/Cel5st1a/Agentic-FPGA-Skills.git
cd Agentic-FPGA-Skills

# 查看统一工作流入口（自动按 runtime eda_vendor 或 --backend 路由至 vivado / altera / gowin）
python scripts/line/run_workflow.py --help
python scripts/line/prepare_task.py --help
python scripts/line/run_gowin_workflow.py --help
```

先阅读 [fpga-nn-deploy/SKILL.md](fpga-nn-deploy/SKILL.md) 与 [ORDER.md](ORDER.md)，按目标板卡选择路由。为 Agent 配置技能时，应保留整个仓库目录结构（脚本通过相对路径引用共享模块与板卡档案）。

本仓库**不包含**专有 EDA 工具（Vivado/Vitis、Quartus Prime Pro/HLS IP Gen/Questa、Gowin EDA/Programmer）、许可证文件、训练模型权重、板卡官方手册或历史运行日志。使用前需按本机环境配置对应的 Python、Odatix 4.0.0 与 runtime JSON，并在上板前独立核验目标板卡的真实硬件版本、引脚、JTAG 与 UART 身份。

## 核心安全与验证纪律

- **仅易失 JTAG 下载**：严格仅允许易失配置（`.bit` / `.sof` / `.fs` SRAM `operation_index=2`），禁止写板载 Flash；下载前校验当前运行产物 SHA-256。
- **四级验证闭环与早停门禁**：通过 G1（原浮点）→ G2（独立定点参考）→ G3（仿真）→ G4（实板串口逐样本实测）逐级验证；G2/G3 不达标候选在综合前早停拦截。
- **不伪造硬件证据**：工具退出码、仿真、fixture 或历史位流本身不构成硬件验证通过；缺失测量保持 `null` / `unknown`，每次独立尝试写入全新输出目录。
- **零密钥与脱敏公开**：已排除本机历史 `workflow-memory/examples/*.json` 及未使用的本机/服务器草稿 `runtime-altera-{server,bench}.json`；`board-profiles/DE25Nano/runtime-altera-local.json` 与历史笔记已脱敏为占位符模板。

## 离线软件测试

```powershell
python -m pip install pytest PyYAML numpy
python -m pytest board-host-io/tests/test_board_facts_altera.py board-host-io/tests/test_make_host_board_generic.py board-host-io/tests/test_host_geometry.py board-host-io/tests/test_protocol_geometry.py board-host-io/tests/test_attempt_persistence.py board-host-io/tests/test_cycle_metrics.py tests/test_bringup_line.py tests/test_rom_package_board.py tests/test_questa_sim.py tests/test_gowin_manager.py tests/test_gowin_board_and_program.py tests/test_gowin_workflow.py tests/test_odatix_batch.py tests/test_complete_workflow.py tests/test_workflow_audit.py tests/test_hls_scan.py tests/test_gate_feedback.py tests/test_uart_entry.py reuse-factor-resource-tuning/scripts/test_tune_reuse_factor.py -k "not runtime_agree and not unapproved_inputs and not scan_only and not scan_timeout and not sram_program and not download_stops and not g2_stops and not native_odatix_pareto" -q
```

完整测试结果、依赖边界与检查记录见 [VALIDATION.md](VALIDATION.md)。软件测试不代表硬件实板验证。

## 许可证

原创代码与文档采用 [MIT License](LICENSE)。第三方代码与工具许可声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
