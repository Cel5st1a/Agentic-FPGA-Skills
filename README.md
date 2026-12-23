# Agentic FPGA Skills — Gowin TangMega138K Frozen Experiment Snapshot

> **Branch**: `exp-gowin-tang138k` (Tag: `v-exp-gowin-tang138k`)  
> **Unified 3-Vendor Release**: see [`main`](https://github.com/Cel5st1a/Agentic-FPGA-Skills/tree/main)  
> **Sibling Frozen Experiment Branches**: [`exp-amd-ax7a200b`](https://github.com/Cel5st1a/Agentic-FPGA-Skills/tree/exp-amd-ax7a200b) (`6abefa7`) · [`exp-intel-de25nano`](https://github.com/Cel5st1a/Agentic-FPGA-Skills/tree/exp-intel-de25nano)

本分支保存 **RDTM 论文 Gowin Tang Mega 138K Dock（Arora-V `GW5AST-LV138PG484AC1/I0` rev B）实验线**所使用的**原样冻结技能树**（直接采自实验工作区 `opt4-workflow/skills/`，基于 AMD/Xilinx 基线 `6abefa7` 演进），用于保证论文实验结果的逐字节可溯源复现。

## 技能目录（19 个 Skills）

在 `6abefa7` 原有 16 个技能基础上新增 3 个技能：

| 新增 Skill | 用途 |
| --- | --- |
| [fpga-nn-deploy](fpga-nn-deploy/SKILL.md) | TangMega138K / AX7A200B 统一部署入口（自动 G1 范围探针、MAC 并行度规划、G1–G4 闭环、Odatix 4.0.0 实测帕累托选优与独立 `--finalize` 签核） |
| [gowin-convert](gowin-convert/SKILL.md) | 非商业 HLS 路线：从 Keras 2/3、QKeras、ONNX/QONNX 导出定点参数与 ROM 表，生成参数化 SystemVerilog 推理核（支持多 MAC 通道、稳定输入加载与片上 RAM 收发），并执行 G1 / G2 / G3（XSim RTL）门禁 |
| [gowin-manager](gowin-manager/SKILL.md) | 50→100 MHz Gowin PLL + 100 MHz 下降沿 `LOCK` 复位释放板级封装、CST/SDC 生成、`gw_sh` 串行综合/布局布线、Setup/Hold/Removal/Recovery 全时序与引脚签核及 UART G4 采集 |

公共入口与脚本位于 [ORDER.md](ORDER.md)、`board-profiles/TangMega138K/board_profile.yaml`、`board-host-io/scripts/program_gowin.py`（仅允许易失 SRAM 下载 `operation_index=2`）以及 `scripts/line/{run_gowin_workflow,gowin_workflow_audit,gowin_lock,run_workflow,workflow_verify,process_scope}.py`。

## 与实验源目录的一致性声明

- **本分支收录的全部 218 个技能与测试文件均与 Gowin RDTM 实验源目录逐字节一致（0 文件修改、0 敏感信息命中）**，逐文件 SHA-256 记录于 [SOURCE-MANIFEST.json](SOURCE-MANIFEST.json)。
- 本快照仅排除历史本机运行记忆 `workflow-memory/examples/*.json` 及缓存目录（不含任何本机 `runtime-gowin.json`、模型权重、位流、许可证文件或密钥）。

## 快速校验

```powershell
python -m pytest tests/test_gowin_manager.py tests/test_gowin_board_and_program.py tests/test_gowin_workflow.py board-host-io/tests/test_host_geometry.py board-host-io/tests/test_protocol_geometry.py tests/test_bringup_line.py tests/test_rom_package_board.py tests/test_odatix_batch.py tests/test_complete_workflow.py tests/test_workflow_audit.py tests/test_hls_scan.py tests/test_gate_feedback.py tests/test_uart_entry.py reuse-factor-resource-tuning/scripts/test_tune_reuse_factor.py -k "not runtime_agree and not unapproved_inputs and not scan_only and not scan_timeout and not sram_program and not download_stops and not g2_stops and not native_odatix_pareto" -q
```

详细测试记录与已知依赖边界见 [VALIDATION.md](VALIDATION.md)。许可证与第三方声明见 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
