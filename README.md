# Agentic FPGA Skills — Intel / Altera DE25-Nano Frozen Experiment Snapshot

> **Branch**: `exp-intel-de25nano` (Tag: `v-exp-intel-de25nano`)  
> **Unified 3-Vendor Release**: see [`main`](https://github.com/Cel5st1a/Agentic-FPGA-Skills/tree/main)  
> **Sibling Frozen Experiment Branches**: [`exp-amd-ax7a200b`](https://github.com/Cel5st1a/Agentic-FPGA-Skills/tree/exp-amd-ax7a200b) (`6abefa7`) · [`exp-gowin-tang138k`](https://github.com/Cel5st1a/Agentic-FPGA-Skills/tree/exp-gowin-tang138k)

本分支保存 **RDTM 论文 Intel/Altera DE25-Nano Rev. B（Agilex 5 `A5EB013BB23BE4SCS`）实验线**所使用的**原样冻结技能树**（源仓库提交 `3fc9e18`，技能定稿提交 `a59f3df`，基于 AMD/Xilinx 基线 `6abefa7` 演进），用于保证论文实验结果的逐字节可溯源复现。

## 技能目录（20 个 Skills）

在 `6abefa7` 原有 16 个技能基础上新增 4 个技能：

| 新增 Skill | 用途 |
| --- | --- |
| [fpga-nn-deploy](fpga-nn-deploy/SKILL.md) | 跨 Agent 统一部署入口（解析 Prompt 约束 → 准备任务 → 预检 → 帕累托执行 → 独立 `--finalize` 签核 → 报告与记忆） |
| [altera-hls-convert](altera-hls-convert/SKILL.md) | hls4ml `oneAPI` 后端转换、oneAPI 兼容性自动补丁（宽 Dense / Conv / 空间算子 / ELU & Softsign 有界 LUT / PO2）、G2 独立定点参考与 `wrapper.json` 物化 |
| [questa-sim](questa-sim/SKILL.md) | Questa Starter 2025.3 多路并行 RTL 仿真（G3）、逐位对拍 G2 与双次重复稳定性门禁 |
| [quartus-manager](quartus-manager/SKILL.md) | Quartus Prime Pro 26.1 板级封装（含宽标量流 M20K BRAM 串口封装）、100 MHz 时序/引脚/资源静态签核 |

公共入口与脚本位于 [ORDER.md](ORDER.md)、`board-profiles/DE25Nano/`、`board-host-io/scripts/program_quartus.py` 以及 `scripts/line/{prepare_task,run_altera_candidate,altera_workflow,altera_pareto_audit,run_altera_uart,generate_report,run_workflow,workflow_verify}.py`。

## 与实验源目录的一致性及公开脱敏声明

- **全部可执行脚本、Verilog/C++ 资产、`board_profile.yaml` 与单元测试文件均与实验源目录（`3fc9e18` / `a59f3df`）逐字节一致**，逐文件 SHA-256 记录于 [SOURCE-MANIFEST.json](SOURCE-MANIFEST.json)。
- **仅作以下公开安全清理（不影响任何部署逻辑或测试契约）**：
  1. 排除未使用的本机/远程草稿 `board-profiles/DE25Nano/runtime-altera-server.json`、`runtime-altera-bench.json` 及本机历史运行记忆 `workflow-memory/examples/*.json`（仓库不包含任何模型权重、运行日志、许可证文件或密钥）。
  2. 对 `board-profiles/DE25Nano/runtime-altera-local.json`、`board-profiles/DE25Nano/known_issues.md`、`altera-hls-convert/SKILL.md` 中的本机主机名、网卡 MAC、内网 IP、个人用户名与许可证路径替换为占位符模板，并移除 `board-profiles/DE25Nano/board_profile.md` 中指向已排除文件的失效链接；脱敏前后 SHA-256 完整登记在 `SOURCE-MANIFEST.json` 的 `sanitized_files` 中。

## 快速校验

```powershell
python -m pytest board-host-io/tests/test_board_facts_altera.py board-host-io/tests/test_host_geometry.py board-host-io/tests/test_protocol_geometry.py tests/test_bringup_line.py tests/test_rom_package_board.py tests/test_questa_sim.py tests/test_odatix_batch.py tests/test_complete_workflow.py tests/test_workflow_audit.py tests/test_hls_scan.py tests/test_gate_feedback.py tests/test_uart_entry.py reuse-factor-resource-tuning/scripts/test_tune_reuse_factor.py -q
```

详细测试记录与已知依赖边界见 [VALIDATION.md](VALIDATION.md)。许可证与第三方声明见 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
