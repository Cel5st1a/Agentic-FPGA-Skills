---
name: questa-sim
description: >
  Intel/Altera DE25-Nano（Agilex 5）Questa Starter RTL 仿真技能：检查
  SALT_LICENSE_SERVER 配置、用一条真实 RTL 仿真验活 SW-QUESTA 许可、对全部冻结
  样本并行分批仿真并记录核周期与输出稳定性，产出 G3 证据（G3 与 G2 逐位一致，
  G3 相对 G1 满足 契约 abs(err)<=atol+rtol*|ref|）。vsim 缺失或许可签出失败时
  fail-closed 返回 BLOCKED，版本查询/空会话不算许可证据。
allowed-tools: Bash, Read, Write, Edit, Grep, Glob
---

# questa-sim（Questa Starter RTL 仿真与 G3 证据）

本技能是 Intel/Altera 产线 Phase 1 的仿真层，与 `vivado-manager/run_board_sim.py`
（AX7A200B/Vivado xsim）平行。按 [ORDER.md](../ORDER.md#de25-nano-altera) 执行。

## 硬事实（必须尊重）

1. 本机 WSL2 已验证 Questa Starter 2025.3、vsim/vlog 与 SW-QUESTA 真实 RTL 仿真许可门禁。离线 fixture 不代表真实仿真。
2. 真实仿真全程在**本机执行**（Windows 本机或本机 WSL2 Ubuntu-24.04，不走学院远端服务器）；
   耗时仿真应通过本机后台作业落盘日志并遵守本机单 EDA 锁。
3. **许可验活只接受真实 RTL 仿真**：一次真实仿真产生结果行、transcript 含真实
   仿真标记。`vsim -version`、`-help`、GUI 启动、空会话、仅进程退出码 0
   都不算。签出失败必须立即停止并报 `LICENSE_CHECKOUT_FAILED`。
4. `SALT_LICENSE_SERVER` 的值（`port@host` 或 `.dat` 路径）**绝不打印**；证据里只记录
   `kind`、文件是否存在、大小和值 SHA-256。不读取、不回显 `.dat` 内容。
5. 本技能只给 RTL 级 G3 结论，**不是板端验收**：`hardware_verified=false`、
   `on_board_numerical=NOT_RUN`。

## 触发条件

- K1/MLP 的 hls4ml 定点 C++ 已由 `altera-hls-convert` 转出，并经 HLS IP Gen 导出 RTL；
- 需要验证 SW-QUESTA 许可真实可签出（用真实仿真，不用版本查询）；
- 需要对全部冻结样本跑核级 RTL 仿真，并与 G2 逐位、与 G1 容差比较（G3）；
- 需要记录核周期与重复运行输出稳定性；
- 用户说“Questa 仿真”“G3”“SW-QUESTA 许可验活”“核周期”。

## 不适用

- 板级顶层/UART 包装仿真（`board-host-io/simulate_host.py`，另一条线）；
- Quartus 编译/时序签核（`quartus-manager`）；
- 用仿真结果替代真实板端全量数值验收（G4）。

## 输入

| 输入 | 必需 | 说明 |
| --- | --- | --- |
| `deployment.yaml` | 是 | 提供 `precision` 与 `verification.samples/atol/rtol`；G2 栅格必须与之相等 |
| RTL 目录 | 是 | HLS IP Gen 导出并由台账冻结的 RTL；逐文件 SHA-256 入证据 |
| `inputs.json` | 是 | 冻结输入样本；测试台按同一行顺序喂入 |
| `original-python-output.json` | 是 | G1 原模型输出 |
| `g2-codes.json` | 是 | `altera-hls-convert/scripts/fixed_reference.py` 产出的有符号码表 |
| 已编译测试台 | 是 | `--tb`；或给 `--sources` + `--vlog` 先编译 |

测试台契约（TB 必须实现，否则不得声称 G3）：

```
vsim -c ... -do "run -all; quit -f" <tb> \
     +INPUTS=<每行一个样本的文本> +OUTPUTS=<每行一组有符号定点码> \
     +CYCLES=<每行一个核周期整数> +COUNT=<本批样本数>
```

## 输出

`--evidence`（建议 `<run>/evidence/g3-evidence.json`）包含：

- `status`: `PASSED` / `FAILED` / `BLOCKED` / `CONFIG_INVALID`，`error_code`、`missing_evidence`；
- `license.environment`: 只含配置形状与哈希，绝不含许可值；
- `license.gate`: `method=real_rtl_simulation`、真实仿真标记、preflight 结果行数；
- `tool`: `vsim` 路径/SHA-256/launcher 类型、`vlog` 与编译命令、`do` 命令、库名、TB；
- `rtl.files`: RTL 逐文件 SHA-256；`inputs`/`g2_codes`: 输入与 G2 证据身份；
- `coverage`: `expected_samples`、`simulated_samples`、`columns`、批次数；
- `gates.G3_vs_G2`: `bit_exact`、`compared`、`mismatches`、首个差异（样本/输出/双方码）；
- `gates.G3_vs_G1`: 容差 `abs(error) <= atol + rtol*abs(G1)（使用契约容差，含显式零）`、`violations`、
  `max_abs_error`、前 20 个超差索引；
- `cycles`: 每样本核周期及 min/max/median/mean（定义为测试台写出的核时钟周期数，
  不含 UART，不等于孤立 HLS latency/II）；
- `stability`: 重复整批运行的输出逐位一致与周期一致；
- `numerical_verdict`: `G3_PASSED` / `G3_FAILED` / `BLOCKED` / `FAILED`。

## 执行

通过 [Altera 顺序](../ORDER.md#de25-nano-altera) 的候选编排器调用 WSL2 Questa。直接调用 run_questa.py 时必须在 WSL2 模型解释器中运行，并传入 runtime 的 Questa 可执行文件和 WSL 可见路径。许可由 runtime 注入，不回显其值。下方列出 HLS 导出的完整附加参数。


- 先跑 1 条样本的真实仿真做许可验活。候选编排器随后传入 `--expected-samples` 和 `--jobs 4`，每批大小为 `min(verification.questa_batch_size, samples)`，配置默认 32。按批号拼接原始输出码和周期，保持原始样本顺序并检查总覆盖。直接调用时显式提供 `--batch-size` 和 `--jobs`。
- `--stability-repeats 2` 会再跑一遍整批并逐位比较；只用 1 次时稳定性记为 `NOT_RUN`，
  不得当作已测。
- `--timeout` 是每条命令上限，默认 3600 s；超时记 `SIM_TIMEOUT`（FAILED）。

若报 `vopt-14408`，先定位 transcript 的首个优化错误并确认是否达到 Questa Starter 实例数上限，再核对展开实例数、有效复用和宽 Dense/Conv/spatial patch。只有报错指向依赖时才检查 RTL/QIP/ROM 文件。长空间模型单批超时可在新尝试用 `verification.questa_batch_size: 8`，并保留四路、两次完整重复和覆盖门禁。

## Fail-closed 规则

| 条件 | `error_code` | `status` | 退出码 |
| --- | --- | --- | --- |
| `SALT_LICENSE_SERVER` 未配置 | `LICENSE_ENV_MISSING` | `BLOCKED` | 3 |
| 许可文件不存在/为空/格式不识别 | `LICENSE_ENV_INVALID` | `BLOCKED` | 3 |
| `vsim` 不在 PATH 且未给 `--vsim` | `VSIM_NOT_FOUND` | `BLOCKED` | 3 |
| `vlog` 缺失（给了 `--sources`） | `VLOG_NOT_FOUND` | `BLOCKED` | 3 |
| transcript 出现签出失败文本 | `LICENSE_CHECKOUT_FAILED` | `BLOCKED` | 3 |
| 仿真跑完但没有结果行 | `SIM_OUTPUT_MISSING` / `SIM_COVERAGE` | `FAILED` | 4 |
| 结果行/周期格式错误 | `SIM_OUTPUT_INVALID` | `FAILED` | 4 |
| 仿真非零退出（无许可文本） | `SIM_FAILED` | `FAILED` | 4 |
| preflight 有结果行但无仿真标记 | `LICENSE_LIVENESS_UNPROVEN` | `BLOCKED` | 3 |
| G1/G2 缺失、样本数不足或 G2 栅格≠契约 | `G1_COVERAGE`/`G2_COVERAGE`/`G2_FORMAT_MISMATCH` | `BLOCKED` | 3 |
| G3 与 G2 任一码不同，或 G3 相对 G1 任一超差 | `NUMERICAL_GATE_FAILED` | `FAILED` | 4 |
| 重复运行输出/周期不一致 | `NUMERICAL_GATE_FAILED` | `FAILED` | 4 |
| 证据文件已存在 | `EVIDENCE_EXISTS` | `CONFIG_INVALID` | 2 |

失败也会落盘证据；失败路径绝不写 `PASSED`，`numerical_verdict` 不做“部分通过”表述。

## 许可验活的精确含义

- preflight 用第一行样本跑一次完整 `vsim`，要求：进程正常结束、结果文件恰有 1 行、
  该行有 `outputs columns` 个有符号码、周期文件 1 行、transcript 含真实仿真标记，
  且 transcript 不含任何许可失败模式。
- **只**满足上述全部条件才置 `license.gate.accepted=true`。
- 不使用 `vsim -version`；证据中显式写 `version_query_used=false`。
- 许可文本只作匹配，不写进证据正文（证据只记录匹配到的模式摘要和 transcript 路径）。

## 离线单测

离线 fixture 用 `.py` 假 vsim 驱动同一代码路径（`tool.vsim.kind=python_fixture`），
覆盖：许可环境缺失必须不调用仿真、许可签出失败必须 BLOCKED、缺 vsim 必须 BLOCKED、
G3/G2 逐位一致 PASS、单码差异 FAIL、G1 容差通过/超差判定、样本覆盖不足、输出稳定性失败。

```powershell
& $py -m pytest "opt4-workflow\skills\tests\test_questa_sim.py" -q
& $py -m ruff check "opt4-workflow\skills\questa-sim"
```

## HLS IP Gen 2026.1 导出要求

精确工具路径从 runtime 的 eda_host_wsl 读取。SALT_LICENSE_SERVER 指向受保护 .dat；
不打印该环境变量，不读取或回显许可证内容。真实 RTL 仿真才证明许可可用，版本查询不能替代门禁。
M20K 权重 ROM 必须随仿真暂存；缺 init 文件不能当作零权重继续。必需参数：

```text
--stage-data-dir <myproject_ip.prj>
--compile-extra-arg=+incdir+<myproject_ip.prj>/ip
--extra-arg=-L --extra-arg=altera_mf_ver
--extra-arg=-L --extra-arg=lpm_ver
--extra-arg=-L --extra-arg=altera_lnsim_ver
--extra-arg=-L --extra-arg=tennm_ver
--batch-size <batch-size> --jobs 4 --expected-samples <samples> --stability-repeats 2
```

对应 vsim 的 `-L altera_mf_ver -L lpm_ver -L altera_lnsim_ver -L tennm_ver`。
编排器 collect_qip_sources 递归展开 QIP_FILE、SYSTEMVERILOG_FILE、VERILOG_FILE，保序去重；
缺文件、未解析变量或循环 include 必须拒绝。通用 Dense/MLP TB 由 run_altera_candidate.py
生成，实现 +INPUTS/+OUTPUTS/+CYCLES/+COUNT。核周期不含 UART，不可混同 HLS latency/II。
G3 成功仍为 hardware_verified=false；不能替代 G4。