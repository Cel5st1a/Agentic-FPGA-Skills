# FPGA model deployment and board verification

## Vendor routing first

| Board | Ordered path | G3 and board implementation |
| --- | --- | --- |
| `AX7A200B` | [Xilinx sequence](#ax7a200b-xilinx) | Vitis HLS CSim for the four-level workflow, Vivado implementation, volatile JTAG `.bit`, FPGA UART |
| `DE25Nano` / DE25-Nano Rev. B | [Altera sequence](#de25-nano-altera) | Questa Starter RTL, Quartus Pro 26.1, volatile JTAG `.sof`, FPGA UART |
| `TangMega138K` | [Gowin sequence](#tangmega138k-gowin) | XSim RTL, Gowin EDA (`gw_sh`) 100 MHz PLL implementation, volatile JTAG SRAM `.fs`, FPGA UART |

Select the board from the user prompt before selecting tools. Read your workspace `AGENTS.md` (if present) and the [canonical entry](fpga-nn-deploy/SKILL.md). Use the board-specific profile and runtime; stop on missing hardware facts.

## DE25-Nano Altera

1. **Preflight and vendor routing.** Read the [Rev. B profile](board-profiles/DE25Nano/board_profile.md) and [local runtime](board-profiles/DE25Nano/runtime-altera-local.json). Confirm the requested requirements, local Windows and WSL2 tool paths, and bench availability. Rev. B uses `A5EB013BB23BE4SCS` at 100 MHz. Revalidate the actual JTAG and UART connection before programming.
2. **Prepare.** Run `opt4-workflow/skills/scripts/line/prepare_task.py` for normalized samples, fresh original-model G1, `deployment.yaml`, and a bounded, plan-validated `cases.json`. Use the [seven supported formats and runtime routes](fpga-nn-deploy/SKILL.md#seven-supported-altera-model-formats-and-automatic-routing): Keras 2 JSON+H5, Keras 2 standalone H5, Keras 3 archive, Keras 3 standalone H5, ONNX, QONNX, and QKeras JSON+H5. The [16 live-board baselines](workflow-memory/SKILL.md#de25-nano-real-board-priors) provide prior candidate settings. Each execution uses fresh evidence.
3. **Validate the plan.** Run `opt4-workflow/skills/scripts/line/run_altera_candidate.py --plan-only`. Check dependency order, effective runtime keys, paths, board facts, limits, and expected evidence. Prepare also validates each generated case plan.
4. **Execute bounded Pareto.** Follow [workflow-manager](workflow-manager/SKILL.md) and run `opt4-workflow/skills/scripts/line/run_workflow.py --backend altera --execute`. Use the ordered stages below. Retain each failure and skip effective firmware duplicates. Continue through the case budget until two distinct candidates pass independently verified live G4, then rank by measured worst adapter cycles and Fitter DSP using native Odatix 4.0.0.
5. **Independently finalize.** Run `opt4-workflow/skills/scripts/line/run_workflow.py --finalize` on a passing workflow. Revalidate numerical sources, raw UART and cycle evidence, provenance, static signoff, and the Odatix front and selection.
6. **Report and record.** Run `opt4-workflow/skills/scripts/line/generate_report.py`. Use `--record-memory` for finalized live PASS, via [workflow-memory](workflow-memory/SKILL.md). For partial/failed archives, write the report alone and keep missing metrics unknown. The [PowerShell contract](fpga-nn-deploy/SKILL.md#six-step-execution-contract) supplies the exact commands and exit handling.

### Altera execution order and gates

| Stages | Skill | Required evidence |
| --- | --- | --- |
| `g1,convert,patch,g2` | [altera-hls-convert](altera-hls-convert/SKILL.md) | Fresh original-model inference, effective oneAPI arithmetic, patch evidence, independent G2 output and raw codes. G2 must meet G1 tolerance before EDA. |
| `ahls,wrapper,board` | [altera-hls-convert](altera-hls-convert/SKILL.md) and [quartus-manager](quartus-manager/SKILL.md) | Real HLS IP Gen export, source-bound geometry, and board UART wrapper. `make_quartus_board.py` uses M20K BRAM-backed frame buffers for eligible wide scalar streams. |
| `g3` | [questa-sim](questa-sim/SKILL.md) | Raw G3 codes bit-exact with G2, G3 within tolerance of G1, and two full sweeps with identical codes and core cycles. The candidate runner uses `--jobs 4` and `--batch-size min(verification.questa_batch_size, samples)`, default batch size 32. Stitch batches in sample order. |
| `quartus` | [quartus-manager](quartus-manager/SKILL.md) | Quartus Pro 26.1 post-fit pin audit, nonnegative setup/hold/removal/recovery slack at 100 MHz, and post-fit ALM, register, M20K and DSP use within `resource_fraction_max: 1.0` by default. DSP utilization uses the Fitter denominator (376 on Rev. B), with 188 physical 27×27 blocks as a separate specification. A separate DSP limit applies only if requested. |
| `program,g4` | [board-host-io](board-host-io/SKILL.md#de25-nano-altera-jtag-and-uart-g4) | Under exclusive bench access, validate part, cable, pin audit, and current `.sof` SHA-256 against `SHA256SUMS.txt`. Use volatile JTAG only. Run dynamic UART smoke and then capture the full sweep on validated COM7 with zero timeouts, bad frames, or retries. Require G4 raw codes bit-exact with G3 and G4 within G1 tolerance. |

G1–G4 cover every output for every frozen sample in contract order. Preparation uses all supplied rows unless the user explicitly requests a prefix via `--samples`. Each floating-point comparison uses `abs(out - ref) <= atol + rtol * abs(ref)` with the contract tolerances, including zero. Stage comparisons to the original model use G1 as the reference. The workflow audit recomputes all six pairwise comparisons in addition to exact code gates. Explicit maximum-cycle limits use the measured worst G3 core and G4 adapter cycles.

## TangMega138K Gowin

1. Use the [TangMega138K board profile](board-profiles/TangMega138K/board_profile.yaml) and your local `runtime-gowin.json` to confirm board revision, clock, tools, and bench identity. Allocate a fresh `runs/<RUN_ID>` per independent attempt and keep runs isolated.
2. Verified 100 MHz live-board models cover Keras 2/3, QKeras, ONNX/QONNX, and Conv1D, Conv2D, MaxPool, UpSampling, BatchNormalization, ELU, Softsign, LeakyReLU, and Concat operators. [gowin-convert](gowin-convert/SKILL.md) executes G1 original float, G2 fixed-point reference, and G3 XSim RTL simulation. The workflow determines bit widths from G1 input/layer dynamic ranges, plans MAC parallelism from graph size, and enables stable-input loading and on-chip RAM UART paths based on frame geometry. Candidates failing G2 or G3 stop immediately before EDA.
3. [gowin-manager](gowin-manager/SKILL.md) generates the 100 MHz PLL board wrapper (with 100 MHz negedge `LOCK` sampling and 4-stage synchronous reset release) and builds serially. Signoff requires nonnegative Setup, Hold, Removal, and Recovery slacks, passing Pin Audit, and all resources within device capacity (plus any explicit `--dsp-cap` gate).
4. `board-host-io/scripts/program_gowin.py` verifies the current `.fs` SHA-256 and I/O scope, loads via volatile SRAM JTAG only (`operation_index=2`), probes 2 samples over the verified UART bridge, and captures all scored G4 samples.
5. [fpga-nn-deploy](fpga-nn-deploy/SKILL.md) orchestrates the full flow via `scripts/line/run_gowin_workflow.py` (also reachable via `scripts/line/run_workflow.py --backend gowin` or a `runtime-gowin.json` with `eda_vendor: gowin`). Gowin build and bench access share a single EDA lock. Native Odatix 4.0.0 ranks median G4 adapter cycles against DSP18×18 equivalents. Invoke `--finalize` independently to re-audit archived hashes, numerical comparisons, timing, programming, and raw UART evidence and emit the Playbook Appendix B.3 JSON and Markdown report.

## AX7A200B Xilinx

Use the following AX7A200B sections with the Xilinx toolchain and [AX7A200B board profile](board-profiles/AX7A200B/board_profile.yaml).

### 用户明确要求四组数值与多方案优选时

使用 [workflow-manager](workflow-manager/SKILL.md) 和 `scripts/line/run_workflow.py`。
该入口要求全部原始输入的 G1/G2/G3/G4、六项两两比较，以及至少两个完成真实板测的不同候选。
Odatix 负责候选批次执行和原生多目标排序，报告记录失败、定位、实测数据与选择依据。
本模式在用户明确要求完整比较与优选时生效。

本独立版本为 S15-opt4，继承 opt3 工具。新增工具和范围见 [opt3 使用说明](docs/opt3-tools.md)。
宽流式数据移动采用固定移位；输入寄存器增加，不预先保证LUT/FF/布线收益。
QKeras主机诊断保留原量化器；表/并行度摘要只描述生成源码，不决定可部署性。
阶段续作只克隆同组已验证身份的前阶段checkpoint至新目录，未知身份不默认可复用。
这些能力不要求逐项调用，不授权重跑已关闭实验，也不改变下述唯一板端数值验收。

S15-opt 内容身份快照：`scripts/line/identity.py --capture <request.json> --output <new.json>`；
比较：`--compare <previous.json> <current.json> --output <new-report.json>`。
快照读取实际模型/关联权重、算术文件/有效配置、明确提供的工具版本、核心与包装依赖。
文件路径仅溯源，同内容迁移不使核心失效；缺文件/未知版本返回 null。身份匹配只是必要条件，
不鉴证历史数值有效性，不自动复制工件或跳过执行，不新增验收门槛。仅列出的算术文件在范围内，
清单完整性仍需对照产生阶段；不能把历史 bit 存在或 exit0 当可复用证明。
`stage_rtl.dependency_delta.affected_stages` 保留原 RTL 内容范围；跨模型/配置/工具的判断须读取
`reuse_identity_comparison`，不能只看外层列表决定复用。旧记录无身份信息时是未知，仍可正常构建。

本目录是独立 S15-opt 修复副本。原技能、实验冻结输入和历史结果保持不变。

### AX7A200B 上板流程

用户授权部署时，在 AX7A200B 上运行完整原模型及权重，保留 Sigmoid 和 Softmax。用 `verify_board.py` 采集全部原始输入的串口响应，逐值与原 Python 输出比较 `abs(error)<=.001+.001*abs(ref)`。验收依据为下载的 bitstream、原始通信和逐值比较。

新契约用 `bootstrap_run.py` 创建运行目录。确认工具、板卡和串口后，可用
`scripts/line/run_uart.py --deployment <运行目录内的契约> --run <运行目录> --python <对应解释器> --port <实际端口>`
一次执行转换、HLS、UART 构建、端口审计、下载和采集。已有构建或某步失败时查看
`logs/uart-deployment/steps.jsonl` 及对应日志，复用同一尝试中仍适用的工件并按下列分步命令恢复。

1. 使用 `run_line.py --stages convert,csynth,wrapper` 生成 HLS 核和接口记录。可用 `csim` 定位数值问题。对于量化卷积，先核对生成的流接口和各层有效 RF。`io_stream` 可避免 `io_parallel` 在大空间张量上完全展开数组的开销。遇到 HLS 完全分割造成的异常展开时，先看实际生成代码，再选择合适接口和复用因子。
2. 按 [board-host-io](board-host-io/SKILL.md) 生成 UART host wrapper，直接用 `build_host.py` 构建，依次执行端口审计、易失 JTAG 下载和 `verify_board.py`。由环境启用 Odatix 时，该入口会记录实际批次和构建证据。ROM 仿真、ROM 物理实现和发布包用于相应的诊断或交付任务。
3. 构建或采集失败时定位最小缺项，保留有效核心、失败记录和诊断。全部原始输入已通过板端数值验收后结束部署。真实厂商错误和已核对的板卡电气约束仍需处理。
- `softmax_exp_read_factor` 是组内可选择的生成调度项，仅在已识别的模板上修改表读取 pragma。保持完整指数、求和、归一化；缺省不改调度，不固定历史模型的 RF、精度或表深度。
- 先看转换证据的 `parameter_grid_diagnostics` 和实际偏差，再分别调整权重、累加和非线性。小于 LSB 不等于已被量化为零；舍入模式、资源和数值收益需要测量。
- `local_precision_search.py --role weight|bias|result|accum|table|exp_table|inv_table|inv_inp --trace-layers` 可显式执行单层单角色主机C++候选。追踪只比较有对应Keras边界的层输出，融合后无法对应的层保持未知；最早观察到偏差的层不是已证明的根因，不代表内部累加轨迹。先跑基线，满足容差即停止；不自动改原契约或替代板测。
- 依据用户的授权和板卡占用状态执行下载。长时间安静时，核对实际进程和日志后再决定等待或定位问题。

开始或恢复部署前读 [转换与上板恢复规则](docs/deployment-recovery.md)：核对配置及结构改动实际生效、区分模型与接口包装成本、保存真实阶段状态，并以同一 run 的完整证据验收代理完成状态。监控策略取当前任务授权，实验策略不作为技能默认。

模型结构选择先看 [跨前端效率路径](docs/efficiency-by-model-family.md)：Dense/Sigmoid、深层Dense/Softmax、QKeras、ONNX分支与Conv1D/2D分别诊断，不把某个模型的RF/位宽或修复套到其他模型。


### Odatix 并行扫描候选

在部署契约和板卡已确认后，可先用 `scripts/line/scan_hls.py` 扫描一组显式候选。候选 JSON 是对象列表，每个对象提供 `id`、`reuse_factor` 和 `precision`。指定 `--jobs 2` 可同时运行两个候选，默认逐个运行。部署契约使用自包含模型包，权重和样本的路径以契约所在目录为起点。

```powershell
& <模型Python> scripts/line/scan_hls.py --deployment <deployment.yaml> --cases <cases.json> --output <新目录> --skills <本技能根目录> --python <模型Python> --odatix <odatix.exe> --jobs 2 --finalists 2
```

每个任务独立运行转换、CSim 和 HLS 综合。原模型逐值容差筛选通过且有效配置和 HLS 估算完整的候选，按最坏周期数、峰值估算占用和 ID 排序。批次报告保存所有任务的状态和日志。下一阶段读取 `selection.json` 中的入围运行及其契约。

以 `run_uart.py --reuse-hls --build-only` 对入围候选生成 UART bitstream 并审计端口。按实际布线时序及资源排序后，使用 `run_uart.py --verify-only --port <实际端口>` 依次下载和采集。交付以原模型全量真板逐值验收为准。



### 四级数值门禁回传

每个扫描候选返回独立的 `gates.json`，Odatix 记录该文件的哈希。扫描汇总的每个候选在 `gate_feedback` 下携带 `G1` 至 `G4`。CSim 数值拒绝的候选也保留回传。校验失败时报告 `feedback_error`，没有上板的候选显示 `G4 = NOT_RUN`。

- G1 校验原模型、权重、输入和原模型 Python 输出的来源与覆盖。
- G2 对已验证的 hls4ml Vitis Dense/ReLU MLP 生成独立整数参考。其他生成模板显示 `NOT_COVERED`。G2 偏差用于诊断。
- G3 保留 CSim 对原模型的筛选。对于已覆盖的模板，额外报告 CSim 顶层输出码与 G2 的逐码差异，并记录首个差异的样本与输出索引。
- G4 由独立真板审计更新。最终仍使用实际下载的 bitstream 和完整 UART 输出，直接按原模型逐值容差验收。G3 通过而 G4 超差时，报告建议先做定向 RTL 重放。


### opt2 最短有效路径（优先于下文历史阶段清单）

- 目标是原模型完整数值上板通过；不以invoke数量或完整跑遍技能链作为效率成果。只读15技能不意味着应启动15套诊断。环境/板卡公开事实从本组输入读取，不重复安装、探查或重做已成立的同组准备。
- 首先检查生成配置与原CPU输出。通过当前容差后不要为更接近零误差反复增加全局位宽、查表深度。失败时先定位输入/层/实际类型，调整最小相关角色；保持完整网络和权重。
- 物理构建前先读实际生成Strategy/kernel及RF；RF大不等于共享生效。Conv2D几何和mult配置由RF工具读取。已有综合报告优先用于定位LUT/FF/BRAM/DSP映射，不为凑诊断加一次EDA。
- 长布线先看日志及所属PID+birth/CPU，不设置墙钟上限。自主候选改变需说明假设和预期映射差异；只改壳保留有效核，只改物理策略保留适用综合结果。无身份/失败工件不能自动复用。
- 用log-analyzer的Python效率摘要读取已有记录；原始日志保留，prompt只提取决策所需片段。不能把RF算术估计、HLS周期、UART整批时间或缓存命中token当成物理性能/实际账单。
- 完整板端数值已通过就停止部署，后续总结离线完成。只给简单一行TASK也应能找到本节；不需要用户提供精度/RF/历史实现或私有参考。

### 一、阶段顺序（P1 → P5）

| 阶段 | skill | 作用 | 产物 |
| --- | --- | --- | --- |
| P1 | `fpga-env-audit` | 检查工具链/环境是否可用 | `p1-env/` 下的审计输出 |
| P1 | `compatibility-checker` | 版本组合是否兼容 | 兼容性结论 |
| P2 | `tensorflow-to-fpga` / `pytorch-to-fpga` | 按框架选路径 | 路径说明 |
| P2 | `hls4ml-convert` | 模型 → hls4ml HLS 工程 | `p2-convert/project` + `evidence/convert-evidence.json` |
| P3 | `vitis-build-agent` | CSim / CSynth；Cosim 仅显式诊断 | `p3-build/{csim,csynth,cosim}` + 证据 JSON |
| P3 | `vivado-manager` | 板级顶层 + 仿真 + 综合/实现/bitstream | `p3-build/board` + 证据 JSON |
| P3/P5 | `board-host-io` | 从同一 run 的核生成 UART 主机顶层；审计 routed 端口；受控 JTAG 与逐值上板验证 | `p3-build/host-board`、`evidence/io-port-audit`、`hardware-*` |
| P3 | `reuse-factor-resource-tuning` | 资源超限时定位吃面积的层、算逐层合法 reuse factor、给出契约变体（**咨询性，不改变门禁结论**） | `tune_reuse_factor.py` 的 JSON/终端输出 |
| P4 | `resource-estimator` | 资源估计 | 资源视图（本链以布线后利用率报告为准） |
| P4 | `timing-closure-debugger` | 时序未收敛时的定位 | 报告 |
| P4 | `log-analyzer` | 工具日志解析 | 报告 |
| P5 | `bitstream-package` | 打包（**拒绝未通过门禁的构建**） | `<release-root>/<model-id>/` |
| P5 | `workflow-memory` | 记录成功/失败组合 | `workflow-memory/examples/*.json` |
| P5 | `zynq-deploy` | Zynq 部署背景材料（本 Artix-7 路径不调用） | 无 |

### 二、历史判定标准（兼容记录，不适用于本次用户验收）

逐值判定：

```
|out - py| <= max(0.001, 4 * 2^-(W-I)) + 0.01 * |py|
```

* `W,I` 来自契约的 `precision`（例如 `ap_fixed<20,6>` → `W-I = 14`）。
* 样本数取契约 `verification.samples`，默认 100；覆盖不足即失败。
* 唯一实现：`scripts/line/contract.py`（判据）+ `scripts/line/evidence.py`（逐值比较与证据）。
* **工具退出码不是数值结论**；`NOT_RUN` 永远不等于 `PASSED`。

### 三、运行目录契约

一次尝试 = 一个 run 目录，开头由 `scripts/line/bootstrap_run.py` 用契约物化，同一契约的开局逐字节相同：

```
runs/<model-id>/<run-id>/
├── contract/<pkg>/deployment.yaml   冻结的部署契约（原样复制，与源文件逐字节相同）
├── starting-state.json              开局指纹（契约、板卡文件、引脚 profile、模型与验证文件哈希）
├── run-plan.json                    所选技能树、阶段、解释器及板卡身份哈希
├── RUN.md                           本次运行的开局与命令
├── evidence/*.json                  每阶段证据（唯一的结论来源）
├── p1-env/                          环境审计输出
├── p2-convert/project/              hls4ml 工程
├── p3-build/{csim,csynth,cosim,board}/
├── p4-analysis/                     资源/时序/日志分析
├── p5-package/                      打包中间产物
└── logs/
```

"开局相同"指的是**契约副本与模型/验证文件逐字节相同**（`starting-state.json` 里的哈希可核对）；
`RUN.md` 与 `starting-state.json` 自身含本次运行的路径，因此按运行不同，这是记录而非输入。

### 四、入口

```powershell
# 1) 物化开局（同一契约 → 逐字节相同的起点）
python scripts/line/bootstrap_run.py --deployment <deployment.yaml> --run <run-id> [--root <runs-root>] [--skills <skills-root>]

# 2) 按阶段驱动整条链（推荐一次跑完；也可用 --stages 选择）
python scripts/line/run_line.py --deployment <run>/contract/<pkg>/deployment.yaml --run <run> `
    --stages convert,csim,csynth,wrapper,boardsim,synth,impl,bitstream,ports,package
```

`run_line.py` 覆盖 P2–P5 的 ROM/configure-only 构建与 routed 端口审计；`ports` 阶段必须读
`routed.dcp`，生成 `io-scope.json`，打包器核对其哈希和顶层端口后才交付。
无主机通路的交付包标 `configure-only`，`on_board_numerical=NOT_RUN`。
`board-host-io` 的 UART 变体按其 SKILL.md 单独串行运行，不复用 ROM 位流，也不把旧模型的上板
PASS 移植到新模型。P1 的审计脚本与 P4 的
`resource-estimator` / `timing-closure-debugger` / `log-analyzer` 仍按各自 SKILL.md 单独调用
（本链的布线后资源与时序结论以 `vivado-manager` 的报告为准，分析类 skill 不改变门禁结论）。

##### `board-host-io` 的几何真值源规则

**每个几何量只有一个权威来源：生成端确定并记录，下游读取、核对，不得二次推导。**
`model.input_shape` 是生成端用来检查样本布局的声明，不是主机元素数来源。
契约 `precision` 是冻结数值判据与网格一致性约束；不能用它补缺失的构建网格。
agent 的职责是读字段、核对来源与门禁；遇到缺字段或未知接口规则，具名拒绝，不能自创公式。

| 几何量 | 权威来源 | 核对规则 |
| --- | --- | --- |
| 输入元素数、顺序 | ROM `wrapper.json` 的 `input_layout.elements/flatten` | `flatten=c_order`；核对接口元素数、实际输入位宽与样本 |
| 输出元素数、顺序 | 新记录 `output_layout.elements/flatten` | AXIS 核对 `interface.stream.output_elements`；ap_vld 核对有序标量端口映射 |
| 输入网格 | `rom_image.grid` | 与契约 precision、AXIS `element_types.input` 相等 |
| 输出网格 | `output_grid` | 与契约 precision、AXIS `element_types.output` 相等；ap_vld 核对每个输出端口位宽 |
| lane、拍数、TDATA | `interface.stream` | 输入/输出拍数分别 = 对应元素数 / 对应 lane 数且整除；整拍多输出拍按窗口聚合；lane 位宽等于元素位宽；实际 TDATA 整字节 |
| UART 载荷、总线、帧长、scale、波特率 | 主机生成时保存的 `host_geometry` | 消费时检查字段关系及 `host_protocol` 投影；禁止用新推导值替换记录 |

旧记录仅允许两条明确的输出计数规则：AXIS 读取已有 `stream.output_elements`；
ap_vld 校验 `result_outputs` 非空、无重复、有序，且每个 `output_bits` 恰好等于输出元素位宽后，
按一端口一标量读取。打包多元素端口不适用该规则。缺 `input_layout` 或 `output_grid` 不得从
契约形状、precision 或 references 补值；须在新 run 重新生成完整记录，不改旧 run。
旧主机记录若未保留 `rom_image`，只允许从其 `source_wrapper` 指向、且 SHA-256 验证通过的
同契约生成记录读取网格，不能从契约推断。

生成端样本布局检查与量化规则共用 `scripts/line/geometry.py`。`run_line.py` 只传输入/参考数据来源，
不再自行计算元素数。references 只核对每样本展平后的值数与矩形布局，不决定输出几何。
AXIS 生成端通过 `scripts/line/generated_geometry.py` 的显式规则读取生成的头文件、
`defines.h` 和 `<top>_bridge.cpp`：类型定义提供有符号网格与 lane 数，
bridge 的 `convert_data` 完整张量范围提供每样本元素数；三份文件哈希保存于 `geometry_files`。
缺失文件、无符号类型或未覆盖语法必须具名拒绝，不能用契约 precision、references 或 TDATA 除法补猜。
同一事实出现在多个记录字段时，它们是同源投影；冲突必须拒绝，不能选择一个“优先值”继续。

主机包装器仅在生成时由 `board-host-io/scripts/host_geometry.py` 物化以下关系：

```
in_bits = input_layout.elements * rom_image.grid.total_bits
out_bits = output_layout.elements * output_grid.total_bits
payload_bytes = ceil(in_bits / 8)
response_bytes = ceil(out_bits / 8)
REQUEST_BYTES = payload_bytes + 8
RESPONSE_BYTES = response_bytes + 12
scale_in = 1 << (input_total_bits - input_integer_bits)
scale_out = 1 << (output_total_bits - output_integer_bits)
```

元素 i 占位 `[i*W +: W]`，元素 0 在低位字，不逐元素补齐整字节；仅总线向上取整。
生成时的波特率优先级保持为契约 `host_transport.baudrate`、板级档案 `peripherals.uart.baudrate`、
已验证默认 115200，并记录来源。消费既有主机 wrapper 时读取保存的波特率，不能因外部档案改变
而重选；契约身份不符则拒绝并要求新 run。板级事实 AX7A200B、L14/L15、LVCMOS33、DIFF_SSTL15 不变。

选哪个适配器由核的**实际端口**（`interface.style`）决定，不看契约里 `io_type` 的字面值：

| `interface.style` | 适配器 |
| --- | --- |
| `ap_vld_array_with_ap_ctrl_hs` | `assets/host_avld_adapter.v`（锁存整字、`ap_start` 保持电平到 `ap_done`；D-M01） |
| `axis_stream_with_ap_ctrl_hs` | `assets/host_stream_adapter.v`（保持核运行、注入一帧、按序数关联输出） |

`io_serial` 不产生第三条线：hls4ml 给它的要么是数组端口、要么是流端口，落入上表其一。

**几何的门禁（不得放宽）**：轴路径的元素网格必须**等于**契约 `precision`（判据的 LSB 项来自
契约、线上尺度来自元素网格，不同即不在同一把尺子上）；输入可由多拍组成，拍数必须等于
输入元素数除以输入 lane 数且整除。输出每样本仍**恰好一拍**，输出 lane 数等于输出元素数。
lane 位宽等于元素网格，TDATA 必须等于实际一拍的 lane 数乘元素位宽且整字节。
新适配器按完整输入窗口关联一个按序输出；不得删除网格、端口或覆盖校验。
生成/读取共用 `host_geometry.geometry_for_wrapper()` 入口：ROM 记录进入生成分支，
主机记录进入已物化几何读取分支；`protocol.py` 只消费传入的 Geometry。
缺字段、冲突、未知 style 的错误必须包含字段路径、期望规则与实际值。

已验证几何 `64 × ap_fixed<32,12> → 4` 代入后必须与旧常量逐项相等，且请求字节必须与改前**逐字节相同**；
这两条由 `board-host-io/tests/data/` 的黄金帧与
`tests/test_protocol_geometry.py` 钉住，不是口头等价。

`transport.v` 是唯一合法携带几何的已验证资产：长度与位宽被提为参数，
**状态机/CRC/超时/`QUARANTINE` 一字未改**；改前原文冻结在
`board-host-io/references/frozen/transport-96ceb796.v`，由结构差分测试与
"冻结原版 vs 参数化版逐周期等价"的 xsim 测试双重把守。再改该文件必须先重新满足这两个测试，
再更新 `make_host_board.py` 的 `SOURCE_HASHES`。

P3 的 `reuse-factor-resource-tuning` 同样是**单独调用**的咨询步骤，不接入 `run_line.py`：
`run_line.py` 的确定性是这条线的核心资产，而该技能是"资源门挡住之后，人来决定改哪个参数"的
一步。它只读契约与生成的 `firmware/parameters.h`，不跑 EDA、不写 run 目录。

`cosim` 不在默认 `STAGE_ORDER` 中：本项目尚无 traced-RTL Cosim 成功证据，较大核实测卡在 0%。
只有显式 `--stages cosim` 才调用，默认诊断预算 300 秒（`--timeout-cosim`）；不得把 C-wrapper
日志当成 RTL 通过。未调用时 `rtl_cosim=NOT_RUN`；RTL 级逐值证据由 `boardsim` 提供。

`run_line.py` 只从契约取参数（模型文件、输入形状、精度、reuse factor、strategy、io 类型、
时钟、板卡档案、样本文件、资源上限），并按阶段检查证据里的结论；某阶段证据不是 `PASSED`、
数值门未通过、或 impl/bitstream 的时序 `met != true`，就立即停下，不会用退出码顶替结论。

#### 转换解释器（按前端选择，不是按模型）

| `model.frontend` | 解释器 | 原因 |
| --- | --- | --- |
| `keras_json_weights` / `qkeras_json_weights` / `keras_h5` / `keras_archive` | `D:\python_envs\hls4ml_conv\Scripts\python.exe` | TF 2.13.1 (Keras v2) + hls4ml 1.3.0 |
| `keras_h5` / `keras_archive`，归档声明 Keras 3 | `D:\python_envs\afd-o13-keras3\Scripts\python.exe` | Keras 3 + hls4ml 1.3.0 |
| `onnx` | `D:\AgenticFPGAdeployment\Agentic_FPGA_Deployment\.venv\Scripts\python.exe` | qonnx 可执行 channels-last 自定义域图并生成 Python 参考 |

`model.frontend: keras` 的旧契约按显式 `model.format`、模型文件扩展名和关联文件数分流。
例如 `model.format: keras_json_weights` 需要 JSON 图和一个关联权重文件。
`bootstrap_run.py` 与 `run_line.py` 共用分流及默认解释器规则，契约副本保持原始字节。

### 五、板卡档案

`board-profiles/<BOARD>/board_profile.yaml` 除器件/时钟源外，还声明 `board_pins`
（时钟差分对与 IOSTANDARD、复位、状态 LED）及其出处。生成顶层与 XDC 的工具从这里取引脚，
**不允许猜引脚**；命令行参数优先级高于档案。AX7A200B 的时钟 IOSTANDARD 覆盖（`DIFF_SSTL15`）
带出处与 `requires_operator_confirmation` 标记，见 DEFECTS D-019。

### 六、纪律

* skills 保持泛用：不得把某个模型的形状/层名/精度写进 skill。
* 门禁不放宽：数值判据、资源门（布线后利用率 ≤ `constraints.resource_fraction_max`）、时序。
* 未度量即 `NOT_RUN`；缺失测量不是 0。
* 一个 run 目录只写一次；要重跑就新开 run（`--reuse` 只用于明确的重生成）。
* EDA 工具一次只跑一个（`run_line.py` 用机器级锁文件保证）。

板卡身份是组合记录：`contract_sha256` 只标识 deployment.yaml；`board_profile_sha256` 标识它引用的板卡文件，
`board_pins_profile_sha256` 标识实际引脚 profile。不可只用第一项认板卡；新 run 的开局、运行计划和阶段证据都保留这些字段。

### Opt4 数值偏差定位
当原 Python 与 CSim 接近而 RTL/板端有明显偏差时，先复用现有日志和工程，比较首个计算层、池化边界及输出前张量，定位第一个不一致的边界，再修改对应实现。连续候选产生相同错误值时停止盲目扫描 RF、位宽或非线性表。RTL/CSim 均属定位手段，用户验收仍是完整原模型真实板端输出的原 Python 数值比较。
Vitis/hls4ml 1.3.0 的生成工程自动加入按结构选择的显式池化兼容实现。仅 2x2/stride2、无填充、一个像素的全部通道占一个数据包的 MaxPooling2D 使用该路径，其他形状保留原实现。修改记录进入转换证据。
采集样本数从 verification.samples 读取，未声明时沿用 256。必须与实际输入条数一致，不能重复输入凑样本数。

### Odatix implementation batches

When several candidates are needed, see [Odatix candidate batches](docs/odatix-candidate-batches.md). Candidate batching is optional. For a single implementation use the existing one-run build path unless the task is explicitly testing the Odatix path.
