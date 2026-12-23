---
name: quartus-manager
description: >
  Intel/Altera DE25-Nano（Agilex 5）Quartus Prime Pro 26.1 板级集成、100 MHz 编译与
  三重静态签核门禁技能：严格按 board_profile.yaml 与共享 host_geometry.py 生成
  DE25-Nano 100 MHz UART 顶层（复用冻结 transport.v/uart_rx.v/uart_tx.v/host_avld_adapter.v）、
  .qsf/.sdc、适用时的 M20K BRAM 标量封装与 UART smoke 测试台；单锁调用 quartus_sh --flow compile；硬门禁解析
  Timing（Setup/Hold/Removal/Recovery >= 0）、Fitter Resource（默认不超过报告可用容量的 100%）、
  Pin-Out（.pin -> io-scope.json），全部通过后归档 .sof 与 SHA256SUMS.txt。
allowed-tools: Bash, Read, Write, Edit, Grep, Glob
---

# quartus-manager（Quartus Pro 26.1 板级集成与 100 MHz 静态签核）

本技能是 Intel/Altera 产线 Phase 2 的板级实现层，与 `vivado-manager`（AX7A200B/Vivado 路径）
平行、互不替代。按 [ORDER.md](../ORDER.md#de25-nano-altera) 执行。

## 硬纪律（Fail-Closed）

1. **零猜测引脚与器件**：正式板级生成（非 `--sim-only`）强制通过 `board_facts.load_facts()`
   读取 `DE25Nano/board_profile.yaml` 并要求 `eda_vendor == "altera"`；档案含任何 `TBD`
   或缺失 provenance 一律拒绝。
2. **冻结传输层一字不改**：直接复用 `board-host-io/assets/{transport.v,uart_rx.v,uart_tx.v,host_avld_adapter.v}`，
   并在生成清单中记录逐文件 SHA-256；几何完全由共享 `host_geometry.geometry_for_wrapper()` 决定。
3. **单任务锁**：同一时间只允许运行一个大型 Quartus 编译任务，防止本机/WSL2 内存溢出。
4. **三重静态签核硬门禁**（任一不通过即 `FAILED`，严禁签发 `PASSED` 或允许上板）：
   - **Timing Analyzer**：所有时钟域 Setup、Hold、Removal、Recovery 均 `>= 0`；
   - **Fitter Resource Summary** 检查 ALM、Register、M20K 和 DSP 的已用量占报告可用量的比例，默认上限为 100%。可通过 `--max-resource-fraction` 设置比例上限，或用 `--dsp-cap` 额外限制 DSP 数量。部署默认 `constraints.resource_fraction_max: 1.0`，DSP 数量另设上限仅在用户要求时生效。
   - **Pin-Out Audit**：布线后 `.pin` 报告中 `sys_clk`、`rst_n`、`uart_rx`、`uart_tx` 与 `board_profile.yaml` 逐项一致，落盘 `io-scope.json`。
5. **只归档本轮产物**：全部门禁通过后写出 `.sof` 与 `SHA256SUMS.txt`；严禁复用历史 `.sof`。

## 入口脚本

- `scripts/make_quartus_board.py`：生成板级顶层 `.sv`、`.qpf`、`.qsf`、`.sdc` 与 UART smoke 测试台。宽标量 pipe 使用同步 M20K RX/TX 帧缓冲，按 LSB-first 解包/打包，保持 UART 帧协议。
- `scripts/run_quartus.py`：单锁调用 `quartus_sh --flow compile`，解析 Timing/Resource/Pin-Out 报告，输出 `io-scope.json`、`SHA256SUMS.txt` 与 `quartus-evidence.json`（亦支持 `--parse-only` 对已有报告离线执行三重签核审计）。

`run_quartus.py` 退出码为 `0`（签核通过）、`2`（配置或 CLI 参数无效）、`4`（编译或签核失败）。

## 已验证 DE25-Nano Rev. B 本地流程

Quartus Pro 26.1，目标 `A5EB013BB23BE4SCS`。官方 Rev. B golden_top.qsf 与 board profile
记录 `CLOCK1_50=PIN_V16` 经 `iopll_50_to_100` 生成 100 MHz，`KEY[0]=PIN_C8`，
`FPGA_UART_RX=PIN_BR19`、`FPGA_UART_TX=PIN_CJ1`。新板或新 revision 必须重核 provenance，
不得照抄猜测；运行时由 board_facts.load_profile 验证。

适配器支持 `output_elements >= 1`，从 `myproject_ip_di.sv` module header 自动检测 pipe 名称和
slot 位宽；缺少或歧义时拒绝。wrapper 多输出 manifest 为每元素一个标量端口，adapter/TB 的
layer5_out 仍为打包总线。编译位于 native WSL2 ext4，先将本轮 IP 的所有 `*.mif` 复制到工程目录，
同名不同内容时拒绝。归档本轮 output_files 报告、.sof、io-scope.json 和 SHA256SUMS.txt。

DSP 规格为 188 个物理 27×27 块，Rev. B Fitter 报告容量为 376 单位。资源门禁使用报告中的实际分母。
ALM、Reg、M20K 和四项时序继续独立检查。
只允许易失 JTAG .sof；加载前核对本轮 SHA-256、io-scope 和 part，严禁 Flash。