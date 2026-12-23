---
name: gowin-manager
description: Build Tang Mega 138K UART inference tops from gowin-convert wrappers, gate Gowin routed reports, and verify volatile SRAM images with live UART frames.
---

Use the control interpreter from runtime-gowin.json. Run each stage sequentially from the repository root.

```powershell
$py = 'framework/.venv/Scripts/python.exe'
$s = 'opt4-workflow/skills/gowin-manager/scripts'
$run = 'runs/<assigned-run-id>'
$b = "$run/board"
& $py "$s/make_gowin_board.py" --source-wrapper "$run/convert/wrapper.json" --out $b
& $py "$s/run_gowin.py" --board $b
& $py "$s/signoff_gowin.py" --board $b
& $py "$s/run_gowin_uart.py" --board $b
```

Stop on any nonzero exit. Use a fresh output directory for a new build. The target uses the four profile pins with top-level port names sys_clk, rst_n, uart_rx (fpga_rxd), and uart_tx (fpga_txd) required by program_gowin. The frozen transport counts rising edges from accelerator start through completion and includes the count in the CRC-protected response.

The default build uses timing-driven placement and resource replication. It selects placement option 2 and route option 1 for the packed input, and placement option 1 and route option 2 for stable wide input. The generated wrapper selects receive frame RAM and streamed transmit RAM from the candidate's input and output geometry.

GW5AST-LV138PG484AC1/I0 revision B uses Gowin's `PLL`. Its 50 MHz input and internal feedback use IDIV=1, FBDIV=1, MDIV=16 and ODIV0=8 for 100 MHz at CLKOUT0. The reset circuit asynchronously clears on button reset or loss of lock, samples release on the falling core edge, and shifts through four rising edges. Check the post-route clock summary for the 20 ns reference and the 10 ns generated clock, and the global clock table for the core net `clk`.

The UART entry point repeats routed signoff, validates the selected USB bridge, delegates SRAM programming and uses the shared strict protocol decoder. It captures two probe responses and every scored sample declared in the contract, including the suite's 256- and 100-sample sets. Inspect `hardware/probe` and `hardware/g4` for raw events, returned signed codes and cycle counts. Read `hardware/comparison.json` for all six comparisons and the integer mismatches. Build and hardware phases share the exclusive `runs/.eda-gowin.lock`.

For the 15-model deployment route, [fpga-nn-deploy](../fpga-nn-deploy/SKILL.md) orchestrates the automatic candidates, measured Pareto ranking and independent `--finalize` review, which rechecks the current run's archived evidence and writes the Playbook B.3 report.
