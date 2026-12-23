# DE25-Nano Rev. B board profile

Use the verified [machine-readable profile](board_profile.yaml) and [local runtime](runtime-altera-local.json). The YAML records provenance from the official Terasic Rev. B resource package and user manual, the Quartus Pro 26.1 Fitter reports, and the Windows bench probe and volatile UART loopback of 2026-11-26.

| Field | Verified Rev. B value |
| --- | --- |
| Board and device | DE25-Nano B0 (Rev. B), Agilex 5 E-Series, `A5EB013BB23BE4SCS` |
| Clock | `CLOCK1_50` / `V16`, 50 MHz reference to a 100 MHz core through `iopll_50_to_100` |
| Reset | `KEY[0]` / `C8`, active low |
| Fabric UART | RX `BR19`, TX `CJ1`, 115200 baud, verified Windows bridge channel D on `COM7` |
| I/O standard | 3.3-V LVCMOS for clock, reset, and fabric UART |
| JTAG | USB-Blaster III, `DE25-Nano [USB-1]`, SW5 MSEL=`111`, volatile `.sof` only |
| Resource capacity | 46,800 ALMs, 187,200 registers, 358 M20Ks, and 376 DSP units in the Rev. B Fitter report |
| Physical DSP capacity | 188 physical 27×27 DSP blocks |
| Default resource limit | `constraints.resource_fraction_max: 1.0` (100% of each actual reported Fitter capacity). A separate DSP ceiling applies only when requested and uses Fitter-count units. |

Read the YAML provenance and revalidate current bench identity before live use. Unknown or conflicting board facts block the dependent stage. Verify the current `.sof` SHA-256 against its archive before programming. Flash writes are forbidden.

The [older blocker notes](known_issues.md) document the historical split-host setup (machine-specific server/bench runtime records are excluded from this public snapshot). Use the [canonical local order](../../ORDER.md#de25-nano-altera) for current work.
