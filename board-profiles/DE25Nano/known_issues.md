# DE25-Nano Known Issues / Blockers (2026-11-25)

> Historical snapshot of the split-host setup on 2026-11-25. For current local execution, use the [verified Rev. B profile](board_profile.md) and [Altera order](../../ORDER.md#de25-nano-altera).

## B1 — Server has no Altera toolchain (blocks Task 1 HLS IP Gen, Task 2 compile)

- `HLS IP Gen Beta 2026.1`, `Quartus Prime Pro 26.1` and `Questa Starter` are **not installed** anywhere
  reachable on `<internal-compile-server>`. `find /` (depth 4) for `quartus|questa|hls|altera` finds nothing.
- The archived installers at `<restricted-shared-installers-dir>/` are
  **not readable** by the local user account (`getfacl`: only the archive owner account have access;
  no group/other bits). Copying another user's license or bypassing ACLs is forbidden by project rules.
- `downloads.altera.com` does not resolve from the server; `www.altera.com` returns HTTP 403. Python
  packages (PyPI), GitHub and conda-forge are reachable, so the Python side (hls4ml, TF, numpy) can be
  installed.

## B2 — No SW-QUESTA licence file (blocks Task 1 G3 and any Questa run)

- No `questa.dat` exists under `<server-workspace>/licenses/`; no `SALT_LICENSE_SERVER`/`LM_LICENSE_FILE`
  is exported in the account environment.
- The free `SW-QUESTA` FIXED licence must be requested from `https://licensing.altera.com/sslc` by the
  account owner against this server's stable NIC ID (`lmutil lmhostid -ether`). That needs a MyAltera
  login/captcha the agent does not have; it is a human-credential step, not an execution step.

## B3 — No DE25-Nano board on the Windows bench (blocks Task 0 bench facts, Task 3)

- No USB Blaster/FTDI device in `Get-PnpDevice` (`VID_09FB`/`VID_0403` absent); no COM port.
- No standalone Quartus Programmer (`jtagconfig.exe` / `quartus_pgm.exe` not found on C: or D:).
- No official DE25-Nano resource package / `golden_top.qsf` / manual in the dev kit; the board revision
  silkscreen therefore cannot be confirmed (see `board_profile.md`).

## B4 — hls4ml real-world version differs from the plan

- PyPI `hls4ml` latest is **0.8.1** (no 1.3.0, and no official "Altera" backend). The plan/ORDER.md
  reference `hls4ml 1.3.0`. Any conversion done here is recorded as a documented deviation; a
  `hls4ml`-generated Altera/SYCL artifact cannot be claimed until the pinned toolchain exists.

## What is NOT a blocker

- SSH `BatchMode=yes` to `<ssh-host-alias>` (verified), server workspace (writable, 256 GB RAM), `tmux`
  (built locally as 3.5a, sockets kept under the personal workspace), PyPI access for G1/G2 numeric
  work, and the Windows control venv.
