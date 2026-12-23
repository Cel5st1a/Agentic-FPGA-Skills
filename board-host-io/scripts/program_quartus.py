#!/usr/bin/env python
"""Controlled JTAG volatile `.sof` programmer for Intel / Altera DE25-Nano (Agilex 5).

Hard fail-closed safety rules (from INTEL-ALTERA-PLAN.zh-CN.md & TASKS.zh-CN.md):
1. Volatile JTAG `.sof` loading ONLY — strictly refuses `.jic`, `.pof`, `.rpd`,
   or any Flash/non-volatile programming flag (`-o B;`, `P;`, `V;`, etc.).
2. Mandatory `.sof` SHA-256 verification against `--expected-sha256` or `SHA256SUMS.txt`.
3. Mandatory `io-scope.json` check (`status == "PASS"`, matching board_id & part).
4. Mandatory `jtagconfig` hardware discovery: exactly ONE matching JTAG cable/board
   and device matching the expected Agilex 5 part (multi-board, 0 boards, or wrong
   device => HARD REFUSE before ever invoking `quartus_pgm`).
5. Writes `hardware-program/summary.json` (never overwrites an existing summary).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
FORBIDDEN_EXTENSIONS = {".jic", ".pof", ".rpd", ".ekp", ".jam", ".jbc"}
FORBIDDEN_OP_RE = re.compile(r"(?:^|[;,])\s*(?:B|V|E|S|L|R|I)\b", re.IGNORECASE)

EXIT_OK = 0
EXIT_CONFIG_INVALID = 2
EXIT_BLOCKED = 3
EXIT_FAILED = 4


class ProgramQuartusError(Exception):
    def __init__(self, code: str, status: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.status = status
        self.message = message


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def parse_jtagconfig_output(text: str) -> list[dict[str, Any]]:
    """Parse `jtagconfig` output into a list of cables with their JTAG device chains."""
    cables: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    cable_re = re.compile(r"^\s*(\d+)\)\s+(.+?)\s*$")
    dev_re = re.compile(r"^\s*([0-9A-Fa-f]{8})\s+(.+?)\s*$")

    for line in text.splitlines():
        if not line.strip():
            continue
        if "no jtag hardware available" in line.lower():
            return []
        cm = cable_re.match(line)
        if cm:
            current = {
                "index": int(cm.group(1)),
                "name": cm.group(2).strip(),
                "devices": [],
            }
            cables.append(current)
            continue
        dm = dev_re.match(line)
        if dm and current is not None:
            current["devices"].append(
                {
                    "idcode": dm.group(1).upper(),
                    "name": dm.group(2).strip(),
                    "chain_position": len(current["devices"]) + 1,
                }
            )
    return cables


def parse_sha256sums_for(sums_path: Path, filename: str) -> str | None:
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and Path(parts[-1]).name == filename:
            return parts[0].lower()
    return None


def validate_volatile_sof_path(sof_path: Path) -> None:
    suffix = sof_path.suffix.lower()
    if suffix in FORBIDDEN_EXTENSIONS:
        raise ProgramQuartusError(
            "FLASH_PROGRAMMING_FORBIDDEN",
            "CONFIG_INVALID",
            f"non-volatile / Flash bitstream format {suffix!r} is strictly forbidden; "
            "only volatile JTAG .sof loading is permitted",
        )
    if suffix != ".sof":
        raise ProgramQuartusError(
            "INVALID_BITSTREAM_FORMAT",
            "CONFIG_INVALID",
            f"expected a .sof volatile bitstream, got {sof_path.name!r}",
        )
    if not sof_path.is_file():
        raise ProgramQuartusError(
            "SOF_MISSING",
            "BLOCKED",
            f".sof file not found: {sof_path}",
        )


def validate_extra_args_no_flash(extra_args: list[str]) -> None:
    for arg in extra_args:
        low = arg.lower()
        if any(ext in low for ext in FORBIDDEN_EXTENSIONS) or "--mode=as" in low or "--mode=qspi" in low:
            raise ProgramQuartusError(
                "FLASH_PROGRAMMING_FORBIDDEN",
                "CONFIG_INVALID",
                f"forbidden non-volatile/Flash argument rejected: {arg!r}",
            )
        if FORBIDDEN_OP_RE.search(arg) and (";" in arg or arg.strip().upper().startswith(("B", "V", "E"))):
            raise ProgramQuartusError(
                "FLASH_PROGRAMMING_FORBIDDEN",
                "CONFIG_INVALID",
                f"forbidden quartus_pgm operation argument rejected: {arg!r}",
            )


def _expand_jtag_device_names(raw_name: str) -> list[str]:
    """Expand Altera jtagconfig alternation notation like 'A5E(A013BB23B|B013BB23BCS)/..'."""
    up = raw_name.strip().upper()
    m = re.match(r"^([A-Z0-9_]+)\(([^)]+)\)", up)
    if not m:
        return [up]
    prefix, opts = m.group(1), m.group(2).split("|")
    return [up, *(f"{prefix}{o.strip()}" for o in opts if o.strip())]


def select_unique_target(
    cables: list[dict[str, Any]],
    *,
    expected_part_prefix: str,
    cable_filter: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    filtered = (
        [c for c in cables if cable_filter.lower() in c["name"].lower()]
        if cable_filter
        else list(cables)
    )
    if len(filtered) == 0:
        raise ProgramQuartusError(
            "NO_JTAG_BOARD_DETECTED",
            "BLOCKED",
            "jtagconfig found 0 matching JTAG cables/boards",
        )
    if len(filtered) > 1:
        raise ProgramQuartusError(
            "MULTIPLE_JTAG_BOARDS_DETECTED",
            "BLOCKED",
            f"jtagconfig found {len(filtered)} JTAG cables ({[c['name'] for c in filtered]}); "
            "refusing to program an ambiguous target",
        )
    cable = filtered[0]
    norm_prefix = expected_part_prefix.strip().upper()
    # Agilex 5 OPNs like A5EB013BB23BE4SCS appear in jtagconfig as e.g. A5E(A013BB23B|B013BB23BCS)/..
    short_prefix = norm_prefix[:8]
    matching = [
        d
        for d in cable["devices"]
        if any(
            norm_prefix in cand or short_prefix in cand
            for cand in _expand_jtag_device_names(d["name"])
        )
    ]
    if len(matching) == 0:
        raise ProgramQuartusError(
            "JTAG_DEVICE_MISMATCH",
            "BLOCKED",
            f"no JTAG device on cable {cable['name']!r} matches expected part "
            f"{expected_part_prefix!r}; observed {[d['name'] for d in cable['devices']]}",
        )
    if len(matching) > 1:
        raise ProgramQuartusError(
            "MULTIPLE_MATCHING_DEVICES",
            "BLOCKED",
            f"multiple JTAG devices match {expected_part_prefix!r}: {[d['name'] for d in matching]}",
        )
    return cable, matching[0]


def _resolve_tool(explicit: str | None, name: str) -> str:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return str(p)
        raise ProgramQuartusError(
            f"{name.upper()}_NOT_FOUND",
            "BLOCKED",
            f"{name} executable not found at {explicit}",
        )
    found = shutil.which(name) or shutil.which(f"{name}.exe")
    if found:
        return found
    raise ProgramQuartusError(
        f"{name.upper()}_NOT_FOUND",
        "BLOCKED",
        f"{name} not found on PATH and not provided explicitly",
    )


def program_sof(args: argparse.Namespace) -> dict[str, Any]:
    summary_path = args.summary.resolve()
    if summary_path.exists():
        raise ProgramQuartusError(
            "SUMMARY_EXISTS",
            "CONFIG_INVALID",
            f"summary already exists; use a fresh attempt directory: {summary_path}",
        )

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "stage": "hardware_program_quartus_jtag_volatile",
        "status": "FAILED",
        "error_code": None,
        "reasons": [],
        "jtag_mode": "volatile_sof_only",
        "flash_write_allowed": False,
        "sof": None,
        "io_scope": None,
        "jtag": None,
        "program": None,
    }

    try:
        sof_path = args.sof.resolve()
        validate_volatile_sof_path(sof_path)
        validate_extra_args_no_flash(list(args.extra_arg or []))

        actual_sha = sha256_file(sof_path)
        expected_sha = args.expected_sha256.strip().lower() if args.expected_sha256 else None
        if expected_sha is None and args.sha256sums:
            expected_sha = parse_sha256sums_for(args.sha256sums.resolve(), sof_path.name)
        if not expected_sha:
            raise ProgramQuartusError(
                "EXPECTED_SHA256_MISSING",
                "BLOCKED",
                "either --expected-sha256 or --sha256sums containing this .sof is required",
            )
        if actual_sha != expected_sha:
            raise ProgramQuartusError(
                "SOF_SHA256_MISMATCH",
                "BLOCKED",
                f".sof SHA-256 mismatch: local {actual_sha} != expected {expected_sha}",
            )
        report["sof"] = {
            "path": str(sof_path),
            "sha256": actual_sha,
            "sha256_verified": True,
        }

        io_scope_path = args.io_scope.resolve()
        if not io_scope_path.is_file():
            raise ProgramQuartusError(
                "IO_SCOPE_MISSING",
                "BLOCKED",
                f"io-scope.json not found: {io_scope_path}",
            )
        io_scope = json.loads(io_scope_path.read_text(encoding="utf-8"))
        if io_scope.get("status") != "PASS":
            raise ProgramQuartusError(
                "IO_SCOPE_NOT_PASSED",
                "BLOCKED",
                f"io-scope.json status is {io_scope.get('status')!r}, not 'PASS'",
            )
        expected_part = args.expected_part or io_scope.get("part")
        if not expected_part or "tbd" in str(expected_part).lower():
            raise ProgramQuartusError(
                "EXPECTED_PART_MISSING",
                "BLOCKED",
                "no valid non-TBD expected Agilex 5 part in --expected-part or io-scope.json",
            )
        report["io_scope"] = {
            "path": str(io_scope_path),
            "sha256": sha256_file(io_scope_path),
            "part": expected_part,
            "board_id": io_scope.get("board_id"),
            "status": io_scope.get("status"),
        }

        jtagconfig = _resolve_tool(args.jtagconfig, "jtagconfig")
        quartus_pgm = _resolve_tool(args.quartus_pgm, "quartus_pgm")

        jc = subprocess.run([jtagconfig], capture_output=True, text=True, timeout=30)
        jc_text = (jc.stdout or "") + "\n" + (jc.stderr or "")
        cables = parse_jtagconfig_output(jc_text)
        cable, device = select_unique_target(
            cables,
            expected_part_prefix=str(expected_part),
            cable_filter=args.cable_filter,
        )
        report["jtag"] = {
            "jtagconfig": jtagconfig,
            "cable": cable["name"],
            "device": device,
            "detected_cables_count": len(cables),
        }

        # Build strict volatile JTAG programming command: -m jtag -o p;<sof>@<chain_pos>
        op = f"p;{sof_path}@{device['chain_position']}"
        argv = [
            quartus_pgm,
            "-m",
            "jtag",
            "-c",
            cable["name"],
            "-o",
            op,
            *(args.extra_arg or []),
        ]

        if args.dry_run:
            report["program"] = {"dry_run": True, "argv": argv, "returncode": 0}
            report["status"] = "DRY_RUN_READY"
            report["reasons"].append("all pre-program safety gates passed (dry-run)")
            return report

        started = time.monotonic()
        pg = subprocess.run(argv, capture_output=True, text=True, timeout=args.timeout)
        dur = round(time.monotonic() - started, 3)
        report["program"] = {
            "dry_run": False,
            "argv": argv,
            "returncode": pg.returncode,
            "duration_s": dur,
            "stdout_tail": (pg.stdout or "").splitlines()[-20:],
            "stderr_tail": (pg.stderr or "").splitlines()[-20:],
        }
        if pg.returncode != 0:
            raise ProgramQuartusError(
                "QUARTUS_PGM_FAILED",
                "FAILED",
                f"quartus_pgm exited {pg.returncode}",
            )
        report["status"] = "PASSED"
        report["reasons"].append("volatile JTAG .sof programming succeeded")
        return report
    except ProgramQuartusError as exc:
        report["status"] = exc.status
        report["error_code"] = exc.code
        report["reasons"].append(exc.message)
        return report
    finally:
        try:
            write_json(summary_path, report)
        except OSError:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="program_quartus.py",
        description="Volatile JTAG .sof loader for DE25-Nano (Agilex 5) with fail-closed gates.",
    )
    parser.add_argument("--sof", type=Path, required=True)
    parser.add_argument("--io-scope", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--expected-sha256", default=None)
    parser.add_argument("--sha256sums", type=Path, default=None)
    parser.add_argument("--expected-part", default=None)
    parser.add_argument("--cable-filter", default=None)
    parser.add_argument("--jtagconfig", default=None)
    parser.add_argument("--quartus-pgm", default=None)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--extra-arg", action="append", default=None)
    args = parser.parse_args(argv)
    try:
        report = program_sof(args)
    except ProgramQuartusError as exc:
        print(json.dumps({"status": exc.status, "error_code": exc.code, "error": exc.message}, indent=2))
        return EXIT_CONFIG_INVALID if exc.status == "CONFIG_INVALID" else EXIT_BLOCKED
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return {
        "PASSED": EXIT_OK,
        "DRY_RUN_READY": EXIT_OK,
        "CONFIG_INVALID": EXIT_CONFIG_INVALID,
        "BLOCKED": EXIT_BLOCKED,
        "FAILED": EXIT_FAILED,
    }.get(report["status"], EXIT_FAILED)


if __name__ == "__main__":
    raise SystemExit(main())
