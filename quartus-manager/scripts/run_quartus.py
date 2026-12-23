#!/usr/bin/env python
"""Quartus Prime Pro 26.1 compile runner and triple static signoff gate auditor.

Enforces three fail-closed static signoff gates before archiving `.sof` + `SHA256SUMS.txt`:
1. Timing Analyzer: Setup, Hold, Removal, Recovery slacks all >= 0.0 ns (missing or < 0 => FAIL).
2. Fitter Resource Summary: ALM, register, M20K, and DSP use <= 100% of reported capacity by default.
3. Pin-Out Audit: post-fit `.pin` report matches `board_profile.yaml` (`sys_clk`, `rst_n`,
   `uart_rx`, `uart_tx`) -> emits `io-scope.json`.

Supports both direct local execution (Linux/WSL/Windows) and `--parse-only` offline auditing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

SKILL_DIR = Path(__file__).resolve().parents[1]
SKILLS_ROOT = SKILL_DIR.parent
BOARD_HOST_SCRIPTS = SKILLS_ROOT / "board-host-io" / "scripts"
if str(BOARD_HOST_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(BOARD_HOST_SCRIPTS))

import board_facts  # noqa: E402

SCHEMA_VERSION = 1
DEFAULT_AGILEX5_DSP_TOTAL = 188
DEFAULT_AGILEX5_DSP_CAP: int | None = None
DEFAULT_RESOURCE_FRACTION_MAX = 1.0

EXIT_PASSED = 0
EXIT_CONFIG_INVALID = 2
EXIT_BLOCKED = 3
EXIT_FAILED = 4


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Gate 1: Timing Analyzer parser (Setup / Hold / Removal / Recovery >= 0)
# ---------------------------------------------------------------------------

_TIMING_TYPES = ("setup", "hold", "removal", "recovery")
_SLACK_BLOCK_RE = re.compile(
    r"Type\s*:\s*[^:\n]*\b(Setup|Hold|Removal|Recovery)\b[^\n]*\n"
    r"(?:[^\n]*\n){0,4}?"
    r"Slack\s*:\s*([+-]?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_TABLE_SLACK_RE = re.compile(
    r";\s*(Setup|Hold|Removal|Recovery)\s*;\s*[^;]*;\s*([+-]?\d+(?:\.\d+)?)\s*;",
    re.IGNORECASE,
)


def parse_timing_report(text: str) -> dict[str, Any]:
    """Extract worst slack per timing check type; fail-closed on missing or negative slack."""
    observed: dict[str, list[float]] = {k: [] for k in _TIMING_TYPES}
    for m in _SLACK_BLOCK_RE.finditer(text):
        observed[m.group(1).lower()].append(float(m.group(2)))
    for m in _TABLE_SLACK_RE.finditer(text):
        observed[m.group(1).lower()].append(float(m.group(2)))

    worst: dict[str, float | None] = {}
    failing: list[str] = []
    missing: list[str] = []
    for kind in _TIMING_TYPES:
        vals = observed[kind]
        if not vals:
            worst[kind] = None
            missing.append(kind)
        else:
            w = min(vals)
            worst[kind] = w
            if w < 0.0:
                failing.append(f"{kind}={w:.4f}ns < 0")

    passed = (not missing) and (not failing)
    return {
        "status": "PASS" if passed else "FAIL",
        "met": passed,
        "worst_slack_ns": worst,
        "missing_checks": missing,
        "failing_checks": failing,
        "all_samples_count": {k: len(v) for k, v in observed.items()},
    }


# ---------------------------------------------------------------------------
# Gate 2: Fitter Resource Summary parser (ALM / Reg / M20K / physical DSP)
# ---------------------------------------------------------------------------

def _parse_int(s: str) -> int:
    return int(s.replace(",", "").strip())


_RES_PATTERNS = {
    "alm": re.compile(
        r"Logic utilization \(in ALMs\)\s*[:;]\s*([\d,]+)\s*/\s*([\d,]+)", re.IGNORECASE
    ),
    "registers": re.compile(
        r"Total (?:dedicated logic )?registers\s*[:;]\s*([\d,]+)(?:\s*/\s*([\d,]+))?", re.IGNORECASE
    ),
    "m20k": re.compile(
        r"Total RAM Blocks\s*[:;]\s*([\d,]+)\s*/\s*([\d,]+)", re.IGNORECASE
    ),
    "dsp": re.compile(
        r"Total DSP Blocks\s*[:;]\s*([\d,]+)\s*/\s*([\d,]+)", re.IGNORECASE
    ),
}


def parse_fitter_resources(
    text: str,
    *,
    max_fraction: float = DEFAULT_RESOURCE_FRACTION_MAX,
    dsp_cap: int | None = DEFAULT_AGILEX5_DSP_CAP,
    dsp_total_expected: int = DEFAULT_AGILEX5_DSP_TOTAL,
) -> dict[str, Any]:
    """Check resource use against reported capacity and an optional DSP count limit."""
    metrics: dict[str, dict[str, Any]] = {}
    violations: list[str] = []
    missing: list[str] = []

    for key, pat in _RES_PATTERNS.items():
        m = pat.search(text)
        if not m:
            metrics[key] = {"used": None, "available": None, "fraction": None}
            if key in {"alm", "m20k", "dsp"}:
                missing.append(key)
            continue
        used = _parse_int(m.group(1))
        avail = _parse_int(m.group(2)) if m.lastindex and m.group(2) else None
        frac = (used / avail) if (avail and avail > 0) else None
        metrics[key] = {"used": used, "available": avail, "fraction": frac}
        if frac is not None and frac > max_fraction:
            violations.append(
                f"{key}: {used}/{avail} ({frac * 100:.2f}%) exceeds {max_fraction * 100:.1f}%"
            )

    dsp_row = metrics["dsp"]
    if dsp_row["used"] is not None:
        if dsp_cap is not None and dsp_row["used"] > dsp_cap:
            violations.append(
                f"dsp: {dsp_row['used']} exceeds explicit DSP count limit {dsp_cap}"
            )
        if dsp_row["available"] is not None and dsp_row["available"] not in {dsp_total_expected, 188, 376}:
            violations.append(
                f"dsp total mismatch: fitter reported {dsp_row['available']}, expected {dsp_total_expected}"
            )

    passed = (not missing) and (not violations)
    return {
        "status": "PASS" if passed else "FAIL",
        "max_fraction": max_fraction,
        "dsp_cap": dsp_cap,
        "dsp_total_expected": dsp_total_expected,
        "metrics": metrics,
        "missing_metrics": missing,
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# Gate 3: Post-fit Pin-Out Audit (.pin -> io-scope.json)
# ---------------------------------------------------------------------------

def parse_pin_report(text: str) -> dict[str, dict[str, str]]:
    """Parse Quartus `.pin` colon-separated pin table into {signal: {pin, direction, iostandard}}."""
    rows: dict[str, dict[str, str]] = {}
    for line in text.splitlines():
        if ":" not in line or line.lstrip().startswith(("-", "--", "Pin Name")):
            continue
        parts = [p.strip() for p in line.split(":")]
        if len(parts) < 5:
            continue
        sig, pin, direction, iostd = parts[0], parts[1], parts[2], parts[3]
        if not sig or not pin or sig.startswith(("GND", "VCC", "RESERVED", "NC", "DNU")):
            continue
        norm_pin = pin.upper()
        if norm_pin.startswith("PIN_"):
            norm_pin = norm_pin[4:]
        rows[sig] = {
            "pin": norm_pin,
            "direction": direction.lower(),
            "iostandard": iostd,
        }
    return rows


def audit_pinout(pin_text: str, facts: board_facts.BoardFacts) -> dict[str, Any]:
    """Compare routed `.pin` entries for sys_clk, rst_n, uart_rx, uart_tx against board_profile."""
    observed = parse_pin_report(pin_text)
    expected = {
        "sys_clk": {
            "pin": str(facts.clock_pins[0]).upper().removeprefix("PIN_"),
            "direction": "input",
            "iostandard": facts.clock_iostandard,
        },
        "rst_n": {
            "pin": str(facts.reset_pin).upper().removeprefix("PIN_"),
            "direction": "input",
            "iostandard": facts.reset_iostandard,
        },
        "uart_rx": {
            "pin": str(facts.uart_rx_pin).upper().removeprefix("PIN_"),
            "direction": "input",
            "iostandard": facts.uart_iostandard,
        },
        "uart_tx": {
            "pin": str(facts.uart_tx_pin).upper().removeprefix("PIN_"),
            "direction": "output",
            "iostandard": facts.uart_iostandard,
        },
    }

    checks: dict[str, Any] = {}
    mismatches: list[str] = []
    for sig, exp in expected.items():
        got = observed.get(sig)
        if got is None:
            checks[sig] = {"expected": exp, "observed": None, "match": False}
            mismatches.append(f"missing routed port {sig!r} in .pin report")
            continue
        pin_ok = got["pin"] == exp["pin"]
        dir_ok = exp["direction"] in got["direction"]
        std_ok = got["iostandard"].strip().lower() == exp["iostandard"].strip().lower()
        ok = pin_ok and dir_ok and std_ok
        checks[sig] = {"expected": exp, "observed": got, "match": ok}
        if not ok:
            mismatches.append(
                f"port {sig!r} mismatch: expected {exp}, observed {got}"
            )

    passed = not mismatches
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "PASS" if passed else "FAIL",
        "board_id": facts.board_id,
        "part": facts.part,
        "eda_vendor": facts.eda_vendor,
        "ports": checks,
        "mismatches": mismatches,
    }


def _acquire_lock(lock_path: Path) -> int:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    try:
        fd = os.open(str(lock_path), flags)
    except FileExistsError as exc:
        raise RuntimeError(
            f"EDA_LOCK_BUSY: another Quartus build holds {lock_path}"
        ) from exc
    os.write(fd, f"pid={os.getpid()}\nstarted={time.time():.3f}\n".encode("utf-8"))
    return fd


def _release_lock(fd: int | None, lock_path: Path) -> None:
    if fd is not None:
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def run_compile_and_audit(args: argparse.Namespace) -> dict[str, Any]:
    project_dir = args.project_dir.resolve()
    rev = args.revision
    evidence_path = args.evidence.resolve()
    if evidence_path.exists():
        raise RuntimeError(f"EVIDENCE_EXISTS: {evidence_path}")

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "stage": "quartus_compile_and_signoff",
        "status": "FAILED",
        "error_code": None,
        "reasons": [],
        "project_dir": str(project_dir),
        "revision": rev,
        "diagnostic_virtual_pins": bool(args.diagnostic_virtual_pins),
        "compile": None,
        "gates": {},
        "artifacts": {},
    }

    facts: board_facts.BoardFacts | None = None
    if not args.diagnostic_virtual_pins:
        if args.board_profile is None:
            raise ValueError("BOARD_PROFILE_REQUIRED for non-diagnostic Quartus signoff")
        _, facts = board_facts.load_profile(args.board_profile.resolve())
        if facts.eda_vendor != "altera":
            raise ValueError(f"EDA_VENDOR_MISMATCH: expected 'altera', got {facts.eda_vendor!r}")

    lock_fd: int | None = None
    lock_path = (args.lock_file or (project_dir / ".quartus.lock")).resolve()
    try:
        if not args.parse_only:
            lock_fd = _acquire_lock(lock_path)
            argv = [args.quartus_sh, "--flow", "compile", rev]
            started = time.monotonic()
            proc = subprocess.run(
                argv,
                cwd=str(project_dir),
                capture_output=True,
                text=True,
                timeout=args.timeout,
            )
            dur = round(time.monotonic() - started, 3)
            log_path = project_dir / f"{rev}.quartus_compile.log"
            log_path.write_text(
                (proc.stdout or "") + "\n" + (proc.stderr or ""),
                encoding="utf-8",
            )
            report["compile"] = {
                "argv": argv,
                "returncode": proc.returncode,
                "duration_s": dur,
                "log": str(log_path),
            }
            if proc.returncode != 0:
                report["error_code"] = "QUARTUS_COMPILE_FAILED"
                report["reasons"].append(f"quartus_sh exited {proc.returncode}")
                return report
        else:
            report["compile"] = {"status": "PARSE_ONLY"}

        # Locate reports
        sta_path = args.timing_report or _find_report(
            project_dir, [f"output_files/{rev}.sta.summary", f"{rev}.sta.summary", f"output_files/{rev}.sta.rpt", f"{rev}.sta.rpt"]
        )
        fit_path = args.fitter_report or _find_report(
            project_dir, [f"output_files/{rev}.fit.summary", f"{rev}.fit.summary", f"output_files/{rev}.fit.rpt", f"{rev}.fit.rpt"]
        )
        pin_path = args.pin_report or _find_report(
            project_dir, [f"output_files/{rev}.pin", f"{rev}.pin"]
        )
        sof_path = args.sof or _find_report(
            project_dir, [f"output_files/{rev}.sof", f"{rev}.sof"]
        )

        if sta_path is None or not sta_path.is_file():
            report["error_code"] = "TIMING_REPORT_MISSING"
            report["reasons"].append("Timing Analyzer report (.sta.summary/.sta.rpt) not found")
            return report
        if fit_path is None or not fit_path.is_file():
            report["error_code"] = "FITTER_REPORT_MISSING"
            report["reasons"].append("Fitter report (.fit.summary/.fit.rpt) not found")
            return report

        timing_gate = parse_timing_report(sta_path.read_text(encoding="utf-8", errors="replace"))
        resource_gate = parse_fitter_resources(
            fit_path.read_text(encoding="utf-8", errors="replace"),
            max_fraction=args.max_resource_fraction,
            dsp_cap=args.dsp_cap,
            dsp_total_expected=args.dsp_total,
        )
        report["gates"]["timing"] = timing_gate
        report["gates"]["resources"] = resource_gate

        pin_gate: dict[str, Any]
        if args.diagnostic_virtual_pins:
            pin_gate = {
                "status": "SKIPPED_DIAGNOSTIC_VIRTUAL_PINS",
                "programmable": False,
            }
        else:
            if pin_path is None or not pin_path.is_file():
                report["error_code"] = "PIN_REPORT_MISSING"
                report["reasons"].append("Post-fit .pin report not found")
                return report
            assert facts is not None
            pin_gate = audit_pinout(pin_path.read_text(encoding="utf-8", errors="replace"), facts)
            io_scope_path = args.io_scope or (project_dir / "io-scope.json")
            write_json(io_scope_path, pin_gate)
            report["artifacts"]["io_scope"] = {
                "path": str(io_scope_path),
                "sha256": sha256_file(io_scope_path),
            }
        report["gates"]["pinout"] = pin_gate

        if timing_gate["status"] != "PASS":
            report["error_code"] = "TIMING_GATE_FAILED"
            report["reasons"].append(f"timing gate failed: {timing_gate['failing_checks'] or timing_gate['missing_checks']}")
            return report
        if resource_gate["status"] != "PASS":
            report["error_code"] = "RESOURCE_GATE_FAILED"
            report["reasons"].append(f"resource gate failed: {resource_gate['violations'] or resource_gate['missing_metrics']}")
            return report
        if not args.diagnostic_virtual_pins and pin_gate["status"] != "PASS":
            report["error_code"] = "PINOUT_AUDIT_FAILED"
            report["reasons"].append(f"pinout audit failed: {pin_gate['mismatches']}")
            return report

        if not args.diagnostic_virtual_pins:
            if sof_path is None or not sof_path.is_file():
                report["error_code"] = "SOF_MISSING"
                report["reasons"].append(".sof bitstream not found after compile")
                return report
            sof_sha = sha256_file(sof_path)
            report["artifacts"]["sof"] = {"path": str(sof_path), "sha256": sof_sha}
            sums_path = project_dir / "SHA256SUMS.txt"
            sum_lines = [f"{sof_sha}  {sof_path.relative_to(project_dir).as_posix()}"]
            for label, p in (("sta", sta_path), ("fit", fit_path), ("pin", pin_path)):
                if p and p.is_file():
                    sum_lines.append(f"{sha256_file(p)}  {p.relative_to(project_dir).as_posix()}")
            if "io_scope" in report["artifacts"]:
                io_p = Path(report["artifacts"]["io_scope"]["path"])
                sum_lines.append(f"{report['artifacts']['io_scope']['sha256']}  {io_p.name}")
            sums_path.write_text("\n".join(sum_lines) + "\n", encoding="utf-8")
            report["artifacts"]["sha256sums"] = str(sums_path)

        report["status"] = "PASSED"
        report["reasons"].append(
            "Quartus compile & static signoff gates passed"
            if not args.diagnostic_virtual_pins
            else "Diagnostic virtual-pin compile & timing/resource gates passed (NOT programmable)"
        )
        return report
    finally:
        _release_lock(lock_fd, lock_path)
        try:
            write_json(evidence_path, report)
        except OSError:
            pass


def _find_report(root: Path, candidates: list[str]) -> Path | None:
    for rel in candidates:
        p = root / rel
        if p.is_file():
            return p
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_quartus.py",
        description="Run Quartus Prime Pro 26.1 compile and triple static signoff gates.",
    )
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--board-profile", type=Path, default=None)
    parser.add_argument("--quartus-sh", default="quartus_sh")
    parser.add_argument("--lock-file", type=Path, default=None)
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument(
        "--max-resource-fraction", type=float, default=DEFAULT_RESOURCE_FRACTION_MAX,
        help="Maximum fraction of reported resource capacity (default: %(default)s)",
    )
    parser.add_argument(
        "--dsp-cap", type=int, default=DEFAULT_AGILEX5_DSP_CAP,
        help="Optional maximum DSP count in Fitter report units",
    )
    parser.add_argument("--dsp-total", type=int, default=DEFAULT_AGILEX5_DSP_TOTAL)
    parser.add_argument("--parse-only", action="store_true")
    parser.add_argument("--diagnostic-virtual-pins", action="store_true")
    parser.add_argument("--timing-report", type=Path, default=None)
    parser.add_argument("--fitter-report", type=Path, default=None)
    parser.add_argument("--pin-report", type=Path, default=None)
    parser.add_argument("--sof", type=Path, default=None)
    parser.add_argument("--io-scope", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        report = run_compile_and_audit(args)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "CONFIG_INVALID", "error": str(exc)}, indent=2, ensure_ascii=False))
        return EXIT_CONFIG_INVALID
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return EXIT_PASSED if report["status"] == "PASSED" else EXIT_FAILED


if __name__ == "__main__":
    raise SystemExit(main())
