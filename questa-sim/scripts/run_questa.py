#!/usr/bin/env python
"""Questa Starter RTL simulation driver and G3 numerical evidence producer.

The script exists to make one claim, and only from real evidence:

* `SW-QUESTA` is really licensed on this machine. The accepted evidence is a
  **real RTL simulation** that produced result rows -- never `vsim -version`, an
  empty session, a GUI start, or an exit code. A license-checkout failure is
  `BLOCKED`, no matter what the process exit code says.
* All frozen samples (`verification.samples`, 256 for K1) were simulated, the
  per-sample core cycle counts were recorded, and repeated runs were stable.
* G3 equals G2 **bit for bit** on the signed output codes.
* G3 is within ``abs(err) <= 0.001 + 0.001 * abs(ref)`` of G1 (the original model).

Fail-closed boundary:

* missing ``SALT_LICENSE_SERVER`` / unreadable license file -> ``BLOCKED``;
* missing ``vsim`` -> ``BLOCKED``;
* license text in the transcript, or no result rows -> never ``PASSED``;
* missing/short G1/G2 evidence -> ``BLOCKED`` (a stage that cannot compare must
  not report a numerical verdict);
* any mismatch -> ``FAILED``.

Testbench contract (see SKILL.md): the compiled top ``--tb`` reads each staged
input line from ``+INPUTS=<file>``, writes one signed fixed-point code row per
sample to ``+OUTPUTS=<file>``, writes one core-cycle integer per sample to
``+CYCLES=<file>``, and honours ``+COUNT=<n>``. The runner stages the batch files.

A ``.py`` path is accepted for ``--vsim`` solely so the offline fixture tests can
drive the same code path; it is recorded as a fixture launcher, not a simulator.

Usage:
  python run_questa.py --deployment deployment.yaml --rtl-dir <rtl> \
      --inputs inputs.json --g1-reference original-python-output.json \
      --g2-codes g2-codes.json --tb k1_core_tb --work <new-work-dir> \
      --evidence <run>/evidence/g3-evidence.json \
      [--vsim <vsim>] [--vlog <vlog>] [--sources a.v b.v] [--library work] \
      [--batch-size 256] [--jobs 1] [--stability-repeats 2] [--timeout 3600] \
      [--expected-samples 256]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

SKILL = Path(__file__).resolve().parents[1]
SKILL_NAME = "questa-sim"
SCHEMA_VERSION = 1
DEFAULT_SAMPLES = 256
TOL_ATOL = 0.001
TOL_RTOL = 0.001
LICENSE_VARIABLE = "SALT_LICENSE_SERVER"
SECONDARY_LICENSE_VARIABLE = "LM_LICENSE_FILE"
DEFAULT_DO_COMMAND = "run -all; quit -f"
PRECISION_RE = re.compile(r"ap_fixed<(\d+),(\d+)>")

#: Transcript patterns that prove the license was not checked out. These are
#: matched case-insensitively; they describe vendor messages, not our own text.
LICENSE_FAILURE_PATTERNS = (
    r"unable to checkout",
    r"license checkout (?:failed|error|refused)",
    r"failed to (?:obtain|checkout|acquire|get)[^\n]{0,60}licen[cs]e",
    r"licen[cs]e[^\n]{0,80}(?:expired|invalid|denied|not available|not found)",
    r"cannot find licen[cs]e",
    r"no such feature",
    r"questa[^\n]{0,40}not licensed",
    r"feature[^\n]{0,60}not available",
    r"checkout[^\n]{0,40}(?:error|fail)",
)
#: Transcript patterns that show an actual simulation ran (not a version query).
SIMULATION_MARKERS = (
    r"^\s*#\s*Loading\b",
    r"^\s*#\s*run -all\b",
    r"^\s*#\s*\*\*\s*Note:",
    r"^\s*#\s*Simulation\b",
    r"^\s*#\s*vsim\b",
    r"^\s*#\s*VSIM\b",
    r"\bLoading\s+(?:work\.)?\w+",
)

EXIT_PASSED = 0
EXIT_CONFIG_INVALID = 2
EXIT_BLOCKED = 3
EXIT_FAILED = 4

STATUS_PASSED = "PASSED"
STATUS_FAILED = "FAILED"
STATUS_BLOCKED = "BLOCKED"
STATUS_CONFIG_INVALID = "CONFIG_INVALID"


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "altera-hls-convert" / "scripts"))
try:
    from altera_samples import output_sample_shape, reference_rows
finally:
    sys.path.pop(0)


class QuestaError(Exception):
    """A fail-closed simulation condition with a machine-readable code."""

    def __init__(
        self,
        code: str,
        status: str,
        message: str,
        *,
        field: str | None = None,
        missing_evidence: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status = status
        self.message = message
        self.field = field
        self.missing_evidence = dict(missing_evidence or {})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Mapping[str, Any]) -> str:
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_json(path: Path, field: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        raise QuestaError(
            "INPUT_MISSING",
            STATUS_BLOCKED,
            f"{field} not found: {path}",
            field=field,
            missing_evidence={field: str(path)},
        ) from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise QuestaError(
            "INPUT_INVALID",
            STATUS_CONFIG_INVALID,
            f"{field} is not readable JSON: {exc}",
            field=field,
        ) from exc


def _rows(payload: Any, field: str) -> list[list[float]]:
    if isinstance(payload, dict):
        payload = next(
            (payload[key] for key in ("inputs", "samples", "data") if key in payload),
            None,
        )
    if not isinstance(payload, list) or not payload:
        raise QuestaError(
            "INPUT_INVALID", STATUS_CONFIG_INVALID, f"{field}: expected a nonempty sample list"
        )
    rows: list[list[float]] = []
    for index, row in enumerate(payload):
        if not isinstance(row, list) or not row:
            raise QuestaError(
                "INPUT_INVALID",
                STATUS_CONFIG_INVALID,
                f"{field}[{index}]: expected a nonempty numeric list",
            )
        try:
            rows.append([float(value) for value in row])
        except (TypeError, ValueError) as exc:
            raise QuestaError(
                "INPUT_INVALID",
                STATUS_CONFIG_INVALID,
                f"{field}[{index}]: non-numeric value ({exc})",
            ) from exc
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise QuestaError(
            "INPUT_INVALID", STATUS_CONFIG_INVALID, f"{field}: ragged sample rows"
        )
    return rows


def parse_precision(text: Any, field: str = "precision") -> tuple[int, int]:
    if not isinstance(text, str):
        raise QuestaError(
            "PRECISION_INVALID", STATUS_CONFIG_INVALID, f"{field}: expected ap_fixed<W,I>"
        )
    match = PRECISION_RE.fullmatch(text.strip())
    if match is None:
        raise QuestaError(
            "PRECISION_INVALID",
            STATUS_CONFIG_INVALID,
            f"{field}: expected ap_fixed<W,I>; got {text!r}",
            field=field,
        )
    total, integer = (int(part) for part in match.groups())
    if not 1 <= integer <= total <= 64:
        raise QuestaError(
            "PRECISION_INVALID",
            STATUS_CONFIG_INVALID,
            f"{field}: expected 1 <= I <= W <= 64; got {text!r}",
            field=field,
        )
    return total, integer


def license_presence(environ: Mapping[str, str]) -> dict:
    """The license configuration shape that can be reported before validation."""
    value = environ.get(LICENSE_VARIABLE)
    return {
        "variable": LICENSE_VARIABLE,
        "configured": bool(value),
        "kind": None,
        "value_sha256": (
            hashlib.sha256(value.encode("utf-8")).hexdigest() if value else None
        ),
        "secondary": {
            "variable": SECONDARY_LICENSE_VARIABLE,
            "configured": SECONDARY_LICENSE_VARIABLE in environ,
        },
    }


def check_license_environment(environ: Mapping[str, str]) -> dict:
    """Inspect ``SALT_LICENSE_SERVER`` without ever printing its contents."""
    value = environ.get(LICENSE_VARIABLE)
    record = license_presence(environ)
    if not value:
        raise QuestaError(
            "LICENSE_ENV_MISSING",
            STATUS_BLOCKED,
            f"{LICENSE_VARIABLE} is not configured; Questa license checkout cannot "
            "be attempted. Configure it in the container environment (never paste the "
            "license contents into chat or logs)",
            field=LICENSE_VARIABLE,
            missing_evidence={LICENSE_VARIABLE: "port@host or a readable license file"},
        )
    record["value_sha256"] = hashlib.sha256(value.encode("utf-8")).hexdigest()
    text = value.strip()
    if re.fullmatch(r"\d{1,5}@[^@\s]+", text):
        record["kind"] = "port_at_host"
        record["port"] = int(text.split("@", 1)[0])
        record["host_configured"] = True
        return record
    candidate = Path(text)
    looks_like_path = bool(
        ("/" in text) or ("\\" in text) or text.lower().endswith((".dat", ".lic", ".txt"))
    )
    if looks_like_path:
        record["kind"] = "file"
        record["file_exists"] = candidate.is_file()
        if not candidate.is_file():
            raise QuestaError(
                "LICENSE_ENV_INVALID",
                STATUS_BLOCKED,
                f"{LICENSE_VARIABLE} names a license file that does not exist: "
                f"{candidate}",
                field=LICENSE_VARIABLE,
                missing_evidence={LICENSE_VARIABLE: str(candidate)},
            )
        try:
            record["file_size_bytes"] = candidate.stat().st_size
        except OSError as exc:
            raise QuestaError(
                "LICENSE_ENV_INVALID",
                STATUS_BLOCKED,
                f"{LICENSE_VARIABLE} names an unreadable license file: {exc}",
                field=LICENSE_VARIABLE,
            ) from exc
        if record["file_size_bytes"] <= 0:
            raise QuestaError(
                "LICENSE_ENV_INVALID",
                STATUS_BLOCKED,
                f"{LICENSE_VARIABLE} names an empty license file",
                field=LICENSE_VARIABLE,
            )
        return record
    raise QuestaError(
        "LICENSE_ENV_INVALID",
        STATUS_BLOCKED,
        f"{LICENSE_VARIABLE} is neither port@host nor a license file path",
        field=LICENSE_VARIABLE,
    )


def locate_vsim(explicit: str | None) -> Path:
    if explicit:
        path = Path(explicit).expanduser()
        if path.is_file():
            return Path(os.path.abspath(str(path)))
        raise QuestaError(
            "VSIM_NOT_FOUND",
            STATUS_BLOCKED,
            f"vsim executable not found at {path}",
            field="--vsim",
            missing_evidence={"vsim": str(path), "searched": [str(path)]},
        )
    for name in ("vsim", "vsim.exe"):
        found = shutil.which(name)
        if found:
            return Path(os.path.abspath(found))
    raise QuestaError(
        "VSIM_NOT_FOUND",
        STATUS_BLOCKED,
        "vsim is not on PATH and --vsim was not given; Questa Starter is required",
        field="--vsim",
        missing_evidence={"vsim": "PATH", "searched": ["vsim", "vsim.exe"]},
    )


def locate_vlog(explicit: str | None) -> Path:
    if explicit:
        path = Path(explicit).expanduser()
        if path.is_file():
            return Path(os.path.abspath(str(path)))
        raise QuestaError(
            "VLOG_NOT_FOUND",
            STATUS_BLOCKED,
            f"vlog executable not found at {path}",
            field="--vlog",
        )
    for name in ("vlog", "vlog.exe"):
        found = shutil.which(name)
        if found:
            return Path(os.path.abspath(found))
    raise QuestaError(
        "VLOG_NOT_FOUND",
        STATUS_BLOCKED,
        "vlog is not on PATH and --vlog was not given, so the RTL cannot be compiled",
        field="--vlog",
        missing_evidence={"vlog": "PATH"},
    )


def launcher_for(tool: Path) -> tuple[list[str], str]:
    """Return the argv prefix and the recorded launcher kind.

    ``.py`` exists only for the offline fixture tests; a real run uses vsim/vlog.
    """
    suffix = tool.suffix.lower()
    if suffix == ".py":
        return [sys.executable, str(tool)], "python_fixture"
    if suffix in {".bat", ".cmd"}:
        return ["cmd", "/c", str(tool)], "windows_batch"
    return [str(tool)], "native"


def _kill_tree(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            capture_output=True,
            text=True,
        )
    else:  # pragma: no cover - the project's toolchain is Linux/Windows
        import signal

        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except OSError:
            pass


def tool_environment(environ: Mapping[str, str]) -> dict[str, str]:
    """Child environment for the simulator: license variables come from the caller."""
    env = dict(os.environ)
    for name in (LICENSE_VARIABLE, SECONDARY_LICENSE_VARIABLE):
        env.pop(name, None)
        if name in environ:
            env[name] = environ[name]
    return env


def run_command(
    argv: list[str],
    work: Path,
    timeout: int | None,
    env: Mapping[str, str],
) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    stdout_path = work / "stdout.txt"
    stderr_path = work / "stderr.txt"
    started = time.monotonic()
    timed_out = False
    returncode: int | None = None
    with (
        stdout_path.open("w", encoding="utf-8", errors="replace") as out,
        stderr_path.open("w", encoding="utf-8", errors="replace") as err,
    ):
        process = subprocess.Popen(argv, cwd=str(work), env=dict(env), stdout=out,
                                   stderr=err, start_new_session=os.name != "nt")
        try:
            returncode = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_tree(process.pid)
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                process.kill()
    duration = round(time.monotonic() - started, 3)
    stdout_text = stdout_path.read_text(encoding="utf-8", errors="replace")
    stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace")
    (work / "command.json").write_text(
        json.dumps(
            {
                "argv": argv,
                "timeout_s": timeout,
                "returncode": returncode,
                "timed_out": timed_out,
                "duration_s": duration,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "argv": argv,
        "returncode": returncode,
        "timed_out": timed_out,
        "duration_s": duration,
        "stdout_path": str(stdout_path),
        "stderr_path": str(stderr_path),
        "transcript": stdout_text + "\n" + stderr_text,
    }


def find_license_failure(transcript: str) -> str | None:
    for pattern in LICENSE_FAILURE_PATTERNS:
        match = re.search(pattern, transcript, re.IGNORECASE)
        if match:
            return match.group(0).strip()
    return None


def find_simulation_marker(transcript: str) -> str | None:
    for pattern in SIMULATION_MARKERS:
        match = re.search(pattern, transcript, re.IGNORECASE | re.MULTILINE)
        if match:
            return match.group(0).strip()
    return None


def parse_codes(path: Path, *, rows: int, columns: int) -> list[list[int]]:
    if not path.is_file():
        raise QuestaError(
            "SIM_OUTPUT_MISSING",
            STATUS_FAILED,
            f"the simulation produced no output file: {path}",
            missing_evidence={"simulation_output": str(path)},
        )
    parsed: list[list[int]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8",
                                                    errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        try:
            parsed.append([int(token) for token in line.split()])
        except ValueError as exc:
            raise QuestaError(
                "SIM_OUTPUT_INVALID",
                STATUS_FAILED,
                f"{path.name} line {line_number} is not a row of signed integer "
                f"codes: {exc}",
            ) from exc
    if len(parsed) != rows:
        raise QuestaError(
            "SIM_COVERAGE",
            STATUS_FAILED,
            f"{path.name} has {len(parsed)} rows, the batch expected {rows}",
        )
    if any(len(row) != columns for row in parsed):
        raise QuestaError(
            "SIM_OUTPUT_INVALID",
            STATUS_FAILED,
            f"{path.name} rows have widths {sorted({len(row) for row in parsed})}, "
            f"expected {columns}",
        )
    return parsed


def parse_cycles(path: Path, *, rows: int) -> list[int]:
    if not path.is_file():
        raise QuestaError(
            "SIM_OUTPUT_MISSING",
            STATUS_FAILED,
            f"the simulation recorded no cycle file: {path}",
            missing_evidence={"cycle_file": str(path)},
        )
    cycles: list[int] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8",
                                                    errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        tokens = line.split()
        if len(tokens) != 1:
            raise QuestaError(
                "SIM_OUTPUT_INVALID",
                STATUS_FAILED,
                f"{path.name} line {line_number}: expected one cycle count per line",
            )
        try:
            cycles.append(int(tokens[0]))
        except ValueError as exc:
            raise QuestaError(
                "SIM_OUTPUT_INVALID",
                STATUS_FAILED,
                f"{path.name} line {line_number}: cycle count is not an integer",
            ) from exc
    if len(cycles) != rows:
        raise QuestaError(
            "SIM_COVERAGE",
            STATUS_FAILED,
            f"{path.name} has {len(cycles)} cycle rows, the batch expected {rows}",
        )
    if any(cycle <= 0 for cycle in cycles):
        raise QuestaError(
            "SIM_OUTPUT_INVALID",
            STATUS_FAILED,
            "cycle counts must be positive core-clock cycles",
        )
    return cycles


def stage_rows(path: Path, rows: Sequence[Sequence[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(" ".join(f"{value:.17g}" for value in row) + "\n")


def sim_argv(
    tool_prefix: list[str],
    *,
    work: Path,
    tb: str,
    library: str,
    inputs: Path,
    outputs: Path,
    cycles: Path,
    count: int,
    do_command: str,
    extra_args: Sequence[str],
) -> list[str]:
    argv = [*tool_prefix, "-c", "-quiet"]
    if library:
        argv += ["-work", library]
    argv += [
        "-l",
        str(work / "transcript.log"),
        *extra_args,
        "-do",
        do_command,
        tb,
        f"+INPUTS={inputs}",
        f"+OUTPUTS={outputs}",
        f"+CYCLES={cycles}",
        f"+COUNT={count}",
    ]
    return argv


def compare_codes(expected: Sequence[Sequence[int]],
                  actual: Sequence[Sequence[int]]) -> dict:
    mismatches = 0
    first: dict | None = None
    for sample, (wanted_row, observed_row) in enumerate(
        zip(expected, actual, strict=True)
    ):
        for output, (wanted, observed) in enumerate(
            zip(wanted_row, observed_row, strict=True)
        ):
            if wanted != observed:
                mismatches += 1
                if first is None:
                    first = {
                        "sample": sample,
                        "output": output,
                        "expected_signed_code": wanted,
                        "actual_signed_code": observed,
                    }
    return {
        "status": "PASS" if mismatches == 0 else "FAIL",
        "bit_exact": mismatches == 0,
        "compared": sum(len(row) for row in expected),
        "mismatches": mismatches,
        "first": first,
        "boundary": "signed fixed-point output code",
    }


def compare_to_g1(
    codes: Sequence[Sequence[int]],
    reference: Sequence[Sequence[float]],
    *,
    total_bits: int,
    integer_bits: int,
    atol: float,
    rtol: float,
) -> dict:
    scale = float(1 << (total_bits - integer_bits))
    errors: list[float] = []
    tolerances: list[float] = []
    first_failing: list[dict] = []
    for sample, (code_row, reference_row) in enumerate(
        zip(codes, reference, strict=True)
    ):
        for output, (code, wanted) in enumerate(zip(code_row, reference_row, strict=True)):
            value = code / scale
            error = abs(value - wanted)
            tolerance = atol + rtol * abs(wanted)
            errors.append(error)
            tolerances.append(tolerance)
            if error > tolerance and len(first_failing) < 20:
                first_failing.append(
                    {
                        "sample": sample,
                        "output": output,
                        "g3_value": value,
                        "g1_reference": wanted,
                        "abs_error": error,
                        "tolerance": tolerance,
                    }
                )
    violations = sum(
        1 for error, tolerance in zip(errors, tolerances, strict=True)
        if error > tolerance
    )
    return {
        "status": "PASS" if violations == 0 else "FAIL",
        "rule": "abs(error) <= atol + rtol * abs(reference)",
        "atol": atol,
        "rtol": rtol,
        "values": len(errors),
        "violations": violations,
        "max_abs_error": max(errors),
        "first_failing": first_failing,
        "grid": {"total_bits": total_bits, "integer_bits": integer_bits},
        "decoding": "signed_code / 2**(total_bits - integer_bits)",
    }


def cycle_stats(cycles: Sequence[int]) -> dict:
    ordered = sorted(cycles)
    count = len(ordered)
    middle = count // 2
    median = (
        ordered[middle]
        if count % 2
        else (ordered[middle - 1] + ordered[middle]) / 2.0
    )
    return {
        "samples": count,
        "min": ordered[0],
        "max": ordered[-1],
        "median": median,
        "mean": sum(ordered) / count,
        "per_sample": list(cycles),
        "unit": "core clock cycles written by the testbench",
    }


def _read_g2(path: Path, expected_samples: int, expected_columns: int,
             contract_precision: str) -> dict:
    payload = read_json(path, "--g2-codes")
    if not isinstance(payload, dict):
        raise QuestaError(
            "G2_INVALID", STATUS_BLOCKED, "--g2-codes must be a JSON object"
        )
    fmt = payload.get("format")
    if not isinstance(fmt, dict):
        raise QuestaError(
            "G2_INVALID", STATUS_BLOCKED, "G2 evidence has no fixed-point format block"
        )
    total = fmt.get("total_bits")
    integer = fmt.get("integer_bits")
    if isinstance(total, bool) or not isinstance(total, int) or total <= 0 \
            or isinstance(integer, bool) or not isinstance(integer, int) or integer <= 0:
        raise QuestaError(
            "G2_INVALID", STATUS_BLOCKED, "G2 format has invalid total/integer bits"
        )
    if not 1 <= integer <= total <= 64:
        raise QuestaError(
            "G2_INVALID", STATUS_BLOCKED, "G2 format is not a valid ap_fixed grid"
        )
    if f"ap_fixed<{total},{integer}>" != contract_precision.strip():
        raise QuestaError(
            "G2_FORMAT_MISMATCH",
            STATUS_BLOCKED,
            f"G2 grid ap_fixed<{total},{integer}> differs from the contract "
            f"precision {contract_precision!r}; G3 and G1 would be on different rulers",
            field="G2.format",
        )
    codes = payload.get("codes")
    if not isinstance(codes, list) or not codes:
        raise QuestaError("G2_INVALID", STATUS_BLOCKED, "G2 evidence has no output codes")
    rows: list[list[int]] = []
    for index, row in enumerate(codes):
        if not isinstance(row, list) or not row:
            raise QuestaError(
                "G2_INVALID",
                STATUS_BLOCKED,
                f"G2 codes[{index}] is not a nonempty list",
            )
        parsed = []
        for value in row:
            if isinstance(value, bool) or not isinstance(value, int):
                raise QuestaError(
                    "G2_INVALID",
                    STATUS_BLOCKED,
                    f"G2 codes[{index}] contains a non-integer {value!r}",
                )
            parsed.append(value)
        rows.append(parsed)
    columns = len(rows[0])
    if any(len(row) != columns for row in rows):
        raise QuestaError("G2_INVALID", STATUS_BLOCKED, "G2 codes are ragged")
    if len(rows) != expected_samples:
        raise QuestaError(
            "G2_COVERAGE",
            STATUS_BLOCKED,
            f"G2 evidence has {len(rows)} samples, the contract requires "
            f"{expected_samples}",
        )
    if columns != expected_columns:
        raise QuestaError(
            "G2_COVERAGE",
            STATUS_BLOCKED,
            f"G2 evidence has {columns} outputs per sample, G1 has {expected_columns}",
        )
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "samples": len(rows),
        "columns": columns,
        "total_bits": total,
        "integer_bits": integer,
        "rounding": fmt.get("rounding"),
        "codes": rows,
    }


def run(args: argparse.Namespace, *, environ: Mapping[str, str] | None = None) -> dict:
    environ = dict(os.environ if environ is None else environ)
    work = args.work.resolve()
    evidence_path = args.evidence.resolve()
    codes_path = evidence_path.with_name("g3-codes.json")
    report: dict = {
        "schema_version": SCHEMA_VERSION,
        "stage": "questa_rtl_sim",
        "skill": SKILL_NAME,
        "skill_path": str(SKILL / "SKILL.md"),
        "status": STATUS_FAILED,
        "error_code": None,
        "reasons": [],
        "missing_evidence": {},
        "contract": None,
        "license": None,
        "tool": None,
        "rtl": None,
        "inputs": None,
        "batches": [],
        "coverage": None,
        "gates": {},
        "stability": None,
        "cycles": None,
        "artifacts": {},
        "numerical_verdict": "NOT_RUN",
        "hardware_verified": False,
        "on_board_numerical": "NOT_RUN",
        "notes": [
            "this evidence covers RTL simulation only; it is not board acceptance",
            "a version query or an empty session is never accepted as license evidence",
        ],
    }
    try:
        if args.jobs < 1:
            raise QuestaError(
                "JOBS_INVALID", STATUS_CONFIG_INVALID,
                "--jobs must be at least 1", field="--jobs",
            )
        if codes_path.exists() or codes_path == evidence_path:
            raise QuestaError(
                "G3_CODES_PATH_INVALID", STATUS_CONFIG_INVALID,
                f"G3 codes need a fresh path distinct from the evidence: {codes_path}",
            )
        deployment_path = args.deployment.resolve()
        if not deployment_path.is_file():
            raise QuestaError(
                "DEPLOYMENT_MISSING",
                STATUS_CONFIG_INVALID,
                f"deployment not found: {deployment_path}",
                field="--deployment",
                missing_evidence={"deployment": str(deployment_path)},
            )
        try:
            import yaml

            contract = yaml.safe_load(deployment_path.read_text(encoding="utf-8-sig"))
        except ImportError as exc:  # pragma: no cover - declared dependency
            raise QuestaError(
                "DEPENDENCY_MISSING", STATUS_BLOCKED, f"PyYAML is required: {exc}"
            ) from exc
        except (OSError, ValueError) as exc:
            raise QuestaError(
                "DEPLOYMENT_INVALID",
                STATUS_CONFIG_INVALID,
                f"cannot read deployment: {exc}",
            ) from exc
        if not isinstance(contract, dict):
            raise QuestaError(
                "DEPLOYMENT_INVALID", STATUS_CONFIG_INVALID, "deployment is not a mapping"
            )
        precision = contract.get("precision")
        total_bits, integer_bits = parse_precision(precision, "precision")
        verification = contract.get("verification") or {}
        declared_samples = verification.get("samples")
        expected_samples = (
            args.expected_samples
            if args.expected_samples is not None
            else (declared_samples if isinstance(declared_samples, int) else DEFAULT_SAMPLES)
        )
        if isinstance(expected_samples, bool) or expected_samples <= 0:
            raise QuestaError(
                "SAMPLE_COUNT_INVALID",
                STATUS_CONFIG_INVALID,
                f"expected samples must be a positive integer; got {expected_samples!r}",
            )
        atol = float(verification.get("atol", TOL_ATOL))
        rtol = float(verification.get("rtol", TOL_RTOL))
        report["contract"] = {
            "path": str(deployment_path),
            "sha256": sha256_file(deployment_path),
            "precision": str(precision),
            "samples": expected_samples,
        }

        # 1) License configuration: presence and shape, never the value.
        report["license"] = {"environment": None}
        try:
            report["license"]["environment"] = check_license_environment(environ)
        except QuestaError:
            # Keep the honest presence record even when validation refuses it.
            report["license"]["environment"] = license_presence(environ)
            raise

        # 2) Frozen evidence: G1 inputs/reference and the G2 code table.
        inputs_path = args.inputs.resolve()
        g1_path = args.g1_reference.resolve()
        g2_path = args.g2_codes.resolve()
        inputs_rows = _rows(read_json(inputs_path, "--inputs"), "--inputs")
        try:
            reference_shape = output_sample_shape(contract)
            reference_payload = read_json(g1_path, "--g1-reference")
            g1_rows = (_rows(reference_payload, "--g1-reference") if reference_shape is None
                       else reference_rows(reference_payload, reference_shape))
        except ValueError as exc:
            raise QuestaError("INPUT_INVALID", STATUS_CONFIG_INVALID, str(exc), field="--g1-reference") from exc
        if len(g1_rows) != expected_samples:
            raise QuestaError(
                "G1_COVERAGE",
                STATUS_BLOCKED,
                f"G1 has {len(g1_rows)} samples, the contract requires {expected_samples}",
                missing_evidence={"g1_samples": f"{len(g1_rows)} != {expected_samples}"},
            )
        if len(inputs_rows) != expected_samples:
            raise QuestaError(
                "INPUT_COVERAGE",
                STATUS_BLOCKED,
                f"inputs have {len(inputs_rows)} samples, the contract requires "
                f"{expected_samples}",
            )
        g2 = _read_g2(g2_path, expected_samples, len(g1_rows[0]), str(precision))
        report["inputs"] = {
            "g1_inputs": {
                "path": str(inputs_path),
                "sha256": sha256_file(inputs_path),
                "samples": len(inputs_rows),
                "columns": len(inputs_rows[0]),
            },
            "g1_reference": {
                "path": str(g1_path),
                "sha256": sha256_file(g1_path),
                "samples": len(g1_rows),
                "columns": len(g1_rows[0]),
            },
            "g2_codes": {
                "path": g2["path"],
                "sha256": g2["sha256"],
                "samples": g2["samples"],
                "columns": g2["columns"],
                "format": {
                    "total_bits": g2["total_bits"],
                    "integer_bits": g2["integer_bits"],
                    "rounding": g2["rounding"],
                },
            },
        }

        # 3) Simulator discovery and RTL binding.
        vsim = locate_vsim(args.vsim)
        vsim_prefix, vsim_kind = launcher_for(vsim)
        rtl_dir = args.rtl_dir.resolve()
        if not rtl_dir.is_dir():
            raise QuestaError(
                "RTL_MISSING",
                STATUS_BLOCKED,
                f"RTL directory not found: {rtl_dir}",
                field="--rtl-dir",
                missing_evidence={"rtl_dir": str(rtl_dir)},
            )
        rtl_files = {
            path.relative_to(rtl_dir).as_posix(): sha256_file(path)
            for path in sorted(rtl_dir.rglob("*"))
            if path.is_file()
        }
        if not rtl_files:
            raise QuestaError(
                "RTL_MISSING",
                STATUS_BLOCKED,
                f"RTL directory contains no files: {rtl_dir}",
                field="--rtl-dir",
            )
        report["rtl"] = {"dir": str(rtl_dir), "files": rtl_files}
        report["tool"] = {
            "vsim": {
                "path": str(vsim),
                "sha256": sha256_file(vsim),
                "kind": vsim_kind,
                "version": None,
                "version_query_used_for_license": False,
            },
            "do_command": args.do_command,
            "library": args.library,
            "tb": args.tb,
        }
        child_env = tool_environment(environ)

        if work.exists() and any(work.iterdir()):
            raise QuestaError(
                "WORK_NOT_EMPTY",
                STATUS_CONFIG_INVALID,
                f"work directory is not empty; use a fresh attempt directory: {work}",
                field="--work",
            )
        work.mkdir(parents=True, exist_ok=True)

        compile_record: dict[str, Any] = {"status": "NOT_RUN", "argv": None}
        if args.sources:
            vlog = locate_vlog(args.vlog)
            vlog_prefix, vlog_kind = launcher_for(vlog)
            source_paths = [
                (rtl_dir / source).resolve() if not Path(source).is_absolute()
                else Path(source).resolve()
                for source in args.sources
            ]
            for source in source_paths:
                if not source.is_file():
                    raise QuestaError(
                        "RTL_SOURCE_MISSING",
                        STATUS_BLOCKED,
                        f"RTL source not found: {source}",
                        field="--sources",
                    )
            compile_extra = list(getattr(args, "compile_extra_arg", None) or [])
            compile_argv = [
                *vlog_prefix,
                *compile_extra,
                "-work",
                args.library,
                *[str(source) for source in source_paths],
            ]
            execution = run_command(
                compile_argv, work / "compile", args.timeout, child_env
            )
            compile_record = {
                "status": "PASSED" if execution["returncode"] == 0 else "FAILED",
                "argv": execution["argv"],
                "returncode": execution["returncode"],
                "timed_out": execution["timed_out"],
                "duration_s": execution["duration_s"],
                "transcript": execution["stdout_path"],
                "vlog_kind": vlog_kind,
                "sources": [str(source) for source in source_paths],
            }
            report["tool"]["vlog"] = {"path": str(vlog), "kind": vlog_kind}
            report["tool"]["compile"] = compile_record
            if execution["returncode"] != 0:
                failure = find_license_failure(execution["transcript"])
                if failure:
                    raise QuestaError(
                        "LICENSE_CHECKOUT_FAILED",
                        STATUS_BLOCKED,
                        f"vlog reported a license failure: {failure!r}",
                        missing_evidence={"license_transcript": failure},
                    )
                raise QuestaError(
                    "COMPILE_FAILED",
                    STATUS_BLOCKED,
                    f"vlog exited {execution['returncode']}; see "
                    f"{execution['stdout_path']}",
                )
        else:
            compile_record["reason"] = (
                "no --sources given; the caller-supplied library is assumed prepared"
            )
            report["tool"]["compile"] = compile_record

        extra_args = list(args.extra_arg or [])
        stage_data_dir = (
            Path(args.stage_data_dir).resolve()
            if getattr(args, "stage_data_dir", None)
            else None
        )
        if stage_data_dir is not None and not stage_data_dir.is_dir():
            raise QuestaError(
                "SIM_DATA_DIR_MISSING",
                STATUS_BLOCKED,
                f"--stage-data-dir not found: {stage_data_dir}",
                field="--stage-data-dir",
            )

        def simulate_batch(
            label: str,
            batch_rows: Sequence[Sequence[float]],
            batch_expected: Sequence[Sequence[int]],
            index: int,
        ) -> dict:
            batch_work = work / label
            batch_work.mkdir(parents=True, exist_ok=True)
            if stage_data_dir is not None:
                for data_file in sorted(stage_data_dir.rglob("*")):
                    if data_file.is_file() and data_file.suffix.lower() in {".hex", ".mif", ".ver"}:
                        dest = batch_work / data_file.name
                        if not dest.exists():
                            try:
                                os.symlink(data_file, dest)
                            except OSError:
                                shutil.copy2(data_file, dest)
            inputs_file = batch_work / "inputs.txt"
            outputs_file = batch_work / "outputs.codes"
            cycles_file = batch_work / "cycles.txt"
            stage_rows(inputs_file, batch_rows)
            argv = sim_argv(
                vsim_prefix,
                work=batch_work,
                tb=args.tb,
                library=args.library,
                inputs=inputs_file,
                outputs=outputs_file,
                cycles=cycles_file,
                count=len(batch_rows),
                do_command=args.do_command,
                extra_args=extra_args,
            )
            execution = run_command(argv, batch_work, args.timeout, child_env)
            licensed = find_license_failure(execution["transcript"])
            if licensed:
                raise QuestaError(
                    "LICENSE_CHECKOUT_FAILED",
                    STATUS_BLOCKED,
                    f"vsim reported a license failure: {licensed!r}",
                    missing_evidence={
                        "license_transcript": licensed,
                        "transcript": execution["stdout_path"],
                    },
                )
            if execution["timed_out"]:
                raise QuestaError(
                    "SIM_TIMEOUT",
                    STATUS_FAILED,
                    f"{label} exceeded the {args.timeout}s timeout",
                )
            if execution["returncode"] != 0:
                raise QuestaError(
                    "SIM_FAILED",
                    STATUS_FAILED,
                    f"{label}: vsim exited {execution['returncode']}; see "
                    f"{execution['stdout_path']}",
                )
            codes = parse_codes(
                outputs_file,
                rows=len(batch_rows),
                columns=len(batch_expected[0]),
            )
            cycles = parse_cycles(cycles_file, rows=len(batch_rows))
            return {
                "label": label,
                "index": index,
                "samples": len(batch_rows),
                "returncode": execution["returncode"],
                "duration_s": execution["duration_s"],
                "transcript": execution["stdout_path"],
                "transcript_sha256": sha256_file(Path(execution["stdout_path"])),
                "codes": codes,
                "cycles": cycles,
            }

        # 4) License liveness: one real RTL simulation, one sample, real result row.
        preflight = simulate_batch(
            "preflight", inputs_rows[:1], g2["codes"][:1], index=0
        )
        marker = find_simulation_marker(
            Path(preflight["transcript"]).read_text(encoding="utf-8", errors="replace")
        )
        if marker is None:
            raise QuestaError(
                "LICENSE_LIVENESS_UNPROVEN",
                STATUS_BLOCKED,
                "the preflight run wrote a result row but the transcript has no "
                "simulation marker; a version query or empty session is not accepted",
                missing_evidence={"simulation_marker": "none found"},
            )
        report["license"]["gate"] = {
            "method": "real_rtl_simulation",
            "accepted": True,
            "version_query_used": False,
            "transcript_marker": marker,
            "preflight_samples": 1,
            "preflight_result_rows": 1,
            "transcript": preflight["transcript"],
            "transcript_sha256": preflight["transcript_sha256"],
        }

        # 5) All frozen samples in batches (default one 256-sample batch).
        batch_size = max(1, int(args.batch_size))
        starts = range(0, expected_samples, batch_size)

        def simulate_batches(prefix: str):
            def simulate(start: int) -> dict:
                index = start // batch_size + 1
                stop = min(expected_samples, start + batch_size)
                return simulate_batch(
                    f"{prefix}batch-{index:02d}",
                    inputs_rows[start:stop],
                    g2["codes"][start:stop],
                    index=index,
                )

            if args.jobs == 1:
                yield from map(simulate, starts)
            else:
                with ThreadPoolExecutor(max_workers=min(args.jobs, len(starts))) as executor:
                    # map yields in submission order even if later batches finish first.
                    yield from executor.map(simulate, starts)

        batches = []
        codes_all: list[list[int]] = []
        cycles_all: list[int] = []
        for batch in simulate_batches(""):
            batches.append(
                {
                    key: batch[key]
                    for key in (
                        "label",
                        "index",
                        "samples",
                        "returncode",
                        "duration_s",
                        "transcript",
                        "transcript_sha256",
                    )
                }
            )
            codes_all.extend(batch["codes"])
            cycles_all.extend(batch["cycles"])
        report["batches"] = batches
        report["coverage"] = {
            "expected_samples": expected_samples,
            "simulated_samples": len(codes_all),
            "columns": len(codes_all[0]) if codes_all else 0,
            "batches": len(batches),
        }
        if len(codes_all) != expected_samples:
            raise QuestaError(
                "SIM_COVERAGE",
                STATUS_FAILED,
                f"simulated {len(codes_all)} of {expected_samples} samples",
            )

        # 6) G3 vs G2 (bit exact) and G3 vs G1 (original-model tolerance).
        g2_gate = compare_codes(g2["codes"], codes_all)
        g1_gate = compare_to_g1(
            codes_all,
            g1_rows,
            total_bits=total_bits,
            integer_bits=integer_bits,
            atol=atol,
            rtol=rtol,
        )
        report["gates"] = {"G3_vs_G2": g2_gate, "G3_vs_G1": g1_gate}
        report["cycles"] = cycle_stats(cycles_all)

        # 7) Output stability: repeat the whole batch and require identical rows.
        repeats = max(1, int(args.stability_repeats))
        if repeats > 1:
            stable = True
            first_difference: dict | None = None
            for repeat in range(1, repeats):
                repeat_codes: list[list[int]] = []
                repeat_cycles: list[int] = []
                for batch in simulate_batches(f"stability-{repeat + 1}-"):
                    repeat_codes.extend(batch["codes"])
                    repeat_cycles.extend(batch["cycles"])
                codes_same = repeat_codes == codes_all
                cycles_same = repeat_cycles == cycles_all
                if not (codes_same and cycles_same):
                    stable = False
                    if first_difference is None:
                        for sample, (a, b) in enumerate(
                            zip(codes_all, repeat_codes, strict=True)
                        ):
                            if a != b:
                                first_difference = {
                                    "sample": sample,
                                    "first_run": a,
                                    "repeat_run": b,
                                }
                                break
                        if first_difference is None and cycles_all != repeat_cycles:
                            for sample, (a, b) in enumerate(
                                zip(cycles_all, repeat_cycles, strict=True)
                            ):
                                if a != b:
                                    first_difference = {
                                        "sample": sample,
                                        "first_cycles": a,
                                        "repeat_cycles": b,
                                    }
                                    break
            report["stability"] = {
                "runs": repeats,
                "outputs_bit_identical": stable,
                "cycles_identical": stable,
                "first_difference": first_difference,
                "status": "PASS" if stable else "FAIL",
            }
        else:
            report["stability"] = {
                "runs": 1,
                "outputs_bit_identical": None,
                "cycles_identical": None,
                "first_difference": None,
                "status": "NOT_RUN",
                "reason": "--stability-repeats=1; output stability was not measured",
            }

        artifacts = {
            "preflight_transcript": preflight["transcript"],
            "batches": [
                {"label": row["label"], "transcript": row["transcript"]}
                for row in batches
            ],
        }
        verdicts = {
            "g2": g2_gate["status"],
            "g1": g1_gate["status"],
            "stability": report["stability"]["status"],
        }
        passed = (
            g2_gate["status"] == "PASS"
            and g1_gate["status"] == "PASS"
            and report["stability"]["status"] in {"PASS", "NOT_RUN"}
        )
        if passed:
            codes_path.parent.mkdir(parents=True, exist_ok=True)
            with codes_path.open("x", encoding="utf-8") as stream:
                json.dump({"codes": codes_all}, stream, indent=2)
                stream.write("\n")
            artifacts["g3_codes"] = str(codes_path)
        report["status"] = STATUS_PASSED if passed else STATUS_FAILED
        report["error_code"] = None if passed else "NUMERICAL_GATE_FAILED"
        report["numerical_verdict"] = "G3_PASSED" if passed else "G3_FAILED"
        report["reasons"].append(
            "G3 bit-exact against G2 and within tolerance against G1 for "
            f"{len(codes_all)} samples"
            if passed
            else f"numerical gates failed: {verdicts}"
        )
        report["artifacts"] = artifacts
        return report
    except QuestaError as error:
        report["status"] = error.status
        report["error_code"] = error.code
        report["reasons"].append(error.message)
        report["missing_evidence"].update(error.missing_evidence)
        if error.field:
            report["failed_field"] = error.field
        report["numerical_verdict"] = "BLOCKED" if error.status == STATUS_BLOCKED else "FAILED"
        return report
    except Exception as error:  # noqa: BLE001 - never fake a numerical verdict
        report["status"] = STATUS_FAILED
        report["error_code"] = "UNEXPECTED_ERROR"
        report["reasons"].append(f"unexpected {type(error).__name__}: {error}")
        report["traceback_tail"] = traceback.format_exc().splitlines()[-5:]
        report["numerical_verdict"] = "FAILED"
        return report
    finally:
        try:
            write_json(evidence_path, report)
        except OSError:
            pass


def main(argv: list[str] | None = None, *,
         environ: Mapping[str, str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_questa.py",
        description="Run Questa Starter RTL simulation for all frozen samples and "
                    "produce G3 evidence (fail-closed on license/tool absence).",
    )
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--rtl-dir", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True,
                        help="frozen input samples JSON (G1 inputs)")
    parser.add_argument("--g1-reference", type=Path, required=True,
                        help="original-model Python output JSON")
    parser.add_argument("--g2-codes", type=Path, required=True,
                        help="G2 signed output codes JSON from fixed_reference.py")
    parser.add_argument("--tb", required=True, help="testbench top name")
    parser.add_argument("--work", type=Path, required=True,
                        help="fresh work directory for transcript/artifacts")
    parser.add_argument("--evidence", type=Path, required=True,
                        help="G3 evidence JSON path")
    parser.add_argument("--vsim", default=None, help="vsim executable (default: PATH)")
    parser.add_argument("--vlog", default=None, help="vlog executable (optional)")
    parser.add_argument("--sources", nargs="*", default=None,
                        help="RTL sources to compile with vlog before simulating")
    parser.add_argument("--library", default="work", help="Questa library name")
    parser.add_argument("--do-command", default=DEFAULT_DO_COMMAND)
    parser.add_argument("--extra-arg", action="append", default=None)
    parser.add_argument(
        "--compile-extra-arg",
        action="append",
        default=None,
        help="extra arguments passed to vlog when --sources is used",
    )
    parser.add_argument(
        "--stage-data-dir",
        type=Path,
        default=None,
        help="optional directory containing .hex/.mif/.ver ROM init files staged into each batch work dir",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--jobs", type=int, default=1,
                        help="maximum concurrent simulations within each batch pass")
    parser.add_argument("--stability-repeats", type=int, default=2,
                        help="total full-batch runs; 2 means one stability repeat")
    parser.add_argument("--timeout", type=int, default=3600,
                        help="per-command timeout in seconds")
    parser.add_argument("--expected-samples", type=int, default=None)
    args = parser.parse_args(argv)
    if args.evidence.exists():
        print(
            json.dumps(
                {
                    "status": "CONFIG_INVALID",
                    "error_code": "EVIDENCE_EXISTS",
                    "reasons": [
                        f"evidence already exists, use a new attempt: {args.evidence}"
                    ],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return EXIT_CONFIG_INVALID
    report = run(args, environ=environ)
    gates = report.get("gates") or {}
    summary = {
        "status": report["status"],
        "error_code": report["error_code"],
        "reasons": report["reasons"],
        "missing_evidence": report["missing_evidence"] or None,
        "license_gate": (report.get("license") or {}).get("gate"),
        "coverage": report.get("coverage"),
        "G3_vs_G2": {
            key: gates.get("G3_vs_G2", {}).get(key)
            for key in ("status", "bit_exact", "compared", "mismatches", "first")
        }
        if gates.get("G3_vs_G2")
        else None,
        "G3_vs_G1": {
            key: gates.get("G3_vs_G1", {}).get(key)
            for key in ("status", "values", "violations", "max_abs_error",
                        "first_failing")
        }
        if gates.get("G3_vs_G1")
        else None,
        "stability": {
            key: (report.get("stability") or {}).get(key)
            for key in ("runs", "status", "outputs_bit_identical")
        }
        if report.get("stability")
        else None,
        "cycles": {
            key: (report.get("cycles") or {}).get(key)
            for key in ("samples", "min", "max", "median", "mean")
        }
        if report.get("cycles")
        else None,
        "numerical_verdict": report["numerical_verdict"],
        "hardware_verified": report["hardware_verified"],
        "evidence": str(args.evidence.resolve()),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return {
        STATUS_PASSED: EXIT_PASSED,
        STATUS_CONFIG_INVALID: EXIT_CONFIG_INVALID,
        STATUS_BLOCKED: EXIT_BLOCKED,
        STATUS_FAILED: EXIT_FAILED,
    }.get(report["status"], EXIT_FAILED)


if __name__ == "__main__":
    raise SystemExit(main())
