#!/usr/bin/env python
"""DE25-Nano UART 2-sample smoke probe and 256-sample G4 independent board audit.

Reuses the shared `board-host-io` geometry (`host_geometry.py`) and frame codec
(`protocol.py`). Fail-closed rules:
1. Must pass 2-sample smoke probe first (header 0x5AA5, seq match, CRC-16 valid,
   bit-exact match to this run's Questa G3 codes if supplied). Smoke failure
   immediately aborts — never runs the full 256-sample sweep.
2. Full sweep requires zero timeouts, zero bad frames, zero retries, 100% sample
   coverage (256/256), `abs(board - ref) <= atol + rtol * abs(ref)`, and bit-exact
   equality against this run's Questa RTL G3 output codes.
3. Archives raw `events.jsonl` (request/response hex, cycles, RTT) and `g4-audit.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

SKILLS = Path(__file__).resolve().parents[2]
BOARD_HOST_SCRIPTS = SKILLS / "board-host-io" / "scripts"
if str(BOARD_HOST_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(BOARD_HOST_SCRIPTS))

import host_geometry  # noqa: E402
import protocol  # noqa: E402

sys.path.insert(0, str(SKILLS / "altera-hls-convert" / "scripts"))
try:
    from altera_samples import output_sample_shape, reference_rows
finally:
    sys.path.pop(0)

SCHEMA_VERSION = 1
def default_smoke_indices(count: int) -> tuple[int, ...]:
    if count < 1:
        raise ValueError("smoke requires at least one sample")
    return (39, 45) if count > 45 else (0, count - 1) if count > 1 else (0,)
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


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _load_rows(path: Path) -> list[list[float]]:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(raw, dict):
        raw = next((raw[k] for k in ("inputs", "outputs", "samples", "data") if k in raw), None)
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path}: expected non-empty list")
    rows: list[list[float]] = []
    for row in raw:
        if isinstance(row, list):
            rows.append([float(v) for v in row])
        else:
            rows.append([float(row)])
    return rows


def _load_g3_codes(path: Path) -> list[list[int]]:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(raw, dict) and "codes" in raw:
        codes = raw["codes"]
    elif isinstance(raw, list):
        codes = raw
    else:
        raise ValueError(f"{path}: expected list or {{'codes': [...]}}")
    return [[int(v) for v in (r if isinstance(r, list) else [r])] for r in codes]


def decode_signed_codes(response_payload: bytes, geom: host_geometry.Geometry) -> list[int]:
    """Unpack `out_elements` signed two's-complement codes from response payload bytes."""
    word = int.from_bytes(response_payload, "little", signed=False)
    w = geom.out_element_bits
    mask = (1 << w) - 1
    sign = 1 << (w - 1)
    codes: list[int] = []
    for i in range(geom.out_elements):
        raw = (word >> (i * w)) & mask
        codes.append(raw - (1 << w) if (raw & sign) else raw)
    return codes


def _serial_exchange(port_obj: Any, req_frame: bytes, response_len: int, timeout_s: float) -> bytes:
    port_obj.reset_input_buffer()
    port_obj.write(req_frame)
    port_obj.flush()
    return protocol.read_exact(port_obj, response_len, time.monotonic() + timeout_s)


def run_uart_audit(
    *,
    wrapper_path: Path,
    inputs_path: Path,
    g1_reference_path: Path,
    output_dir: Path,
    deployment_path: Path | None = None,
    port: str | None = None,
    baudrate: int | None = None,
    timeout_s: float = 2.0,
    smoke_indices: tuple[int, ...] | None = None,
    g3_codes_path: Path | None = None,
    program_summary_path: Path | None = None,
    atol: float = 0.001,
    rtol: float = 0.001,
    exchange_fn: Callable[[bytes, int], bytes] | None = None,
) -> dict[str, Any]:
    """Run a smoke probe, full UART capture, and independent G4 audit."""
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f"OUTPUT_NOT_EMPTY: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    wrapper = json.loads(wrapper_path.resolve().read_text(encoding="utf-8"))
    dep_path = deployment_path.resolve() if deployment_path else (
        Path(str(wrapper["contract"])).resolve() if wrapper.get("contract") else None
    )
    if dep_path is None or not dep_path.is_file():
        raise ValueError(f"DEPLOYMENT_REQUIRED: provide --deployment or valid wrapper.contract (got {dep_path})")
    contract = yaml.safe_load(dep_path.read_text(encoding="utf-8-sig"))
    geom = host_geometry.geometry_for_wrapper(dep_path, contract, wrapper)
    inputs = _load_rows(inputs_path.resolve())
    reference_shape = output_sample_shape(contract)
    g1_ref = (
        _load_rows(g1_reference_path.resolve()) if reference_shape is None else
        reference_rows(json.loads(g1_reference_path.read_text(encoding="utf-8-sig")), reference_shape)
    )
    if any(len(row) != geom.out_elements for row in g1_ref):
        raise ValueError("G1 reference width differs from transport geometry")
    if len(inputs) != len(g1_ref):
        raise ValueError(f"sample count mismatch: inputs={len(inputs)} vs g1={len(g1_ref)}")
    g3_codes = _load_g3_codes(g3_codes_path.resolve()) if g3_codes_path else None
    if g3_codes is not None and len(g3_codes) != len(inputs):
        raise ValueError(f"g3 codes count mismatch: {len(g3_codes)} != {len(inputs)}")

    if smoke_indices is None:
        smoke_indices = default_smoke_indices(len(inputs))
    if not smoke_indices or any(not 0 <= index < len(inputs) for index in smoke_indices):
        raise ValueError("smoke indices must be within the input sample range")
    effective_baud = baudrate or geom.baudrate
    live_exchange = exchange_fn is None and port is not None
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "stage": "altera_uart_g4_audit",
        "status": "FAILED",
        "error_code": None,
        "reasons": [],
        "port": port or "injected_exchange",
        "baudrate": effective_baud,
        "host_geometry": geom.to_dict(),
        "provenance": {
            "wrapper": {"path": str(wrapper_path.resolve()), "sha256": sha256_file(wrapper_path.resolve())},
            "inputs": {"path": str(inputs_path.resolve()), "sha256": sha256_file(inputs_path.resolve())},
            "g1_reference": {"path": str(g1_reference_path.resolve()), "sha256": sha256_file(g1_reference_path.resolve())},
            "g3_codes": (
                {"path": str(g3_codes_path.resolve()), "sha256": sha256_file(g3_codes_path.resolve())}
                if g3_codes_path
                else None
            ),
            "program_summary": (
                {"path": str(program_summary_path.resolve()), "sha256": sha256_file(program_summary_path.resolve())}
                if program_summary_path and program_summary_path.is_file()
                else None
            ),
        },
        "smoke": None,
        "full_sweep": None,
        "gates": {},
        "numerical_verdict": "NOT_RUN",
        "hardware_verified": False,
    }

    serial_handle = None
    try:
        if exchange_fn is None:
            if not port or "tbd" in port.lower():
                report["status"] = "BLOCKED"
                report["error_code"] = "PORT_UNRESOLVED"
                report["reasons"].append(f"valid COM port required; got {port!r}")
                return report
            import serial  # type: ignore[import-untyped]

            serial_handle = serial.Serial(port=port, baudrate=effective_baud, timeout=0.05)

            def _do_exchange(req: bytes, resp_len: int) -> bytes:
                return _serial_exchange(serial_handle, req, resp_len, timeout_s)

            exchange_fn = _do_exchange

        def _probe_sample(sample_idx: int, seq: int) -> dict[str, Any]:
            req = protocol.encode_request(inputs[sample_idx], seq, geom)
            t0 = time.monotonic()
            resp = exchange_fn(req, geom.response_frame_bytes)
            rtt_ms = round((time.monotonic() - t0) * 1000.0, 3)
            cycles, values = protocol.decode_response(resp, seq, geom)
            raw_payload = resp[10 : 10 + geom.response_bytes]
            codes = decode_signed_codes(raw_payload, geom)
            return {
                "sample": sample_idx,
                "sequence": seq,
                "request_hex": req.hex(),
                "response_hex": resp.hex(),
                "cycles": int(cycles),
                "values": [float(v) for v in values],
                "codes": codes,
                "rtt_ms": rtt_ms,
            }

        # 1) Mandatory smoke probe (hard stop before full sweep)
        smoke_events: list[dict[str, Any]] = []
        for pos, sidx in enumerate(smoke_indices):
            try:
                ev = _probe_sample(sidx, 0xF000 + pos)
            except Exception as exc:  # noqa: BLE001
                report["status"] = "FAILED"
                report["error_code"] = "SMOKE_FAILED"
                report["smoke"] = {"status": "FAIL", "events": smoke_events, "error": str(exc)}
                report["reasons"].append(f"smoke sample {sidx} failed: {exc}")
                return report
            # Check smoke against G1 tolerance (and G3 codes if provided)
            ref_row = g1_ref[sidx]
            for val, ref in zip(ev["values"], ref_row, strict=True):
                if abs(val - ref) > atol + rtol * abs(ref):
                    report["status"] = "FAILED"
                    report["error_code"] = "SMOKE_NUMERICAL_FAILED"
                    report["smoke"] = {"status": "FAIL", "events": [*smoke_events, ev]}
                    report["reasons"].append(
                        f"smoke sample {sidx} exceeded tolerance: board={val} ref={ref}"
                    )
                    return report
            if g3_codes is not None and ev["codes"] != g3_codes[sidx]:
                report["status"] = "FAILED"
                report["error_code"] = "SMOKE_G3_MISMATCH"
                report["smoke"] = {"status": "FAIL", "events": [*smoke_events, ev]}
                report["reasons"].append(
                    f"smoke sample {sidx} code {ev['codes']} != G3 {g3_codes[sidx]}"
                )
                return report
            smoke_events.append(ev)

        report["smoke"] = {"status": "PASS", "indices": list(smoke_indices), "events": smoke_events}

        # 2) Full sample sweep (zero timeouts, zero bad frames, zero retries)
        events_path = output_dir / "events.jsonl"
        board_codes: list[list[int]] = []
        board_values: list[list[float]] = []
        cycles_list: list[int] = []
        rtts_ms: list[float] = []
        g1_violations = 0
        max_abs_err = 0.0
        first_g1_fail: list[dict[str, Any]] = []
        g3_mismatches = 0
        first_g3_mismatch: dict[str, Any] | None = None

        with events_path.open("w", encoding="utf-8") as ef:
            for sidx in range(len(inputs)):
                try:
                    ev = _probe_sample(sidx, sidx)
                except Exception as exc:  # noqa: BLE001
                    report["status"] = "FAILED"
                    report["error_code"] = "UART_FRAME_ERROR"
                    report["reasons"].append(f"sample {sidx} failed (zero retries allowed): {exc}")
                    return report
                ef.write(json.dumps(ev, ensure_ascii=False) + "\n")
                board_codes.append(ev["codes"])
                board_values.append(ev["values"])
                cycles_list.append(ev["cycles"])
                rtts_ms.append(ev["rtt_ms"])

                for oidx, (val, ref) in enumerate(zip(ev["values"], g1_ref[sidx], strict=True)):
                    err = abs(val - ref)
                    tol = atol + rtol * abs(ref)
                    if err > max_abs_err:
                        max_abs_err = err
                    if err > tol:
                        g1_violations += 1
                        if len(first_g1_fail) < 20:
                            first_g1_fail.append(
                                {"sample": sidx, "output": oidx, "board": val, "ref": ref, "err": err, "tol": tol}
                            )

                if g3_codes is not None and ev["codes"] != g3_codes[sidx]:
                    g3_mismatches += 1
                    if first_g3_mismatch is None:
                        first_g3_mismatch = {
                            "sample": sidx,
                            "board_codes": ev["codes"],
                            "g3_codes": g3_codes[sidx],
                        }

        report["full_sweep"] = {
            "requested_samples": len(inputs),
            "received_samples": len(board_codes),
            "timeouts": 0,
            "bad_frames": 0,
            "retries": 0,
            "events_jsonl": str(events_path),
            "events_jsonl_sha256": sha256_file(events_path),
            "cycles": {
                "min": min(cycles_list),
                "max": max(cycles_list),
                "median": statistics.median(cycles_list),
                "mean": sum(cycles_list) / len(cycles_list),
            },
            "rtt_ms_median": statistics.median(rtts_ms),
        }
        g4_vs_g1 = {
            "status": "PASS" if g1_violations == 0 else "FAIL",
            "rule": "abs(board - ref) <= atol + rtol * abs(ref)",
            "atol": atol,
            "rtol": rtol,
            "values": sum(len(r) for r in board_values),
            "violations": g1_violations,
            "max_abs_error": max_abs_err,
            "first_failing": first_g1_fail,
        }
        g4_vs_g3 = (
            {
                "status": "PASS" if g3_mismatches == 0 else "FAIL",
                "bit_exact": g3_mismatches == 0,
                "compared": len(board_codes),
                "mismatches": g3_mismatches,
                "first": first_g3_mismatch,
            }
            if g3_codes is not None
            else {"status": "NOT_RUN", "bit_exact": None}
        )
        report["gates"] = {"G4_vs_G1": g4_vs_g1, "G4_vs_G3": g4_vs_g3}

        passed = g4_vs_g1["status"] == "PASS" and g4_vs_g3["status"] in {"PASS", "NOT_RUN"}
        report["status"] = "PASSED" if passed else "FAILED"
        report["error_code"] = None if passed else "G4_NUMERICAL_FAILED"
        report["numerical_verdict"] = "G4_PASSED" if passed else "G4_FAILED"
        report["hardware_verified"] = bool(passed and live_exchange)
        report["reasons"].append(
            f"G4 audit passed {len(board_codes)}/{len(inputs)} samples (max_abs_error={max_abs_err:.6e})"
            if passed
            else f"G4 audit failed: g1_violations={g1_violations}, g3_mismatches={g3_mismatches}"
        )
        return report
    finally:
        if serial_handle is not None:
            try:
                serial_handle.close()
            except Exception:  # noqa: BLE001
                pass
        write_json(output_dir / "g4-audit.json", report)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_altera_uart.py",
        description="Run DE25-Nano smoke probe and full G4 UART audit.",
    )
    parser.add_argument("--wrapper", type=Path, required=True)
    parser.add_argument("--deployment", type=Path, default=None)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--g1-reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", default=None)
    parser.add_argument("--baudrate", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=2.0)
    parser.add_argument("--g3-codes", type=Path, default=None)
    parser.add_argument("--program-summary", type=Path, default=None)
    parser.add_argument("--atol", type=float, default=0.001)
    parser.add_argument("--rtol", type=float, default=0.001)
    args = parser.parse_args(argv)
    try:
        report = run_uart_audit(
            wrapper_path=args.wrapper,
            deployment_path=args.deployment,
            inputs_path=args.inputs,
            g1_reference_path=args.g1_reference,
            output_dir=args.output,
            port=args.port,
            baudrate=args.baudrate,
            timeout_s=args.timeout,
            g3_codes_path=args.g3_codes,
            program_summary_path=args.program_summary,
            atol=args.atol,
            rtol=args.rtol,
        )
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "CONFIG_INVALID", "error": str(exc)}, indent=2, ensure_ascii=False))
        return EXIT_CONFIG_INVALID
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return {
        "PASSED": EXIT_PASSED,
        "BLOCKED": EXIT_BLOCKED,
        "FAILED": EXIT_FAILED,
        "CONFIG_INVALID": EXIT_CONFIG_INVALID,
    }.get(report["status"], EXIT_FAILED)


if __name__ == "__main__":
    raise SystemExit(main())
