"""Scan a Tang Mega 138K or load a signed-off .fs into volatile SRAM.

The build wrapper records fs_sha256, board.pins_profile, part and top_ports.
The routed io-scope.json records fs_sha256, wrapper_sha256, the pre-program
host I/O audit flags and the four routed ports (direction, pin, iostandard).
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from ctypes import wintypes
from pathlib import Path

from attempt_evidence import CableLock, attempt_output
from board_facts import GOWIN_BOARD_ID, VOLATILE_SRAM_ONLY, BoardFacts, load_profile

SKILLS = Path(__file__).resolve().parents[2]
WORKSPACE = SKILLS.parents[1]
DEFAULT_PROFILE = SKILLS / "board-profiles" / GOWIN_BOARD_ID / "board_profile.yaml"
DEFAULT_RUNTIME = WORKSPACE / "runtime-gowin.json"
SRAM_OPERATION = 2
SCAN_TIMEOUT = 10
PROGRAM_TIMEOUT = 120
IDCODE_LINE = re.compile(
    r"^[ \t]*ID:[ \t]*(0x[0-9a-f]{8})[ \t]*\r?$", re.IGNORECASE | re.MULTILINE
)


class D2xxDevice(ctypes.Structure):
    _fields_ = [
        ("flags", wintypes.DWORD),
        ("device_type", wintypes.DWORD),
        ("usb_id", wintypes.DWORD),
        ("location", wintypes.DWORD),
        ("serial", ctypes.c_char * 16),
        ("description", ctypes.c_char * 64),
        ("handle", wintypes.HANDLE),
    ]


def resolve_location(programmer: Path, serial: str, vid: int, pid: int) -> int:
    """Resolve the current location via D2XX enumeration without opening either channel."""
    if os.name != "nt":
        raise ValueError("FTDI D2XX USB location lookup requires Windows")
    bin_dir = programmer.parent
    driver_dir = bin_dir / "data" / "DLL" / "ftdi"
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        bundled = driver_dir / "x64" / "ftd2xx64.dll"
    else:
        bundled = driver_dir / "x86" / "ftd2xx.dll"
    errors = []
    for candidate in (bundled, bin_dir / "ftd2xx.dll"):
        try:
            driver = ctypes.WinDLL(str(candidate))
            break
        except OSError as exc:
            errors.append(f"{candidate}: {exc}")
    else:
        raise ValueError("cannot load Gowin FTDI D2XX DLL: " + "; ".join(errors))

    # FTDI D2XX Programmer's Guide, FT_CreateDeviceInfoList / FT_GetDeviceInfoList.
    # https://ftdichip.com/wp-content/uploads/2025/06/D2XX_Programmers_Guide.pdf#page=8
    count = wintypes.DWORD()
    create = driver.FT_CreateDeviceInfoList
    create.argtypes = [ctypes.POINTER(wintypes.DWORD)]
    create.restype = wintypes.DWORD
    status = create(ctypes.byref(count))
    if status != 0:
        raise ValueError(f"FT_CreateDeviceInfoList failed: FT_STATUS={status}")
    if not count.value:
        raise ValueError("FTDI D2XX found no USB devices")
    devices = (D2xxDevice * count.value)()
    get_list = driver.FT_GetDeviceInfoList
    get_list.argtypes = [ctypes.POINTER(D2xxDevice), ctypes.POINTER(wintypes.DWORD)]
    get_list.restype = wintypes.DWORD
    status = get_list(devices, ctypes.byref(count))
    if status != 0:
        raise ValueError(f"FT_GetDeviceInfoList failed: FT_STATUS={status}")
    matches = [node for node in devices[:count.value] if node.serial == serial.encode("ascii")]
    if len(matches) != 1:
        raise ValueError(f"expected one FTDI D2XX entry for {serial}, found {len(matches)}")
    device = matches[0]
    if device.usb_id != ((vid << 16) | pid):
        raise ValueError(f"FTDI {serial} has unexpected VID/PID: 0x{device.usb_id:08X}")
    if device.flags & 1 or not device.location:
        raise ValueError(f"FTDI {serial} is busy or has no current USB location")
    if sum(node.location == device.location for node in devices[:count.value]) != 1:
        raise ValueError(f"FTDI {serial} has an ambiguous USB location: {device.location}")
    return device.location


def parse_scan_output(stdout: str) -> list[str]:
    return [f"0x{int(match, 16):08X}" for match in IDCODE_LINE.findall(stdout)]


def _read_json(data: bytes, path: Path) -> dict:
    record = json.loads(data.decode("utf-8-sig"))
    if not isinstance(record, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return record


def _require_sram(operation_index: int) -> None:
    if type(operation_index) is not int or operation_index != SRAM_OPERATION:
        raise ValueError(
            f"operation_index {operation_index!r} refused. Only 2 (SRAM Program) is allowed"
        )


def _validate_runtime(runtime: dict, facts: BoardFacts) -> Path:
    gowin = facts.gowin
    if gowin is None or facts.jtag_mode != VOLATILE_SRAM_ONLY:
        raise ValueError("Gowin programming requires a validated volatile_sram_only board profile")
    _require_sram(runtime.get("operation_index", SRAM_OPERATION))
    expected = {
        "eda_vendor": "gowin",
        "board_id": facts.board_id,
        "part": facts.part,
        "device_version": gowin.device_version,
        "programmer_device": facts.jtag_target_name,
        "jtag_idcode": gowin.jtag_idcode,
        "cable": gowin.jtag_cable,
        "cable_index": gowin.jtag_cable_index,
        "jtag_serial": facts.jtag_cable_serial,
        "port": gowin.uart_port,
        "uart_serial": facts.uart_bridge_serial,
        "caps": gowin.caps,
    }
    for key, declared in expected.items():
        value = runtime.get(key)
        if type(value) is not type(declared) or value != declared:
            raise ValueError(
                f"runtime {key}={value!r} disagrees with board profile value {declared!r}"
            )
    executable = runtime.get("programmer_cli")
    if not isinstance(executable, str) or not executable.strip():
        raise ValueError("runtime must declare programmer_cli")
    programmer = Path(executable)
    if not programmer.is_absolute() or programmer.name.lower() != "programmer_cli.exe":
        raise ValueError("runtime programmer_cli must be an absolute path to programmer_cli.exe")
    return programmer


def validate_inputs(
    fs: Path, wrapper_path: Path, scope_path: Path, facts: BoardFacts, summary: dict,
) -> bytes:
    if fs.suffix.lower() != ".fs" or not fs.is_file():
        raise ValueError(f"Gowin .fs file is missing or invalid: {fs}")
    wrapper_data = wrapper_path.read_bytes()
    wrapper = _read_json(wrapper_data, wrapper_path)
    expected = wrapper.get("fs_sha256")
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
        raise ValueError("wrapper.json must declare the expected fs_sha256")
    image = fs.read_bytes()
    fs_hash = hashlib.sha256(image).hexdigest()
    summary.update(fs=str(fs), fs_sha256=fs_hash, expected_fs_sha256=expected.lower())
    if fs_hash != expected.lower():
        raise ValueError("Gowin .fs SHA-256 does not match wrapper.json")
    if not image:
        raise ValueError("Gowin .fs is empty")

    board = wrapper.get("board")
    profile_path = board.get("pins_profile") if isinstance(board, dict) else None
    if not isinstance(profile_path, str) or not profile_path:
        raise ValueError("wrapper.json must declare board.pins_profile")
    if Path(profile_path).resolve() != facts.profile_path.resolve():
        raise ValueError("wrapper board profile differs from the selected Gowin profile")
    if wrapper.get("part") != facts.part:
        raise ValueError("wrapper part differs from the selected Gowin profile")

    scope_data = scope_path.read_bytes()
    scope = _read_json(scope_data, scope_path)
    wrapper_hash = hashlib.sha256(wrapper_data).hexdigest()
    if scope.get("wrapper_sha256") != wrapper_hash or scope.get("fs_sha256") != fs_hash:
        raise ValueError("io-scope.json must bind the audited wrapper and .fs by SHA-256")
    if (
        scope.get("host_input_output_available") is not True
        or scope.get("wrapper_ports_match") is not True
        or scope.get("verification_scope") != "host-path-present-unverified"
        or scope.get("on_board_numerical") != "NOT_RUN"
        or scope.get("hardware_verified") is not False
    ):
        raise ValueError("io-scope.json does not record a passing pre-program host I/O audit")

    ports = scope.get("ports")
    top_ports = wrapper.get("top_ports")
    expected_ports = {
        facts.clock_ports[0]: ("IN", facts.clock_pins[0], facts.clock_iostandard),
        "rst_n": ("IN", facts.reset_pin, facts.reset_iostandard),
        "uart_rx": ("IN", facts.uart_rx_pin, facts.uart_iostandard),
        "uart_tx": ("OUT", facts.uart_tx_pin, facts.uart_iostandard),
    }
    if (
        not isinstance(ports, dict) or ports.keys() != expected_ports.keys()
        or not isinstance(top_ports, list) or sorted(top_ports, key=str) != sorted(expected_ports)
    ):
        raise ValueError("routed top ports differ from the wrapper and Gowin host port contract")
    for name, declared in expected_ports.items():
        port = ports[name]
        if not isinstance(port, dict) or tuple(
            port.get(key) for key in ("direction", "pin", "iostandard")
        ) != declared:
            raise ValueError(
                f"routed {name} direction, pin or IOSTANDARD differs from the board profile"
            )
    summary.update(
        wrapper_sha256=wrapper_hash, io_scope_sha256=hashlib.sha256(scope_data).hexdigest(),
    )
    return image


def _run_command(command: list[str], record: dict, output: Path, timeout: int) -> None:
    record.update(command=command, stdout="", stderr="", exit_code=None)
    started = time.monotonic()
    try:
        result = subprocess.run(
            command, cwd=output, capture_output=True, text=True, errors="replace", timeout=timeout,
        )
        record.update(stdout=result.stdout, stderr=result.stderr, exit_code=result.returncode)
    except subprocess.TimeoutExpired as exc:
        for key in ("stdout", "stderr"):
            captured = getattr(exc, key)
            if isinstance(captured, bytes):
                captured = captured.decode(errors="replace")
            record[key] = captured or ""
        record["timed_out"] = True
        raise
    finally:
        record["elapsed_sec"] = round(time.monotonic() - started, 6)


def _require_finished(stdout: str, device: str, idcode: str) -> None:
    if re.search(r"^[ \t]*(?:Error:|Program failed\b)", stdout, re.IGNORECASE | re.MULTILINE):
        raise ValueError("Gowin SRAM log reported a programming error")
    target = rf"^\s*Target Device:[ \t]*{re.escape(device)}[ \t]*\({re.escape(idcode)}\)[ \t]*$"
    if not re.search(target, stdout, re.IGNORECASE | re.MULTILINE):
        raise ValueError("Gowin SRAM log did not confirm the configured target device and IDCODE")
    if not re.search(r"^\s*Finished\.[ \t]*$", stdout, re.MULTILINE):
        raise ValueError("Gowin SRAM log did not confirm completion (Finished.)")


def program(
    *,
    output: Path,
    runtime: Path = DEFAULT_RUNTIME,
    scan_only: bool = False,
    fs: Path | None = None,
    wrapper: Path | None = None,
    io_scope: Path | None = None,
    operation_index: int = SRAM_OPERATION,
) -> dict:
    """Return the persisted attempt summary for a scan or volatile SRAM download."""
    output = Path(output).resolve()
    summary = {
        "status": "FAILED",
        "mode": "scan_only" if scan_only else VOLATILE_SRAM_ONLY,
        "programmed": False,
        "hardware_numerical_verified": False,
        "fs_sha256": None,
        "location": None,
        "idcode": None,
        "scan": {},
    }
    with attempt_output(output, summary):
        try:
            _require_sram(operation_index)
            inputs = (fs, wrapper, io_scope)
            if scan_only and any(path is not None for path in inputs):
                raise ValueError("--scan-only excludes --fs, --wrapper and --io-scope")
            if not scan_only and any(path is None for path in inputs):
                raise ValueError("SRAM Program requires --fs, --wrapper and --io-scope")
            _, facts = load_profile(DEFAULT_PROFILE)
            runtime = Path(runtime)
            programmer = _validate_runtime(_read_json(runtime.read_bytes(), runtime), facts)
            gowin = facts.gowin
            summary.update(
                board=facts.to_record(), expected_idcode=gowin.jtag_idcode,
                jtag_serial=facts.jtag_cable_serial, cable_index=gowin.jtag_cable_index,
            )
            if not scan_only:
                image = validate_inputs(*(Path(path).resolve() for path in inputs), facts, summary)

            serial = facts.jtag_cable_serial
            usb_bridge = (facts.uart_usb_vid, facts.uart_usb_pid)
            with CableLock(serial):
                location = resolve_location(programmer, serial, *usb_bridge)
                summary["location"] = location
                cable = ["--cable-index", str(gowin.jtag_cable_index), "--location", str(location)]
                scan = summary["scan"]
                _run_command([str(programmer), "--scan", *cable], scan, output, SCAN_TIMEOUT)
                ids = parse_scan_output(scan["stdout"])
                scan["idcodes"] = ids
                if len(ids) == 1:
                    summary["idcode"] = ids[0]
                if scan["exit_code"] != 0:
                    raise ValueError(f"Gowin scan exited {scan['exit_code']}")
                if ids != [f"0x{int(gowin.jtag_idcode, 16):08X}"]:
                    raise ValueError(f"Gowin scan expected one ID {gowin.jtag_idcode}, found {ids}")
                if not scan_only:
                    with tempfile.TemporaryDirectory(prefix="gowin-fs-", dir=output) as stage:
                        # Pass a private snapshot of the bytes whose digest matched the wrapper.
                        staged = Path(stage) / "verified.fs"
                        staged.write_bytes(image)
                        if resolve_location(programmer, serial, *usb_bridge) != location:
                            raise ValueError("FTDI USB location changed after the JTAG scan")
                        download = summary["program"] = {}
                        command = [
                            str(programmer), *cable, "--device", facts.jtag_target_name,
                            "--operation_index", "2", "--fsFile", str(staged),
                        ]
                        _run_command(command, download, output, PROGRAM_TIMEOUT)
                        if download["exit_code"] != 0:
                            raise ValueError(f"Gowin SRAM Program exited {download['exit_code']}")
                        _require_finished(
                            download["stdout"], facts.jtag_target_name, gowin.jtag_idcode,
                        )
                    summary["programmed"] = True
            summary["status"] = "PASSED"
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            summary["error"] = str(exc)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--runtime", type=Path, default=DEFAULT_RUNTIME)
    parser.add_argument("--output", type=Path, help="new directory for summary.json")
    parser.add_argument("--scan-only", action="store_true")
    parser.add_argument("--fs", type=Path)
    parser.add_argument("--wrapper", type=Path)
    parser.add_argument("--io-scope", type=Path)
    parser.add_argument("--operation-index", "--operation_index", type=int, action="append")
    args = vars(parser.parse_args(argv))
    operations = args.pop("operation_index") or []
    rejected = next((index for index in operations if index != SRAM_OPERATION), SRAM_OPERATION)
    if args["output"] is None:
        if not args["scan_only"]:
            parser.error("SRAM Program requires --output")
        args["output"] = WORKSPACE / "runs" / f"gowin-scan-{time.time_ns()}"
    try:
        summary = program(operation_index=rejected, **args)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
