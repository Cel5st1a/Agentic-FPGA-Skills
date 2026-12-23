"""Gowin board facts and volatile downloader contract tests without hardware access."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

SKILLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILLS / "board-host-io" / "scripts"))

import board_facts  # noqa: E402
import program_gowin  # noqa: E402

RUNTIME = SKILLS.parents[1] / "runtime-gowin.json"
SCAN_LOG = (
    " Scanning!\r\n Target Cable: USB Debugger A/0/777/null@2.5MHz\r\n"
    "Device Info:\r\n\tName: GW5AST-138B GW5AST-138C (One of them)\r\n"
    "\tID: 0x0001081b  \r\n 1 device(s) found!\r\n"
)
PROGRAM_LOG = " Target Device: GW5AST-138B(0x0001081B)\n Programming...\n Finished.\n"


def test_tang_mega_profile_and_runtime_agree():
    profile, facts = board_facts.load_profile(program_gowin.DEFAULT_PROFILE)
    assert facts.board_id == "TangMega138K"
    assert facts.part == "GW5AST-LV138PG484AC1/I0"
    assert facts.host_ports == ("sys_clk", "rst_n", "uart_rx", "uart_tx")
    assert (facts.clock_pins, facts.reference_mhz, facts.core_frequency_mhz) == (("V22",), 50, 100)
    assert (facts.reset_pin, facts.uart_rx_pin, facts.uart_tx_pin) == ("AA13", "V14", "U15")
    assert facts.jtag_target_name == profile["jtag"]["device_name"] == "GW5AST-138B"
    assert facts.jtag_mode == board_facts.VOLATILE_SRAM_ONLY
    assert (facts.uart_usb_vid, facts.uart_usb_pid) == (0x0403, 0x6010)
    assert facts.gowin.vendor_reg == 138240
    record = facts.to_record()
    assert record["caps"] == {"lut": 138240, "ff": 139095, "dsp": 298, "bram": 340}
    assert record["reset"]["pull_mode"] == "UP"
    assert record["reset"]["pll_lock_release_policy"] == "negedge_100mhz_then_4stage_sync"
    assert record["jtag"]["idcode"] == "0x0001081B"
    assert record["uart"]["host_bridge"]["serial_number"] == "2025030317B"
    runtime = json.loads(RUNTIME.read_text(encoding="utf-8"))
    assert program_gowin._validate_runtime(runtime, facts).name == "programmer_cli.exe"


@pytest.mark.parametrize(
    ("path", "replacement", "error"),
    [
        (("eda_vendor",), None, "eda_vendor"),
        (("board_id",), None, "board_id"),
        (("fpga", "part"), "TBD_FITTED_PART", "TBD"),
        (("fpga", "ff_max"), None, "ff_max"),
        (("board_pins", "clock", "core_frequency_mhz"), None, "core_frequency_mhz"),
        (("board_pins", "clock", "provenance"), None, "provenance"),
        (("board_pins", "reset", "pll_lock_release_policy"), None, "pll_lock_release_policy"),
        (("peripherals", "uart", "host_bridge", "provenance"), " ", "provenance"),
        (("sources", "dock", "31005", "sha256"), None, "sha256"),
        (("jtag", "provenance"), None, "provenance"),
        (("jtag", "idcode"), None, "idcode"),
        (("jtag", "mode"), "flash", "volatile_sram_only"),
    ],
)
def test_gowin_profile_fails_closed(path, replacement, error):
    profile, facts = board_facts.load_profile(program_gowin.DEFAULT_PROFILE)
    block = profile
    for key in path[:-1]:
        block = block[key]
    if replacement is None:
        block.pop(path[-1])
    else:
        block[path[-1]] = replacement
    with pytest.raises(board_facts.BoardFactError, match=error):
        board_facts.load_facts(profile, facts.profile_path)


@pytest.mark.parametrize(
    ("board", "kind", "pins"),
    [("AX7A200B", "differential", ("R4", "T4")), ("NexysVideo", "single_ended", ("R4",))],
)
def test_legacy_profiles_load_without_gowin_fields(board, kind, pins):
    _, facts = board_facts.load_profile(SKILLS / "board-profiles" / board / "board_profile.yaml")
    assert facts.board_id == board
    assert (facts.clock_kind, facts.clock_pins) == (kind, pins)
    assert facts.gowin is None
    assert "eda_vendor" not in facts.to_record()


@pytest.fixture
def runtime_path(tmp_path):
    path = tmp_path / "runtime.json"
    runtime = json.loads(RUNTIME.read_text(encoding="utf-8"))
    runtime["programmer_cli"] = str(tmp_path / "programmer_cli.exe")
    path.write_text(json.dumps(runtime), encoding="utf-8")
    return path


@pytest.fixture
def artifacts(tmp_path):
    fs = tmp_path / "board.fs"
    fs.write_bytes(b"mock bitstream")
    wrapper = tmp_path / "wrapper.json"
    fs_hash = hashlib.sha256(fs.read_bytes()).hexdigest()
    wrapper.write_text(json.dumps({
        "fs_sha256": fs_hash,
        "board": {"pins_profile": str(program_gowin.DEFAULT_PROFILE)},
        "part": "GW5AST-LV138PG484AC1/I0",
        "top_ports": ["sys_clk", "rst_n", "uart_rx", "uart_tx"],
    }), encoding="utf-8")
    ports = {
        name: {"direction": direction, "pin": pin, "iostandard": "LVCMOS33"}
        for name, direction, pin in [
            ("sys_clk", "IN", "V22"), ("rst_n", "IN", "AA13"),
            ("uart_rx", "IN", "V14"), ("uart_tx", "OUT", "U15"),
        ]
    }
    io_scope = tmp_path / "io-scope.json"
    io_scope.write_text(json.dumps({
        "fs_sha256": fs_hash,
        "wrapper_sha256": hashlib.sha256(wrapper.read_bytes()).hexdigest(),
        "host_input_output_available": True,
        "wrapper_ports_match": True,
        "verification_scope": "host-path-present-unverified",
        "on_board_numerical": "NOT_RUN",
        "hardware_verified": False,
        "ports": ports,
    }), encoding="utf-8")
    return {"fs": fs, "wrapper": wrapper, "io_scope": io_scope}


def _unexpected_hardware(*_args, **_kwargs):
    pytest.fail("validation should block all access to the programmer")


@pytest.mark.parametrize("failure", ["sha", "port", "operation", "runtime_operation"])
def test_unapproved_inputs_refused_before_d2xx(
    monkeypatch, tmp_path, runtime_path, artifacts, failure,
):
    monkeypatch.setattr(program_gowin, "resolve_location", _unexpected_hardware)
    monkeypatch.setattr(program_gowin.subprocess, "run", _unexpected_hardware)
    operation = 2
    if failure == "sha":
        artifacts["fs"].write_bytes(b"changed bitstream")
        message = "SHA-256"
    elif failure == "port":
        scope = json.loads(artifacts["io_scope"].read_text(encoding="utf-8"))
        scope["ports"]["uart_rx"]["pin"] = "Y14"
        artifacts["io_scope"].write_text(json.dumps(scope), encoding="utf-8")
        message = "routed uart_rx"
    elif failure == "runtime_operation":
        runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
        runtime["operation_index"] = 49
        runtime_path.write_text(json.dumps(runtime), encoding="utf-8")
        message = "Only 2 (SRAM Program)"
    else:
        operation = 49
        message = "Only 2 (SRAM Program)"
    output = tmp_path / "out"
    summary = program_gowin.program(
        runtime=runtime_path, output=output, operation_index=operation, **artifacts,
    )
    assert summary["status"] == "FAILED"
    assert message in summary["error"]
    assert not summary["programmed"]
    assert json.loads((output / "summary.json").read_text(encoding="utf-8")) == summary


def test_cli_rejects_flash_even_if_followed_by_sram(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(program_gowin, "resolve_location", _unexpected_hardware)
    assert program_gowin.main([
        "--scan-only", "--output", str(tmp_path / "refused"),
        "--operation_index", "49", "--operation-index", "2",
    ]) == 1
    assert "operation_index 49 refused" in capsys.readouterr().out


def test_scan_parser_requires_an_exact_id_field():
    assert program_gowin.parse_scan_output(SCAN_LOG) == ["0x0001081B"]
    assert program_gowin.parse_scan_output(
        "Expected ID: 0x0001081B\nID: 0x0001081B0\nID: 0x0001081B extra\n"
    ) == []


@pytest.mark.parametrize(
    ("stdout", "exit_code", "status"),
    [
        (SCAN_LOG, 0, "PASSED"),
        (SCAN_LOG, 49, "FAILED"),
        (SCAN_LOG.replace("1081b", "1081c"), 0, "FAILED"),
        (SCAN_LOG + "\nID: 0x0001081B\n", 0, "FAILED"),
        ("No device found.", 0, "FAILED"),
    ],
)
def test_scan_only(monkeypatch, tmp_path, runtime_path, stdout, exit_code, status):
    def resolve(_programmer, serial, vid, pid):
        assert (serial, vid, pid) == ("2025030317A", 0x0403, 0x6010)
        return 777

    def scan(command, **kwargs):
        assert command[1:] == ["--scan", "--cable-index", "4", "--location", "777"]
        assert kwargs["timeout"] == program_gowin.SCAN_TIMEOUT
        return subprocess.CompletedProcess(command, exit_code, stdout, "mock stderr")

    monkeypatch.setattr(program_gowin, "resolve_location", resolve)
    monkeypatch.setattr(program_gowin.subprocess, "run", scan)
    output = tmp_path / "scan"
    summary = program_gowin.program(runtime=runtime_path, output=output, scan_only=True)
    assert summary["status"] == status
    assert summary["location"] == 777
    assert summary["scan"]["exit_code"] == exit_code
    assert summary["scan"]["stdout"] == stdout
    assert summary["scan"]["stderr"] == "mock stderr"
    assert summary["scan"]["elapsed_sec"] >= 0
    assert not summary["programmed"]
    assert "program" not in summary
    assert json.loads((output / "summary.json").read_text(encoding="utf-8")) == summary


def test_scan_timeout_preserves_partial_output(monkeypatch, tmp_path, runtime_path):
    def time_out(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"], b"partial", b"driver message")

    monkeypatch.setattr(program_gowin, "resolve_location", lambda *_: 777)
    monkeypatch.setattr(program_gowin.subprocess, "run", time_out)
    summary = program_gowin.program(
        runtime=runtime_path, output=tmp_path / "timeout", scan_only=True,
    )
    assert summary["status"] == "FAILED"
    assert summary["scan"]["timed_out"]
    assert summary["scan"]["exit_code"] is None
    assert summary["scan"]["stdout"] == "partial"
    assert summary["scan"]["stderr"] == "driver message"


@pytest.mark.parametrize(
    ("download_stdout", "download_exit", "programmed"),
    [(PROGRAM_LOG, 0, True), (PROGRAM_LOG, 49, False), ("Programming...\n", 0, False)],
)
def test_sram_program_after_passing_scan(
    monkeypatch, tmp_path, runtime_path, artifacts, download_stdout, download_exit, programmed,
):
    calls = []

    def run(command, **_kwargs):
        calls.append(command)
        if "--scan" in command:
            # A post-validation change to the original must not change the bytes sent to Gowin.
            artifacts["fs"].write_bytes(b"regenerated bitstream")
            return subprocess.CompletedProcess(command, 0, SCAN_LOG, "")
        assert command[1:-1] == [
            "--cable-index", "4", "--location", "777", "--device", "GW5AST-138B",
            "--operation_index", "2", "--fsFile",
        ]
        assert Path(command[-1]).read_bytes() == b"mock bitstream"
        return subprocess.CompletedProcess(command, download_exit, download_stdout, "")

    monkeypatch.setattr(program_gowin, "resolve_location", lambda *_: 777)
    monkeypatch.setattr(program_gowin.subprocess, "run", run)
    summary = program_gowin.program(runtime=runtime_path, output=tmp_path / "out", **artifacts)
    assert len(calls) == 2
    assert summary["programmed"] is programmed
    assert summary["idcode"] == "0x0001081B"
    assert summary["fs_sha256"] == hashlib.sha256(b"mock bitstream").hexdigest()
    assert summary["program"]["exit_code"] == download_exit
    assert summary["status"] == ("PASSED" if programmed else "FAILED")


@pytest.mark.parametrize("moved", [False, True])
def test_download_stops_on_scan_mismatch_or_location_change(
    monkeypatch, tmp_path, runtime_path, artifacts, moved,
):
    locations = iter([777, 778])
    monkeypatch.setattr(program_gowin, "resolve_location", lambda *_: next(locations))

    def scan(command, **_kwargs):
        assert "--scan" in command
        stdout = SCAN_LOG if moved else SCAN_LOG.replace("1081b", "1081c")
        return subprocess.CompletedProcess(command, 0, stdout, "")

    monkeypatch.setattr(program_gowin.subprocess, "run", scan)
    summary = program_gowin.program(runtime=runtime_path, output=tmp_path / "out", **artifacts)
    assert summary["status"] == "FAILED"
    assert ("location changed" if moved else "expected one ID") in summary["error"]
    assert "program" not in summary
