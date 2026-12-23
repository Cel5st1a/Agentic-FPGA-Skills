"""Offline & negative tests for Task 3 (program_quartus, run_altera_uart) and Task 4 (Pareto audit)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

SKILLS = Path(__file__).resolve().parents[1]
ROOT = SKILLS.parents[1]
BOARD_HOST_SCRIPTS = SKILLS / "board-host-io" / "scripts"
LINE_SCRIPTS = SKILLS / "scripts" / "line"
K1_DIR = ROOT / "starter-models" / "k1"

if str(BOARD_HOST_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(BOARD_HOST_SCRIPTS))

import host_geometry  # noqa: E402
import protocol  # noqa: E402


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


prog_q = _load("test_mod_program_quartus", BOARD_HOST_SCRIPTS / "program_quartus.py")
altera_uart = _load("test_mod_run_altera_uart", LINE_SCRIPTS / "run_altera_uart.py")
pareto_audit = _load("test_mod_altera_pareto_audit", LINE_SCRIPTS / "altera_pareto_audit.py")


# ---------------------------------------------------------------------------
# Task 3A: program_quartus.py safety gates
# ---------------------------------------------------------------------------

def _make_fake_jtag_tools(tmp_path: Path, jtag_output: str, pgm_rc: int = 0):
    jc = tmp_path / "fake_jtagconfig.bat"
    escaped_lines = [
        "echo " + line.replace("|", "^|").replace("(", "^(").replace(")", "^)")
        for line in jtag_output.splitlines()
    ]
    jc.write_text(
        "@echo off\n" + "\n".join(escaped_lines) + "\n",
        encoding="utf-8",
    )
    pgm = tmp_path / "fake_quartus_pgm.bat"
    pgm.write_text(f"@echo off\necho PROGRAMMED_OK\nexit /b {pgm_rc}\n", encoding="utf-8")
    return jc, pgm


def _setup_sof_and_scope(tmp_path: Path):
    sof = tmp_path / "k1.sof"
    sof.write_bytes(b"VOLATILE_SOF_BYTES")
    sha = hashlib.sha256(sof.read_bytes()).hexdigest()
    io_scope = tmp_path / "io-scope.json"
    io_scope.write_text(
        json.dumps({"status": "PASS", "board_id": "DE25Nano", "part": "A5ED013BB32AE4SCS"}),
        encoding="utf-8",
    )
    return sof, sha, io_scope


def test_program_quartus_accepts_valid_volatile_sof(tmp_path: Path):
    sof, sha, io_scope = _setup_sof_and_scope(tmp_path)
    jc, pgm = _make_fake_jtag_tools(
        tmp_path,
        "1) USB-BlasterIII [USB-1]\n  0341A0DD   A5ED013BB32AE4SCS\n",
    )
    summary = tmp_path / "hw-prog" / "summary.json"
    rc = prog_q.main(
        [
            "--sof", str(sof),
            "--expected-sha256", sha,
            "--io-scope", str(io_scope),
            "--jtagconfig", str(jc),
            "--quartus-pgm", str(pgm),
            "--summary", str(summary),
        ]
    )
    assert rc == 0
    doc = json.loads(summary.read_text(encoding="utf-8"))
    assert doc["status"] == "PASSED"
    assert doc["flash_write_allowed"] is False


def test_program_quartus_matches_real_revb_alternation_jtag_name(tmp_path: Path):
    sof = tmp_path / "revb.sof"
    sof.write_bytes(b"REVB_VOLATILE_SOF")
    sha = hashlib.sha256(sof.read_bytes()).hexdigest()
    io_scope = tmp_path / "io-scope-revb.json"
    io_scope.write_text(
        json.dumps({"status": "PASS", "board_id": "DE25Nano", "part": "A5EB013BB23BE4SCS"}),
        encoding="utf-8",
    )
    jc, pgm = _make_fake_jtag_tools(
        tmp_path,
        "1) DE25-Nano [USB-1]\n  4362C0DD   A5E(A013BB23B|B013BB23BCS)/..\n",
    )
    summary = tmp_path / "hw-prog-revb" / "summary.json"
    rc = prog_q.main(
        [
            "--sof", str(sof),
            "--expected-sha256", sha,
            "--io-scope", str(io_scope),
            "--jtagconfig", str(jc),
            "--quartus-pgm", str(pgm),
            "--summary", str(summary),
        ]
    )
    assert rc == 0
    assert json.loads(summary.read_text(encoding="utf-8"))["status"] == "PASSED"


def test_program_quartus_refuses_flash_jic_and_flash_flags(tmp_path: Path):
    jic = tmp_path / "k1.jic"
    jic.write_bytes(b"FLASH_IMAGE")
    _sof, sha, io_scope = _setup_sof_and_scope(tmp_path)
    summary = tmp_path / "s_jic.json"
    rc = prog_q.main(
        [
            "--sof", str(jic),
            "--expected-sha256", sha,
            "--io-scope", str(io_scope),
            "--summary", str(summary),
        ]
    )
    assert rc == 2
    assert json.loads(summary.read_text())["error_code"] == "FLASH_PROGRAMMING_FORBIDDEN"

    # Also refuse Flash extra flag even with .sof
    summary2 = tmp_path / "s_flag.json"
    rc2 = prog_q.main(
        [
            "--sof", str(_sof),
            "--expected-sha256", sha,
            "--io-scope", str(io_scope),
            "--extra-arg=--mode=qspi",
            "--summary", str(summary2),
        ]
    )
    assert rc2 == 2
    assert json.loads(summary2.read_text())["error_code"] == "FLASH_PROGRAMMING_FORBIDDEN"


def test_program_quartus_refuses_multi_board_and_wrong_device_and_bad_sha(tmp_path: Path):
    sof, sha, io_scope = _setup_sof_and_scope(tmp_path)

    # Multi-board
    jc_multi, pgm = _make_fake_jtag_tools(
        tmp_path,
        "1) USB-BlasterIII [USB-1]\n  0341A0DD   A5ED013BB32AE4SCS\n"
        "2) USB-BlasterIII [USB-2]\n  0341A0DD   A5ED013BB32AE4SCS\n",
    )
    s1 = tmp_path / "s_multi.json"
    rc1 = prog_q.main(
        [
            "--sof", str(sof), "--expected-sha256", sha, "--io-scope", str(io_scope),
            "--jtagconfig", str(jc_multi), "--quartus-pgm", str(pgm), "--summary", str(s1),
        ]
    )
    assert rc1 == 3
    assert json.loads(s1.read_text())["error_code"] == "MULTIPLE_JTAG_BOARDS_DETECTED"

    # Wrong device
    jc_wrong, _ = _make_fake_jtag_tools(
        tmp_path,
        "1) USB-BlasterIII [USB-1]\n  02D020DD   5CSEBA6U23I7\n",
    )
    s2 = tmp_path / "s_wrong.json"
    rc2 = prog_q.main(
        [
            "--sof", str(sof), "--expected-sha256", sha, "--io-scope", str(io_scope),
            "--jtagconfig", str(jc_wrong), "--quartus-pgm", str(pgm), "--summary", str(s2),
        ]
    )
    assert rc2 == 3
    assert json.loads(s2.read_text())["error_code"] == "JTAG_DEVICE_MISMATCH"

    # Bad SHA-256
    s3 = tmp_path / "s_sha.json"
    rc3 = prog_q.main(
        [
            "--sof", str(sof), "--expected-sha256", "0" * 64, "--io-scope", str(io_scope),
            "--jtagconfig", str(jc_wrong), "--quartus-pgm", str(pgm), "--summary", str(s3),
        ]
    )
    assert rc3 == 3
    assert json.loads(s3.read_text())["error_code"] == "SOF_SHA256_MISMATCH"


# ---------------------------------------------------------------------------
# Task 3B: run_altera_uart.py smoke gate + 256-sample G4 audit
# ---------------------------------------------------------------------------

def _build_response_frame(seq: int, cycles: int, signed_code: int, geom: host_geometry.Geometry) -> bytes:
    header = bytes([0x5A, 0xA5]) + seq.to_bytes(2, "little") + geom.response_length_field.to_bytes(2, "little")
    cyc = cycles.to_bytes(4, "little")
    payload = (signed_code & ((1 << (8 * geom.response_bytes)) - 1)).to_bytes(geom.response_bytes, "little")
    body = header + cyc + payload
    crc = protocol.crc16(body)
    return body + crc.to_bytes(2, "little")


def _k1_wrapper_file(tmp_path: Path) -> tuple[Path, host_geometry.Geometry]:
    dep = K1_DIR / "deployment.de25nano.template.yaml"
    contract = yaml.safe_load(dep.read_text(encoding="utf-8-sig"))
    w = {
        "schema_version": 1,
        "contract": str(dep),
        "contract_sha256": hashlib.sha256(dep.read_bytes()).hexdigest(),
        "top": "altera_hls_core_adapter",
        "part": "A5ED013BB32AE4SCS",
        "clock_period_ns": 10.0,
        "input_layout": {"elements": 10, "flatten": "c_order"},
        "output_layout": {"elements": 1, "flatten": "c_order"},
        "rom_image": {"grid": {"total_bits": 24, "integer_bits": 8, "signed": True}},
        "output_grid": {"total_bits": 24, "integer_bits": 8, "signed": True},
        "interface": {
            "style": "ap_vld_array_with_ap_ctrl_hs",
            "input_port": "input_1",
            "input_vld": "input_1_ap_vld",
            "input_bits": 240,
            "elements": 10,
            "result_outputs": ["layer5_out"],
            "output_bits": {"layer5_out": 24},
        },
        "host_transport": {"baudrate": 115200},
    }
    p = tmp_path / "wrapper.json"
    p.write_text(json.dumps(w), encoding="utf-8")
    return p, host_geometry.geometry_for_wrapper(dep, contract, w)


def test_run_altera_uart_256_pass_and_smoke_failure_aborts_before_sweep(tmp_path: Path):
    wrapper_p, geom = _k1_wrapper_file(tmp_path)
    g1_path = K1_DIR / "verification" / "original-python-output.json"
    inputs_path = K1_DIR / "verification" / "inputs.json"
    g1_rows = altera_uart._load_rows(g1_path)
    g3_codes = [[int(round(r[0] * 65536))] for r in g1_rows]
    g3_path = tmp_path / "g3_codes.json"
    g3_path.write_text(json.dumps({"codes": g3_codes}), encoding="utf-8")

    # Map sample seq -> expected code (smoke uses 0xF000 -> idx 39, 0xF001 -> idx 45)
    def ok_exchange(req: bytes, resp_len: int) -> bytes:
        seq = int.from_bytes(req[2:4], "little")
        sidx = 39 if seq == 0xF000 else (45 if seq == 0xF001 else seq)
        return _build_response_frame(seq, 31, g3_codes[sidx][0], geom)

    report = altera_uart.run_uart_audit(
        wrapper_path=wrapper_p,
        inputs_path=inputs_path,
        g1_reference_path=g1_path,
        g3_codes_path=g3_path,
        output_dir=tmp_path / "uart_pass",
        exchange_fn=ok_exchange,
    )
    assert report["status"] == "PASSED"
    assert report["gates"]["G4_vs_G1"]["violations"] == 0
    assert report["gates"]["G4_vs_G3"]["bit_exact"] is True
    assert report["full_sweep"]["received_samples"] == 256

    # Smoke failure must abort immediately without running full 256 sweep
    calls = 0

    def bad_smoke_exchange(req: bytes, resp_len: int) -> bytes:
        nonlocal calls
        calls += 1
        seq = int.from_bytes(req[2:4], "little")
        # Return wrong code (+999) on first smoke frame
        return _build_response_frame(seq, 31, g3_codes[39][0] + 999, geom)

    bad_report = altera_uart.run_uart_audit(
        wrapper_path=wrapper_p,
        inputs_path=inputs_path,
        g1_reference_path=g1_path,
        g3_codes_path=g3_path,
        output_dir=tmp_path / "uart_smoke_fail",
        exchange_fn=bad_smoke_exchange,
    )
    assert bad_report["status"] == "FAILED"
    assert bad_report["error_code"] in {"SMOKE_NUMERICAL_FAILED", "SMOKE_G3_MISMATCH"}
    assert calls == 1
    assert bad_report["full_sweep"] is None


# ---------------------------------------------------------------------------
# Task 4: Four controlled negative audit tests (G2 / G3 / G4 / Odatix front)
# ---------------------------------------------------------------------------

def _make_valid_two_candidate_bundle(tmp_path: Path):
    g1_path = K1_DIR / "verification" / "original-python-output.json"
    g1_rows = altera_uart._load_rows(g1_path)
    codes = [[int(round(r[0] * 65536))] for r in g1_rows]
    max_err = max(abs((codes[i][0] / 65536.0) - g1_rows[i][0]) for i in range(256))

    cands = []
    for cid, dsp, cyc in [("cand_low_dsp", 36, 31), ("cand_fast", 72, 18)]:
        cdir = tmp_path / cid
        cdir.mkdir(parents=True, exist_ok=True)
        g2_codes_p = cdir / "g2-codes.json"
        g2_codes_p.write_text(
            json.dumps({"format": {"total_bits": 24, "integer_bits": 8}, "codes": codes}),
            encoding="utf-8",
        )
        g2_sum_p = cdir / "fixed-reference.json"
        g2_sum_p.write_text(
            json.dumps({"status": "PASS", "g1_comparison": {"status": "PASS", "max_abs_error": max_err}}),
            encoding="utf-8",
        )
        g2_sha = hashlib.sha256(g2_codes_p.read_bytes()).hexdigest()
        rtl_sha = hashlib.sha256(f"rtl-{cid}".encode()).hexdigest()
        g3_p = cdir / "g3-evidence.json"
        g3_p.write_text(
            json.dumps({
                "status": "PASSED",
                "numerical_verdict": "G3_PASSED",
                "inputs": {"g2_codes": {"sha256": g2_sha}},
                "rtl": {"files": {"top.sv": rtl_sha}},
            }),
            encoding="utf-8",
        )
        ev_p = cdir / "events.jsonl"
        ev_p.write_text(
            "\n".join(json.dumps({"sample": i, "cycles": cyc, "codes": codes[i]}) for i in range(256)) + "\n",
            encoding="utf-8",
        )
        g4_p = cdir / "g4-audit.json"
        g4_p.write_text(json.dumps({"status": "PASSED"}), encoding="utf-8")
        cands.append({
            "id": cid,
            "dsp": dsp,
            "g2_codes": str(g2_codes_p),
            "g2_summary": str(g2_sum_p),
            "g3_evidence": str(g3_p),
            "expected_rtl_file_sha256": {"top.sv": rtl_sha},
            "g4_events_jsonl": str(ev_p),
            "g4_audit": str(g4_p),
        })
    manifest = {
        "candidates": cands,
        "claimed_pareto_front_ids": ["cand_fast", "cand_low_dsp"],
    }
    return manifest, g1_path


def test_task4_four_controlled_negative_audits(tmp_path: Path):
    manifest, g1_path = _make_valid_two_candidate_bundle(tmp_path)
    # Baseline passes
    ok = pareto_audit.finalize_pareto_audit(manifest, g1_path=g1_path)
    assert ok["status"] == "PASSED"
    assert ok["recomputed_front0_ids"] == ["cand_fast", "cand_low_dsp"]

    # Negative 1: Forged G2 summary (tamper max_abs_error in summary)
    m1, _ = _make_valid_two_candidate_bundle(tmp_path / "n1")
    p = Path(m1["candidates"][0]["g2_summary"])
    d = json.loads(p.read_text())
    d["g1_comparison"]["max_abs_error"] = 0.0
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ValueError, match="G2_FORGED_SUMMARY"):
        pareto_audit.finalize_pareto_audit(m1, g1_path=g1_path)

    # Negative 2: Replaced G3 source (g3 references a different RTL sha256)
    m2, _ = _make_valid_two_candidate_bundle(tmp_path / "n2")
    p2 = Path(m2["candidates"][0]["g3_evidence"])
    d2 = json.loads(p2.read_text())
    d2["rtl"]["files"]["top.sv"] = "deadbeef" * 8
    p2.write_text(json.dumps(d2), encoding="utf-8")
    with pytest.raises(ValueError, match="G3_SOURCE_REPLACED"):
        pareto_audit.finalize_pareto_audit(m2, g1_path=g1_path)

    # Negative 3: Shortened G4 summary (truncate events.jsonl to 200 rows while g4-audit claims PASSED)
    m3, _ = _make_valid_two_candidate_bundle(tmp_path / "n3")
    p3 = Path(m3["candidates"][0]["g4_events_jsonl"])
    p3.write_text("\n".join(p3.read_text().splitlines()[:200]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="G4_SHORTENED_SUMMARY"):
        pareto_audit.finalize_pareto_audit(m3, g1_path=g1_path)

    # Negative 4: Tampered Odatix Pareto front
    m4, _ = _make_valid_two_candidate_bundle(tmp_path / "n4")
    m4["claimed_pareto_front_ids"] = ["cand_low_dsp"]  # omitted non-dominated cand_fast
    with pytest.raises(ValueError, match="ODATIX_FRONTIER_TAMPERED"):
        pareto_audit.finalize_pareto_audit(m4, g1_path=g1_path)
