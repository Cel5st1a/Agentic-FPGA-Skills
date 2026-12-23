"""Offline unit & negative tests for the Intel/Altera `quartus-manager` skill."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

SKILLS = Path(__file__).resolve().parents[1]
ROOT = SKILLS.parents[1]
QM_SCRIPTS = SKILLS / "quartus-manager" / "scripts"
DE25_PROFILE_DRAFT = SKILLS / "board-profiles" / "DE25Nano" / "board_profile.yaml"
K1_DEPLOYMENT = ROOT / "starter-models" / "k1" / "deployment.de25nano.template.yaml"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


make_board = _load("qm_make_quartus_board", QM_SCRIPTS / "make_quartus_board.py")
run_quartus = _load("qm_run_quartus", QM_SCRIPTS / "run_quartus.py")


def _complete_profile(tmp_path: Path) -> Path:
    profile = {
        "board_id": "DE25Nano",
        "board_name": "Terasic DE25-Nano Rev. B",
        "eda_vendor": "altera",
        "fpga": {
            "family": "Agilex 5 E-Series",
            "part": "A5ED013BB32AE4SCS",
            "provenance": "official golden_top.qsf (test fixture)",
        },
        "board_pins": {
            "clock": {
                "kind": "single_ended",
                "pin": "CH128",
                "frequency_mhz": 50,
                "iostandard": "3.3-V LVCMOS",
                "provenance": "golden_top.qsf",
            },
            "reset": {
                "pin": "BM78",
                "iostandard": "1.2-V",
                "active_low": True,
                "provenance": "golden_top.qsf",
            },
        },
        "peripherals": {
            "uart": {
                "fpga_rxd": "AD72",
                "fpga_txd": "N71",
                "iostandard": "1.8-V",
                "baudrate": 115200,
                "host_bridge": {
                    "chip": "FTDI",
                    "usb_vid": "0x0403",
                    "usb_pid": "0x6011",
                    "serial_number": "TEST-SN-01",
                    "provenance": "bench fixture",
                },
                "provenance": "official Rev. B manual fixture",
            }
        },
    }
    p = tmp_path / "board_profile.yaml"
    p.write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")
    return p


def _sample_wrapper(tmp_path: Path) -> Path:
    wrapper = {
        "schema_version": 1,
        "contract": str(K1_DEPLOYMENT),
        "contract_sha256": hashlib.sha256(K1_DEPLOYMENT.read_bytes()).hexdigest(),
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
    p.write_text(json.dumps(wrapper, indent=2), encoding="utf-8")
    return p


def test_make_quartus_board_refuses_tbd_profile(tmp_path: Path):
    wrapper = _sample_wrapper(tmp_path)
    tbd_profile = yaml.safe_load(DE25_PROFILE_DRAFT.read_text(encoding="utf-8-sig"))
    tbd_profile["peripherals"]["uart"]["fpga_rxd"] = "TBD_RX_PIN"
    p = tmp_path / "tbd_profile.yaml"
    p.write_text(yaml.safe_dump(tbd_profile, sort_keys=False), encoding="utf-8")
    out = tmp_path / "board_out"
    rc = make_board.main(
        ["--wrapper", str(wrapper), "--board-profile", str(p), "--output", str(out)]
    )
    assert rc == 2
    assert not (out / "de25_uart_host_top.qsf").exists()


def test_make_quartus_board_accepts_official_de25nano_revb_profile(tmp_path: Path):
    wrapper = _sample_wrapper(tmp_path)
    out = tmp_path / "board_revb_official"
    rc = make_board.main(
        ["--wrapper", str(wrapper), "--board-profile", str(DE25_PROFILE_DRAFT), "--output", str(out)]
    )
    assert rc == 0
    qsf = (out / "de25_uart_host_top.qsf").read_text(encoding="utf-8")
    assert "DEVICE A5EB013BB23BE4SCS" in qsf
    assert "PIN_V16 -to sys_clk" in qsf
    assert "PIN_C8 -to rst_n" in qsf
    assert "PIN_BR19 -to uart_rx" in qsf
    assert "PIN_CJ1 -to uart_tx" in qsf


def test_make_quartus_board_generates_qsf_sdc_and_top_for_complete_profile(tmp_path: Path):
    wrapper = _sample_wrapper(tmp_path)
    profile = _complete_profile(tmp_path)
    out = tmp_path / "board_ok"
    rc = make_board.main(
        ["--wrapper", str(wrapper), "--board-profile", str(profile), "--output", str(out)]
    )
    assert rc == 0
    qsf = (out / "de25_uart_host_top.qsf").read_text(encoding="utf-8")
    assert "DEVICE A5ED013BB32AE4SCS" in qsf
    assert "PIN_CH128 -to sys_clk" in qsf
    assert "PIN_BM78 -to rst_n" in qsf
    assert "PIN_AD72 -to uart_rx" in qsf
    assert "PIN_N71 -to uart_tx" in qsf
    assert (out / "de25_uart_host_top.sdc").is_file()
    assert (out / "rtl" / "de25_uart_host_top.sv").is_file()
    assert (out / "rtl" / "uart_smoke_tb.sv").is_file()


@pytest.mark.parametrize(
    ("in_elements", "out_elements", "bits", "named_scalar", "scalar"),
    [(1024, 1024, 19, True, True), (768, 512, 18, False, True), (768, 512, 18, False, False)],
)
def test_wide_board_selects_bram_only_for_scalar_ip(
    tmp_path: Path, monkeypatch, in_elements, out_elements, bits, named_scalar, scalar,
):
    wrapper = _sample_wrapper(tmp_path)
    base = make_board._resolve_geometry(json.loads(wrapper.read_text()), None)
    payload_bytes = (in_elements * bits + 7) // 8
    response_bytes = (out_elements * bits + 7) // 8
    geom = replace(
        base, in_elements=in_elements, out_elements=out_elements,
        in_element_bits=bits, out_element_bits=bits, payload_bytes=payload_bytes,
        response_bytes=response_bytes, in_words_bits=8 * payload_bytes, out_words_bits=8 * response_bytes,
    )
    monkeypatch.setattr(make_board, "_resolve_geometry", lambda *args, **kwargs: geom)
    in_name, out_name = (
        ("SpatialInputLanePipeID", "SpatialOutputLanePipeID")
        if named_scalar else ("Input1PipeID", "Layer5OutPipeID")
    )
    in_port = f"avm_channel_id_acl_c_{in_name}_pipe_channel_read"
    out_port = f"avm_channel_id_acl_c_{out_name}_pipe_channel_write"
    ip = tmp_path / "myproject_ip_di.sv"
    ip.write_text(
        "module myproject_ip_di (\n"
        f"input [{(1 if scalar else in_elements) * 32 - 1}:0] {in_port}_data,\n"
        f"output [{(1 if scalar else out_elements) * 32 - 1}:0] {out_port}_data\n"
        ");\nendmodule\n", encoding="utf-8",
    )
    out = tmp_path / "board"
    assert make_board.main([
        "--wrapper", str(wrapper), "--output", str(out),
        "--diagnostic-virtual-pins", "--ip-sv", str(ip),
    ]) == 0
    top = (out / "rtl/de25_uart_host_top.sv").read_text()
    adapter = (out / "rtl/altera_hls_core_adapter.sv").read_text()
    smoke_tb = (out / "rtl/uart_smoke_tb.sv").read_text()
    qsf = (out / "de25_uart_host_top.qsf").read_text()
    assert f"reg [{geom.in_bits - 1}:0] latched_in;" in adapter
    if scalar:
        assert '(* ramstyle = "M20K" *) reg [7:0] rx_mem [0:PAYLOAD_BYTES-1]' in top
        assert '(* ramstyle = "M20K" *) reg [7:0] tx_mem [0:RESPONSE_BYTES-1]' in top
        assert f"[{geom.in_bits - 1}:0]" not in top
        assert f"[{geom.out_bits - 1}:0]" not in top
        assert f".{in_port}_data(pipe_in_data)" in top
        assert f".{out_port}_data(pipe_out_data)" in top
        assert "$signed(in_residue[IN_BITS-1:0])" in top
        assert "cnn_uart_transport" not in top
        assert "altera_hls_core_adapter.sv" not in qsf
        assert "BAD_CRC_FRAME" in smoke_tb
    else:
        assert "M20K" not in top
        assert "cnn_uart_transport" in top
        assert f"[{geom.in_bits - 1}:0]  transport_in_words" in top
        assert "transport.v" in qsf
        assert "altera_hls_core_adapter.sv" in qsf
        assert "BAD_CRC_FRAME" not in smoke_tb


SAMPLE_STA_PASS = """
Type  : Slow 900mV 100C Model Setup 'sys_clk'
Slack : 1.425
TNS   : 0.000

Type  : Fast 900mV 0C Model Hold 'sys_clk'
Slack : 0.185
TNS   : 0.000

Type  : Slow 900mV 100C Model Recovery 'sys_clk'
Slack : 2.110
TNS   : 0.000

Type  : Fast 900mV 0C Model Removal 'sys_clk'
Slack : 0.640
TNS   : 0.000
"""

SAMPLE_FIT_PASS = """
Fitter Summary
Logic utilization (in ALMs) : 4,512 / 46,000 ( 10 % )
Total registers : 6,210
Total RAM Blocks : 48 / 421 ( 11 % )
Total DSP Blocks : 72 / 188 ( 38 % )
"""

SAMPLE_PIN_PASS = """
Pin Name/Usage               : Location  : Dir.   : I/O Standard      : Voltage : I/O Bank
------------------------------------------------------------------------------------------
sys_clk                      : PIN_CH128 : input  : 3.3-V LVCMOS      :         : 3A
rst_n                        : PIN_BM78  : input  : 1.2-V             :         : 2A
uart_rx                      : PIN_AD72  : input  : 1.8-V             :         : 6A
uart_tx                      : PIN_N71   : output : 1.8-V             :         : 6A
"""


def test_timing_gate_rejects_negative_slack():
    res = run_quartus.parse_timing_report(SAMPLE_STA_PASS)
    assert res["status"] == "PASS"
    assert res["met"] is True

    bad_setup = SAMPLE_STA_PASS.replace("Slack : 1.425", "Slack : -0.042")
    res_bad = run_quartus.parse_timing_report(bad_setup)
    assert res_bad["status"] == "FAIL"
    assert res_bad["met"] is False
    assert any("setup=" in x for x in res_bad["failing_checks"])

    bad_hold = SAMPLE_STA_PASS.replace("Slack : 0.185", "Slack : -0.011")
    assert run_quartus.parse_timing_report(bad_hold)["status"] == "FAIL"


@pytest.mark.parametrize("used,total", [(151, 188), (188, 188), (376, 376)])
def test_resource_gate_accepts_full_reported_capacity(used, total):
    report = SAMPLE_FIT_PASS.replace("4,512 / 46,000 ( 10 % )", "43,416 / 46,800 ( 92.77 % )")
    report = report.replace("72 / 188 ( 38 % )", f"{used} / {total}")
    result = run_quartus.parse_fitter_resources(report)
    assert result["status"] == "PASS"
    assert result["max_fraction"] == 1.0
    assert result["dsp_cap"] is None
    assert result["metrics"]["dsp"] == {"used": used, "available": total, "fraction": used / total}


@pytest.mark.parametrize(("original", "overflow", "metric"), [
    ("4,512 / 46,000", "46,801 / 46,800", "alm"),
    ("6,210", "187,201 / 187,200", "registers"),
    ("48 / 421", "359 / 358", "m20k"),
    ("72 / 188", "189 / 188", "dsp"),
    ("72 / 188", "377 / 376", "dsp"),
])
def test_resource_gate_rejects_usage_above_reported_capacity(original, overflow, metric):
    result = run_quartus.parse_fitter_resources(SAMPLE_FIT_PASS.replace(original, overflow))
    assert result["status"] == "FAIL"
    assert any(v.startswith(f"{metric}:") for v in result["violations"])


def test_resource_gate_honors_explicit_limits():
    report = SAMPLE_FIT_PASS.replace("72 / 188 ( 38 % )", "151 / 188")
    assert run_quartus.parse_fitter_resources(report, dsp_cap=151)["status"] == "PASS"
    capped = run_quartus.parse_fitter_resources(report, dsp_cap=150)
    assert capped["status"] == "FAIL"
    assert capped["violations"] == ["dsp: 151 exceeds explicit DSP count limit 150"]

    limited = run_quartus.parse_fitter_resources(report, max_fraction=0.75)
    assert limited["status"] == "FAIL"
    assert any(v.startswith("dsp:") and v.endswith("exceeds 75.0%") for v in limited["violations"])


def test_quartus_parse_only_full_signoff_pass_and_pin_mismatch_rejection(tmp_path: Path):
    proj = tmp_path / "proj"
    (proj / "output_files").mkdir(parents=True)
    profile = _complete_profile(tmp_path)
    (proj / "output_files" / "top.sta.summary").write_text(SAMPLE_STA_PASS, encoding="utf-8")
    (proj / "output_files" / "top.fit.summary").write_text(SAMPLE_FIT_PASS, encoding="utf-8")
    (proj / "output_files" / "top.pin").write_text(SAMPLE_PIN_PASS, encoding="utf-8")
    (proj / "output_files" / "top.sof").write_bytes(b"FAKE_SOF_PAYLOAD_FOR_UNIT_TEST")

    ev_pass = tmp_path / "ev_pass.json"
    rc = run_quartus.main(
        [
            "--project-dir", str(proj),
            "--revision", "top",
            "--board-profile", str(profile),
            "--parse-only",
            "--evidence", str(ev_pass),
        ]
    )
    assert rc == 0
    doc = json.loads(ev_pass.read_text(encoding="utf-8"))
    assert doc["status"] == "PASSED"
    assert (proj / "io-scope.json").is_file()
    assert (proj / "SHA256SUMS.txt").is_file()

    # Mutate uart_tx pin -> must fail closed PINOUT_AUDIT_FAILED
    (proj / "output_files" / "top.pin").write_text(
        SAMPLE_PIN_PASS.replace("PIN_N71", "PIN_AA99"), encoding="utf-8"
    )
    ev_fail = tmp_path / "ev_fail.json"
    rc_bad = run_quartus.main(
        [
            "--project-dir", str(proj),
            "--revision", "top",
            "--board-profile", str(profile),
            "--parse-only",
            "--evidence", str(ev_fail),
        ]
    )
    assert rc_bad == 4
    doc_bad = json.loads(ev_fail.read_text(encoding="utf-8"))
    assert doc_bad["status"] == "FAILED"
    assert doc_bad["error_code"] == "PINOUT_AUDIT_FAILED"
