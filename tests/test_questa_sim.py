"""Offline tests for the Intel/Altera `questa-sim` skill.

A fake `vsim` (a Python script recorded as a fixture launcher) drives the exact
same runner code path as a real Questa run. The tests pin the fail-closed license
boundary and the G3/G2/G1 + stability comparisons; they assert nothing about real
EDA behaviour.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import textwrap
from pathlib import Path
from threading import Event

import pytest

SKILLS = Path(__file__).resolve().parents[1]


def load_skill_script(name: str, filename: str):
    path = SKILLS / "questa-sim" / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


run_questa = load_skill_script("questa_sim_run_skill", "run_questa.py")

LICENSE_ENV = {"SALT_LICENSE_SERVER": "5280@license-host"}

FAKE_VSIM_SOURCE = '''\
"""Offline fake vsim: emulates one Questa batch invocation from a sidecar JSON."""
import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
data = json.loads((here / "fake_data.json").read_text(encoding="utf-8"))
mode = data["mode"]
if mode != "parallel":
    calls_path = here / "fake_calls.txt"
    calls = int(calls_path.read_text(encoding="utf-8")) if calls_path.exists() else 0
    calls += 1
    calls_path.write_text(str(calls), encoding="utf-8")

args = sys.argv[1:]


def plusarg(name):
    for index, item in enumerate(args):
        if item.startswith(name + "="):
            return item.split("=", 1)[1]
    return None


count = int(plusarg("+COUNT") or "0")
outputs = Path(plusarg("+OUTPUTS"))
cycles = Path(plusarg("+CYCLES"))

print("# vsim -c -do run-all")
if mode == "license_fail":
    print("Error: Unable to checkout a license for feature msim")
    sys.exit(1)
if mode == "sim_fail":
    print("# Loading work.k1_core_tb")
    print("ERROR: fatal elaboration failure")
    sys.exit(2)
if mode == "no_output":
    print("# Loading work.k1_core_tb")
    print("# ** Note: simulation finished with no result file")
    sys.exit(0)

start = 0
if mode == "parallel":
    first_input = Path(plusarg("+INPUTS")).read_text(encoding="utf-8").split()[0]
    start = round(float(first_input) * 100)
codes = [list(row) for row in data["codes"][start:start + count]]
if mode == "unstable" and calls >= 3 and codes:
    codes[0][0] += 1
cycle_rows = list(data["cycles"][start:start + count])
outputs.write_text("\\n".join(" ".join(str(v) for v in row) for row in codes) + "\\n",
                   encoding="utf-8")
cycles.write_text("\\n".join(str(v) for v in cycle_rows) + "\\n", encoding="utf-8")
print("# Loading work.k1_core_tb")
print("# run -all")
print("# ** Note: Simulation complete")
sys.exit(0)
'''


def write_yaml(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def write_fake_vsim(tmp: Path, *, mode: str, codes, cycles) -> Path:
    (tmp / "fake_data.json").write_text(
        json.dumps({"mode": mode, "codes": codes, "cycles": cycles}),
        encoding="utf-8",
    )
    fake = tmp / "fake_vsim.py"
    fake.write_text(textwrap.dedent(FAKE_VSIM_SOURCE), encoding="utf-8")
    return fake


def make_case(
    tmp_path: Path,
    *,
    mode: str = "ok",
    samples: int = 8,
    codes=None,
    g1_reference=None,
    expected_samples: int | None = None,
    license_value: str = "5280@license-host",
    input_columns: int = 1,
) -> tuple[list[str], Path, Path]:
    rtl = tmp_path / "rtl"
    rtl.mkdir()
    (rtl / "k1_core.v").write_text("// synthetic RTL placeholder\n", encoding="utf-8")
    deployment = write_yaml(
        tmp_path / "deployment.yaml",
        {
            "precision": "ap_fixed<24,8>",
            "verification": {"samples": samples, "atol": 0.001, "rtol": 0.001},
        },
    )
    inputs = [
        [round(index / 100.0 + column / 1000.0, 6) for column in range(input_columns)]
        for index in range(samples)
    ]
    codes = codes or [[100 + index] for index in range(samples)]
    g1 = g1_reference or [[row[0] / 65536.0] for row in codes]
    (tmp_path / "inputs.json").write_text(json.dumps(inputs), encoding="utf-8")
    (tmp_path / "g1.json").write_text(json.dumps(g1), encoding="utf-8")
    (tmp_path / "g2.json").write_text(
        json.dumps(
            {
                "format": {"total_bits": 24, "integer_bits": 8, "rounding": "trunc"},
                "samples": samples,
                "columns": 1,
                "codes": codes,
            }
        ),
        encoding="utf-8",
    )
    fake = write_fake_vsim(
        tmp_path, mode=mode, codes=codes, cycles=[31] * samples
    )
    work = tmp_path / "work"
    evidence = tmp_path / "evidence" / "g3-evidence.json"
    argv = [
        "--deployment", str(deployment),
        "--rtl-dir", str(rtl),
        "--inputs", str(tmp_path / "inputs.json"),
        "--g1-reference", str(tmp_path / "g1.json"),
        "--g2-codes", str(tmp_path / "g2.json"),
        "--tb", "k1_core_tb",
        "--work", str(work),
        "--evidence", str(evidence),
        "--vsim", str(fake),
    ]
    if expected_samples is not None:
        argv += ["--expected-samples", str(expected_samples)]
    return argv, work, evidence


def run_case(argv: list[str], environ: dict | None = None) -> tuple[int, dict]:
    environ = LICENSE_ENV if environ is None else environ
    code = run_questa.main(argv, environ=environ)
    evidence_path = Path(argv[argv.index("--evidence") + 1])
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    return code, evidence


def fake_calls(tmp_path: Path) -> int:
    path = tmp_path / "fake_calls.txt"
    return int(path.read_text(encoding="utf-8")) if path.exists() else 0


def test_success_profile_records_license_gates_and_cycles(tmp_path):
    argv, work, evidence_path = make_case(tmp_path)
    code, evidence = run_case(argv)
    assert code == 0
    assert evidence["status"] == "PASSED"
    assert evidence["numerical_verdict"] == "G3_PASSED"
    assert evidence["license"]["gate"]["method"] == "real_rtl_simulation"
    assert evidence["license"]["gate"]["accepted"] is True
    assert evidence["license"]["gate"]["version_query_used"] is False
    assert evidence["license"]["gate"]["preflight_result_rows"] == 1
    assert evidence["coverage"]["simulated_samples"] == 8
    assert evidence["gates"]["G3_vs_G2"]["bit_exact"] is True
    assert evidence["gates"]["G3_vs_G2"]["mismatches"] == 0
    assert evidence["gates"]["G3_vs_G1"]["violations"] == 0
    assert evidence["stability"]["status"] == "PASS"
    assert evidence["cycles"]["samples"] == 8
    assert evidence["cycles"]["min"] == 31
    assert evidence["cycles"]["unit"].startswith("core clock cycles")
    assert evidence["hardware_verified"] is False
    assert evidence["on_board_numerical"] == "NOT_RUN"
    assert work.is_dir()
    assert fake_calls(tmp_path) == 3  # preflight + batch + stability repeat


def test_multi_feature_inputs_do_not_require_matching_output_width(tmp_path):
    argv, _work, _evidence = make_case(tmp_path, input_columns=10)
    code, evidence = run_case(argv)
    assert code == 0
    assert evidence["status"] == "PASSED"
    assert evidence["inputs"]["g1_inputs"]["columns"] == 10
    assert evidence["gates"]["G3_vs_G1"]["values"] == 8


def test_parallel_batches_stitch_in_sample_order(tmp_path, monkeypatch):
    codes = [[100 + index] for index in range(5)]
    cycles = [31, 32, 33, 34, 35]
    argv, work, evidence_path = make_case(tmp_path, samples=5, codes=codes)
    write_fake_vsim(tmp_path, mode="parallel", codes=codes, cycles=cycles)
    vlog = tmp_path / "fake_vlog.py"
    vlog.write_text("print('compiled')\n", encoding="utf-8")
    run_command = run_questa.run_command
    late_batches = {"batch-02": Event(), "stability-2-batch-02": Event()}

    def run_out_of_order(argv, folder, timeout, env):
        if folder.name == "preflight":
            assert (work / "compile/command.json").is_file()
        if folder.name.endswith("batch-01"):
            assert (work / "preflight/command.json").is_file()
            assert late_batches[folder.name[:-2] + "02"].wait(timeout=10)
        result = run_command(argv, folder, timeout, env)
        if folder.name in late_batches:
            late_batches[folder.name].set()
        return result

    cycle_stats = run_questa.cycle_stats

    def check_cycles(stitched):
        assert stitched == cycles
        return cycle_stats(stitched)

    monkeypatch.setattr(run_questa, "run_command", run_out_of_order)
    monkeypatch.setattr(run_questa, "cycle_stats", check_cycles)
    code, evidence = run_case([
        *argv, "--batch-size", "2", "--jobs", "2",
        "--vlog", str(vlog), "--sources", "k1_core.v",
    ])
    assert code == 0
    assert evidence["stability"]["status"] == "PASS"
    assert [(b["label"], b["index"], b["samples"]) for b in evidence["batches"]] == [
        ("batch-01", 1, 2), ("batch-02", 2, 2), ("batch-03", 3, 1),
    ]
    assert json.loads(evidence_path.with_name("g3-codes.json").read_text()) == {"codes": codes}


def test_missing_license_variable_blocks_without_running_vsim(tmp_path):
    argv, _work, evidence_path = make_case(tmp_path)
    code, evidence = run_case(argv, environ={})
    assert code == 3
    assert evidence["status"] == "BLOCKED"
    assert evidence["error_code"] == "LICENSE_ENV_MISSING"
    assert evidence["license"]["environment"]["configured"] is False
    assert "SALT_LICENSE_SERVER" in evidence["missing_evidence"]
    assert fake_calls(tmp_path) == 0


def test_invalid_license_specification_blocks(tmp_path):
    argv, _work, _evidence_path = make_case(tmp_path)
    code, evidence = run_case(argv, environ={"SALT_LICENSE_SERVER": "not-a-license"})
    assert code == 3
    assert evidence["error_code"] == "LICENSE_ENV_INVALID"
    assert fake_calls(tmp_path) == 0


def test_license_checkout_failure_is_blocked(tmp_path):
    argv, _work, _evidence = make_case(tmp_path, mode="license_fail")
    code, evidence = run_case(argv)
    assert code == 3
    assert evidence["status"] == "BLOCKED"
    assert evidence["error_code"] == "LICENSE_CHECKOUT_FAILED"
    assert "Unable to checkout" in evidence["missing_evidence"]["license_transcript"]
    assert evidence["numerical_verdict"] == "BLOCKED"


def test_missing_vsim_is_blocked(tmp_path):
    argv, _work, _evidence = make_case(tmp_path)
    argv[argv.index("--vsim") + 1] = str(tmp_path / "no-such-vsim")
    code, evidence = run_case(argv)
    assert code == 3
    assert evidence["error_code"] == "VSIM_NOT_FOUND"
    assert fake_calls(tmp_path) == 0


def test_simulation_without_output_rows_fails(tmp_path):
    argv, _work, _evidence = make_case(tmp_path, mode="no_output")
    code, evidence = run_case(argv)
    assert code == 4
    assert evidence["status"] == "FAILED"
    assert evidence["error_code"] == "SIM_OUTPUT_MISSING"


def test_g3_g2_single_code_difference_fails_bit_exact_gate(tmp_path):
    codes = [[100 + index] for index in range(8)]
    published = [list(row) for row in codes]
    published[7][0] += 1
    g1 = [[row[0] / 65536.0] for row in codes]
    argv, _work, _evidence = make_case(
        tmp_path, codes=codes, g1_reference=g1
    )
    # The simulated codes come from the sidecar (the truthful set); G2 differs.
    argv[argv.index("--g2-codes") + 1] = str(tmp_path / "g2-wrong.json")
    (tmp_path / "g2-wrong.json").write_text(
        json.dumps(
            {
                "format": {"total_bits": 24, "integer_bits": 8},
                "samples": 8,
                "columns": 1,
                "codes": published,
            }
        ),
        encoding="utf-8",
    )
    code, evidence = run_case(argv)
    assert code == 4
    assert evidence["status"] == "FAILED"
    assert evidence["error_code"] == "NUMERICAL_GATE_FAILED"
    assert evidence["gates"]["G3_vs_G2"]["status"] == "FAIL"
    assert evidence["gates"]["G3_vs_G2"]["mismatches"] == 1
    assert evidence["gates"]["G3_vs_G2"]["first"]["sample"] == 7
    assert evidence["gates"]["G3_vs_G1"]["status"] == "PASS"


def test_g3_g1_tolerance_violation_fails(tmp_path):
    codes = [[100 + index] for index in range(8)]
    g1 = [[row[0] / 65536.0 + 0.01] for row in codes]
    argv, _work, _evidence = make_case(tmp_path, codes=codes, g1_reference=g1)
    code, evidence = run_case(argv)
    assert code == 4
    assert evidence["status"] == "FAILED"
    assert evidence["gates"]["G3_vs_G2"]["status"] == "PASS"
    assert evidence["gates"]["G3_vs_G1"]["status"] == "FAIL"
    assert evidence["gates"]["G3_vs_G1"]["violations"] == 8
    assert evidence["gates"]["G3_vs_G1"]["max_abs_error"] == pytest.approx(0.01, abs=1e-4)


def test_unstable_repeat_output_fails_stability_gate(tmp_path):
    argv, _work, _evidence = make_case(tmp_path, mode="unstable")
    code, evidence = run_case(argv)
    assert code == 4
    assert evidence["status"] == "FAILED"
    assert evidence["stability"]["status"] == "FAIL"
    assert evidence["stability"]["outputs_bit_identical"] is False
    assert evidence["gates"]["G3_vs_G2"]["status"] == "PASS"


def test_sample_coverage_shortfall_blocks_before_simulating(tmp_path):
    argv, _work, _evidence = make_case(tmp_path, samples=8, expected_samples=256)
    code, evidence = run_case(argv)
    assert code == 3
    assert evidence["status"] == "BLOCKED"
    assert evidence["error_code"] == "G1_COVERAGE"
    assert fake_calls(tmp_path) == 0


def test_g2_grid_must_match_contract_precision(tmp_path):
    argv, _work, _evidence = make_case(tmp_path)
    (tmp_path / "g2.json").write_text(
        json.dumps(
            {
                "format": {"total_bits": 16, "integer_bits": 6},
                "samples": 8,
                "columns": 1,
                "codes": [[1]] * 8,
            }
        ),
        encoding="utf-8",
    )
    code, evidence = run_case(argv)
    assert code == 3
    assert evidence["error_code"] == "G2_FORMAT_MISMATCH"
    assert fake_calls(tmp_path) == 0


def test_license_file_value_is_never_echoed(tmp_path):
    license_file = tmp_path / "secret-abc-license.dat"
    license_file.write_text("INCREMENT msim ...\n", encoding="utf-8")
    argv, _work, evidence_path = make_case(tmp_path)
    code, evidence = run_case(argv, environ={"SALT_LICENSE_SERVER": str(license_file)})
    assert code == 0
    assert evidence["license"]["environment"]["kind"] == "file"
    assert evidence["license"]["environment"]["file_size_bytes"] > 0
    text = evidence_path.read_text(encoding="utf-8")
    assert "secret-abc-license" not in text
    assert str(license_file) not in text


def test_existing_evidence_is_refused(tmp_path):
    argv, _work, evidence_path = make_case(tmp_path)
    evidence_path.parent.mkdir(parents=True)
    evidence_path.write_text("{}", encoding="utf-8")
    code = run_questa.main(argv, environ=LICENSE_ENV)
    assert code == 2
    assert fake_calls(tmp_path) == 0


def test_stage_data_dir_stages_hex_files_into_batch_work(tmp_path):
    data_dir = tmp_path / "rom_hex"
    data_dir.mkdir()
    (data_dir / "lut_part0.hex").write_text(":00000001FF\n", encoding="utf-8")
    argv, work, _evidence = make_case(tmp_path)
    code, evidence = run_case([*argv, "--stage-data-dir", str(data_dir)])
    assert code == 0
    assert evidence["status"] == "PASSED"
    assert (work / "preflight" / "lut_part0.hex").is_file()
    assert (work / "batch-01" / "lut_part0.hex").is_file()


def test_missing_stage_data_dir_is_blocked(tmp_path):
    argv, _work, _evidence = make_case(tmp_path)
    code, evidence = run_case(
        [*argv, "--stage-data-dir", str(tmp_path / "does-not-exist")]
    )
    assert code == 3
    assert evidence["status"] == "BLOCKED"
    assert evidence["error_code"] == "SIM_DATA_DIR_MISSING"


def test_sim_argv_places_extra_args_before_tb(tmp_path):
    argv = run_questa.sim_argv(
        ["vsim"],
        work=tmp_path,
        tb="k1_core_tb",
        library="work",
        inputs=tmp_path / "in.txt",
        outputs=tmp_path / "out.codes",
        cycles=tmp_path / "cyc.txt",
        count=1,
        do_command="run -all; quit -f",
        extra_args=["-L", "altera_lnsim_ver"],
    )
    assert argv.index("-L") < argv.index("k1_core_tb")
    assert argv.index("k1_core_tb") < argv.index(f"+INPUTS={tmp_path / 'in.txt'}")
