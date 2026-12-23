import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

LINE = Path(__file__).resolve().parents[1] / "scripts/line"
sys.path.insert(0, str(LINE))

import run_gowin_workflow as gowin  # noqa: E402
from gowin_workflow_audit import finalize, seal, write_report  # noqa: E402
from odatix_batch import file_digest, write_json  # noqa: E402
from run_workflow import dispatch_gowin  # noqa: E402
from workflow_verify import compare_levels  # noqa: E402


def test_candidate_matrix():
    matrix = gowin.candidate_matrix()
    assert [(x["total_bits"], x["int_bits"], x["mac_lanes"]) for x in matrix] == [
        (12, 6, 1),
        (24, 8, 1),
        (24, 8, 4),
    ]
    assert [x["mac_lanes"] for x in gowin.candidate_matrix(dsp_cap=4)] == [1, 1, 2]
    compact = gowin.candidate_matrix(total_bits=18, int_bits=14, input_bits=5)
    assert [case.get("input_bits") for case in compact] == [None, 5, 5]
    with pytest.raises(ValueError, match="fractional bits"):
        gowin.candidate_matrix(total_bits=18, int_bits=14, input_bits=4)


@pytest.mark.parametrize(
    ("input_peak", "layer_peak", "coefficient_peak", "inputs", "activations", "expected"),
    [
        (1, 12, 3, 16, 135, (8, 16, [1, 4, 2, 3], 4096)),
        (355, 240, 1, 256, 13000, (10, 16, [1, 2, 3, 4], 4096)),
        (2, 128, 1, 16, 64, (9, 16, [1, 2, 3, 4], 4096)),
        (2, 4, 512, 16, 64, (11, 16, [1, 2, 3, 4], 4096)),
        (2, 4, 1, 16, 9000, (8, 16, [1, 2, 3, 4], 4096)),
        (707, 759, 1, 256, 13000, (11, 17, [1, 2, 3, 4], 4096)),
    ],
)
def test_automatic_parameters_use_numeric_range_and_geometry(
    input_peak, layer_peak, coefficient_peak, inputs, activations, expected
):
    profile = dict(
        input_peak=input_peak, layer_peaks={"arbitrary-layer": layer_peak},
        coefficient_peak=coefficient_peak, input_elements=inputs, output_elements=4,
        activation_elements=activations,
    )
    integer, fractional, lanes, lut_entries = gowin.automatic_parameters(profile, 0.001, 0.001)
    assert (integer, fractional, lanes, lut_entries) == expected
    assert gowin.automatic_parameters(profile, 0.0001, 0.001)[1::2] == (fractional + 4, 8192)
    cases = gowin.candidate_matrix(total_bits=integer + fractional, int_bits=integer, mac_lanes=lanes[:2])
    assert [case["mac_lanes"] for case in cases] == [1, *lanes[:2]]
    assert [case["total_bits"] for case in cases] == [12, integer + fractional, integer + fractional]


def test_dry_run_plans_stable_input_and_respects_overrides(tmp_path, monkeypatch, capsys):
    model = tmp_path / "unnamed.keras"
    model.touch()
    inputs = tmp_path / "frozen.json"
    write_json(inputs, [[1.0] * 256] * 100)
    runtime = tmp_path / "runtime.json"
    write_json(runtime, dict(
        eda_vendor="gowin", board_id="TangMega138K", odatix=sys.executable,
        **dict.fromkeys(("control_python", "python_mlp", "xvlog", "xelab", "simulator"), sys.executable),
    ))
    profile = dict(
        input_peak=355, layer_peaks={"layer": 240}, coefficient_peak=1,
        input_elements=256, output_elements=4, activation_elements=13000,
    )
    output = tmp_path / "run"

    def probe(_config, _runtime, scratch_parent):
        assert scratch_parent == output and scratch_parent.is_dir()
        return profile

    monkeypatch.setattr(gowin, "native_profile", probe)
    args = [
        "--model", str(model), "--inputs", str(inputs), "--runtime", str(runtime),
        "--output", str(output), "--dry-run",
    ]
    assert gowin.main(args) == 0
    plan = json.loads(capsys.readouterr().out.rsplit("DRY_RUN", 1)[0])
    assert plan["range_profile"] == profile
    assert plan["stable_input"] and plan["frame_ram"] and plan["samples"] == 100
    assert plan["matrix"] == gowin.candidate_matrix(total_bits=26, int_bits=10, mac_lanes=[1, 2])
    assert not output.exists()

    assert gowin.main(args + [
        "--total-bits", "24", "--int-bits", "8", "--mac-lanes", "1", "3", "--lut-entries", "1024",
    ]) == 0
    plan = json.loads(capsys.readouterr().out.rsplit("DRY_RUN", 1)[0])
    assert plan["lut_entries"] == 1024
    assert plan["matrix"] == gowin.candidate_matrix(mac_lanes=[1, 3])


def test_route_option_reaches_gowin_build(tmp_path, monkeypatch):
    from argparse import Namespace

    import gowin_workflow_audit as audit

    runtime = tmp_path / "runtime.json"
    write_json(runtime, {"control_python": sys.executable})
    configs = dict(
        runtime=str(runtime), model="model", inputs="inputs", weights=None,
        atol=0.001, rtol=0.001, route_option=1, min_candidates=2,
        matrix=gowin.candidate_matrix(),
    )
    monkeypatch.setattr(gowin, "plan", lambda _: configs)
    monkeypatch.setattr(gowin, "preflight_sources", lambda _: None)
    monkeypatch.setattr(audit, "screen", lambda *_: None)
    monkeypatch.setattr(audit, "write_report", lambda *_, **__: None)
    builds = []

    def run_stage(output, folder, stage, argv):
        if stage == "build":
            builds.append(argv)
            return 1
        assert stage in {"convert", "wrapper"}
        return 0

    monkeypatch.setattr(gowin, "run_stage", run_stage)
    output = tmp_path / "run"
    assert gowin.execute(Namespace(output=output, dry_run=False, skip_board=False)) == "PARTIAL"
    assert [argv[-2:] for argv in builds] == [["--route-option", 1]] * 3
    assert json.loads((output / "plan.json").read_text())["route_option"] == 1


def test_zero_tolerances_and_all_six_pairs():
    levels = {key: [[0.0]] for key in ("G1", "G2", "G3", "G4")}
    assert compare_levels(levels, 0, 0)["pass"]
    levels["G4"] = [[0.0001]]
    result = compare_levels(levels, 0, 0)
    assert len(result["pairs"]) == 6 and not result["pass"]
    assert result["pairs"]["G1-G4"]["violations"] == 1


def test_g2_stops_and_report_has_playbook_fields(tmp_path, monkeypatch):
    from argparse import Namespace

    cases = gowin.candidate_matrix()
    config = dict(
        matrix=cases,
        model="original.json",
        model_name="test",
        model_sha256="a",
        weights=None,
        weights_sha256=None,
        inputs_sha256="b",
        board="TangMega138K",
        runtime=str(tmp_path / "runtime.json"),
        min_candidates=2,
        dsp_cap=None,
        inputs="inputs.json",
        clock_mhz=100,
        atol=0.001,
        rtol=0.001,
    )
    write_json(Path(config["runtime"]), {"control_python": sys.executable})
    monkeypatch.setattr(gowin, "plan", lambda _: config)
    monkeypatch.setattr(gowin, "preflight_sources", lambda _: None)

    def stage(output, folder, name, argv):
        assert name == "convert"
        assert "--synthesis" not in argv
        assert folder.parent == output
        source = folder / "convert"
        for key in ("g1", "g2"):
            (source / key).mkdir(parents=True)
        np.save(source / "g1/reference.npy", np.zeros((256, 1)))
        np.save(source / "g2/fixed_reference.npy", np.ones((256, 1)))
        write_json(
            source / "g1/summary.json",
            dict(
                model_sha256={"original.json": "a"},
                inputs_sha256="b",
                verdict="PASS",
                samples=256,
            ),
        )
        write_json(
            source / "g2/summary.json", dict(verdict="REJECTED_G2", violations=256)
        )
        write_json(source / "summary.json", {"verdict": "REJECTED_G2"})
        write_json(folder / "convert.command.json", {"exit": 2})
        return 2

    monkeypatch.setattr(gowin, "run_stage", stage)
    output = tmp_path / "case"
    assert (
        gowin.execute(Namespace(output=output, dry_run=False, skip_board=False))
        == "FAILED"
    )
    result = json.loads((output / "report/deployment-report.json").read_text())
    assert result["candidates_rejected_early_gate"] == 3
    assert result["candidates_rejected_stages"] == ["g2"] * 3
    assert (
        result["candidates_eligible"]
        == result["wasted_synth_on_invalid_candidates"]
        == 0
    )
    assert result["schema_version"] == "rdtm-playbook-v1"
    playbook = (gowin.ROOT / "RDTM-EXPERIMENT-PLAYBOOK.zh-CN.md").read_text(
        encoding="utf-8"
    )
    schema = json.loads(
        playbook.split("### B.3", 1)[1].split("```json", 1)[1].split("```")[0]
    )
    assert set(schema) <= result.keys()
    assert not any(output.glob("*/board"))
    write_json(output / "candidate-01/build.command.json", {"exit": 0})
    with pytest.raises(ValueError, match="rejected candidate reached"):
        write_report(output, config, [], None, "FAILED")


@pytest.mark.parametrize("remove", [False, True])
def test_finalize_refuses_changed_or_missing_uart_evidence(tmp_path, remove):
    raw = tmp_path / "events.jsonl"
    raw.write_text("raw", encoding="utf-8")
    seal(tmp_path)
    if remove:
        raw.unlink()
    else:
        raw.write_text("modified", encoding="utf-8")
    with pytest.raises(ValueError, match="missing, added or changed"):
        finalize(tmp_path)
    assert not (tmp_path / "report").exists()


def test_finalize_refuses_changed_original(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    model = tmp_path / "model"
    model.write_bytes(b"original")
    write_json(
        output / "plan.json",
        {
            "model": str(model),
            "model_sha256": file_digest(model),
            "weights": None,
            "inputs": None,
            "runtime": None,
        },
    )
    seal(output)
    model.write_bytes(b"changed")
    with pytest.raises(ValueError, match="original model changed"):
        finalize(output)


def test_native_odatix_pareto(tmp_path):
    runtime = json.loads((gowin.ROOT / "runtime-gowin.json").read_text())
    py = Path(runtime["odatix"]).with_name("python.exe")
    source, result = tmp_path / "input.json", tmp_path / "result.json"
    write_json(
        source,
        [
            dict(id=identifier, g4_latency_cycles_median=cycles, dsp_18x18_equiv=dsp)
            for identifier, cycles, dsp in [
                ("small", 20, 2),
                ("fast", 9, 8),
                ("dominated", 25, 8),
            ]
        ],
    )
    subprocess.run([py, gowin.__file__, "--native-rank", source, result], check=True)
    data = json.loads(result.read_text())
    assert data["odatix_version"] == "4.0.0"
    assert data["method"] == "odatix.dse.objectives.non_dominated_sort"
    assert set(data["fronts"][0]) == {"small", "fast"}
    assert data["fronts"][1] == ["dominated"]


def test_workflow_dispatch_board_compatibility(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime.json"
    write_json(runtime, {"eda_vendor": "xilinx"})
    argv = ["--runtime", str(runtime), "--model", "model.keras", "--dry-run"]
    assert dispatch_gowin(argv) is None
    write_json(runtime, {"part": "xc7a200t"})
    assert dispatch_gowin(argv) is None
    write_json(runtime, {"eda_vendor": "gowin"})
    seen = []
    monkeypatch.setattr(gowin, "main", lambda args: seen.extend(args) or 0)
    assert dispatch_gowin(argv) == 0
    assert seen == argv


def test_screen_rejects_truncated_variable_batch(tmp_path):
    from gowin_workflow_audit import screen

    folder = tmp_path / "candidate-01"
    source = folder / "convert"
    config = dict(model="m", model_sha256="a", weights=None, inputs_sha256="b",
                  samples=100, atol=0.001, rtol=0.001)
    for level in ("g1", "g2"):
        (source / level).mkdir(parents=True)
    write_json(folder / "convert.command.json", {"exit": 2})
    write_json(source / "summary.json", {"verdict": "REJECTED_G2"})
    write_json(source / "g1/summary.json", dict(model_sha256={"m": "a"},
               inputs_sha256="b", samples=100, verdict="PASS"))
    write_json(source / "g2/summary.json", dict(violations=100, verdict="REJECTED_G2"))
    for count in (100, 99):
        np.save(source / "g1/reference.npy", np.zeros((count, 1)))
        np.save(source / "g2/fixed_reference.npy", np.ones((count, 1)))
        if count == 100:
            assert screen(folder, config) == "g2"
        else:
            with pytest.raises(ValueError):
                screen(folder, config)
