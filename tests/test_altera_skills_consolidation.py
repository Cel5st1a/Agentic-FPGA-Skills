"""Offline contracts for prompt-to-deployment preparation, continuation, and reporting."""

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

SKILLS = Path(__file__).resolve().parents[1]
ROOT = SKILLS.parents[1]
sys.path[:0] = [str(SKILLS / "scripts/line"), str(SKILLS / "workflow-memory/scripts")]

import altera_workflow as workflow  # noqa: E402
import generate_report as reports  # noqa: E402
import prepare_task as prep  # noqa: E402
import record_workflow as memory  # noqa: E402
import run_altera_candidate as candidate  # noqa: E402
from run_altera_uart import default_smoke_indices, run_uart_audit  # noqa: E402
from workflow_verify import compare_levels  # noqa: E402

STARTER = ROOT / "starter-models"
MODEL = STARTER / "k1/original/KERAS_1layer.json"
RUNTIME = SKILLS / "board-profiles/DE25Nano/runtime-altera-local.json"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def args(tmp_path, *extra, inputs=None, model=MODEL):
    inputs = inputs or write(tmp_path / "input.json", [[0.125] * 10, [0.75] * 10])
    return prep.parser().parse_args([
        "--model", str(model), "--inputs", str(inputs), "--board", "DE25Nano",
        "--atol", "0", "--rtol", "0", "--output", str(tmp_path / "prepared"), *extra,
    ])


@pytest.mark.parametrize(("file", "frontend", "interpreter", "spatial"), [
    ("k1/original/KERAS_1layer.json", "keras_json_weights", "python_k1", False),
    ("qkeras_mnist_dense/original/qkeras_mnist_dense.json", "qkeras_json_weights", "python_qkeras", False),
    ("autoencoder_conv2d/original/keras_model.h5", "keras_h5", "python_k1", True),
    ("fullkit_ours_encoder/original/encoder.h5", "keras_h5", "python_mlp", False),
    ("mlp/original/encoder.keras", "keras_archive", "python_mlp", False),
    ("three_layer_keras_onnx/original/three_layer_keras.onnx", "onnx", "python_onnx", False),
    ("branched_qonnx/original/branched_small_ch_last.onnx", "onnx", "python_onnx", True),
])
def test_prepare_seven_frontends(tmp_path, file, frontend, interpreter, spatial):
    model = STARTER / file
    # Exercise actual standalone H5 metadata for both major versions.
    if model.suffix == ".h5":
        with h5py.File(model, "r") as h5:
            major = prep.fixed.keras_h5_metadata(h5)[0][0]
        assert major == ("2" if interpreter == "python_k1" else "3")
    found = prep.model_metadata(model)
    assert found[:2] == (frontend, interpreter)
    shape, output_shape = found[3:5]
    assert (len(shape) > 1) is spatial
    values = np.full((2, *shape), np.float32(0.13))
    data = tmp_path / "data.npz"
    np.savez(data, custom=values, outputs=np.zeros((2, *(output_shape or (1,)))))
    options = args(tmp_path, "--inputs-key", "custom", "--reference", str(data),
                   "--reference-key", "outputs", "--no-fresh-g1", "--samples", "1",
                   inputs=data, model=model)
    meta = prep.prepare(options, memory_dir=tmp_path / "cold")
    assert meta["interpreter_key"] == interpreter
    assert meta["source_sha256"][str(data)] == candidate.digest(data)
    assert not meta["fresh_g1"]
    assert candidate.read_json(options.output / "inputs.json") == values[:1].tolist()
    assert not list(options.output.glob("candidate-*/"))


@pytest.mark.parametrize("extension", ["json", "npy", "npz"])
def test_numeric_input_formats(tmp_path, extension):
    data = np.asarray([[0.13, 0.5], [0.0, -1]], dtype=np.float32)
    path = tmp_path / f"input.{extension}"
    if extension == "json":
        write(path, {"inputs": data.tolist()})
    elif extension == "npy":
        np.save(path, data)
    else:
        np.savez(path, inputs=data)
    np.testing.assert_array_equal(prep.load_tensor(path, "inputs"), data)


@pytest.mark.parametrize(("data", "message"), [
    ([[float("nan")] * 10], "non-finite"), ([[float("inf")] * 10], "non-finite"),
    ([[]], "nonempty"), ([[1, 2]], "differs from model input shape"),
    ([[1], [1, 2]], "inhomogeneous"), ([["0.5"] * 10], "numeric"),
])
def test_reject_inputs(tmp_path, data, message):
    options = args(tmp_path, inputs=write(tmp_path / "bad.json", data))
    with pytest.raises(ValueError, match=message):
        prep.prepare(options)
    assert not options.output.exists()


def test_npz_missing_key_and_pickle_protection(tmp_path):
    path = tmp_path / "input.npz"
    np.savez(path, objects=np.array([[object()]], dtype=object))
    with pytest.raises(ValueError, match="missing key"):
        prep.load_tensor(path, "inputs")
    with pytest.raises(ValueError, match="allow_pickle=False"):
        prep.load_tensor(path, "objects")


def test_weights_companion_fail_closed(tmp_path):
    file = tmp_path / MODEL.name
    file.write_bytes(MODEL.read_bytes())
    with pytest.raises(ValueError, match="missing"):
        prep.model_metadata(file)
    for name in ("one.h5", "two.h5"):
        (tmp_path / name).touch()
    with pytest.raises(ValueError, match="ambiguous"):
        prep.model_metadata(file)


def test_fresh_reference_checked_and_frozen(tmp_path):
    reference = write(tmp_path / "given.json", [[0.4], [0.5]])
    results = np.array([[0.4], [0.5 + 2e-4]])
    options = args(tmp_path, "--reference", str(reference))
    with pytest.raises(ValueError, match="differs from fresh G1"):
        prep.prepare(options, fresh_runner=lambda *unused: results)
    meta = candidate.read_json(options.output / "prepared-meta.json")
    assert meta["reference_cross_check"]["status"] == "FAIL"
    assert not (options.output / "deployment.yaml").exists()
    results[1, 0] = 0.5 + 1e-5
    options.output = tmp_path / "match"
    meta = prep.prepare(options, fresh_runner=lambda *unused: results)
    assert meta["reference_cross_check"]["status"] == "PASS"
    assert candidate.read_json(options.output / "original-python-output.json") == results.tolist()


@pytest.mark.parametrize(("option", "message"), [
    (("--clock-mhz", "125"), "100 MHz supported"), (("--atol", "nan"), "finite and nonnegative"),
    (("--rtol", "-1"), "finite and nonnegative"), (("--max-candidates", "1"), "two distinct"),
    (("--dsp-cap", "0"), "dsp_cap"), (("--max-cycles", "0"), "max_cycles"),
    (("--max-resource-fraction", "0"), "resource_fraction_max"),
])
def test_requirements_rejected_before_output(tmp_path, option, message):
    options = args(tmp_path, *option)
    with pytest.raises(ValueError, match=message):
        prep.prepare(options)
    assert not options.output.exists()


def test_memory_priors_and_bounded_cold_cases(tmp_path):
    reference = write(tmp_path / "reference.json", [[0.4], [0.5]])
    options = args(tmp_path, "--reference", str(reference), "--no-fresh-g1", "--max-candidates", "2")
    memory_dir = tmp_path / "memory"
    write(memory_dir / "matching.json", {
        "board": "DE25Nano", "status": "success", "project": "matched K1",
        "model": {"frontend": "keras_json_weights", "type": "MLP", "input_shape": [10],
                  "precision": "ap_fixed<18,5>", "reuse_factor": 2, "activation": "sigmoid"},
        "results": {"hardware_verified": True},
        "measured": {"candidates": [{"run_dir": "runs/stale", "dsp": 10, "adapter_cycles": 20}]},
    })
    prep.prepare(options, memory_dir=memory_dir)
    cases = candidate.read_json(options.output / "cases.json")
    assert "matched K1" in cases[0]["rationale"]
    assert len(cases) == 2
    assert len({(c["precision"], c["reuse_factor"]) for c in cases}) == 2
    assert not any("run_dir" in c for c in cases)
    contract = yaml.safe_load((options.output / "deployment.yaml").read_text(encoding="utf-8"))
    assert contract["constraints"] == {"resource_fraction_max": 1.0}
    for _ in range(2):
        options.output = options.output.with_name(options.output.name + "-cold")
        options.dsp_cap = 9
        prep.prepare(options, memory_dir=memory_dir)
        cold = candidate.read_json(options.output / "cases.json")
        assert all("matched K1" not in c["rationale"] for c in cold)
        if options.output.name == "prepared-cold":
            saved = cold
        else:
            assert saved == cold


@pytest.mark.parametrize(("atol", "rtol", "passes"), [(0, 0, False), (0, 0.02, True), (0.02, 0, True)])
def test_comparator_and_forwarded_tolerances(tmp_path, atol, rtol, passes):
    levels = dict(G1=[[1.0]], G2=[[1.01]], G3=[[1.01]], G4=[[1.01]])
    comparison = compare_levels(levels, atol=atol, rtol=rtol)
    assert comparison["pass"] is passes
    if not passes:
        assert comparison["pairs"]["G1-G2"]["max_tolerance_ratio"] is None
        assert comparison["pairs"]["G1-G2"]["first_differences"][0]["sample"] == 0
    assert compare_levels({key: [[0.0]] for key in levels}, atol=0, rtol=0)["pass"]
    options = args(tmp_path, "--atol", str(atol), "--rtol", str(rtol),
                   "--dsp-cap", "100", "--max-cycles", "20",
                   "--reference", str(write(tmp_path / "reference.json", [[0], [0]])), "--no-fresh-g1")
    prep.prepare(options, memory_dir=tmp_path / "cold")
    plan = candidate.build_plan(candidate.parser().parse_args([
        "--deployment", str(options.output / "deployment.yaml"), "--run-dir", str(tmp_path / "run"),
        "--runtime", str(RUNTIME), "--plan-only",
    ]))
    for stage in ("g2", "g4"):
        command = plan["commands"][stage]
        assert float(command[command.index("--atol") + 1]) == atol
        assert float(command[command.index("--rtol") + 1]) == rtol
    quartus = plan["commands"]["quartus"]
    assert quartus[quartus.index("--dsp-cap") + 1] == "100"
    assert plan["contract"]["constraints"]["max_cycles"] == 20


@pytest.mark.parametrize(("count", "indices"), [(1, (0,)), (10, (0, 9)), (256, (39, 45))])
def test_smoke_indices(tmp_path, count, indices):
    from test_program_quartus_and_uart import _build_response_frame, _k1_wrapper_file

    assert default_smoke_indices(count) == indices
    wrapper, geometry = _k1_wrapper_file(tmp_path)
    inputs = write(tmp_path / "inputs.json", [[0.0] * 10] * count)
    reference = write(tmp_path / "reference.json", [[0.0]] * count)
    codes = write(tmp_path / "codes.json", {"codes": [[0]] * count})

    def exchange(request, _length):
        sequence = int.from_bytes(request[2:4], "little")
        return _build_response_frame(sequence, 2, 0, geometry)

    report = run_uart_audit(wrapper_path=wrapper, inputs_path=inputs, g1_reference_path=reference,
                            g3_codes_path=codes, output_dir=tmp_path / "capture", atol=0.0, rtol=0.0,
                            port="mock-exchange", exchange_fn=exchange)
    assert report["status"] == "PASSED"
    assert report["smoke"]["indices"] == list(indices)
    assert report["full_sweep"]["received_samples"] == count
    assert report["hardware_verified"] is False


def test_explicit_limits_and_missing_cycles():
    fit = "Logic utilization (in ALMs) : 10 / 46,800\nTotal RAM Blocks : 10 / 358\nTotal DSP Blocks : 20 / 376"
    assert workflow.quartus.parse_fitter_resources(fit, dsp_cap=20)["status"] == "PASS"
    resources = workflow.quartus.parse_fitter_resources(fit, dsp_cap=19)
    assert resources["status"] == "FAIL"
    assert "explicit DSP count limit 19" in str(resources["violations"])
    candidate.require_cycle_limit(20, adapter_cycles=20)
    with pytest.raises(ValueError, match="max_cycles=20"):
        candidate.require_cycle_limit(20, adapter_cycles=21)
    with pytest.raises(ValueError, match="max_cycles=20"):
        candidate.require_cycle_limit(20, core_cycles=None)


def test_cycle_limit_uses_raw_questa_trace(tmp_path):
    trace = tmp_path / "p3-sim-questa/batch-01/cycles.txt"
    trace.parent.mkdir(parents=True)
    trace.write_text("19\n21\n", encoding="utf-8")
    evidence = {"cycles": {"max": 21, "per_sample": [19, 21], "samples": 2},
                "batches": [{"label": "batch-01", "index": 1, "samples": 2}]}
    assert candidate.measured_core_max(tmp_path, evidence) == 21
    evidence["cycles"]["max"] = 19
    with pytest.raises(ValueError, match="raw core cycle trace"):
        candidate.measured_core_max(tmp_path, evidence)


@pytest.mark.parametrize(("duplicate", "passed"), [(False, True), (True, False)])
def test_continues_after_g2_failure(tmp_path, monkeypatch, duplicate, passed):
    calls = []
    cases = write(tmp_path / "cases.json", [
        dict(id=f"c{i}", precision="ap_fixed<18,5>", reuse_factor=i) for i in (1, 2, 3)
    ])
    runtime = write(tmp_path / "runtime.json", {})
    output = tmp_path / "workflow"
    deployment = STARTER / "k1/deployment.de25nano.yaml"

    def runner(argv):
        path = Path(argv[argv.index("--run-dir") + 1])
        stages = argv[argv.index("--stages") + 1].split(",")
        calls.append((path.name, stages))
        status = "COMPLETED"
        if stages == candidate.STAGES[:4]:
            if path.name == "c1":
                write(path / "candidate-result.json", dict(status="FAILED", failed_stage="g2"))
                return 2
            firmware = path / "p2-convert/firmware/defines.h"
            firmware.parent.mkdir(parents=True)
            firmware.write_text("same" if duplicate else path.name, encoding="utf-8")
        live = "g4" in stages
        if live:
            assert (output / ".eda.lock.bench").exists()
        write(path / "candidate-result.json", dict(status=status, stages=candidate.STAGES if live else stages,
                                                   hardware_verified=live))
        return 0

    def verify(case, *_args, **_kwargs):
        return dict(id=case["id"], hardware_verified=True,
                    effective_sha256=workflow.effective_firmware(Path(case["run_dir"]))[0])

    def finalize(path):
        state = candidate.read_json(path / "workflow.json")
        state["status"] = "PASS"
        return state

    monkeypatch.setattr(workflow, "verify_candidate", verify)
    monkeypatch.setattr(workflow, "native_ranking", lambda *_: None)
    monkeypatch.setattr(workflow, "finalize_altera_workflow", finalize)
    def run():
        return workflow.run_altera_workflow(deployment, cases, runtime, output, execute=True, candidate_runner=runner)
    if passed:
        assert run()["status"] == "PASS"
    else:
        with pytest.raises(ValueError, match="two distinct"):
            run()
    state = candidate.read_json(output / "workflow.json")
    assert state["failures"][0]["candidate"] == "c1"
    assert "g2" in state["failures"][0]["error"]
    assert all(stages == candidate.STAGES[:4] for _, stages in calls[:3])
    assert [key for key, stages in calls if "g4" in stages] == (["c2", "c3"] if passed else ["c2"])


@pytest.mark.parametrize(("status", "expected"), [("FAILED", "FAILED"), ("COMPLETED", "PARTIAL")])
def test_report_missing_measurements_remain_null(tmp_path, status, expected):
    run = tmp_path / "candidate"
    write(run / "candidate-result.json", dict(status=status, hardware_verified=False, stages=["g1"]))
    output = tmp_path / "report"
    assert reports.main(["--run", str(run), "--output", str(output)]) == 0
    payload = candidate.read_json(output / "deployment-report.json")
    assert payload["verdict"] == expected
    item = payload["candidates"][0]
    assert item["core_cycles"] is None
    assert item["uart"]["timeouts"] is None
    assert item["numerical"]["G1-G4"]["mismatches"] is None
    assert "unknown" in (output / "deployment-report.md").read_text(encoding="utf-8")
    assert reports.main(["--run", str(run), "--output", str(output), "--record-memory"]) == 2
    assert memory.main(["--run", str(run)]) == 2


def test_report_live_archive_idempotence_and_hash_tamper(tmp_path, monkeypatch):
    import shutil

    # Archive evidence structure with an injected offline verifier for the positive path.
    run = tmp_path / "run"
    reference = write(run / "g1.json", [[0.0]])
    fresh = run / "g1/reference.npy"
    fresh.parent.mkdir()
    np.save(fresh, [[0.0]], allow_pickle=False)
    write(run / "g1/reference.json",
          {"reference": candidate.digest(fresh), "source_sha256": {str(reference): candidate.digest(reference)}})
    contract = dict(board="DE25Nano", precision="ap_fixed<18,5>", reuse_factor=1,
                    model=dict(frontend="keras_json_weights", input_shape=[1, 10]),
                    verification=dict(references=reference.name, samples=1))
    (run / "deployment.yaml").write_text(yaml.safe_dump(contract), encoding="utf-8")
    write(run / "candidate-result.json", dict(status="COMPLETED", hardware_verified=True, stages=candidate.STAGES))
    sof = run / "p4-quartus-board/output_files/top.sof"
    sof.parent.mkdir(parents=True)
    sof.write_bytes(b"offline evidence")
    sha = candidate.digest(sof)
    (sof.parents[1] / "SHA256SUMS.txt").write_text(f"{sha}  output_files/top.sof\n", encoding="utf-8")
    program = write(run / "hardware-program/summary.json", dict(jtag_mode="volatile_sof_only",
                    program=dict(dry_run=False), sof=dict(sha256=sha, sha256_verified=True)))
    events = write(run / "hardware-uart-g4/events.jsonl", {"sample": 0})
    write(run / "evidence/g3-evidence.json", dict(stability=dict(outputs_bit_identical=True, cycles_identical=True, runs=2)))
    write(run / "hardware-uart-g4/g4-audit.json", dict(status="PASSED", hardware_verified=True, port="fixture-port",
          numerical_verdict="G4_PASSED", smoke=dict(status="PASS"),
          full_sweep=dict(received_samples=1, requested_samples=1, timeouts=0, bad_frames=0, retries=0,
                          events_jsonl_sha256=candidate.digest(events)),
          provenance=dict(program_summary=dict(sha256=candidate.digest(program))),
          gates=dict(G4_vs_G3=dict(bit_exact=True))))
    comparison = compare_levels({level: [[0]] for level in ("G1", "G2", "G3", "G4")})
    monkeypatch.setattr(reports, "verify_candidate", lambda *_: dict(
        effective_sha256="effective", core_cycles=2, adapter_cycles=3, comparison=comparison))
    out = tmp_path / "memory"
    report = reports.build_report(run)
    assert report["verdict"] == "PASS"
    assert report["selected"] == "run"
    first = memory.record_altera(run, out)
    assert memory.record_altera(run, out) == first
    assert list(out.glob("*.json")) == [first]
    other = tmp_path / "other"
    shutil.copytree(run, other)
    assert memory.record_altera(other, out) != first
    sof.write_bytes(b"replaced")
    report = reports.build_report(run)
    assert report["verdict"] == "FAILED"
    assert report["candidates"][0]["bitstream"]["matches"] is False
    assert not report["hardware_verified"]
    with pytest.raises(ValueError, match="finalized live-hardware"):
        memory.record_altera(run, out)
