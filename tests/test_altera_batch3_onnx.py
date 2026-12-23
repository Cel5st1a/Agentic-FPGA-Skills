"""Batch 3B control-host checks using the stdlib ONNX reader."""

import builtins
import hashlib
import struct
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

SKILLS = Path(__file__).resolve().parents[1]
ROOT = SKILLS.parents[1]
MODEL = ROOT / "starter-models/three_layer_keras_onnx"
DEPLOYMENT = MODEL / "deployment.de25nano.yaml"
ONNX = MODEL / "original/three_layer_keras.onnx"
INPUTS = MODEL / "verification/inputs.json"
FROZEN = MODEL / "verification/original-python-output.json"
RUNTIME = SKILLS / "board-profiles/DE25Nano/runtime-altera-local.json"
DENSE = ["Dense__class__keras_layers_core_Dense__" + i for i in ("", "1", "2", "3")]

sys.path.insert(0, str(SKILLS / "altera-hls-convert/scripts"))
sys.path.insert(0, str(SKILLS / "scripts/line"))
import altera_onnx as wire  # noqa: E402
import altera_workflow as workflow  # noqa: E402
import run_altera_candidate as candidate  # noqa: E402

fixed = candidate.fixed


@pytest.fixture(autouse=True)
def without_onnx(monkeypatch):
    original_import = builtins.__import__

    def control_import(name, *args, **kwargs):
        if name.split(".")[0] in {"onnx", "onnxruntime", "hls4ml"}:
            raise ModuleNotFoundError(name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", control_import)


def test_starter_protobuf_graph_and_coefficients():
    graph = wire.read_graph(ONNX)
    assert graph.opset == 9
    assert {k: v for k, v in graph.inputs.items() if k not in graph.initializers} == {"input_1_0": (1, 16)}
    assert graph.outputs == {"output_softmax_Softmax_01": (1, 5)}
    assert [n.op for n in graph.nodes] == ["MatMul", "Add", "Relu"] * 3 + ["MatMul", "Add", "Softmax"]
    assert graph.nodes[-1].attributes == {"axis": 1}
    specs, shape, output, weights = fixed.parse_onnx_model(ONNX)
    assert (shape, output) == ((16,), (5,))
    assert [s.name for s in specs] == [
        DENSE[0], "Relu", DENSE[1], "Relu1", DENSE[2], "Relu2", DENSE[3], "Softmax",
    ]
    assert [s.units for s in specs if s.class_name == "Dense"] == [64, 32, 32, 5]
    assert [tensor.shape for tensor, _ in weights.values()] == [(16, 64), (64, 32), (32, 32), (32, 5)]
    assert [tensor.shape for _, tensor in weights.values()] == [(64,), (32,), (32,), (5,)]
    coeffs = b"".join(struct.pack(f"<{len(t.values)}f", *t.values)
                      for pair in weights.values() for t in pair)
    assert hashlib.sha256(coeffs).hexdigest() == "4db3e33688c009247efa844acc2502bb3d23fd2e1ebabfa0c5808594e06b3818"


def encode_varint(number):
    result = bytearray()
    while number > 127:
        result.append((number & 127) | 128)
        number >>= 7
    result.append(number)
    return bytes(result)


def integer(field, value):
    return encode_varint(field << 3) + encode_varint(value % 2**64)


def message(field, value):
    if isinstance(value, str):
        value = value.encode()
    return encode_varint((field << 3) | 2) + encode_varint(len(value)) + value


def shape_info(name, shape):
    dims = b"".join(message(1, integer(1, dim)) for dim in shape)
    return message(1, name) + message(2, message(1, integer(1, 1) + message(2, dims)))


def operator(name, op, inputs, outputs, attrs=b""):
    return (b"".join(message(1, name) for name in inputs) + b"".join(message(2, name) for name in outputs)
            + message(3, name) + message(4, op) + attrs)


def scalar_int(name, value):
    return message(5, message(1, name) + integer(3, value) + integer(20, 2))


def scalar_float(name, value):
    payload = message(1, name) + b"\x15" + struct.pack("<f", value) + integer(20, 1)
    return message(5, payload)


def tiny_onnx(*, axis=-1, bias_suffix=b"", dropout_inputs=("gemm",), output_shape=(1, 3)):
    kernel = (message(1, b"\x03\x02") + integer(2, 1) + message(8, "kernel")
              + message(9, struct.pack("<6f", 1, 2, 3, 4, 5, 6)))
    bias = (integer(1, 3) + integer(2, 1) + message(8, "bias")
            + b"\x25" + struct.pack("<f", 1) + message(4, struct.pack("<2f", 2, 3)) + bias_suffix)
    gemm = operator("0.fc", "Gemm", ["x", "kernel", "bias"], ["gemm"],
                    scalar_int("transB", 1) + scalar_float("alpha", 0.5) + scalar_float("beta", 2))
    identity = operator("identity", "Identity", ["drop"], ["identity"])
    dropout = operator("drop", "Dropout", dropout_inputs, ["drop", ""])
    softmax = operator("soft.max", "Softmax", ["identity"], ["y"], scalar_int("axis", axis))
    graph = (b"".join(message(1, node) for node in (gemm, dropout, identity, softmax))
             + message(5, kernel) + message(5, bias)
             + message(11, shape_info("x", (1, 2))) + message(12, shape_info("y", output_shape)))
    return integer(1, 7) + message(8, integer(2, 12)) + message(7, graph)


def test_gemm_raw_and_packed_float32_with_passthroughs(tmp_path):
    path = tmp_path / "tiny.onnx"
    path.write_bytes(tiny_onnx())
    specs, shape, output, weights = fixed.parse_onnx_model(path)
    assert (shape, output) == ((2,), (3,))
    assert [(s.name, s.activation) for s in specs] == [("Dense_matmul0_fc", "linear"), ("soft_max", "softmax")]
    kernel, bias = weights["Dense_matmul0_fc"]
    assert kernel.shape == (2, 3)
    assert kernel.values == (0.5, 1.5, 2.5, 1.0, 2.0, 3.0)
    assert bias.values == (2.0, 4.0, 6.0)


@pytest.mark.parametrize(("payload", "reason"), [
    (b"\x08\x80", "truncated protobuf varint"),
    (b"\x08" + b"\xff" * 10, "overflows 64 bits"),
    (b"\x3a\x05\x08", "truncated protobuf field"),
    (tiny_onnx(axis=0), "feature axis"),
    (tiny_onnx(bias_suffix=integer(14, 1)), "external"),
    (tiny_onnx(bias_suffix=message(9, b"\x00" * 12)), "exactly one data encoding"),
    (tiny_onnx(dropout_inputs=("gemm", "", "training_mode")), "one inference input"),
    (tiny_onnx(output_shape=(1, 4)), "output does not match"),
])
def test_unsupported_or_corrupt_onnx_fails_closed(tmp_path, payload, reason):
    path = tmp_path / "bad.onnx"
    path.write_bytes(payload)
    with pytest.raises(fixed.FixedReferenceError, match=reason) as error:
        fixed.parse_onnx_model(path)
    assert error.value.code == "ONNX_MODEL_INVALID"


def test_precision_overrides_bind_to_emitted_names():
    specs, shape, _, weights = fixed.parse_onnx_model(ONNX)
    cfg = yaml.safe_load(DEPLOYMENT.read_text())
    named = cfg["hls_config"]["LayerName"]
    named[DENSE[0]]["Precision"] = {"weight": "ap_fixed<18,5>", "accum": "ap_fixed<40,12>", "result": "ap_fixed<21,6>"}
    named["Relu"] = {"Precision": {"result": "ap_fixed<19,6>"}}
    fmt = fixed.FixedFormat(20, 6)
    layers, formats, lut = fixed.oneapi_batch_layers(specs, None, None, np, SimpleNamespace(), fmt, cfg, {},
                                                     shape, onnx_weights=weights)
    assert formats[DENSE[0]].format_text() == "ap_fixed<18,5>"
    assert layers[0][2].format_text() == "ap_fixed<21,6>"
    assert layers[0][3][1].format_text() == "ap_fixed<40,12>"
    assert layers[1][2].format_text() == "ap_fixed<19,6>"
    assert layers[-2][2] == fmt
    assert lut.to_dict()["table_size"] == 16384


@pytest.fixture
def g2_run(tmp_path):
    run = tmp_path / "run"
    assert fixed.main([
        "--onnx-model", str(ONNX), "--deployment", str(DEPLOYMENT),
        "--inputs", str(INPUTS), "--g1-reference", str(FROZEN), "--output", str(run / "g2"),
        "--precision", "ap_fixed<20,6>", "--expected-samples", "100",
    ]) == 0
    return run


def test_fixed_reference_compares_all_frozen_g1_rows(g2_run):
    report = candidate.read_json(g2_run / "g2/fixed-reference.json")
    codes = candidate.read_json(g2_run / "g2/g2-codes.json")
    comparison = report["g1_comparison"]
    assert comparison["status"] == "PASS"
    assert comparison["values"] == 500
    assert comparison["violations"] == 0
    assert comparison["max_abs_error"] == pytest.approx(0.0006902217864990234)
    assert report["model"]["weights"]["embedded"]
    assert codes["source"]["onnx_model_sha256"] == candidate.digest(ONNX)
    assert codes["softmax_lut"] == report["softmax_lut"]
    assert (codes["samples"], codes["columns"]) == (100, 5)


def test_plan_only_selects_onnx_environment_and_exact_rf_names(tmp_path):
    plan_path = tmp_path / "plan.json"
    with tempfile.TemporaryDirectory(dir=ROOT) as same_drive:
        run = Path(same_drive) / "candidate"
        assert candidate.main([
            "--deployment", str(DEPLOYMENT), "--runtime", str(RUNTIME), "--run-dir", str(run),
            "--plan-out", str(plan_path), "--plan-only", "--skip-hardware", "--layer-rf", DENSE[1] + "=32",
        ], runner=lambda _: pytest.fail("plan-only launched a subprocess")) == 0
        assert not run.exists()
    plan = candidate.read_json(plan_path)
    assert plan["interpreter_key"] == "python_onnx"
    assert plan["geometry"] == [16, 5, 20, 6]
    assert plan["contract"]["constraints"]["resource_fraction_max"] == 1.0
    assert plan["contract"]["hls_config"]["LayerName"][DENSE[1]]["ReuseFactor"] == 32
    assert plan["commands"]["g2"][-2:] == ["--onnx-model", candidate.wsl_path(ONNX)]
    assert plan["commands"]["g1"][0] == plan["commands"]["convert"][0] == plan["interpreter"]


@pytest.mark.parametrize("tamper", [False, True])
def test_finalize_replays_onnx_g2_and_fails_closed_without_g3(tmp_path, g2_run, tamper):
    firmware = g2_run / "p2-convert/project/src/firmware"
    firmware.mkdir(parents=True)
    (firmware / "defines.h").write_text("// G2-only fixture\n")
    output = tmp_path / "workflow"
    (output / "g1").mkdir(parents=True)
    folder = output / "onnx"
    folder.mkdir()
    rows = candidate.read_json(FROZEN)
    g2 = candidate.read_json(g2_run / "g2/fixed-reference.json")
    workflow.write_json(folder / "four-levels.json", {"G2": g2["outputs"]["values"]})
    g1 = output / "g1/reference.npy"
    np.save(g1, np.asarray(rows), allow_pickle=False)
    workflow.write_json(output / "g1/reference.json", {
        "sources": {str(path): candidate.digest(path) for path in (ONNX, INPUTS, FROZEN)},
        "reference": candidate.digest(g1),
    })
    workflow.write_json(output / "workflow.json", {
        "deployment": str(DEPLOYMENT),
        "cases": [{"id": "onnx", "run_dir": str(g2_run), "precision": "ap_fixed<20,6>"}],
    })
    if tamper:
        codes_path = g2_run / "g2/g2-codes.json"
        codes = candidate.read_json(codes_path)
        codes["codes"][0][0] += 1
        candidate.write_json(codes_path, codes)
    expected = "G2_FORGED_SUMMARY" if tamper else "G3_SOURCE_REPLACED"
    with pytest.raises(ValueError, match=expected):
        workflow.finalize_altera_workflow(output)
