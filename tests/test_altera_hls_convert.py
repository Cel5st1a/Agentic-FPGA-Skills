"""Offline tests for the Intel/Altera `altera-hls-convert` skill.

Everything here runs without EDA tools, without hls4ml and without TensorFlow:
the tests pin the fail-closed boundary plus the pure arithmetic/audit code.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SKILLS = Path(__file__).resolve().parents[1]
ROOT = SKILLS.parents[1]
STARTER_K1 = ROOT / "starter-models" / "k1"
K1_JSON = STARTER_K1 / "original" / "KERAS_1layer.json"
K1_H5 = STARTER_K1 / "original" / "KERAS_1layer_weights.h5"
K1_INPUTS = STARTER_K1 / "verification" / "inputs.json"
K1_G1 = STARTER_K1 / "verification" / "original-python-output.json"
K1_DEPLOYMENT = STARTER_K1 / "deployment.de25nano.template.yaml"
BOARD_PROFILE_TEMPLATE = ROOT / "templates" / "DE25Nano" / "board_profile.template.yaml"


def load_skill_script(name: str, filename: str):
    """Load a skill script under a unique module name.

    The shared `tests/` directory also exercises `scripts/line/fixed_reference.py`,
    so importing our script as plain `fixed_reference` would shadow that module.
    """
    path = SKILLS / "altera-hls-convert" / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


convert_altera = load_skill_script("altera_convert_skill", "convert_altera.py")
fixed_reference = load_skill_script("altera_fixed_reference_skill", "fixed_reference.py")
make_wrapper_json = load_skill_script(
    "altera_make_wrapper_json_skill", "make_wrapper_json.py"
)


def write_yaml(path: Path, payload: dict) -> Path:
    # JSON is valid YAML; this keeps the fixtures free of a YAML writer dependency.
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def deployment_payload(tmp: Path, **overrides) -> dict:
    payload = {
        "schema_version": 1,
        "model": {
            "frontend": "keras_json_weights",
            "path": str(K1_JSON),
            "associated_files": [str(K1_H5)],
            "input_shape": [256, 10],
        },
        "backend": "altera_sycl",
        "precision": "ap_fixed<24,8>",
        "reuse_factor": 2,
        "strategy": "Latency",
        "io_type": "io_parallel",
        "clock_period_ns": 10.0,
        "host_transport": {"baudrate": 115200},
        "verification": {"samples": 256, "atol": 0.001, "rtol": 0.001},
    }
    payload.update(overrides)
    return payload


def fake_hls4ml(requested_available: bool = True):
    """Return an importer whose hls4ml module exposes a controllable registry."""

    def get_backend(name):
        if name == "altera_sycl" and not requested_available:
            raise RuntimeError("backend 'altera_sycl' not found")
        return SimpleNamespace(name=name)

    backends = SimpleNamespace(
        get_backend_names=lambda: ["altera_sycl", "Vivado", "Vitis"],
        get_backend=get_backend,
    )
    module = SimpleNamespace(version="0.8.1", backends=backends)

    def importer(name: str):
        if name == "hls4ml":
            return module
        raise ModuleNotFoundError(name)

    return importer


def run_convert(tmp: Path, deployment: Path, importer=None, extra=()):
    output = tmp / "project"
    argv = [
        "--deployment",
        str(deployment),
        "--output",
        str(output),
        *extra,
    ]
    code = convert_altera.main(argv, importer=importer)
    evidence = json.loads((output.parent / "convert-evidence.json").read_text("utf-8"))
    return code, evidence, output


# --------------------------------------------------------------------------
# convert_altera.py: contract validation, backend probe, fail-closed reporting
# --------------------------------------------------------------------------


def test_validate_contract_missing_precision_is_named_refusal():
    payload = deployment_payload(Path("."))
    del payload["precision"]
    with pytest.raises(convert_altera.StructuredError) as error:
        convert_altera.validate_contract(payload)
    assert error.value.code == "CONFIG_INVALID"
    assert error.value.field == "precision"


def test_missing_hls4ml_is_unsupported_and_lists_no_backends(tmp_path):
    deployment = write_yaml(tmp_path / "deployment.yaml", deployment_payload(tmp_path))

    def raising_importer(name: str):
        raise ModuleNotFoundError(f"No module named {name!r}")

    code, evidence, output = run_convert(
        tmp_path, deployment, importer=raising_importer, extra=["--probe-only"]
    )
    assert code == 3
    assert evidence["status"] == "UNSUPPORTED"
    assert evidence["error_code"] == "HLS4ML_IMPORT_FAILED"
    assert evidence["backend"]["available_backends"] == []
    assert evidence["backend"]["requested"] == "altera_sycl"
    assert evidence["missing_evidence"]["python_module"] == "hls4ml"
    assert evidence["numerical_verdict"] == "NOT_EVALUATED_BY_THIS_SCRIPT"
    assert not output.exists()


def test_unavailable_altera_backend_reports_installed_backends(tmp_path):
    deployment = write_yaml(tmp_path / "deployment.yaml", deployment_payload(tmp_path))
    code, evidence, output = run_convert(
        tmp_path,
        deployment,
        importer=fake_hls4ml(requested_available=False),
        extra=["--probe-only"],
    )
    assert code == 3
    assert evidence["status"] == "UNSUPPORTED"
    assert evidence["error_code"] == "HLS4ML_BACKEND_UNAVAILABLE"
    available = evidence["backend"]["available_backends"]
    assert "Vivado" in available and "Vitis" in available
    assert "altera_sycl" not in available
    assert evidence["backend"]["hls4ml_version"] == "0.8.1"
    assert not output.exists()


def test_probe_only_reports_supported_without_converting(tmp_path):
    deployment = write_yaml(tmp_path / "deployment.yaml", deployment_payload(tmp_path))
    code, evidence, output = run_convert(
        tmp_path,
        deployment,
        importer=fake_hls4ml(requested_available=True),
        extra=["--probe-only"],
    )
    assert code == 0
    assert evidence["status"] == "SUPPORTED"
    assert evidence["backend"]["requested_available"] is True
    assert not output.exists()


def test_tbd_target_part_blocks_before_conversion(tmp_path):
    payload = deployment_payload(tmp_path, board_profile=str(BOARD_PROFILE_TEMPLATE))
    deployment = write_yaml(tmp_path / "deployment.yaml", payload)
    code, evidence, output = run_convert(
        tmp_path, deployment, importer=fake_hls4ml(requested_available=True)
    )
    assert code == 3
    assert evidence["status"] == "BLOCKED"
    assert evidence["error_code"] == "TARGET_PART_UNRESOLVED"
    assert evidence["failed_field"] == "board_profile.fpga.part"
    assert evidence["missing_evidence"]
    assert not output.exists()


def test_concrete_target_part_is_accepted(tmp_path):
    payload = deployment_payload(tmp_path, part="A5ED065BB32AE6SR0")
    deployment = write_yaml(tmp_path / "deployment.yaml", payload)
    part = convert_altera.resolve_target_part(payload, deployment)
    assert part["part"] == "A5ED065BB32AE6SR0"
    assert part["source"] == "deployment.part"


def test_missing_target_part_is_blocked(tmp_path):
    payload = deployment_payload(tmp_path)
    deployment = write_yaml(tmp_path / "deployment.yaml", payload)
    with pytest.raises(convert_altera.StructuredError) as error:
        convert_altera.resolve_target_part(payload, deployment)
    assert error.value.code == "TARGET_PART_MISSING"
    assert error.value.status == "BLOCKED"


def test_audit_config_reports_match_for_requested_effective(tmp_path):
    requested = {
        "precision": "ap_fixed<24,8>",
        "reuse_factor": 2,
        "strategy": "Latency",
        "io_type": "io_parallel",
        "backend": "altera_sycl",
        "layer_config": {
            "output_sigmoid_sigmoid": {
                "TableSize": 16384,
                "Precision": {"table": "ap_fixed<24,8>"},
            }
        },
    }
    effective = {
        "Model": {"Precision": {"default": "ap_fixed<24,8>"}, "ReuseFactor": 2,
                  "Strategy": "Latency"},
        "LayerName": {
            "output_sigmoid_sigmoid": {
                "TableSize": 16384,
                "Precision": {"table": "ap_fixed<24,8>"},
            }
        },
    }
    audit = convert_altera.audit_config(
        requested,
        effective,
        "typedef ap_fixed<24,8> model_default_t;\n",
        "#define TABLE_SIZE 16384\n",
    )
    assert audit["status"] == "MATCH"
    assert audit["precision"]["status"] == "MATCH"
    assert audit["sigmoid_lut"]["status"] == "MATCH"
    assert audit["sigmoid_lut"]["effective_table_sizes"] == {
        "output_sigmoid_sigmoid": 16384
    }
    assert audit["layers"][0]["precision_status"] == "MATCH"


def test_audit_config_flags_a_different_table_size():
    requested = {
        "precision": "ap_fixed<24,8>",
        "layer_config": {"output_sigmoid_sigmoid": {"TableSize": 16384}},
    }
    effective = {
        "Model": {"Precision": {"default": "ap_fixed<24,8>"}},
        "LayerName": {"output_sigmoid_sigmoid": {"TableSize": 8192}},
    }
    audit = convert_altera.audit_config(requested, effective, None, None)
    assert audit["sigmoid_lut"]["status"] == "DIFFERS"
    assert audit["status"] == "DIFFERS"


def test_audit_config_never_fills_missing_effective_values():
    requested = {"precision": "ap_fixed<24,8>", "layer_config": {}}
    audit = convert_altera.audit_config(requested, None, None, None)
    assert audit["precision"]["status"] == "NOT_OBSERVED"
    assert audit["status"] == "INCOMPLETE"
    assert audit["precision"]["generated_model_default_t"] is None


def test_build_hls_config_rejects_conflicting_top_level_reuse_factor():
    contract = {"hls_config": {"Model": {"ReuseFactor": 8}}}
    normalized = convert_altera.validate_contract(deployment_payload(Path(".")))
    template = {"Model": {"Precision": {"default": "ap_fixed<16,6>"}},
                "ClockUncertainty": 12.5}
    with pytest.raises(convert_altera.StructuredError) as error:
        convert_altera.build_hls_config(contract, normalized, template)
    assert error.value.code == "CONFIG_CONFLICT"


# --------------------------------------------------------------------------
# fixed_reference.py: quantisation, saturation, LUT bounds, G2 vs G1
# --------------------------------------------------------------------------


def test_fixed_format_truncation_rounding_and_saturation():
    trunc = fixed_reference.FixedFormat(8, 4, "trunc")
    assert trunc.to_code(0.96875) == 15
    assert trunc.to_code(0.999) == 15
    assert trunc.to_code(7.9) == 126
    assert trunc.to_code(8.0) == 127  # saturates at ap_fixed<8,4> max (7.9375)
    assert trunc.to_code(-8.0) == -128
    assert trunc.to_code(-8.5) == -128
    assert trunc.to_code(-0.1) == -2  # floor, the verified AP_TRN packer rule

    nearest = fixed_reference.FixedFormat(8, 4, "round")
    assert nearest.to_code(0.96875) == 16
    assert nearest.to_code(0.03125) == 1
    assert nearest.to_code(-0.03125) == 0
    assert nearest.to_code(8.0) == 127


def test_rescale_matches_declared_rounding_rule():
    assert fixed_reference.rescale(-1, 4, "trunc") == -1
    assert fixed_reference.rescale(-1, 4, "round") == 0
    assert fixed_reference.rescale(15, 4, "trunc") == 0
    assert fixed_reference.rescale(24, 4, "trunc") == 1
    assert fixed_reference.rescale(24, 4, "round") == 2


def test_sigmoid_lut_boundaries_clip_and_stay_monotonic():
    table_format = fixed_reference.FixedFormat(24, 8)
    values = fixed_reference.analytic_sigmoid_table(4, table_format, -8.0, 8.0)
    lut = fixed_reference.SigmoidLut(
        depth=4,
        table_format=table_format,
        x_min=-8.0,
        x_max=8.0,
        values=values,
        source="unit-test",
    )
    assert lut.lookup(-1e9) == values[0]
    assert lut.lookup(1e9) == values[-1]
    assert all(0.0 <= value <= 1.0 for value in values)
    assert list(values) == sorted(values)
    assert lut.to_dict()["index_rule"].startswith("index = clip(")


def test_sigmoid_lut_rejects_degenerate_depth():
    with pytest.raises(fixed_reference.FixedReferenceError) as error:
        fixed_reference.analytic_sigmoid_table(
            1, fixed_reference.FixedFormat(24, 8), -8.0, 8.0
        )
    assert error.value.code == "LUT_INVALID"


def test_k1_g2_reference_matches_g1_tolerance(tmp_path):
    output = tmp_path / "g2"
    code = fixed_reference.main([
        "--model-json", str(K1_JSON),
        "--weights-h5", str(K1_H5),
        "--inputs", str(K1_INPUTS),
        "--g1-reference", str(K1_G1),
        "--deployment", str(K1_DEPLOYMENT),
        "--precision", "ap_fixed<24,8>",
        "--sigmoid-lut-depth", "16384",
        "--output", str(output),
    ])
    assert code == 0
    report = json.loads((output / "fixed-reference.json").read_text("utf-8"))
    assert report["status"] == "PASS"
    assert report["inputs"]["samples"] == 256
    assert report["sigmoid_lut"]["depth"] == 16384
    assert report["g1_comparison"]["status"] == "PASS"
    assert report["g1_comparison"]["violations"] == 0
    assert report["g1_comparison"]["max_abs_error"] < 0.001
    codes = json.loads((output / "g2-codes.json").read_text("utf-8"))
    assert codes["format"]["total_bits"] == 24
    assert codes["format"]["integer_bits"] == 8
    assert len(codes["codes"]) == 256
    assert all(isinstance(value, int) for row in codes["codes"] for value in row)


def test_missing_numpy_h5py_is_a_blocked_report(tmp_path):
    output = tmp_path / "g2"

    def missing_dependencies():
        raise ImportError("No module named 'h5py'")

    code = fixed_reference.main(
        [
            "--model-json", str(K1_JSON),
            "--weights-h5", str(K1_H5),
            "--inputs", str(K1_INPUTS),
            "--output", str(output),
        ],
        dependency_loader=missing_dependencies,
    )
    assert code == 3
    report = json.loads((output / "fixed-reference.json").read_text("utf-8"))
    assert report["status"] == "BLOCKED"
    assert report["error_code"] == "DEPENDENCY_MISSING"
    assert "h5py" in report["missing_evidence"]["python_modules"]
    assert not (output / "g2-codes.json").exists()


def test_graph_parser_refuses_unsupported_layer(tmp_path):
    model = {
        "class_name": "Model",
        "config": {
            "input_layers": [["input_1", 0, 0]],
            "output_layers": [["conv", 0, 0]],
            "layers": [
                {"class_name": "InputLayer", "name": "input_1",
                 "config": {"batch_input_shape": [None, 2]}, "inbound_nodes": []},
                {"class_name": "Conv2D", "name": "conv",
                 "config": {"filters": 1, "activation": "linear"},
                 "inbound_nodes": [[["input_1", 0, 0, {}]]]},
            ],
        },
    }
    (tmp_path / "model.json").write_text(json.dumps(model), encoding="utf-8")
    with pytest.raises(fixed_reference.FixedReferenceError) as error:
        fixed_reference.parse_model_graph(model)
    assert error.value.code == "UNSUPPORTED_LAYER"


def write_toy_model(tmp_path: Path) -> tuple[Path, Path, Path]:
    import h5py
    import numpy as np

    model = {
        "class_name": "Model",
        "config": {
            "input_layers": [["input_1", 0, 0]],
            "output_layers": [["d2", 0, 0]],
            "layers": [
                {"class_name": "InputLayer", "name": "input_1",
                 "config": {"batch_input_shape": [None, 2]}, "inbound_nodes": []},
                {"class_name": "Dense", "name": "d1",
                 "config": {"units": 2, "activation": "relu"},
                 "inbound_nodes": [[["input_1", 0, 0, {}]]]},
                {"class_name": "Dense", "name": "d2",
                 "config": {"units": 1, "activation": "sigmoid"},
                 "inbound_nodes": [[["d1", 0, 0, {}]]]},
            ],
        },
    }
    model_path = tmp_path / "toy.json"
    model_path.write_text(json.dumps(model), encoding="utf-8")
    weights_path = tmp_path / "toy_weights.h5"
    with h5py.File(weights_path, "w") as handle:
        handle.attrs["layer_names"] = np.array([b"d1", b"d2"])
        d1 = handle.create_group("d1").create_group("d1")
        d1.create_dataset("kernel:0", data=np.array([[1.0, -1.0], [0.5, 2.0]]))
        d1.create_dataset("bias:0", data=np.array([0.25, -0.25]))
        d2 = handle.create_group("d2").create_group("d2")
        d2.create_dataset("kernel:0", data=np.array([[1.0], [2.0]]))
        d2.create_dataset("bias:0", data=np.array([0.0]))
    inputs_path = tmp_path / "inputs.json"
    inputs_path.write_text(json.dumps([[0.5, -0.5]]), encoding="utf-8")
    return model_path, weights_path, inputs_path


def test_toy_model_g2_matches_hand_computation(tmp_path):
    model_path, weights_path, inputs_path = write_toy_model(tmp_path)
    output = tmp_path / "g2"
    code = fixed_reference.main([
        "--model-json", str(model_path),
        "--weights-h5", str(weights_path),
        "--inputs", str(inputs_path),
        "--precision", "ap_fixed<16,6>",
        "--sigmoid-lut-depth", "4096",
        "--output", str(output),
    ])
    assert code == 0
    report = json.loads((output / "fixed-reference.json").read_text("utf-8"))
    value = report["outputs"]["values"][0][0]
    # input [0.5, -0.5]; hidden = ReLU([0.5, -1.75]) -> [0.5, 0];
    # pre-activation = 0.5; sigmoid(0.5) = 0.622459331...
    assert abs(value - 0.6224593312018546) <= 0.005
    assert report["outputs"]["codes"][0][0] == fixed_reference.FixedFormat(
        16, 6, "trunc"
    ).to_code(value)
    assert report["quantization"]["layers"]["d1"]["integer_bits"] == 6


# --------------------------------------------------------------------------
# make_wrapper_json.py: host_geometry contract and field-level refusals
# --------------------------------------------------------------------------


def wrapper_manifest() -> dict:
    return {
        "schema_version": 1,
        "source": {
            "tool": "HLS IP Gen Beta 2026.1",
            "tool_version": "2026.1",
            "export_path": "/workspace/user/k1-ip",
            "extracted_at": "2026-11-25T22:00:00+08:00",
        },
        "top": "myproject",
        "part": "A5ED065BB32AE6SR0",
        "clock": {"name": "ap_clk", "period_ns": 10.0},
        "reset": {"name": "ap_rst", "polarity": "active_high"},
        "handshake": {
            "protocol": "ap_ctrl_hs",
            "start": "ap_start",
            "done": "ap_done",
            "idle": "ap_idle",
        },
        "interface": {
            "style": "ap_vld_array_with_ap_ctrl_hs",
            "input_port": "input_1",
            "input_vld": "input_1_ap_vld",
            "input_bits": 240,
            "result_outputs": ["layer5_out"],
            "output_bits": {"layer5_out": 24},
        },
        "input_layout": {"elements": 10, "flatten": "c_order"},
        "output_layout": {"elements": 1, "flatten": "c_order"},
        "grids": {
            "input": {"total_bits": 24, "integer_bits": 8, "signed": True,
                      "source": "model_default_t"},
            "output": {"total_bits": 24, "integer_bits": 8, "signed": True,
                       "source": "result_t"},
        },
    }


def run_wrapper(tmp_path: Path, manifest: dict, deployment: Path | None = None):
    manifest_path = tmp_path / "ports.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    if deployment is None:
        deployment = write_yaml(
            tmp_path / "deployment.yaml", deployment_payload(tmp_path)
        )
    output = tmp_path / "board" / "wrapper.json"
    code = make_wrapper_json.main([
        "--manifest", str(manifest_path),
        "--deployment", str(deployment),
        "--output", str(output),
    ])
    evidence = json.loads(
        (output.parent / "wrapper-validation.json").read_text("utf-8")
    )
    return code, evidence, output


def test_wrapper_is_accepted_by_shared_host_geometry(tmp_path):
    code, evidence, output = run_wrapper(tmp_path, wrapper_manifest())
    assert code == 0
    assert evidence["status"] == "WRITTEN"
    wrapper = json.loads(output.read_text("utf-8"))
    assert wrapper["skill"] == "altera-hls-convert"
    assert wrapper["geometry_binding"]["mode"] == "manifest_only"
    assert wrapper["geometry_binding"]["status"] == "NOT_RUN"
    geometry = evidence["validation"]["geometry"]
    assert geometry["payload_bytes"] == 30
    assert geometry["request_bytes"] == 38
    assert geometry["response_frame_bytes"] == 15
    assert geometry["scale_in"] == 65536
    assert geometry["baudrate_source"] == "contract.host_transport.baudrate"
    assert wrapper["hardware_verified"] is False
    assert wrapper["on_board_numerical"] == "NOT_RUN"


def test_wrapper_missing_handshake_idle_fails_closed(tmp_path):
    manifest = wrapper_manifest()
    del manifest["handshake"]["idle"]
    code, evidence, output = run_wrapper(tmp_path, manifest)
    assert code == 3
    assert evidence["status"] == "BLOCKED"
    assert evidence["error_code"] == "MISSING_FIELD"
    assert evidence["failed_field"] == "handshake.idle"
    assert not output.exists()


def test_wrapper_input_bits_conflict_is_named(tmp_path):
    manifest = wrapper_manifest()
    manifest["interface"]["input_bits"] = 248
    code, evidence, output = run_wrapper(tmp_path, manifest)
    assert code == 2
    assert evidence["status"] == "CONFIG_INVALID"
    assert evidence["error_code"] == "GEOMETRY_CONFLICT"
    assert evidence["failed_field"] == "interface.input_bits"
    assert not output.exists()


def test_wrapper_grid_disagreeing_with_contract_is_rejected(tmp_path):
    manifest = wrapper_manifest()
    deployment = write_yaml(
        tmp_path / "deployment.yaml",
        deployment_payload(tmp_path, precision="ap_fixed<16,6>"),
    )
    code, evidence, output = run_wrapper(tmp_path, manifest, deployment=deployment)
    assert code == 2
    assert evidence["error_code"] == "GEOMETRY_VALIDATION_FAILED"
    assert "host_geometry" in evidence["reasons"][0]
    assert not output.exists()


def test_wrapper_tbd_part_is_blocked(tmp_path):
    manifest = wrapper_manifest()
    manifest["part"] = "TBD_EXACT_AGILEX5_DEVICE"
    code, evidence, output = run_wrapper(tmp_path, manifest)
    assert code == 3
    assert evidence["error_code"] == "PART_UNRESOLVED"
    assert not output.exists()


def test_wrapper_unknown_interface_style_is_rejected(tmp_path):
    manifest = wrapper_manifest()
    manifest["interface"]["style"] = "io_serial_magic"
    code, evidence, output = run_wrapper(tmp_path, manifest)
    assert code == 2
    assert evidence["error_code"] == "UNSUPPORTED_INTERFACE_STYLE"
    assert not output.exists()


def test_wrapper_missing_provenance_field_is_blocked(tmp_path):
    manifest = wrapper_manifest()
    del manifest["source"]["tool_version"]
    code, evidence, output = run_wrapper(tmp_path, manifest)
    assert code == 3
    assert evidence["error_code"] == "MISSING_FIELD"
    assert evidence["failed_field"] == "source.tool_version"


def test_wrapper_axis_style_geometry_is_accepted(tmp_path):
    manifest = copy.deepcopy(wrapper_manifest())
    manifest["interface"] = {
        "style": "axis_stream_with_ap_ctrl_hs",
        "input_port": "input_1",
        "output_port": "layer5_out",
        "input_lanes_per_beat": 5,
        "output_lanes_per_beat": 1,
        "lane_bits": 24,
    }
    code, evidence, output = run_wrapper(tmp_path, manifest)
    assert code == 0
    wrapper = json.loads(output.read_text("utf-8"))
    stream = wrapper["interface"]["stream"]
    assert stream["input_beats_per_sample"] == 2
    assert stream["tdata_bits"] == 120
    assert stream["output_tdata_bits"] == 24


def test_parse_typedefs_recognizes_ac_fixed():
    defines = (
        "typedef ac_fixed<24,8,true> model_default_t;\n"
        "typedef ac_fixed<24, 8, true> output_sigmoid_sigmoid_table_t;\n"
    )
    rows = convert_altera.parse_typedefs(defines)
    by_name = {row["name"]: row for row in rows}
    assert by_name["model_default_t"]["total_bits"] == 24
    assert by_name["model_default_t"]["integer_bits"] == 8
    assert by_name["output_sigmoid_sigmoid_table_t"]["text"] == "ap_fixed<24,8>"


def test_fixed_reference_oneapi_symmetric_lut_and_trunc_zero():
    fmt = fixed_reference.FixedFormat(24, 8, "trunc")
    # Negative accumulator -65537: floor >> 16 gives -2, trunc_zero gives -1
    assert fixed_reference.rescale(-65537, 16, "trunc", "floor") == -2
    assert fixed_reference.rescale(-65537, 16, "trunc", "trunc_zero") == -1
    assert fixed_reference.rescale(65537, 16, "trunc", "trunc_zero") == 1

    # Symmetric [0, 8] LUT: lookup(-x) == 1 - lookup(x)
    table = tuple(0.5 + 0.05 * i for i in range(8))
    lut = fixed_reference.SigmoidLut(
        depth=8,
        table_format=fmt,
        x_min=0.0,
        x_max=8.0,
        values=table,
        source="test:oneapi_sym",
        mode="oneapi_symmetric",
    )
    assert lut.lookup(2.2) == pytest.approx(table[2])
    assert lut.lookup(-2.2) == pytest.approx(1.0 - table[2])
    assert lut.lookup(12.0) == pytest.approx(table[7])
    assert lut.lookup(-12.0) == pytest.approx(1.0 - table[7])
