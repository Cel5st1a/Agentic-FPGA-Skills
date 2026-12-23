"""Offline checks for oneAPI spatial layers and shaped candidate inputs."""

import hashlib
import io
import json
import struct
import sys
import tempfile
import zipfile
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import yaml

SKILLS = Path(__file__).resolve().parents[1]
ROOT = SKILLS.parents[1]
sys.path.insert(0, str(SKILLS / "scripts/line"))
import altera_workflow as workflow  # noqa: E402
import run_altera_candidate as candidate  # noqa: E402
from test_altera_p0_productization import DENSE, convert, patch  # noqa: E402
from test_altera_workflow_and_mlp import bundle as bundle  # noqa: E402

fixed = workflow.fixed
MODELS = [
    ("keras_conv1d_small", [40, 5, 18, 4], 100),
    ("asymmetric_cnn_fc", [64, 4, 20, 5], 256),
]
RUNTIME = SKILLS / "board-profiles/DE25Nano/runtime-altera-local.json"


def test_rank_two_validation_and_flattening():
    assert fixed._as_rows([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], sample_shape=(2, 2)) == [
        [1, 2, 3, 4], [5, 6, 7, 8],
    ]
    for invalid in ([[1, 2, 3, 4]], [[[1], [2, 3, 4]]],
                    [[[1, 2], [3, 4]], [[5, 6, 7], [8]]],
                    [[[1, 2], [3, float("inf")]]], [[[1, True], [3, 4]]]):
        with pytest.raises(fixed.FixedReferenceError):
            fixed._as_rows(invalid, sample_shape=(2, 2))


@pytest.mark.parametrize("padding", ["rf_pad", "bf_pad"])
def test_padded_dense_rf_gt_keeps_generator_routing(tmp_path, padding):
    firmware = tmp_path / "src/firmware"
    dense = firmware / "nnet_utils/nnet_dense.h"
    dense.parent.mkdir(parents=True)
    dense.write_text(DENSE)
    (firmware / "parameters.h").write_text(f"static constexpr unsigned {padding} = 2;\n")
    report = patch.patch_project(tmp_path)
    assert report["dense_routing_preserved_for_padding"]
    assert "out_index[" in dense.read_text() and "reuse_factor_rounded" in dense.read_text()
    assert patch.patch_project(tmp_path)["status"] == "UNCHANGED"


@pytest.fixture
def spatial_patch_project(tmp_path):
    firmware = tmp_path / "src/firmware"
    (firmware / "nnet_utils").mkdir(parents=True)
    template = "template <class data_T, class res_T, typename CONFIG_T>"
    arguments = "(const data_T &data, res_T &res)"
    source = """\
    [[intel::fpga_register]] input_t input;
    [[intel::fpga_{storage}]] layer2_t conv;
    [[intel::fpga_{storage}]] layer3_t activation;
    [[intel::fpga_register]] layer2_t_small narrow;
    [[intel::fpga_register]] result_t output;
    [[intel::fpga_memory]] layer2_t already_in_memory;
    layer2_t default_storage;
"""
    activation = f"""\
{template} void relu{arguments} {{
    #pragma unroll{{outer}}
    {{relu_ivdep}}for (int ii = 0; ii < CONFIG_T::n_in; ii++) {{
        res[ii] = data[ii] > 0 ? data[ii] : 0;
    }}
}}
{template} void relu_max{arguments} {{
    #pragma unroll
    for (int i = 0; i < CONFIG_T::n_in; ++i) res[i] = data[i];
}}
"""
    pooling = f"""\
{template} void pooling1d_cl{arguments} {{
FiltLoop:
    #pragma unroll{{outer}}
    {{pool_attribute}} for (int f = 0; f < CONFIG_T::n_filt; ++f) {{
    InputWidthLoop:
        #pragma unroll{{outer}}
        {{pool_attribute}} for (int w = 0; w < CONFIG_T::out_width; ++w) {{
        PoolWidthLoop:
            #pragma unroll
            [[intel::disable_loop_pipelining]] for (int p = 0; p < CONFIG_T::pool_width; ++p)
                res[w] += data[w + p];
        }}
    }}
}}
{template} void global_pooling1d_cl{arguments} {{
FiltLoop:
    #pragma unroll
    [[intel::disable_loop_pipelining]] for (int f = 0; f < CONFIG_T::n_filt; ++f) res[f] = data[f];
}}
{template}
void pooling2d_cl{arguments} {{
FiltLoop:
    #pragma unroll{{outer}}
    {{pool_attribute}} for (int f = 0; f < CONFIG_T::n_filt; ++f) {{
    InputHeightLoop:
        #pragma unroll{{outer}}
        {{pool_attribute}} for (int h = 0; h < CONFIG_T::out_height; ++h) {{
        InputWidthLoop:
            #pragma unroll 1
            {{pool_attribute}}
            for (int w = 0; w < CONFIG_T::out_width; ++w) {{
            PoolHeightLoop:
                #pragma unroll
                [[intel::disable_loop_pipelining]] for (int y = 0; y < CONFIG_T::pool_height; ++y) {{
                PoolWidthLoop:
                    #pragma unroll
                    [[intel::disable_loop_pipelining]] for (int x = 0; x < CONFIG_T::pool_width; ++x)
                        res[w] += data[w + x + y];
                }}
            }}
        }}
    }}
}}
{template} void global_pooling2d_cl{arguments} {{
FiltLoop:
    #pragma unroll
    for (int f = 0; f < CONFIG_T::n_filt; ++f) res[f] = data[f];
}}
"""

    def create(dims, other_dims, newline="\n"):
        defines = f"""\
typedef nnet::array<ac_fixed<24,8,true>, 256> input_t;
typedef nnet::array<ac_fixed<24,8,true>, {dims}> layer2_t;
typedef nnet::array<ac_fixed<24,8,true>, {other_dims}> layer3_t;
typedef nnet::array<ac_fixed<24,8,true>, 127> layer2_t_small;
typedef nnet::array<ac_fixed<24,8,true>, 512> result_t;
typedef nnet::array<ac_fixed<24,8,true>, 4096> w2_t;
typedef nnet::array<ac_fixed<24,8,true>, 256> b2_t;
typedef nnet::array<ac_fixed<24,8,true>, 256> s3_t;
"""

        def contents(storage, outer, relu_ivdep, pool_attribute):
            return {firmware / name: data.replace("\n", newline).encode() for name, data in {
                "defines.h": defines,
                "myproject.cpp": source.replace("{storage}", storage),
                "nnet_utils/nnet_activation.h": activation.replace("{outer}", outer).replace("{relu_ivdep}", relu_ivdep),
                "nnet_utils/nnet_pooling.h": pooling.replace("{outer}", outer).replace("{pool_attribute}", pool_attribute),
            }.items()}

        before = contents("register", "", "", "[[intel::disable_loop_pipelining]]")
        for path, data in before.items():
            path.write_bytes(data)
        return before, contents("memory", " 1", "[[intel::ivdep]] ", "[[intel::ivdep]]")

    return create


def test_small_intermediates_leave_spatial_files_untouched(tmp_path, spatial_patch_project):
    before, _ = spatial_patch_project("8*8", "127")
    report = patch.patch_project(tmp_path)
    assert report["status"] == "UNCHANGED"
    assert report["files"] == []
    assert {path: path.read_bytes() for path in before} == before


@pytest.mark.parametrize("dims,newline", [("64*8", "\n"), ("8 * 8 * 16", "\r\n"), ("128", "\n")])
def test_large_intermediates_use_memory_and_pipeline_outer_loops(tmp_path, spatial_patch_project, dims, newline):
    before, expected = spatial_patch_project(dims, "8*16", newline)
    report = patch.patch_project(tmp_path)
    assert report["status"] == "PATCHED"
    assert {Path(entry["file"]).name: entry["patches_applied"] for entry in report["files"]} == {
        "myproject.cpp": ["large_tensor_fpga_memory"],
        "nnet_activation.h": ["relu_unroll_1_and_ivdep_for_memory_tensors"],
        "nnet_pooling.h": ["pooling_unroll_1_and_ivdep_for_memory_tensors"],
    }
    for entry in report["files"]:
        path = tmp_path / entry["file"]
        assert entry["before_sha256"] == hashlib.sha256(before[path]).hexdigest()
        assert entry["after_sha256"] == hashlib.sha256(expected[path]).hexdigest()
    assert {path: path.read_bytes() for path in expected} == expected
    second = patch.patch_project(tmp_path)
    assert second["status"] == "UNCHANGED"
    assert all(not entry["patches_applied"] for entry in second["files"])
    assert {path: path.read_bytes() for path in expected} == expected


def test_oneapi_conv_result_uses_model_grid_except_before_batchnorm(tmp_path, monkeypatch):
    conv1 = type("Conv1D", (), {})()
    conv1.name = "conv1"
    conv2 = type("Conv2D", (), {})()
    conv2.name = "conv2"
    conv_bn = type("Conv1D", (), {})()
    conv_bn.name = "conv_bn"
    bn = type("BatchNormalization", (), {})()
    bn.name, bn.input = "bn", SimpleNamespace(_keras_history=(conv_bn, 0, 0))
    dense = SimpleNamespace(name="output")
    model = SimpleNamespace(layers=[conv1, conv2, conv_bn, bn, dense])
    layer_config = {layer.name: {"Precision": {"weight": "auto", "bias": "auto", "result": "auto"}}
                    for layer in (conv1, conv2, conv_bn, dense)}
    monkeypatch.setattr(convert, "load_keras_model", lambda *_: (model, {}))
    project = tmp_path / "project"

    def write():
        firmware = project / "src/firmware"
        firmware.mkdir(parents=True)
        (firmware / "myproject.cpp").touch()

    def emit(_, *, hls_config, **_kwargs):
        assert all(hls_config["LayerName"][layer]["Precision"] == {
            "weight": "ap_fixed<18,4>", "bias": "ap_fixed<18,4>", "accum": "auto",
            "result": "auto" if layer == "conv_bn" else "ap_fixed<18,4>",
        } for layer in ("conv1", "conv2", "conv_bn", "output"))
        assert hls_config["LayerName"]["conv2"]["ReuseFactor"] == 6
        return SimpleNamespace(write=write, get_layers=lambda: [])

    hls4ml = SimpleNamespace(
        utils=SimpleNamespace(config_from_keras_model=lambda *_, **_kwargs: {"LayerName": layer_config}),
        converters=SimpleNamespace(convert_from_keras_model=emit),
    )
    convert.perform_conversion(
        normalized={"backend": "oneAPI", "io_type": "io_parallel", "strategy": "Resource",
                    "precision": "ap_fixed<18,4>", "reuse_factor": 1, "clock_period_ns": 10.0},
        contract_path=tmp_path / "deployment.yaml", part_record={"part": "fixture"},
        hls_config={"LayerName": {"conv2": {"ReuseFactor": 6}}}, project_dir=project, importer=lambda _: hls4ml,
    )


@pytest.mark.parametrize("padding,taps,stride,shape,pads,expected", [
    ("valid", 3, 2, (5, 2), (0, 0), [9, -12, 21, -24]),
    ("same", 4, 1, (5, 2), (1, 2), [9, -12, 16, -20, 24, -28, 21, -24, 16, -18]),
    ("same", 3, 2, (5, 2), (1, 1), [4, -6, 15, -18, 16, -18]),
    ("same", 5, 1, (5, 2), (2, 2), [9, -12, 16, -20, 25, -30, 24, -28, 21, -24]),
])
def test_conv1d_integer_windows(tmp_path, padding, taps, stride, shape, pads, expected):
    spec = fixed.LayerSpec("conv", "Conv1D", "linear", 2, config={
        "padding": padding, "kernel_size": [taps], "strides": [stride],
    })
    assert fixed.window_geometry(spec, shape)[-2:] == pads
    kernels = np.tile([[1, 0], [0, -1]], (taps, 1, 1))
    grid = fixed.FixedFormat(10, 7)
    with h5py.File(tmp_path / "weights.h5", "w") as weights:
        group = weights.create_group("conv")
        group["kernel:0"] = kernels
        group["bias:0"] = [0, 0]
        layers, _, _ = fixed.oneapi_batch_layers(
            [spec], weights, h5py, np, SimpleNamespace(), grid, {}, {}, shape,
        )
    row = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert fixed.eval_oneapi_batch(row, layers, grid, None, "floor", None, spatial=True) == [
        code * grid.scale for code in expected
    ]


@pytest.mark.parametrize("options", [
    {"dilation_rate": [2]}, {"groups": 2}, {"padding": "causal"}, {"data_format": "channels_first"},
])
def test_conv1d_rejects_unsupported_geometry(options):
    spec = fixed.LayerSpec("conv", "Conv1D", "linear", 1, config={"kernel_size": [2], **options})
    with pytest.raises(fixed.FixedReferenceError):
        fixed.window_geometry(spec, (4, 2))


@pytest.mark.parametrize("mode,expected", [("floor", -1), ("trunc_zero", 0)])
def test_conv1d_negative_cast_order(tmp_path, mode, expected):
    spec = fixed.LayerSpec("conv", "Conv1D", "linear", 1, config={"kernel_size": 2})
    grid = fixed.FixedFormat(8, 4)
    cfg = {"hls_config": {"LayerName": {"conv": {"Precision": {"accum": "ap_fixed<10,5>"}}}}}
    with h5py.File(tmp_path / "weights.h5", "w") as weights:
        group = weights.create_group("conv")
        group["kernel:0"] = [[[-0.0625]], [[0.0625]]]
        group["bias:0"] = [0]
        layers, _, _ = fixed.oneapi_batch_layers(
            [spec], weights, h5py, np, SimpleNamespace(), grid, cfg, {}, (2, 1),
        )
    # Each product is cast into the accumulator. The negative product becomes
    # one negative accumulator LSB, and the positive product is truncated to zero.
    assert fixed.eval_oneapi_batch([0.25, 0.25], layers, grid, None, mode, None, spatial=True) == [expected]


def test_narrow_conv1d_cast_precedes_relu(tmp_path):
    spec = fixed.LayerSpec("conv", "Conv1D", "relu", 1, config={"kernel_size": 1})
    grid = fixed.FixedFormat(8, 3)
    with h5py.File(tmp_path / "weights.h5", "w") as weights:
        weights["conv/kernel:0"] = [[[2]]]
        weights["conv/bias:0"] = [0]
        layers, _, _ = fixed.oneapi_batch_layers(
            [spec, fixed.LayerSpec("flat", "Flatten", "linear")],
            weights, h5py, np, SimpleNamespace(), grid, {}, {}, (2, 1),
        )
    assert layers[0][2] == grid
    assert layers[0][3][1].total_bits > grid.total_bits
    assert fixed.eval_oneapi_batch([3.5, 1.5], layers, grid, None, "floor", None, spatial=True) == [0, 96]


def test_reshape_and_pooling_channel_order_and_cast(tmp_path):
    reshape = fixed.LayerSpec("shape", "Reshape", "linear", config={"target_shape": [-1, 2]})
    pool = fixed.LayerSpec("pool", "MaxPooling1D", "linear", config={"pool_size": [2], "strides": [2]})
    flatten = fixed.LayerSpec("flat", "Flatten", "linear")
    grid = fixed.FixedFormat(8, 4)
    cfg = {"hls_config": {"LayerName": {"pool": {"Precision": {"accum": "ap_fixed<5,4>"}}}}}
    assert fixed.reshape_dimensions((10,), (-1, 2)) == (5, 2)
    assert fixed.window_geometry(pool, (5, 2)) == (2, 2, 2, 0, 0)
    with h5py.File(tmp_path / "weights.h5", "w") as weights:
        layers, _, _ = fixed.oneapi_batch_layers(
            [reshape, pool, flatten], weights, h5py, np, SimpleNamespace(), grid, cfg, {}, (10,),
        )
    row = [-3, -1.1875, -2.125, -2, 2.25, -3, 1, 4.375, 7, 7]
    trace = {}
    assert fixed.eval_oneapi_batch(row, layers, grid, None, "floor", trace, spatial=True) == [-40, -24, 32, 64]
    assert trace["shape"] == [[grid.to_code(value) for value in row]]
    assert trace["pool"] == trace["flat"]
    for target in ((3, 3), (-1, 3), (-1, -1), (0, 10)):
        with pytest.raises(fixed.FixedReferenceError, match="reshape|Reshape"):
            fixed.reshape_dimensions((10,), target)
    with pytest.raises(fixed.FixedReferenceError, match="padding"):
        fixed.window_geometry(replace(pool, config={**pool.config, "padding": "same"}), (5, 2))


def test_load_named_keras3_conv1d_weights():
    source = ROOT / "starter-models/asymmetric_cnn_fc/original/encoder.keras"
    with zipfile.ZipFile(source) as archive:
        specs, shape = fixed.parse_model_graph(json.loads(archive.read("config.json")))
        assert shape == (64,)
        assert [spec.name for spec in specs if spec.class_name == "Conv1D"] == ["encoder_conv_0", "encoder_conv_1"]
        weights = io.BytesIO(archive.read("model.weights.h5"))
    with h5py.File(weights) as handle:
        for name, shape in (("encoder_conv_0", (5, 1, 8)), ("encoder_conv_1", (3, 8, 16))):
            actual = fixed.load_dense_weights(handle, name, h5py, kernel_rank=3)
            assert actual["kernel"].shape == shape and actual["bias"].shape == (shape[-1],)
            group = next(group["vars"] for group in handle["layers"].values()
                         if group["vars"].attrs.get("name") == name)
            np.testing.assert_array_equal(actual["kernel"], group["0"][()])
            np.testing.assert_array_equal(actual["bias"], group["1"][()])
        with pytest.raises(fixed.FixedReferenceError, match="invalid weights"):
            fixed.load_dense_weights(handle, "encoder_conv_0", h5py)


def test_wrapper_array_extent_product(tmp_path, monkeypatch):
    firmware = tmp_path / "p2-convert/project/src/firmware"
    firmware.mkdir(parents=True)
    defines = firmware / "defines.h"
    data = "typedef nnet::array<ac_fixed<24,8,true>, 10 * 4> input_t;\n"
    data += "typedef nnet::array<ac_fixed<24,8,true>, 5*1> result_t;\n"
    defines.write_text(data)
    calls = []
    monkeypatch.setattr(candidate.subprocess, "run", lambda cmd, **_: calls.append(cmd))
    candidate.internal_wrapper({
        "shared_run_dir": str(tmp_path), "native_stage_dir": str(tmp_path),
        "geometry": [40, 5, 24, 8], "runtime": candidate.read_json(RUNTIME), "interpreter": sys.executable,
    })
    manifest = candidate.read_json(tmp_path / "evidence/hls-ip-ports.json")
    assert manifest["input_layout"] == {"elements": 40, "flatten": "c_order"}
    assert manifest["interface"]["input_bits"] == 960 and len(calls) == 1
    defines.write_text(data.replace("10 * 4", "9 * 4"))
    with pytest.raises(ValueError, match="input_t"):
        candidate.internal_wrapper({"shared_run_dir": str(tmp_path), "geometry": [40, 5, 24, 8]})


@pytest.mark.parametrize("model,geometry,count", MODELS)
def test_batch2_plan_and_flat_archive(tmp_path, model, geometry, count):
    source = ROOT / "starter-models" / model
    deployment = source / "deployment.de25nano.yaml"
    base = ROOT / ".pytest_cache"
    base.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="batch2-", dir=base) as directory:
        run = Path(directory) / "run"
        path = tmp_path / "plan.json"
        args = ["--deployment", str(deployment), "--runtime", str(RUNTIME), "--run-dir", str(run)]
        assert candidate.main(args + ["--plan-only", "--plan-out", str(path)],
                              runner=lambda _: pytest.fail("plan launched a subprocess")) == 0
        plan = candidate.read_json(path)
        assert "TBD" not in path.read_text().upper() and not run.exists()
        assert plan["geometry"] == geometry and plan["contract"]["verification"]["samples"] == count
        g2, g3, g4 = (plan["commands"][stage] for stage in ("g2", "g3", "g4"))
        assert g2[g2.index("--inputs") + 1].endswith("/verification/inputs.json")
        if model == "keras_conv1d_small":
            assert all(cmd[cmd.index("--inputs") + 1].endswith("inputs.flat.json") for cmd in (g3, g4))
            assert plan["transport_inputs"]["sample_shape"] == [10, 4]
            assert candidate.main(args + ["--stages", "g1"], runner=lambda _: 0) == 0
            flat = run / "inputs.flat.json"
            original = candidate.read_json(source / "verification/inputs.json")
            assert candidate.read_json(flat) == np.asarray(original).reshape(count, 40).tolist()
            assert hashlib.sha256(flat.read_bytes()).hexdigest() == plan["transport_inputs"]["sha256"]
            flat.write_text("[]")
            assert candidate.main(args + ["--stages", "g1", "--resume"], runner=lambda _: 0) == 2
        else:
            assert "transport_inputs" not in plan
            assert all(Path(cmd[cmd.index("--inputs") + 1]).name == "inputs.json" for cmd in (g3, g4))


@pytest.mark.parametrize("model,geometry,count", MODELS)
def test_batch2_frozen_g2(tmp_path, model, geometry, count):
    source = ROOT / "starter-models" / model
    deployment = source / "deployment.de25nano.yaml"
    cfg = yaml.safe_load(deployment.read_text())
    model_path, *associated = workflow.reference_paths(deployment, cfg)
    frontend = ["--model-json", str(model_path), "--weights-h5", str(associated[0])] if associated else [
        "--keras-archive", str(model_path)]
    output = tmp_path / "g2"
    assert fixed.main([*frontend, "--inputs", str(source / cfg["verification"]["inputs"]),
                       "--g1-reference", str(source / cfg["verification"]["references"]),
                       "--deployment", str(deployment), "--precision", cfg["precision"],
                       "--expected-samples", str(count), "--output", str(output)]) == 0
    result = workflow.read_json(output / "fixed-reference.json")
    assert result["inputs"]["columns"] == geometry[0]
    comparison = result["g1_comparison"]
    assert (comparison["status"], comparison["violations"], comparison["values"]) == ("PASS", 0, count * geometry[1])


def test_altera_workflow_replays_shaped_g2_and_uart(bundle):
    module, output, cases, _ = bundle
    run = Path(cases[0]["run_dir"])
    base = run.parent
    deployment = base / "deployment.yaml"
    cfg = yaml.safe_load(deployment.read_text())
    cfg["hls_config"] = {"LayerName": {"dense": {"Precision": {"weight": "ap_fixed<6,3>"}}}}
    deployment.write_text(yaml.safe_dump(cfg))
    graph = module.read_json(base / "model.json")
    layers = graph["config"]["layers"]
    layers[0]["config"]["batch_input_shape"] = [None, 2, 1]
    layers[1]["inbound_nodes"] = [[["flat", 0, 0, {}]]]
    layers.insert(1, {"name": "reshape", "class_name": "Reshape", "config": {"target_shape": [1, 2]},
                      "inbound_nodes": [[["input", 0, 0, {}]]]})
    layers.insert(2, {"name": "flat", "class_name": "Flatten", "config": {},
                      "inbound_nodes": [[["reshape", 0, 0, {}]]]})
    module.write_json(base / "model.json", graph)
    with h5py.File(base / "weights.h5", "r+") as weights:
        del weights["dense/kernel:0"]
        weights["dense/kernel:0"] = [[0.5625], [0.0]]
    module.write_json(base / "inputs.json", [[[0.5], [-0.25]], [[0.5], [0.75]]])
    rows = [[0.5, -0.25], [0.5, 0.75]]
    flat = run / "inputs.flat.json"
    flat.write_bytes(candidate.flat_input_bytes(rows))
    plan_path = run / "candidate-plan.json"
    plan = {"transport_inputs": {"path": flat.name, "sample_shape": [2, 1], "sha256": candidate.digest(flat)}}
    module.write_json(plan_path, plan)
    doc_path = run / "hardware-uart-g4/g4-audit.json"
    doc = module.read_json(doc_path)
    geom = module.host_geometry.Geometry(**doc["host_geometry"])
    geom = replace(geom, in_elements=2, payload_bytes=6, in_words_bits=48)
    doc["host_geometry"] = asdict(geom)
    module.write_json(doc_path, doc)
    events_path = run / "hardware-uart-g4/events.jsonl"
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    for event, row in zip(events, rows):
        request = module.protocol.encode_request(row, event["sequence"], geom)
        assert request[4:6] == struct.pack("<H", geom.request_length_field)
        event["request_hex"] = request.hex()
    events_path.write_text("\n".join(map(json.dumps, events)) + "\n")
    # Keep the saved values and codes, which are correct only under the effective weight override.
    result = module.verify_candidate(cases[0], deployment, output, [[0.25], [0.25]], audit=True)
    assert result["max_abs_error"] == 0.0
    flat.write_bytes(candidate.flat_input_bytes([list(reversed(row)) for row in rows]))
    plan["transport_inputs"]["sha256"] = candidate.digest(flat)
    module.write_json(plan_path, plan)
    with pytest.raises(ValueError, match="archived transport inputs differ"):
        module.verify_candidate(cases[0], deployment, output, [[0.25], [0.25]], audit=True)
