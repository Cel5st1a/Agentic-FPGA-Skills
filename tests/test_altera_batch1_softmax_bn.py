"""Offline checks for the Batch 1 oneAPI conversion, reference and candidate flow."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import yaml

SKILLS = Path(__file__).resolve().parents[1]
ROOT = SKILLS.parents[1]
LINE = SKILLS / "scripts/line"
CONVERT = SKILLS / "altera-hls-convert/scripts"
MODELS = ("keras_3layer", "keras_3layer_bn")


def load_script(path, monkeypatch):
    name = f"batch1_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fixed(monkeypatch):
    return load_script(CONVERT / "fixed_reference.py", monkeypatch)


def bn_model(fixed, tmp_path):
    path = tmp_path / "weights.h5"
    with h5py.File(path, "w") as h5:
        dense = h5.create_group("dense/dense")
        dense["kernel:0"] = [[0.9, -0.6], [0.4, 0.8]]
        dense["bias:0"] = [0.4, 0.2]
        bn = h5.create_group("model_weights/bn/bn")
        bn["moving_mean:0"] = [0.2, -0.1]
        bn["moving_variance:0"] = [0.75, 3.75]
    spec = fixed.LayerSpec("bn", "BatchNormalization", "linear",
                           config={"scale": False, "center": False, "epsilon": 0.25})
    return path, spec


def test_bn_fuses_before_fixed_point_quantization(fixed, tmp_path):
    path, bn = bn_model(fixed, tmp_path)
    dense = fixed.LayerSpec("dense", "Dense", "linear", units=2)
    relu = fixed.LayerSpec("relu", "Activation", "relu")
    fmt = fixed.FixedFormat(8, 4)
    with h5py.File(path) as h5:
        scale, bias = fixed.load_batchnorm_weights(h5, bn, h5py, np)
        assert scale.dtype == bias.dtype == np.float64
        np.testing.assert_array_equal(scale, [1.0, 0.5])
        np.testing.assert_allclose(bias, [-0.2, 0.05])
        layers, _, _ = fixed.oneapi_batch_layers(
            [dense, bn, relu], h5, h5py, np, SimpleNamespace(), fmt, {}, {}
        )
    name, op, result, kernel, bias = layers[0]
    assert [layer[0] for layer in layers] == ["dense", "relu"]
    assert (name, op, result) == ("dense", "dense", None)
    assert kernel == ([[14, 6], [-5, 6]], 4)
    assert bias == ([3, 2], 4)


def test_fixed_dense_result_keeps_bn_standalone(fixed, tmp_path):
    path, bn = bn_model(fixed, tmp_path)
    dense = fixed.LayerSpec("dense", "Dense", "linear", units=2)
    fmt = fixed.FixedFormat(8, 4)
    cfg = {"hls_config": {"LayerName": {"dense": {"Precision": {"result": "ap_fixed<8,4>"}}}}}
    with h5py.File(path) as h5:
        layers, _, _ = fixed.oneapi_batch_layers(
            [dense, bn], h5, h5py, np, SimpleNamespace(), fmt, cfg, {}
        )
    assert [layer[1] for layer in layers] == ["dense", "normalize"]
    trace = {}
    assert fixed.eval_oneapi_batch([0.5, 0.25], layers, fmt, None, "floor", trace) == [10, 0]
    assert trace["dense"] == [[14, 1]]
    assert trace["bn"] == [[10, 0]]


@pytest.mark.parametrize("linear_precision", [None, "ap_fixed<9,4>"])
def test_dense_linear_cast_precedes_standalone_bn(fixed, tmp_path, linear_precision):
    path = tmp_path / "weights.h5"
    with h5py.File(path, "w") as h5:
        dense = h5.create_group("dense")
        dense["kernel:0"] = [[0.1875]]
        dense["bias:0"] = [0.0]
        bn = h5.create_group("bn")
        bn["moving_mean:0"] = [0.0]
        bn["moving_variance:0"] = [0.75]
        bn["gamma:0"] = [2.0]
        bn["beta:0"] = [0.0]
    specs = [fixed.LayerSpec("dense", "Dense", "linear", units=1),
             fixed.LayerSpec("bn", "BatchNormalization", "linear", config={"epsilon": 0.25})]
    config = {"dense": {"Precision": {"result": "ap_fixed<9,4>"}}}
    if linear_precision:
        config["dense_linear"] = {"Precision": {"result": linear_precision}}
    fmt = fixed.FixedFormat(8, 4)
    with h5py.File(path) as h5:
        layers, _, _ = fixed.oneapi_batch_layers(
            specs, h5, h5py, np, SimpleNamespace(), fmt, {"hls_config": {"LayerName": config}}, {}
        )
    trace = {}
    outputs = [fixed.eval_oneapi_batch([x], layers, fmt, None, "floor", trace) for x in (0.5, -0.5)]
    assert trace["dense"] == [[3], [-3]]
    if linear_precision:
        assert [layer[1] for layer in layers] == ["dense", "normalize"]
        assert outputs == [[3], [-3]]
    else:
        assert trace["dense_linear"] == [[1], [-2]]
        assert outputs == [[2], [-4]]


def test_bn_fusion_uses_keras_float32_at_fixed_point_boundary(fixed, tmp_path):
    path = tmp_path / "weights.h5"
    with h5py.File(path, "w") as h5:
        dense = h5.create_group("dense")
        dense["kernel:0"] = np.float32([[-0.36524760723114014]])
        dense["bias:0"] = np.float32([0.0])
        bn = h5.create_group("bn")
        bn["gamma:0"] = np.float32([0.992024302482605])
        bn["beta:0"] = np.float32([0.0])
        bn["moving_mean:0"] = np.float32([0.0])
        bn["moving_variance:0"] = np.float32([1.0777859687805176])
    specs = [fixed.LayerSpec("dense", "Dense", "linear", units=1),
             fixed.LayerSpec("bn", "BatchNormalization", "linear", config={"epsilon": 1e-6})]
    cfg = {"hls_config": {"LayerName": {"dense": {"Precision": {"weight": "ap_fixed<18,2>"}}}}}
    with h5py.File(path) as h5:
        layers, _, _ = fixed.oneapi_batch_layers(
            specs, h5, h5py, np, SimpleNamespace(), fixed.FixedFormat(18, 6), cfg, {}
        )
    # The emitted oneAPI value is -0.3490142822265625, on the quantization boundary.
    assert len(layers) == 1
    assert layers[0][3] == ([[-22873]], 16)


def test_batch1_bn_matches_captured_rtl_codes(fixed, tmp_path):
    source = ROOT / "starter-models/keras_3layer_bn"
    out = tmp_path / "g2"
    assert fixed.main([
        "--deployment", str(source / "deployment.de25nano.yaml"),
        "--model-json", str(source / "original/KERAS_3layer_batch_norm.json"),
        "--weights-h5", str(source / "original/KERAS_3layer_batch_norm_weights.h5"),
        "--inputs", str(source / "verification/inputs.json"),
        "--g1-reference", str(source / "verification/original-python-output.json"),
        "--precision", "ap_fixed<18,6>", "--dense-rescale", "floor", "--expected-samples", "100",
        "--output", str(out),
    ]) == 0
    report = json.loads((out / "fixed-reference.json").read_text())
    codes = report["outputs"]["codes"]
    assert codes[1][4] == 962
    # SHA-256 of the 100 x 5 captured Questa rows serialized as compact JSON.
    assert hashlib.sha256(json.dumps(codes, separators=(",", ":")).encode()).hexdigest() == (
        "ca769da8445af3e8f707b37d982a3630b468824515f1e78de8dd3fb2a2bb6bd6"
    )
    assert report["g1_comparison"]["status"] == "PASS"
    assert report["g1_comparison"]["violations"] == 0


def test_bn_requires_declared_gamma_and_beta(fixed, tmp_path):
    path, _ = bn_model(fixed, tmp_path)
    spec = fixed.LayerSpec("bn", "BatchNormalization", "linear")
    with h5py.File(path) as h5, pytest.raises(fixed.FixedReferenceError, match="beta.*gamma"):
        fixed.load_batchnorm_weights(h5, spec, h5py, np)


def test_stable_softmax_uses_signed_exp_bins_and_exp_grid_for_reciprocal(fixed):
    fmt = fixed.FixedFormat(8, 4)
    lut = fixed.SoftmaxLut(16, "ap_fixed<8,3>", "ap_fixed<10,2>", "stable", fmt)
    assert [fixed.stable_index(code, fmt, 16) for code in (0, -1, -16, -128, 1)] == [0, 15, 14, 1, 1]
    assert [lut.exp_codes[i] for i in (0, 15, 14)] == [32, 19, 11]
    assert lut.inv_codes[7] == 146
    assert lut.apply([0, -1, -16], fmt) == [9, 5, 3]
    assert lut.apply([112, -128], fmt) == [16, 0]


def test_stable_softmax_adder_tree_wrap_and_saturation(fixed):
    wrap = fixed.SoftmaxTableFormat.parse("ap_fixed<8,3>")
    saturate = fixed.SoftmaxTableFormat.parse("ap_fixed<8,3,AP_RND,AP_SAT>")
    assert fixed.tree_sum([120, 120, -120, -120, 5], wrap) == 5
    assert fixed.tree_sum([120, 120, -120, -120, 5], saturate) == 4
    assert saturate.quantize(0.5 / 32) == 1
    assert wrap.quantize(0.5 / 32) == 0


@pytest.mark.parametrize(("size", "implementation"), [(17, "stable"), (256, "stable"), (16, "argmax")])
def test_unsupported_softmax_configuration_fails_closed(fixed, size, implementation):
    with pytest.raises(fixed.FixedReferenceError):
        fixed.SoftmaxLut(size, "ap_fixed<8,3>", "ap_fixed<10,2>", implementation, fixed.FixedFormat(8, 4))


@pytest.mark.parametrize(("with_bn", "override_logits"), [(False, False), (True, False), (True, True)])
def test_converter_pins_logits_and_maps_softmax_overrides(tmp_path, monkeypatch, with_bn, override_logits):
    convert = load_script(CONVERT / "convert_altera.py", monkeypatch)

    def layer(kind, name, activation, parent=None):
        instance = type(kind, (), {})()
        instance.name = name
        instance.activation = SimpleNamespace(__name__=activation) if activation else None
        instance.input = SimpleNamespace(_keras_history=(parent, 0, 0)) if parent else None
        return instance

    dense = layer("Dense", "head", "linear" if with_bn else "softmax")
    layers = [dense]
    config = {"hidden": {"Precision": {"weight": "auto", "result": "auto"}},
              "head": {"Precision": {"weight": "auto", "result": "auto"}}}
    softmax_name = "head_softmax"
    if with_bn:
        bn = layer("BatchNormalization", "bn", None, dense)
        linear = layer("Activation", "linear", "linear", bn)
        layers += [bn, linear, layer("Activation", "softmax", "softmax", linear)]
        config["bn"] = {"Precision": {"scale": "auto", "bias": "auto", "result": "auto"}}
        softmax_name = "softmax"
    config[softmax_name] = {"table_size": 1024, "implementation": "stable", "Precision": {"result": "auto"}}
    model = SimpleNamespace(layers=layers)
    monkeypatch.setattr(convert, "load_keras_model", lambda *_: (model, "fixture"))

    def emit(_model, *, hls_config, output_dir, **_):
        def write():
            firmware = Path(output_dir) / "src/firmware"
            firmware.mkdir(parents=True)
            (firmware / "myproject.cpp").write_text("// generated fixture")

        return SimpleNamespace(config=SimpleNamespace(config={"HLSConfig": hls_config}), write=write)

    override = {"TableSize": 8192, "Implementation": "latency", "Precision": {
        "exp_table": "ap_fixed<18,4>", "inv_table": "ap_fixed<18,2>",
        "table": "ap_fixed<18,6>", "inv_inp": "ap_fixed<17,4>",
    }}
    user = {softmax_name: override}
    if override_logits:
        user["head"] = {"Precision": {"result": "ap_fixed<18,3>"}}
    if with_bn:
        user["bn"] = {"Precision": {"scale": "ap_fixed<18,4>"}}
    captured = {}

    def capture(*args, **kwargs):
        captured.update(kwargs["hls_config"]["LayerName"])
        return emit(*args, **kwargs)

    hls4ml = SimpleNamespace(
        utils=SimpleNamespace(config_from_keras_model=lambda *a, **kw: {"LayerName": config}),
        converters=SimpleNamespace(convert_from_keras_model=capture),
    )
    convert.perform_conversion(
        normalized=dict(backend="oneAPI", precision="ap_fixed<18,6>", reuse_factor=32, strategy="Latency",
                        clock_period_ns=10, io_type="io_parallel"),
        contract_path=tmp_path / "deploy.yaml", part_record={"part": "fixture"},
        hls_config={"LayerName": user}, project_dir=tmp_path / "project", importer=lambda _: hls4ml,
    )
    assert captured["hidden"]["Precision"]["result"] == "auto"
    assert captured["head"]["Precision"]["result"] == ("ap_fixed<18,3>" if override_logits else "ap_fixed<18,6>")
    if with_bn:
        assert captured["bn"]["Precision"] == {
            "scale": "ap_fixed<18,4>", "bias": "ap_fixed<18,6>", "result": "ap_fixed<18,6>"
        }
    softmax = captured[softmax_name]
    assert softmax["table_size"] == 8192
    assert softmax["implementation"] == "latency"
    for name, precision in override["Precision"].items():
        assert softmax[f"{name}_t"] == precision


def test_patch_regenerates_stable_tables_for_emitted_types(tmp_path, monkeypatch):
    patch = load_script(CONVERT / "patch_oneapi_project.py", monkeypatch)
    firmware = tmp_path / "src/firmware"
    tables = firmware / "nnet_utils/activation_tables"
    tables.mkdir(parents=True)
    (firmware / "parameters.h").write_text(
        "struct softmax_config9 : nnet::activ_config {\n"
        "static constexpr unsigned table_size = 16;\n"
        "static constexpr auto implementation = nnet::softmax_implementation::stable;\n"
        "typedef head_softmax_exp_table_t exp_table_t;\n};\n"
    )
    (firmware / "defines.h").write_text(
        "typedef nnet::array<ac_fixed<8,4,true>, 3*1> logits_t;\n"
        "typedef ac_fixed<8,3,true> head_softmax_exp_table_t;\n"
    )
    (firmware / "myproject.cpp").write_text("nnet::softmax<logits_t, result_t, softmax_config9>(x, y);\n")
    exp, inv = tables / "exp_table.tb", tables / "invert_table.tb"
    for path in (exp, inv):
        path.write_text("static const typename CONFIG_T::table_t original[16] = {};\n")
    assert patch.patch_project(tmp_path)["status"] == "PATCHED"
    assert patch.patch_project(tmp_path)["status"] == "UNCHANGED"
    assert "::exp_table_t exp_table[16] = {1.0," in exp.read_text()
    assert exp.read_text().endswith("0.367879441171, 0.606530659713};\n")
    assert "::inv_table_t invert_table[16]" in inv.read_text()
    assert ", 4.0, 2.0," in inv.read_text()


@pytest.mark.parametrize("model", MODELS)
def test_candidate_plan_only_batch1(model, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(LINE))
    candidate = load_script(LINE / "run_altera_candidate.py", monkeypatch)
    # On Windows the run and deployment must share a drive.
    run = ROOT / ".pytest_cache" / f"batch1-{model}-{tmp_path.name}"
    path = tmp_path / "plan.json"
    args = [
        "--deployment", str(ROOT / f"starter-models/{model}/deployment.de25nano.yaml"),
        "--runtime", str(SKILLS / "board-profiles/DE25Nano/runtime-altera-local.json"),
        "--run-dir", str(run), "--plan-only", "--plan-out", str(path),
    ]
    assert candidate.main(args, runner=lambda _: pytest.fail("plan launched a subprocess")) == 0
    raw = path.read_text()
    plan = json.loads(raw)
    assert "TBD" not in raw.upper() and not run.exists()
    assert plan["geometry"] == [16, 5, 18, 6]
    assert plan["contract"]["verification"]["samples"] == 100
    assert plan["dense_rescale"] == "floor"
    g2 = plan["commands"]["g2"]
    assert g2[g2.index("--dense-rescale") + 1] == "floor"
    assert g2[g2.index("--expected-samples") + 1] == "100"
    override = candidate.build_plan(candidate.parser().parse_args([*args, "--dense-rescale", "trunc_zero"]))
    assert override["dense_rescale"] == "trunc_zero"


def test_wrapper_accepts_emitted_array_typedefs(tmp_path, monkeypatch):
    candidate = load_script(LINE / "run_altera_candidate.py", monkeypatch)
    firmware = tmp_path / "p2-convert/project/src/firmware"
    firmware.mkdir(parents=True)
    (firmware / "defines.h").write_text(
        "typedef nnet::array<ac_fixed<18,6,true>, 16*1> input_t;\n"
        "typedef nnet::array<ac_fixed<18,6,true>, 5*1> result_t;\n"
    )
    runtime = candidate.read_json(SKILLS / "board-profiles/DE25Nano/runtime-altera-local.json")
    commands = []
    monkeypatch.setattr(candidate.subprocess, "run", lambda cmd, **_: commands.append(cmd))
    candidate.internal_wrapper({"shared_run_dir": str(tmp_path), "native_stage_dir": str(tmp_path),
                                "geometry": [16, 5, 18, 6], "runtime": runtime, "interpreter": sys.executable})
    manifest = candidate.read_json(tmp_path / "evidence/hls-ip-ports.json")
    assert manifest["input_layout"]["elements"] == 16
    assert manifest["output_layout"]["elements"] == 5
    assert manifest["interface"]["output_bits"] == {f"out_{i}": 18 for i in range(5)}
    assert len(commands) == 1 and commands[0][-1].endswith("wrapper.json")


@pytest.mark.parametrize("model", MODELS)
def test_workflow_recomputes_batch1_with_saved_softmax_lut(model, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(LINE))
    workflow = load_script(LINE / "altera_workflow.py", monkeypatch)
    source = ROOT / "starter-models" / model
    deployment = source / "deployment.de25nano.yaml"
    cfg = yaml.safe_load(deployment.read_text())
    model_path, weights_path = workflow.reference_paths(deployment, cfg)
    inputs = source / cfg["verification"]["inputs"]
    g1_path = source / cfg["verification"]["references"]
    g1 = workflow.read_json(g1_path)
    run = tmp_path / "candidate"
    firmware = run / "p2-convert/project/src/firmware"
    firmware.mkdir(parents=True)
    (firmware / "defines.h").write_text("// offline G2 workflow fixture")
    g2 = run / "g2"
    assert workflow.fixed.main([
        "--deployment", str(deployment), "--model-json", str(model_path), "--weights-h5", str(weights_path),
        "--inputs", str(inputs), "--g1-reference", str(g1_path), "--output", str(g2),
        "--precision", cfg["precision"], "--softmax-inv-table-precision", "ap_fixed<19,2>",
    ]) == 0
    summary_path, codes_path = g2 / "fixed-reference.json", g2 / "g2-codes.json"
    summary, codes = map(workflow.read_json, (summary_path, codes_path))
    lut = summary["softmax_lut"]
    assert lut == codes["softmax_lut"]
    assert lut == {"table_size": 16384, "exp_table_t": "ap_fixed<18,4>",
                   "inv_table_t": "ap_fixed<19,2>", "implementation": "stable"}
    assert summary["g1_comparison"]["violations"] == 0
    assert codes["samples"] == 100 and codes["columns"] == 5
    case = {"id": model, "run_dir": str(run), "precision": cfg["precision"]}
    # No RTL artifacts are supplied. Reaching the G3 gate verifies the real G2 replay.
    with pytest.raises(ValueError, match="G3_SOURCE_REPLACED"):
        workflow.verify_candidate(case, deployment, tmp_path, g1)
    codes["softmax_lut"]["table_size"] = 8192
    workflow.write_json(codes_path, codes)
    with pytest.raises(ValueError, match="G2_FORGED_SUMMARY.*Softmax LUT metadata"):
        workflow.verify_candidate(case, deployment, tmp_path, g1)
