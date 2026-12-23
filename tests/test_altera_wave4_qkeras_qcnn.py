"""QKeras oneAPI routing and independent integer arithmetic regressions."""

import json
import os
import shutil

import numpy as np
import pytest
import yaml

from test_altera_wave2_ours_pureae import MODEL_ROOT, RUNTIME, SKILLS, candidate, fixed, patch, workflow


@pytest.mark.parametrize(("name", "count"), [("qkeras_mnist_dense", 256), ("qcnn_mnist", 100)])
def test_qkeras_plan_windows_g2_and_fresh_reference_binding(tmp_path, name, count):
    base = tmp_path / name
    shutil.copytree(MODEL_ROOT / name, base)
    deployment = base / "deployment.de25nano.yaml"
    cfg = yaml.safe_load(deployment.read_text())
    profile = base / "board_profile.yaml"
    shutil.copyfile(SKILLS / "board-profiles/DE25Nano/board_profile.yaml", profile)
    cfg["board_profile"] = profile.name
    deployment.write_text(yaml.safe_dump(cfg))
    run = tmp_path / "run"
    args = candidate.parser().parse_args([
        "--deployment", str(deployment), "--runtime", str(RUNTIME), "--run-dir", str(run), "--plan-only",
    ])
    plan = candidate.build_plan(args)
    assert plan["interpreter_key"] == "python_qkeras"
    assert plan["geometry"] == [784, 10, 24, 2]
    assert not run.exists()
    if os.name == "nt":
        assert plan["commands"]["g2"][0] == plan["runtime"]["python_control"]
    for stage in ("g2", "g3", "g4"):
        command = plan["commands"][stage]
        assert command[command.index("--g1-reference") + 1].replace("\\", "/").endswith("/g1/reference-output.json")
    verification = cfg["verification"]
    inputs, refs = (base / verification[key] for key in ("inputs", "references"))
    out = tmp_path / "g2"
    assert fixed.main([
        "--deployment", str(deployment), "--inputs", str(inputs), "--g1-reference", str(refs),
        "--output", str(out), "--expected-samples", str(count), "--precision", cfg["precision"],
    ]) == 0
    report = json.loads((out / "fixed-reference.json").read_text())
    codes = json.loads((out / "g2-codes.json").read_text())
    assert report["g1_comparison"]["violations"] == 0
    assert report["g1_comparison"]["values"] == count * 10
    assert report["qkeras_quantizers"] == codes["qkeras_quantizers"]
    assert report["softmax_lut"] == codes["softmax_lut"]
    assert report["softmax_lut"]["table_size"] == 16384
    frozen = json.loads(refs.read_text())
    folder = run / "g1"
    folder.mkdir(parents=True)
    np.save(folder / "reference.npy", np.asarray(frozen))
    candidate.write_json(folder / "reference-output.json", frozen)
    candidate.write_json(folder / "reference.json", {
        "reference": candidate.digest(folder / "reference.npy"),
        "reference_json_sha256": candidate.digest(folder / "reference-output.json"),
        "source_sha256": plan["source_sha256"], "frozen_max_abs_error": 0,
    })
    assert workflow.qkeras_g1(run, deployment, cfg, frozen)[0] == frozen
    candidate.write_json(folder / "reference-output.json", [])
    with pytest.raises(ValueError, match="G1 output changed"):
        workflow.qkeras_g1(run, deployment, cfg, frozen)


def test_qkeras_coefficients_and_convergent_activation():
    qbits = {"class_name": "quantized_bits", "config": {"bits": 4, "integer": 0, "symmetric": 1}}
    values, grid = fixed.qkeras_coefficients([-2, -.3125, -.1875, .1875, .3125, 2], qbits, np, "trunc")
    assert values.tolist() == [-.875, -.25, -.25, .25, .25, .875]
    assert grid.fractional_bits == 3
    po2 = {"class_name": "quantized_po2", "config": {"bits": 4, "max_value": 1}}
    values, grid = fixed.qkeras_coefficients([-2, -.001, .00390625, .72, 4], po2, np, "trunc")
    assert values.tolist() == [-1, -2**-8, 2**-8, 1, 1]
    assert grid.fractional_bits == 8
    grid = fixed.FixedFormat(24, 2, "trunc")
    relu = fixed.qkeras_relu_grid("quantized_relu(3,1)", "trunc")
    layers = [("qact", "quantized_relu", relu, None, None)]
    result = fixed.eval_oneapi_batch([-.5, .125, .375, .625, .875, 1.25], layers, grid, None, "floor", None)
    assert [grid.decode(code) for code in result] == [0, 0, .5, .5, 1, 1.25]


def test_qcnn_valid_pool_excludes_trailing_row_and_column():
    image = np.arange(121).reshape(11, 11) / 128
    image[-1, :] = image[:, -1] = 1.5
    grid = fixed.FixedFormat(24, 2, "trunc")
    layers = [("pool", "pool2d", grid, (11, 11, 1), grid)]
    codes = fixed.eval_oneapi_batch(image.ravel(), layers, grid, None, "floor", None, spatial=True, np=np)
    np.testing.assert_array_equal(np.asarray(codes).reshape(5, 5) / grid.scale, image[1:-1:2, 1:-1:2])


def test_po2_padding_guard():
    config = "n_in=2; n_out=1; reuse_factor=2; rf_pad=1; bf_pad=0;"
    padding = "{0.0, -9223372036854775808}"
    source = "{1.0, -8}, {0.0, 0}, " + padding
    result = patch.patch_po2_weights(source, config, 4)
    assert result == "{1, -8}, {0, 0}, {0, 0}"
    assert patch.patch_po2_weights(result, config, 4) == result
    with pytest.raises(ValueError, match="active"):
        patch.patch_po2_weights(padding + ", {0.0, 0}, " + padding, config, 4)
    with pytest.raises(ValueError, match="hls4ml 1.3.1"):
        patch.patch_po2_product(patch.PO2_PRODUCT_OLD)


def test_wide_flat_dense_stages_scalar_input():
    defines = "typedef nnet::array<ac_fixed<24,2,true>, 784*1> input_t;"
    source = ("    auto input = InputPipe::read();\n"
              "    nnet::dense_resource<input_t, result_t, config2>(input, res, w2, b2);\n"
              "    ResultPipe::write(res);\n")
    header = ("class InputPipeID; using InputPipe = intel::pipe<InputPipeID, input_t, 0>;\n"
              "class ResultPipeID; using ResultPipe = intel::pipe<ResultPipeID, result_t, 0>;\n")
    staged = patch.patch_large_conv2d_input(source, defines, wide_quantized=True)
    result, types = patch.patch_spatial_pipe_lanes(staged, header)
    assert "SpatialInputLanePipe::read()" in result and "InputPipe::read()" not in result
    assert "SpatialOutputLanePipe::write" in result
    assert types.count("ac_int<32, false>") == 2
