"""Offline checks for the legacy Keras Conv2D candidate and its transport."""

import hashlib
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

SKILLS = Path(__file__).resolve().parents[1]
MODEL = SKILLS.parents[1] / "starter-models/keras_conv2d_model"
RUNTIME = SKILLS / "board-profiles/DE25Nano/runtime-altera-local.json"
sys.path.insert(0, str(SKILLS / "scripts/line"))
import run_altera_candidate as candidate  # noqa: E402

fixed = candidate.fixed


def test_legacy_sequential_parsing():
    doc = candidate.read_json(MODEL / "original/KERAS_conv2d_model.json")
    layers, shape = fixed.parse_model_graph(doc)
    assert shape == (8, 8, 1)
    assert [(layer.name, layer.class_name, layer.activation, layer.units) for layer in layers] == [
        ("conv2d_1", "Conv2D", "relu", 2),
        ("dropout_1", "Dropout", "linear", None),
        ("flatten_1", "Flatten", "linear", None),
        ("dense_1", "Dense", "softmax", 10),
    ]
    doc["config"][0]["config"].pop("batch_input_shape")
    with pytest.raises(fixed.FixedReferenceError, match="batch input shape"):
        fixed.parse_model_graph(doc)


@pytest.mark.parametrize(("padding", "kernel_shape", "strides", "out_shape", "pads", "activation"), [
    ("valid", (2, 3), (2, 1), (2, 4), ((0, 0), (0, 0)), "linear"),
    ("same", (3, 3), (1, 2), (5, 3), ((1, 1), (0, 1)), "relu"),
    ("same", (2, 4), (2, 2), (3, 3), ((0, 1), (1, 1)), "linear"),
])
def test_conv2d_hwio_windows_and_c_order_flatten(tmp_path, padding, kernel_shape, strides,
                                                  out_shape, pads, activation):
    shape = (5, 6, 2)
    image_codes = (np.arange(np.prod(shape), dtype=np.int64).reshape(shape) % 19) - 9
    kernel_codes = (np.arange(np.prod(kernel_shape) * 4).reshape(*kernel_shape, 2, 2) % 13) - 6
    bias_codes = np.array([-3, 4])
    fmt = fixed.FixedFormat(8, 4)
    conv = fixed.LayerSpec("conv", "Conv2D", activation, 2, config={
        "kernel_size": kernel_shape, "strides": strides, "padding": padding, "data_format": "channels_last",
    })
    flatten = fixed.LayerSpec("flat", "Flatten", "linear")
    # Distinct coefficients distinguish C-order from channel-first flattening.
    dense_codes = np.arange(np.prod(out_shape) * 2) % 7 - 3
    dense = fixed.LayerSpec("dense", "Dense", "linear", 1)
    with h5py.File(tmp_path / "weights.h5", "w") as weights:
        weights["conv/kernel:0"] = kernel_codes / fmt.scale
        weights["conv/bias:0"] = bias_codes / fmt.scale
        weights["dense/kernel:0"] = dense_codes[:, None] / fmt.scale
        weights["dense/bias:0"] = [0]
        layers, _, _ = fixed.oneapi_batch_layers(
            [conv, flatten, dense], weights, h5py, np, SimpleNamespace(), fmt, {}, {}, shape,
        )
    padded = np.pad(image_codes, (*pads, (0, 0)))
    expected = np.empty((*out_shape, 2), dtype=np.int64)
    for y, x in np.ndindex(out_shape):
        row, col = y * strides[0], x * strides[1]
        window = padded[row:row + kernel_shape[0], col:col + kernel_shape[1]]
        expected[y, x] = np.tensordot(window, kernel_codes, axes=3) // fmt.scale + bias_codes
    if activation == "relu":
        expected = expected.clip(min=0)
    trace = {}
    codes = fixed.eval_oneapi_batch((image_codes / fmt.scale).ravel().tolist(), layers, fmt, None,
                                    "floor", trace, spatial=True)
    flat = expected.ravel()
    assert trace["flat"] == [flat.tolist()]
    assert codes == [int(flat @ dense_codes) // fmt.scale]
    trace.clear()
    fixed.eval_oneapi_batch((image_codes / fmt.scale).ravel().tolist(), layers, fmt, None,
                            "trunc_zero", trace, spatial=True)
    assert trace["flat"] == [flat.tolist()]


def test_dropout_is_inference_passthrough():
    doc = candidate.read_json(MODEL / "original/KERAS_conv2d_model.json")
    specs, shape = fixed.parse_model_graph(doc)
    fmt = fixed.FixedFormat(16, 5)
    row = fixed._as_rows(candidate.read_json(MODEL / "verification/inputs.json"), sample_shape=shape)[0]
    config = {"hls_config": {"LayerName": {"dense_1_softmax": {"TableSize": 4096}}}}
    # Even a rate of 1 cannot change inference or the fixed-point grid.
    specs[1].config["rate"] = 1.0
    with h5py.File(MODEL / "original/KERAS_conv2d_model_weights.h5") as weights:
        def evaluate(chain):
            layers, _, _ = fixed.oneapi_batch_layers(
                chain, weights, h5py, np, SimpleNamespace(), fmt, config, {}, shape,
            )
            return fixed.eval_oneapi_batch(row, layers, fmt, None, "floor", None, spatial=True)

        assert evaluate(specs) == evaluate([spec for spec in specs if spec.class_name != "Dropout"])


def test_rank_three_rows_validate_hwc():
    image = [[[[1, 2], [3, 4]], [[5, 6], [7, 8]]]]
    assert fixed._as_rows(image, sample_shape=(2, 2, 2)) == [[1, 2, 3, 4, 5, 6, 7, 8]]
    for bad in ([[1, 2, 3, 4, 5, 6, 7, 8]], [[[[1, 2], [3, 4]], [[5, 6], [7]]]],
                [[[[1, 2], [3, 4]], [[5, 6], [7, True]]]]):
        with pytest.raises(fixed.FixedReferenceError):
            fixed._as_rows(bad, sample_shape=(2, 2, 2))


@pytest.fixture
def same_drive_run():
    cache = SKILLS.parents[1] / ".pytest_cache"
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="batch3-", dir=cache) as directory:
        yield Path(directory) / "run"


def test_batch3_plan_only_and_transport_hash(tmp_path, same_drive_run):
    run = same_drive_run
    plan_path = tmp_path / "plan.json"
    args = ["--deployment", str(MODEL / "deployment.de25nano.yaml"), "--runtime", str(RUNTIME),
            "--run-dir", str(run), "--stages", "g1"]
    assert candidate.main(args + ["--plan-only", "--plan-out", str(plan_path)],
                          runner=lambda _: pytest.fail("plan launched a subprocess")) == 0
    assert not run.exists()
    plan = candidate.read_json(plan_path)
    assert plan["geometry"] == [64, 10, 16, 5]
    assert plan["contract"]["constraints"]["resource_fraction_max"] == 1.0
    assert plan["contract"]["verification"]["samples"] == 100
    assert plan["transport_inputs"]["sample_shape"] == [8, 8, 1]
    for stage in ("g2", "g3", "g4"):
        cmd = plan["commands"][stage]
        assert Path(cmd[cmd.index("--inputs") + 1]).name == (
            "inputs.json" if stage == "g2" else "inputs.flat.json"
        )
    assert candidate.main(args, runner=lambda _: 0) == 0
    flat = run / "inputs.flat.json"
    inputs = candidate.read_json(MODEL / "verification/inputs.json")
    assert candidate.read_json(flat) == np.asarray(inputs).reshape(100, 64).tolist()
    assert hashlib.sha256(flat.read_bytes()).hexdigest() == plan["transport_inputs"]["sha256"]
    flat.write_text("[]")
    assert candidate.main(args + ["--resume"], runner=lambda _: pytest.fail("changed archive accepted")) == 2
