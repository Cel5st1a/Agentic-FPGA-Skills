import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, allow_nan=False, indent=2), encoding="utf-8")


def read_inputs(path):
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(raw, dict):
        raw = next(raw[k] for k in ("inputs", "samples", "data") if k in raw)
    rows = np.asarray(raw, dtype=np.float64)
    if rows.ndim < 2 or rows.size == 0 or not np.isfinite(rows).all():
        raise ValueError("expected a nonempty array of finite samples")
    return rows


def model_runtime(path, runtime=None):
    if path.suffix.lower() == ".onnx":
        return "python_onnx"
    if path.suffix.lower() == ".h5" and runtime and "python_keras_h5" in runtime:
        return "python_keras_h5"
    if path.suffix.lower() != ".json":
        return "python_mlp"
    graph = json.loads(path.read_text(encoding="utf-8-sig"))
    config = graph.get("config", {})
    layers = config if isinstance(config, list) else config.get("layers", [])
    return (
        "python_qkeras"
        if any(layer["class_name"].startswith("Q") for layer in layers)
        else "python_k1"
    )


def native_backend(model, runtime):
    if model.suffix.lower() == ".json":
        return "tensorflow"
    if model_runtime(model, runtime) == "python_keras_h5":
        return runtime.get("keras_h5_backend", "tensorflow")
    return runtime.get("keras_backend", "numpy")


def peak(values):
    values = np.asarray(values)
    if not np.isfinite(values).all():
        raise ValueError("non-finite native activation or coefficient")
    return float(np.max(np.abs(values), initial=0))


def write_profile(out, rows, ir, ranges):
    save_json(
        out / "profile.json",
        dict(
            input_peak=peak(rows),
            layer_peaks=ranges,
            coefficient_peak=max(
                (peak(layer[key]) for layer in ir["layers"]
                 for key in ("kernel", "bias", "scale", "offset") if key in layer),
                default=0.0,
            ),
            input_elements=int(np.prod(ir["input_shape"])),
            output_elements=int(np.prod(ir["output_shape"])),
            activation_elements=sum(
                int(np.prod(layer["output_shape"])) for layer in ir["layers"]
                if layer["op"] not in {"InputLayer", "Flatten", "Dropout", "Reshape"}
            ),
        ),
    )
