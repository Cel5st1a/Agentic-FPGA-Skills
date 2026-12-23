"""Export a linear Keras graph and evaluate the untouched native model."""

import json
import sys
from pathlib import Path

import numpy as np

from fixed import Grid
from records import digest, model_runtime, peak, read_inputs, save_json, write_profile


def activation_table(quantizer, grid):
    """Locate every transition of a deterministic monotone quantizer on this grid."""
    import tensorflow as tf

    cfg = quantizer.get_config()
    if type(quantizer).__name__ not in (
        "quantized_relu",
        "quantized_bits",
        "quantized_po2",
    ):
        raise ValueError(f"unsupported QActivation {type(quantizer).__name__}")
    if (
        cfg.get("use_stochastic_rounding")
        or cfg.get("qnoise_factor", 1) != 1
        or isinstance(cfg.get("alpha"), str)
    ):
        raise ValueError("QActivation requires deterministic fixed scaling")

    def values(codes):
        x = tf.convert_to_tensor(
            np.asarray(codes, dtype=np.float32) / grid.unit, dtype=tf.float32
        )
        return grid.quant(quantizer(x).numpy()).tolist()

    lo, hi = -(1 << (grid.w - 1)), (1 << (grid.w - 1)) - 1
    yl, yr = values([lo, hi])
    changes = {lo: yl}
    pending = [(lo, hi, yl, yr)]
    while pending:
        mids = [(a + b) // 2 for a, b, _, _ in pending]
        following = []
        for (a, b, left, right), mid, val in zip(pending, mids, values(mids)):
            if not left <= val <= right:
                raise ValueError("non-monotone native activation")
            for start, end, u, v in ((a, mid, left, val), (mid, b, val, right)):
                if u != v:
                    if end == start + 1:
                        changes[end] = v
                    else:
                        following.append((start, end, u, v))
        pending = following
    return sorted(changes.items())


def keras_ranges(model, rows):
    """Measure both sides of fused activations, where the integer grid clips."""
    ranges = {}
    for batch in range(0, len(rows), 8):
        x = rows[batch:batch + 8]
        for layer in model.layers:
            if type(layer).__name__ == "InputLayer":
                continue
            activation = getattr(layer, "activation", None)
            if activation is not None:
                layer.activation = lambda value: value
                try:
                    linear = peak(layer(x, training=False))
                finally:
                    layer.activation = activation
            else:
                linear = 0.0
            x = layer(x, training=False)
            ranges[layer.name] = max(ranges.get(layer.name, 0), linear, peak(x))
    return ranges


def export(model_file, weights, inputs, out, grid=None, profile=False):
    if model_file.suffix.lower() == ".onnx":
        from onnx_model import export_onnx

        return export_onnx(model_file, inputs, out, profile)
    import keras

    if grid is None:
        grid = Grid(24, 8, 4096)
    objects = {}
    if model_runtime(model_file) == "python_qkeras":
        from qkeras.utils import _add_supported_quantized_objects

        _add_supported_quantized_objects(objects)
    if weights:
        model = keras.models.model_from_json(
            model_file.read_text(encoding="utf-8-sig"), custom_objects=objects
        )
        model.load_weights(weights)
    else:
        model = keras.models.load_model(model_file, compile=False)
    if len(model.inputs) != 1 or len(model.outputs) != 1:
        raise ValueError("expected one input and one output")
    shape = list(map(int, model.input_shape[1:]))
    rows = read_inputs(inputs)
    rows = rows.reshape(len(rows), *shape)
    reference = np.asarray(model(rows, training=False)).reshape(len(rows), -1)
    if not np.isfinite(reference).all():
        raise ValueError("non-finite native output")
    sources = {str(p): digest(p) for p in (model_file, weights) if p}
    facts = dict(
        model_sha256=sources,
        inputs_sha256=digest(inputs),
        samples=len(rows),
        output_shape=list(reference.shape),
        keras_version=keras.__version__,
        interpreter=sys.executable,
        backend=keras.backend.backend(),
    )
    save_json(out / "g1/summary.json", dict(facts, verdict="PASS"))
    np.save(out / "g1/reference.npy", reference)
    save_json(out / "g1/outputs.json", reference.tolist())
    layers = []
    sequential = isinstance(model, keras.Sequential)
    previous = model.inputs[0]
    for layer in model.layers:
        kind = type(layer).__name__
        cfg = layer.get_config()
        if not sequential and kind != "InputLayer" and layer.input is not previous:
            raise ValueError(f"{layer.name}: expected a linear graph")
        previous = layer.output
        dst = list(map(int, previous.shape[1:]))
        row = dict(op=kind, name=layer.name, input_shape=shape, output_shape=dst)
        if cfg.get("data_format", "channels_last") != "channels_last":
            raise ValueError("channels_last required")
        if kind in ("QDense", "QConv2D"):
            kernel_q, bias_q = (
                layer.kernel_quantizer_internal,
                layer.bias_quantizer_internal,
            )
            kernel = kernel_q(layer.kernel) if kernel_q is not None else layer.kernel
            bias = np.zeros(dst[-1])
            if cfg["use_bias"]:
                bias = bias_q(layer.bias) if bias_q is not None else layer.bias
            kind = kind[1:]
            row.update(
                op=kind,
                kernel=np.asarray(kernel).tolist(),
                bias=np.asarray(bias).tolist(),
                kernel_quantizer=cfg["kernel_quantizer"],
                bias_quantizer=cfg["bias_quantizer"],
            )
        elif kind in ("Dense", "Conv1D", "Conv2D", "Conv2DTranspose"):
            arrays = layer.get_weights()
            row.update(
                kernel=arrays[0].tolist(),
                bias=(arrays[1] if cfg["use_bias"] else np.zeros(dst[-1])).tolist(),
            )
        if kind in ("Conv1D", "Conv2D", "Conv2DTranspose"):
            if kind == "Conv2DTranspose" and cfg.get("output_padding") is not None:
                raise ValueError("explicit output_padding is unsupported")
            if cfg.get("groups", 1) != 1 or any(
                rate != 1 for rate in cfg["dilation_rate"]
            ):
                raise ValueError("grouped or dilated convolution")
            if cfg["padding"] not in ("same", "valid"):
                raise ValueError("unsupported convolution padding")
            row.update(
                stride=cfg["strides"][0] if kind == "Conv1D" else cfg["strides"],
                padding=cfg["padding"],
            )
        if kind in ("MaxPooling1D", "MaxPooling2D"):
            if cfg["padding"] != "valid":
                raise ValueError("valid pooling required")
            row.update(pool=cfg["pool_size"], stride=cfg["strides"])
            if kind == "MaxPooling1D":
                row.update(pool=row["pool"][0], stride=row["stride"][0])
        if kind == "UpSampling2D":
            if cfg.get("interpolation", "nearest") != "nearest":
                raise ValueError("nearest upsampling required")
            row["size"] = list(cfg["size"])
        if kind == "BatchNormalization":
            axis = np.asarray(cfg["axis"]).reshape(-1)
            if len(axis) != 1 or int(axis[0]) % (len(shape) + 1) == 0:
                raise ValueError("expected one non-batch normalization axis")
            row["axis"] = int(axis[0]) % (len(shape) + 1) - 1
            scale = (np.asarray(layer.gamma) if cfg["scale"] else 1) / np.sqrt(
                np.asarray(layer.moving_variance) + cfg["epsilon"]
            )
            offset = (
                np.asarray(layer.beta) if cfg["center"] else 0
            ) - scale * np.asarray(layer.moving_mean)
            row.update(scale=scale.tolist(), offset=offset.tolist())
        embedded = getattr(layer, "activation", None)
        if kind == "QActivation" or type(embedded).__name__ in (
            "quantized_bits", "quantized_po2", "quantized_relu"
        ):
            quantizer = layer.quantizer if kind == "QActivation" else embedded
            row.update(
                op="Activation" if kind == "QActivation" else kind,
                activation="quantizer",
                quantizer=keras.utils.serialize_keras_object(quantizer),
                transitions=[] if profile else activation_table(quantizer, grid),
            )
        elif kind == "ELU":
            row.update(op="Activation", activation="elu", alpha=float(cfg["alpha"]))
        elif kind in ("Dense", "Conv1D", "Conv2D", "Conv2DTranspose", "Activation"):
            row["activation"] = cfg["activation"]
            if row["activation"] not in (
                "linear",
                "relu",
                "sigmoid",
                "softmax",
                "elu",
                "softsign",
            ):
                raise ValueError(row["activation"])
        elif kind not in (
            "InputLayer",
            "Reshape",
            "Flatten",
            "Dropout",
            "BatchNormalization",
            "MaxPooling1D",
            "MaxPooling2D",
            "UpSampling2D",
        ):
            raise ValueError(kind)
        layers.append(row)
        shape = dst
    if not sequential and previous is not model.outputs[0]:
        raise ValueError("graph output mismatch")
    ir = dict(
        schema_version=1,
        model_sha256=sources,
        input_shape=list(model.input_shape[1:]),
        output_shape=shape,
        layers=layers,
    )
    save_json(out / "model_ir.json", ir)
    if profile:
        write_profile(out, rows, ir, keras_ranges(model, rows))


if __name__ == "__main__":
    options = json.loads(sys.argv[1])
    profile = sys.argv[2:] == ["--profile"]
    grid = Grid(int(sys.argv[2]), int(sys.argv[3]), 2) if len(sys.argv) == 4 else None
    export(*(Path(x) if x else None for x in options), grid, profile=profile)
