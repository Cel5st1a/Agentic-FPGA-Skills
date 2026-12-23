"""Lower supported ONNX graphs and independently execute the CPU reference."""

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

from records import digest, peak, read_inputs, save_json, write_profile


def export_onnx(path, inputs, out, profile=False):
    import sys

    model = onnx.load(path)
    graph = model.graph
    if len(graph.input) != 1 or len(graph.output) != 1:
        raise ValueError("one ONNX input and output required")
    entry = graph.input[0]
    shape = [d.dim_value for d in entry.type.tensor_type.shape.dim][1:]
    if not shape or min(shape) <= 0:
        raise ValueError("static sample shape required")
    tensors = {entry.name: shape}
    weights = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    layers = []
    standard = []
    names = {v for n in graph.node for v in (*n.input, *n.output)}

    def fresh(base):
        while base in names:
            base += "_"
        names.add(base)
        return base

    def emit(op, sources, dest, dst, **params):
        tensors[dest] = list(dst)
        layers.append(
            dict(
                op=op,
                name=dest,
                sources=list(sources),
                input_shape=tensors[sources[0]],
                output_shape=list(dst),
                **params,
            )
        )

    def transpose(src, dest, axes):
        dims = tensors[src]
        emit("Transpose", [src], dest, [dims[i] for i in axes], axes=axes)

    for node in graph.node:
        op, sources = node.op_type, list(node.input)
        (dest,) = node.output
        attr = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        custom = node.domain == "qonnx.custom_op.channels_last" and op == "Conv"
        quant = op in ("Quant", "IntQuant") and node.domain in (
            "qonnx.custom_op.general",
            "finn.custom_op.general",
        )
        if quant:
            if len(sources) != 4 or not all(s in weights for s in sources):
                raise ValueError("constant QONNX weight quantization required")
            data, scale, zero, width = [weights[s] for s in sources]
            if width.size != 1 or not np.all(scale > 0):
                raise ValueError("invalid QONNX weight grid")
            bits = int(width.item())
            signed, narrow = bool(attr.get("signed", 1)), bool(attr.get("narrow", 1))
            if not 2 <= bits <= 24 or bits != width.item():
                raise ValueError("unsupported QONNX bit width")
            lo = -(1 << (bits - 1)) + int(narrow) if signed else 0
            hi = (1 << (bits - int(signed))) - 1 - int(narrow and not signed)
            mode = attr.get("rounding_mode", b"ROUND")
            modes = {
                b"ROUND": ("Round", np.rint),
                b"HALF_EVEN": ("Round", np.rint),
                b"FLOOR": ("Floor", np.floor),
                b"CEIL": ("Ceil", np.ceil),
            }
            if mode not in modes:
                raise ValueError(f"unsupported QONNX rounding {mode}")
            round_op, rounding = modes[mode]
            weights[dest] = (
                rounding(np.clip(data / scale + zero, lo, hi)) - zero
            ) * scale
            # Keep G1 arithmetic in ORT. Only the integer frontend consumes
            # the independently extracted NumPy weights.
            bounds = []
            for label, value in (("min", lo), ("max", hi)):
                name = fresh(dest + "_" + label)
                bounds.append(name)
                graph.initializer.append(
                    numpy_helper.from_array(np.asarray(value, np.float32), name)
                )
            a, b, c, e, f = [
                fresh(dest + "_" + tag)
                for tag in ("div", "add", "clip", "round", "sub")
            ]
            standard.extend(
                [
                    helper.make_node("Div", sources[:2], [a]),
                    helper.make_node("Add", [a, sources[2]], [b]),
                    helper.make_node("Clip", [b, *bounds], [c]),
                    helper.make_node(round_op, [c], [e]),
                    helper.make_node("Sub", [e, sources[2]], [f]),
                    helper.make_node("Mul", [f, sources[1]], [dest]),
                ]
            )
            continue
        if node.domain not in ("", "ai.onnx") and not custom:
            raise ValueError(f"unsupported operator {node.domain}.{op}")
        if custom:
            native_inputs = sources.copy()
            for j in (0, 1):
                native_inputs[j] = fresh(dest + f"_nchw_{j}")
                standard.append(
                    helper.make_node(
                        "Transpose", [sources[j]], [native_inputs[j]], perm=[0, 3, 1, 2]
                    )
                )
            intermediate = fresh(dest + "_nchw")
            standard.append(
                helper.make_node("Conv", native_inputs, [intermediate], **attr)
            )
            standard.append(
                helper.make_node("Transpose", [intermediate], [dest], perm=[0, 2, 3, 1])
            )
        else:
            standard.append(node)
        if op == "Constant":
            weights[dest] = numpy_helper.to_array(attr["value"])
            continue
        src = sources[0]
        if op == "DequantizeLinear" and all(s in weights for s in sources):
            data, scale = (weights[s] for s in sources[:2])
            zero = weights[sources[2]] if len(sources) == 3 else 0
            dims = [1] * data.ndim
            if scale.ndim:
                dims[attr.get("axis", 1)] = -1
            weights[dest] = (
                data.astype(np.float32)
                - (np.asarray(zero).reshape(dims) if np.size(zero) > 1 else zero)
            ) * scale.reshape(dims)
        elif op == "Conv":
            k = weights[sources[1]]
            if not custom:
                before = fresh(dest + "_nhwc_input")
                transpose(src, before, [1, 2, 0])
                src = before
                k = k.transpose(0, 2, 3, 1)
            cout, kh, kw, cin = k.shape
            h, w, c = tensors[src]
            if (
                cin != c
                or attr.get("group", 1) != 1
                or attr.get("dilations", [1, 1]) != [1, 1]
                or attr.get("auto_pad", b"NOTSET") != b"NOTSET"
            ):
                raise ValueError("unsupported convolution geometry")
            sy, sx = attr.get("strides", [1, 1])
            t, left, b, r = attr.get("pads", [0] * 4)
            oh, ow = (h + t + b - kh) // sy + 1, (w + left + r - kw) // sx + 1
            target = dest if custom else fresh(dest + "_nhwc")
            emit(
                "Conv2D",
                [src],
                target,
                [oh, ow, cout],
                kernel=k.transpose(1, 2, 3, 0).tolist(),
                bias=(
                    weights[sources[2]] if len(sources) == 3 else np.zeros(cout)
                ).tolist(),
                stride=[sy, sx],
                padding="explicit" if any((t, left, b, r)) else "valid",
                pads=[t, left, b, r],
            )
            if not custom:
                transpose(target, dest, [2, 0, 1])
        elif op == "LeakyRelu":
            emit(
                "Activation",
                [src],
                dest,
                tensors[src],
                activation="leaky_relu",
                alpha=attr.get("alpha", 0.01),
            )
        elif op == "Transpose":
            perm = attr.get("perm", list(reversed(range(len(tensors[src]) + 1))))
            if perm[0] != 0:
                raise ValueError("cannot transpose batch axis")
            transpose(src, dest, [p - 1 for p in perm[1:]])
        elif op == "Concat":
            dst = tensors[src].copy()
            axis = attr["axis"] % (len(dst) + 1) - 1
            if axis < 0:
                raise ValueError("batch concatenation")
            dst[axis] = sum(tensors[s][axis] for s in sources)
            emit(op, sources, dest, dst, axis=axis)
        elif op == "Add":
            dynamic = [s for s in sources if s in tensors]
            if len(dynamic) == 2:
                dst = np.broadcast_shapes(*(tensors[s] for s in sources))
                emit(op, sources, dest, dst)
            elif len(dynamic) == 1:
                bias = weights[next(s for s in sources if s not in tensors)]
                shape_in = tensors[dynamic[0]]
                if bias.ndim > len(shape_in):
                    if bias.ndim != len(shape_in)+1 or bias.shape[0] != 1:
                        raise ValueError("batch-dependent ONNX bias")
                    bias = bias[0]
                dst = np.broadcast_shapes(shape_in, bias.shape)
                emit("BiasAdd", dynamic, dest, dst, bias=bias.tolist())
            else:
                weights[dest] = weights[sources[0]] + weights[sources[1]]
        else:
            raise ValueError(f"unsupported ONNX node {op}")

    output = graph.output[0].name
    del graph.node[:]
    graph.node.extend(standard)
    onnx.checker.check_model(model)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    rows = read_inputs(inputs).astype(np.float32)
    rows = rows.reshape(len(rows), *shape)
    ref = np.stack(
        [session.run([output], {entry.name: row[None]})[0].ravel() for row in rows]
    )
    if ref.shape[1] != np.prod(tensors[output]) or not np.isfinite(ref).all():
        raise ValueError("invalid ONNX output")
    sources = {str(path): digest(path)}
    native_graph = out / "g1/ort-model.onnx"
    native_graph.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, native_graph)
    save_json(
        out / "g1/summary.json",
        dict(
            model_sha256=sources,
            inputs_sha256=digest(inputs),
            samples=len(rows),
            output_shape=list(ref.shape),
            interpreter=sys.executable,
            backend="onnxruntime",
            executed_graph_sha256=digest(native_graph),
            onnxruntime_version=ort.__version__,
            verdict="PASS",
        ),
    )
    np.save(out / "g1/reference.npy", ref)
    save_json(out / "g1/outputs.json", ref.tolist())
    ir = dict(
        schema_version=2,
        model_sha256=sources,
        input_tensor=entry.name,
        output_tensor=output,
        input_shape=shape,
        output_shape=tensors[output],
        layers=layers,
    )
    save_json(out / "model_ir.json", ir)
    if profile:
        tensor_names = {name for node in graph.node for name in node.output}
        intermediates = [name for name in tensors
                         if name in tensor_names and name != output]
        inferred = onnx.shape_inference.infer_shapes(model)
        info = {value.name: value for value in inferred.graph.value_info}
        graph.output.extend(info[name] for name in intermediates)
        probe = ort.InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        ranges = dict.fromkeys(intermediates, 0.0)
        for row in rows:
            for name, value in zip(intermediates, probe.run(intermediates, {entry.name: row[None]})):
                ranges[name] = max(ranges[name], peak(value))
        ranges[output] = peak(ref)
        write_profile(out, rows, ir, ranges)
