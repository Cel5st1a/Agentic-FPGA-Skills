"""Read the self-contained float32 ONNX subset used by the oneAPI Dense and spatial paths."""

import re
import struct
from dataclasses import dataclass
from math import isfinite, prod


CHANNELS_LAST = "qonnx.custom_op.channels_last"


class OnnxModelError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise OnnxModelError(message)


def varint(data, offset):
    value = 0
    for shift in range(0, 70, 7):
        require(offset < len(data), "truncated protobuf varint")
        byte = data[offset]
        offset += 1
        require(shift < 63 or byte <= 1, "protobuf varint overflows 64 bits")
        value |= (byte & 127) << shift
        if byte < 128:
            return value, offset
    raise OnnxModelError("invalid protobuf varint")


def fields(data):
    result = {}
    offset = 0
    while offset < len(data):
        key, offset = varint(data, offset)
        number, wire = key >> 3, key & 7
        require(0 < number < 2**29 and wire in (0, 1, 2, 5), "invalid protobuf tag")
        if wire == 0:
            value, offset = varint(data, offset)
        else:
            if wire == 2:
                size, offset = varint(data, offset)
            else:
                size = 8 if wire == 1 else 4
            end = offset + size
            require(end <= len(data), "truncated protobuf field")
            value, offset = data[offset:end], end
        result.setdefault(number, []).append((wire, value))
    return result


def repeated(message, number, wire):
    entries = message.get(number, ())
    require(all(kind == wire for kind, _ in entries), f"protobuf field {number} has the wrong wire type")
    return tuple(value for _, value in entries)


def single(message, number, wire, default=None):
    values = repeated(message, number, wire)
    require(len(values) <= 1, f"duplicate protobuf field {number}")
    require(values or default is not None, f"missing protobuf field {number}")
    return values[0] if values else default


def string(value):
    try:
        return value.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise OnnxModelError("invalid UTF-8 in ONNX text field") from exc


def signed(value):
    return value if value < 2**63 else value - 2**64


def dimensions(message, number):
    dims = []
    for wire, value in message.get(number, ()):
        require(wire in (0, 2), "invalid TensorProto dimension wire type")
        if wire == 0:
            dims.append(value)
        else:
            offset = 0
            while offset < len(value):
                dim, offset = varint(value, offset)
                dims.append(dim)
    return tuple(dims)


def float32(data):
    require(len(data) % 4 == 0, "invalid float32 data length")
    return tuple(value for (value,) in struct.iter_unpack("<f", data))


@dataclass(frozen=True)
class Tensor:
    shape: tuple
    values: tuple


@dataclass(frozen=True)
class Node:
    name: str
    op: str
    inputs: tuple
    outputs: tuple
    attributes: dict
    domain: str = ""


@dataclass(frozen=True)
class Graph:
    opset: int
    inputs: dict
    outputs: dict
    initializers: dict
    nodes: tuple
    value_info: dict
    spatial: bool = False


def tensor(data):
    message = fields(data)
    require(not message.keys() & {3, 5, 6, 7, 10, 11, 13} and single(message, 14, 0, 0) == 0,
            "external, segmented or non-float32 ONNX tensor data")
    require(single(message, 2, 0) == 1, "ONNX initializers must use float32")
    shape = dimensions(message, 1)
    require(all(0 < dim < 2**63 for dim in shape), "invalid ONNX initializer shape")
    packed = message.get(4, ())
    require(all(wire in (2, 5) and len(value) % 4 == 0 for wire, value in packed),
            "invalid ONNX float_data encoding")
    require(bool(packed) != (9 in message), "ONNX float32 initializer requires exactly one data encoding")
    values = float32(b"".join(value for _, value in packed) if packed else single(message, 9, 2))
    require(len(values) == prod(shape) and all(map(isfinite, values)), "invalid ONNX initializer values")
    return string(single(message, 8, 2)), Tensor(shape, values)


def value_info(data):
    message = fields(data)
    type_proto = fields(single(message, 2, 2))
    require(not type_proto.keys() & {4, 5, 7, 8, 9}, "ONNX value must be a dense tensor")
    value = fields(single(type_proto, 1, 2))
    require(single(value, 1, 0) == 1, "ONNX graph values must use float32")
    dims = []
    for data in repeated(fields(single(value, 2, 2)), 1, 2):
        dim = fields(data)
        require(2 not in dim, "symbolic ONNX dimensions are unsupported")
        size = single(dim, 1, 0)
        require(0 < size < 2**63, "invalid ONNX value dimension")
        dims.append(size)
    return string(single(message, 1, 2)), tuple(dims)


def attribute(data):
    message = fields(data)
    kind = single(message, 20, 0)
    require(kind in (1, 2, 7), "unsupported ONNX attribute type")
    number = {1: 2, 2: 3, 7: 8}[kind]
    require(message.keys() <= {1, number, 13, 20}, "invalid ONNX attribute payload")
    if kind == 7:
        value = tuple(map(signed, dimensions(message, number)))
    else:
        value = float32(single(message, number, 5))[0] if kind == 1 else signed(single(message, number, 0))
        require(isfinite(value), "nonfinite ONNX attribute")
    return string(single(message, 1, 2)), value


def unique(pairs):
    result = {}
    for name, value in pairs:
        require(name and name not in result, f"missing or duplicate ONNX name {name!r}")
        result[name] = value
    return result


def node(data):
    message = fields(data)
    domain = string(single(message, 7, 2, b""))
    require(domain in ("", CHANNELS_LAST) and single(message, 8, 2, b"") == b"",
            "unsupported ONNX operator domain or overload")
    return Node(string(single(message, 3, 2)), string(single(message, 4, 2)),
                tuple(map(string, repeated(message, 1, 2))), tuple(map(string, repeated(message, 2, 2))),
                unique(map(attribute, repeated(message, 5, 2))), domain)


def read_graph(path):
    """Decode ONNX protobuf directly. No generated bindings or ONNX imports are needed."""
    model = fields(path.read_bytes())
    require(single(model, 1, 0) > 0 and not model.keys() & {20, 25, 26},
            "unsupported ONNX model IR, training graph, functions or device configuration")
    imports = opsets((string(single(entry, 1, 2, b"")), single(entry, 2, 0))
                     for entry in map(fields, repeated(model, 8, 2)))
    opset = imports[""]
    require(9 <= opset <= 23, f"unsupported ONNX opset {opset}")
    graph = fields(single(model, 7, 2))
    require(15 not in graph, "sparse ONNX initializers are unsupported")
    initializers = unique(map(tensor, repeated(graph, 5, 2)))
    inputs = unique(map(value_info, repeated(graph, 11, 2)))
    for name in inputs.keys() & initializers.keys():
        require(inputs[name] == initializers[name].shape, f"ONNX initializer input shape differs for {name}")
    return Graph(opset, inputs, unique(map(value_info, repeated(graph, 12, 2))),
                 initializers, tuple(map(node, repeated(graph, 1, 2))),
                 unique(map(value_info, repeated(graph, 13, 2))), CHANNELS_LAST in imports)


def opsets(entries):
    imports = {}
    for domain, version in entries:
        require(domain not in imports, f"duplicate ONNX opset {domain!r}")
        imports[domain] = version
    require("" in imports and imports.keys() <= {"", CHANNELS_LAST}
            and imports.get(CHANNELS_LAST, 1) == 1, "unsupported ONNX opset imports")
    return imports


def graph_from_onnx(model):
    """Extract the same data from a separately loaded, validated ONNX model."""
    from onnx import helper, numpy_helper

    def shapes(values):
        return {v.name: tuple(dim.dim_value for dim in v.type.tensor_type.shape.dim) for v in values}

    graph = model.graph
    imports = opsets((entry.domain, entry.version) for entry in model.opset_import)
    return Graph(
        imports[""], shapes(graph.input), shapes(graph.output),
        {t.name: Tensor(tuple(t.dims), tuple(numpy_helper.to_array(t).ravel().tolist())) for t in graph.initializer},
        tuple(Node(n.name, n.op_type, tuple(n.input), tuple(n.output),
                   {a.name: tuple(a.ints) if a.type == 7 else helper.get_attribute_value(a)
                    for a in n.attribute}, n.domain) for n in graph.node),
        shapes(graph.value_info), CHANNELS_LAST in imports,
    )


@dataclass(frozen=True)
class Dense:
    name: str
    kernel: Tensor
    bias: Tensor


@dataclass(frozen=True)
class Activation:
    name: str
    op: str


def hls_name(name, kind):
    name = name.replace(".", "_")
    require(re.fullmatch(r"[a-zA-Z0-9_]+", name), f"unsupported hls4ml layer name {name!r}")
    return kind.lower() + name if name[0].isdigit() else name


def dense_chain(graph):
    """Resolve a single static inference chain and the names emitted by hls4ml 1.3.1."""
    require(not graph.spatial and all(not n.domain for n in graph.nodes), "expected standard ONNX Dense operators")
    inputs = [(name, shape) for name, shape in graph.inputs.items() if name not in graph.initializers]
    require(len(inputs) == len(graph.outputs) == 1, "ONNX requires one data input and one output")
    (input_name, shape), = inputs
    (output_name, output_shape), = graph.outputs.items()
    require(len(shape) == len(output_shape) == 2 and shape[0] == output_shape[0] == 1,
            "ONNX requires static rank-two, batch-one input and output")
    width = shape[1]
    current = input_name
    seen = set(graph.initializers) | {current}
    names = {"input_1"}
    shapes = {input_name: shape, **{name: value.shape for name, value in graph.initializers.items()}}
    layers = []
    pending_bias = False
    for n in graph.nodes:
        require(n.name and n.outputs and n.outputs[0] and n.outputs[0] not in seen,
                f"missing or duplicate ONNX node output at {n.name!r}")
        attrs = n.attributes
        op = n.op
        if op == "Dropout":
            require(len(n.outputs) <= 2 and (len(n.outputs) == 1 or not n.outputs[1]),
                    "ONNX Dropout mask output is unsupported")
            require(attrs.keys() <= ({"ratio"} if graph.opset < 12 else set())
                    and 0 <= attrs.get("ratio", 0) <= 1, "invalid inference Dropout attributes")
        else:
            require(len(n.outputs) == 1, f"{op} requires one output")
        if op == "Add":
            require(pending_bias and len(n.inputs) == 2 and current in n.inputs and not attrs,
                    f"{n.name}: expected a constant bias Add immediately after MatMul")
            bias_name = n.inputs[1] if n.inputs[0] == current else n.inputs[0]
            previous = layers[-1]
            layers[-1] = Dense(previous.name, previous.kernel, bias_tensor(graph, bias_name, width))
        else:
            require(n.inputs and n.inputs[0] == current, f"{n.name}: ONNX graph must be a single chain")
        if op in {"MatMul", "Gemm"}:
            allowed_inputs = (2,) if op == "MatMul" else (3,) if graph.opset < 11 else (2, 3)
            require(len(n.inputs) in allowed_inputs and (op == "Gemm" or not attrs),
                    f"invalid {op} signature")
            require(op != "Gemm" or graph.opset >= 11 or n.inputs[2], "ONNX Gemm requires a bias before opset 11")
            require(attrs.keys() <= {"alpha", "beta", "transA", "transB"} and attrs.get("transA", 0) == 0
                    and attrs.get("transB", 0) in (0, 1)
                    and all(type(value) is (float if key in {"alpha", "beta"} else int)
                            for key, value in attrs.items()), "unsupported ONNX Gemm attributes")
            weight = graph.initializers.get(n.inputs[1])
            require(weight is not None and len(weight.shape) == 2, f"{n.name}: missing rank-two constant kernel")
            if attrs.get("transB", 0):
                rows, cols = weight.shape
                weight = Tensor((cols, rows), tuple(weight.values[i * cols + j] for j in range(cols) for i in range(rows)))
            require(weight.shape[0] == width, f"{n.name}: kernel input width differs")
            width = weight.shape[1]
            bias = (bias_tensor(graph, n.inputs[2], width, broadcast=True)
                    if len(n.inputs) == 3 and n.inputs[2] else Tensor((width,), (0.0,) * width))
            weight = scale_tensor(weight, attrs.get("alpha", 1.0))
            bias = scale_tensor(bias, attrs.get("beta", 1.0))
            source = hls_name(n.name, "MatMul")
            layers.append(Dense("Dense_" + source, weight, bias))
        elif op in {"Relu", "Softmax", "Identity", "Dropout"}:
            require(len(n.inputs) == 1, f"{op} requires one inference input")
            if op == "Softmax":
                axis = attrs.get("axis", 1 if graph.opset < 13 else -1)
                require(attrs.keys() <= {"axis"} and type(axis) is int and axis in (1, -1),
                        "ONNX Softmax requires the feature axis")
            elif op != "Dropout":
                require(not attrs, f"{op} does not support attributes")
            if op in {"Relu", "Softmax"}:
                layers.append(Activation(hls_name(n.name, "Activation" if op == "Relu" else op), op))
        else:
            require(op == "Add", f"unsupported ONNX operator {op!r}")
        if op in {"MatMul", "Gemm", "Relu", "Softmax"}:
            name = layers[-1].name.lower()
            require(name not in names, f"duplicate hls4ml layer name {name!r}")
            names.add(name)
        pending_bias = op == "MatMul" or (pending_bias and op in {"Identity", "Dropout"})
        current = n.outputs[0]
        seen.add(current)
        shapes[current] = (1, width)
    require(current == output_name and output_shape == (1, width)
            and any(isinstance(layer, Dense) for layer in layers), "ONNX output does not match the Dense chain")
    require(all(shapes.get(name) == dims for name, dims in graph.value_info.items()),
            "ONNX intermediate shape differs from the inferred Dense chain")
    require(all(not isinstance(layer, Activation) or layer.op != "Softmax"
                or (i == len(layers) - 1 and i > 0 and isinstance(layers[i - 1], Dense))
                for i, layer in enumerate(layers)), "ONNX Softmax requires a final Dense producer")
    return input_name, shape, output_shape, layers


def bias_tensor(graph, name, width, *, broadcast=False):
    bias = graph.initializers.get(name)
    require(bias is not None, f"missing constant ONNX bias {name!r}")
    if broadcast and bias.shape in {(), (1,), (1, 1)}:
        return Tensor((width,), bias.values * width)
    require(bias.shape in {(width,), (1, width)}, f"invalid ONNX bias shape for {name!r}")
    return Tensor((width,), bias.values)


def scale_tensor(tensor, factor):
    if factor == 1:
        return tensor
    try:
        values = tuple(struct.unpack("<f", struct.pack("<f", value * factor))[0] for value in tensor.values)
    except OverflowError as exc:
        raise OnnxModelError("Gemm coefficients overflow float32") from exc
    require(all(map(isfinite, values)), "Gemm coefficients overflow float32")
    return Tensor(tensor.shape, values)



def spatial_graph(graph):
    """Validate the static batch-one channels-last Conv graph and infer each tensor shape."""
    require(graph.spatial and graph.opset == 17, "spatial ONNX requires opset 17 and channels-last opset 1")
    inputs = graph.inputs.keys() - graph.initializers.keys()
    require(len(inputs) == len(graph.outputs) == 1, "spatial ONNX requires one input and one output")
    input_name, = inputs
    output_name, = graph.outputs
    shape = graph.inputs[input_name]
    require(len(shape) == 4 and shape[0] == 1, "spatial ONNX requires a static rank-four batch-one input")
    shapes = {input_name: shape}
    names = {hls_name(input_name, "Input").lower()}
    for n in graph.nodes:
        name = hls_name(n.name, n.op).lower()
        require(name not in names and len(n.outputs) == 1 and n.outputs[0]
                and n.outputs[0] not in shapes and n.outputs[0] not in graph.initializers,
                f"{n.name}: duplicate layer or tensor, or invalid output")
        names.add(name)
        attrs = n.attributes
        require(n.inputs and n.inputs[0] in shapes, f"{n.name}: missing preceding data tensor")
        data = shapes[n.inputs[0]]
        if n.op == "Conv" and n.domain == CHANNELS_LAST:
            require(len(n.inputs) == 3 and all(key in graph.initializers for key in n.inputs[1:]),
                    f"{n.name}: Conv requires constant weights and bias")
            weight, bias = (graph.initializers[key] for key in n.inputs[1:])
            kernel = attrs.get("kernel_shape")
            require(kernel in ((1, 1), (3, 3)) and len(weight.shape) == 4
                    and weight.shape[1:] == (*kernel, data[-1]) and bias.shape == weight.shape[:1],
                    f"{n.name}: invalid Conv kernel or bias")
            pad = kernel[0] // 2
            require(attrs.keys() <= {"kernel_shape", "group", "pads", "strides", "dilations"}
                    and type(attrs.get("group", 1)) is int and attrs.get("group", 1) == 1
                    and attrs.get("strides", (1, 1)) == attrs.get("dilations", (1, 1)) == (1, 1)
                    and attrs.get("pads", (0, 0, 0, 0)) == (pad,) * 4,
                    f"{n.name}: unsupported Conv geometry")
            result = (*data[:-1], weight.shape[0])
        elif n.op == "LeakyRelu" and not n.domain:
            require(len(n.inputs) == 1 and attrs.keys() == {"alpha"} and type(attrs["alpha"]) is float,
                    f"{n.name}: LeakyRelu requires an explicit float alpha")
            result = data
        elif n.op == "Transpose" and not n.domain:
            perm = attrs.get("perm")
            require(len(n.inputs) == 1 and attrs.keys() == {"perm"}
                    and perm in ((0, 3, 1, 2), (0, 2, 3, 1)), f"{n.name}: invalid spatial permutation")
            result = tuple(data[i] for i in perm)
        elif n.op == "Concat" and not n.domain:
            require(len(n.inputs) == 2 and n.inputs[1] in shapes and attrs.keys() == {"axis"}
                    and type(attrs["axis"]) is int and attrs["axis"] == 1, f"{n.name}: requires two axis-1 inputs")
            other = shapes[n.inputs[1]]
            require(data[2:] == other[2:], f"{n.name}: Concat spatial extents differ")
            result = (1, data[1] + other[1], *data[2:])
        else:
            raise OnnxModelError(f"{n.name}: unsupported spatial ONNX operator {n.domain}::{n.op}")
        shapes[n.outputs[0]] = result
    declared = {**shapes, **{name: value.shape for name, value in graph.initializers.items()}}
    require(graph.nodes and shapes.get(output_name) == graph.outputs[output_name]
            and graph.nodes[-1].outputs == (output_name,),
            "spatial ONNX output does not match inferred graph")
    require(all(declared.get(name) == dims for name, dims in graph.value_info.items()),
            "spatial ONNX intermediate shape differs from the inferred graph")
    return input_name, output_name, shapes


def onnx_runtime_reference(path, rows):
    import numpy as np
    import onnxruntime as ort

    graph = read_graph(path)
    if graph.spatial:
        input_name, output_name, _ = spatial_graph(graph)
        shape, output = graph.inputs[input_name][1:], graph.outputs[output_name][1:]
        serialized = spatial_runtime_model(path)
    else:
        _, input_shape, output_shape, _ = dense_chain(graph)
        shape, output = input_shape[1:], output_shape[1:]
        serialized = path.read_bytes()
    data = np.asarray(rows, dtype=np.float32)
    if data.shape[1:] != shape or not len(data) or not np.isfinite(data).all():
        raise ValueError("ONNX reference requires finite float32 input rows matching the model shape")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(serialized, sess_options=options, providers=["CPUExecutionProvider"])
    input_info, = session.get_inputs()
    output_info, = session.get_outputs()
    values = [session.run([output_info.name], {input_info.name: row[np.newaxis, ...]})[0] for row in data]
    if any(value.shape != (1, *output) or value.dtype != np.float32 for value in values):
        raise ValueError("ONNX Runtime output differs from the declared float32 tensor")
    return np.concatenate(values), {"onnxruntime": ort.__version__, "numpy": np.__version__}


def spatial_runtime_model(path):
    """Lower validated QONNX OHWI/NHWC convolutions to standard ONNX in memory."""
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(path, load_external_data=False)
    graph = model.graph
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    occupied = {name for node in graph.node for name in (*node.input, *node.output)}
    nodes = []
    for index, node in enumerate(graph.node):
        if node.domain != CHANNELS_LAST:
            nodes.append(node)
            continue
        src, weights, dst = (f"__altera_{index}_{suffix}" for suffix in ("src", "weights", "dst"))
        if occupied.intersection((src, weights, dst)):
            raise ValueError("reserved spatial ONNX rewrite tensor name")
        kernel = numpy_helper.to_array(initializers[node.input[1]])
        graph.initializer.append(numpy_helper.from_array(kernel.transpose(0, 3, 1, 2).copy(), weights))
        nodes.extend((
            helper.make_node("Transpose", [node.input[0]], [src], perm=[0, 3, 1, 2]),
            helper.make_node("Conv", [src, weights, node.input[2]], [dst],
                             **{a.name: helper.get_attribute_value(a) for a in node.attribute}),
            helper.make_node("Transpose", [dst], list(node.output), perm=[0, 2, 3, 1]),
        ))
    used = {name for node in nodes for name in node.input} | {value.name for value in graph.input}
    retained = [tensor for tensor in graph.initializer if tensor.name in used]
    del graph.initializer[:]
    graph.initializer.extend(retained)
    del graph.node[:]
    graph.node.extend(nodes)
    imports = [entry for entry in model.opset_import if entry.domain != CHANNELS_LAST]
    del model.opset_import[:]
    model.opset_import.extend(imports)
    return model.SerializeToString()
