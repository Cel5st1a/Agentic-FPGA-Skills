#!/usr/bin/env python
"""Independent fixed-point G2 reference for the K1/Keras JSON + H5 model family.

The reference is computed with scalar integer arithmetic implemented here; it does
not call hls4ml, TensorFlow or any generated kernel. It mirrors the declared
``ap_fixed<W,I>`` grid:

  * a value is quantised by scaling with ``2**fractional``, applying the selected
    rounding rule (``trunc`` = floor, the rule the verified host packer uses;
    ``round`` = round-half-up) and saturating to
    ``[-(2**(W-1)), 2**(W-1)-1]``;
  * each Dense layer accumulates the exact integer products plus the bias on the
    same grid and rescales once, so the reference states one explicit arithmetic
    model instead of approximating the generated kernel;
  * ReLU is ``max(0, code)``;
  * Sigmoid is an explicit lookup table with configurable depth, table precision
    and input range. Its index/value rules are recorded in the evidence. A table
    observed in a real generated project can be supplied with ``--lut-table``; the
    analytic table is then not claimed to be bit-identical to any vendor emitter.

The oneAPI spatial path also supports Reshape, channels-last im2col Conv1D and
Conv2D, and valid MaxPooling1D. It models each accumulator and result cast separately and
preserves channels-last indexing across Reshape and Flatten. Unsupported layers
and activations fail closed.

Dependencies: only numpy and h5py. When either is missing the script returns a
structured ``DEPENDENCY_MISSING`` report (exit 2) and writes no reference.

Usage:
  python fixed_reference.py --model-json KERAS_1layer.json \
      --weights-h5 KERAS_1layer_weights.h5 --inputs inputs.json \
      --output <new-dir> [--precision ap_fixed<24,8>] [--rounding trunc] \
      [--sigmoid-lut-depth 16384] [--sigmoid-table-precision ap_fixed<24,8>] \
      [--sigmoid-range -8,8] [--lut-table <json>] [--g1-reference <json>] \
      [--deployment deployment.yaml]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import sys
import traceback
import zipfile
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

SKILL = Path(__file__).resolve().parents[1]
SKILL_NAME = "altera-hls-convert"
SCHEMA_VERSION = 1
DEFAULT_PRECISION = "ap_fixed<24,8>"
DEFAULT_SIGMOID_DEPTH = 16384
DEFAULT_SIGMOID_RANGE = (-8.0, 8.0)
SUPPORTED_ROUNDING = ("trunc", "round")
SUPPORTED_SIGMOID_MODES = ("analytic_full", "oneapi_symmetric")
SUPPORTED_DENSE_RESCALE = ("floor", "trunc_zero")
SUPPORTED_ACTIVATIONS = {"linear", "relu", "sigmoid", "softmax", "elu", "softsign"}
BOUNDED_ACTIVATIONS = {"elu", "softsign"}
PRECISION_RE = re.compile(r"ap_fixed<(\d+),(\d+)>")

EXIT_OK = 0
EXIT_CONFIG_INVALID = 2
EXIT_BLOCKED = 3
EXIT_FAILED = 4


sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from altera_onnx import onnx_runtime_reference as onnx_runtime_reference
    from altera_samples import output_sample_shape, reference_rows
finally:
    sys.path.pop(0)


class FixedReferenceError(Exception):
    """A fail-closed G2 condition with a machine-readable code."""

    def __init__(
        self,
        code: str,
        status: str,
        message: str,
        *,
        field: str | None = None,
        missing_evidence: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status = status
        self.message = message
        self.field = field
        self.missing_evidence = dict(missing_evidence or {})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Mapping[str, Any]) -> str:
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class FixedFormat:
    """A signed two's-complement fixed-point grid with saturation."""

    total_bits: int
    integer_bits: int
    rounding: str = "trunc"

    def __post_init__(self) -> None:
        if isinstance(self.total_bits, bool) or not 1 <= self.integer_bits \
                <= self.total_bits <= 64:
            raise FixedReferenceError(
                "PRECISION_INVALID",
                "CONFIG_INVALID",
                f"invalid ap_fixed<{self.total_bits},{self.integer_bits}> grid",
            )
        if self.rounding not in SUPPORTED_ROUNDING:
            raise FixedReferenceError(
                "ROUNDING_INVALID",
                "CONFIG_INVALID",
                f"rounding must be one of {SUPPORTED_ROUNDING}; got {self.rounding!r}",
            )

    @property
    def fractional_bits(self) -> int:
        return self.total_bits - self.integer_bits

    @property
    def scale(self) -> int:
        return 1 << self.fractional_bits

    @property
    def min_code(self) -> int:
        return -(1 << (self.total_bits - 1))

    @property
    def max_code(self) -> int:
        return (1 << (self.total_bits - 1)) - 1

    def to_code(self, value: float) -> int:
        """Quantise one real value onto this grid, with saturation."""
        number = float(value)
        if not math.isfinite(number):
            raise FixedReferenceError(
                "NON_FINITE_VALUE",
                "FAILED",
                f"cannot quantise non-finite value {value!r}",
            )
        scaled = number * self.scale
        code = math.floor(scaled) if self.rounding == "trunc" else math.floor(scaled + 0.5)
        return max(self.min_code, min(self.max_code, code))

    def decode(self, code: int) -> float:
        return float(code) / self.scale

    def format_text(self) -> str:
        return f"ap_fixed<{self.total_bits},{self.integer_bits}>"

    def to_dict(self) -> dict:
        return {
            "text": self.format_text(),
            "total_bits": self.total_bits,
            "integer_bits": self.integer_bits,
            "fractional_bits": self.fractional_bits,
            "scale": self.scale,
            "rounding": self.rounding,
            "overflow": "saturate",
            "min_code": self.min_code,
            "max_code": self.max_code,
        }


def parse_precision(text: Any, field: str = "precision") -> tuple[int, int]:
    if not isinstance(text, str):
        raise FixedReferenceError(
            "PRECISION_INVALID", "CONFIG_INVALID", f"{field}: expected ap_fixed<W,I>"
        )
    match = PRECISION_RE.fullmatch(text.strip())
    if match is None:
        raise FixedReferenceError(
            "PRECISION_INVALID",
            "CONFIG_INVALID",
            f"{field}: expected ap_fixed<W,I>; actual {text!r}",
            field=field,
        )
    total, integer = (int(part) for part in match.groups())
    if not 1 <= integer <= total <= 64:
        raise FixedReferenceError(
            "PRECISION_INVALID",
            "CONFIG_INVALID",
            f"{field}: expected 1 <= I <= W <= 64; actual {text!r}",
            field=field,
        )
    return total, integer


def rescale(
    accumulator: int,
    fractional_bits: int,
    rounding: str,
    dense_rescale: str = "floor",
) -> int:
    """Rescale an exact integer accumulator by ``2**-fractional_bits``."""
    if fractional_bits <= 0:
        return accumulator
    if rounding == "trunc":
        if dense_rescale == "trunc_zero" and accumulator < 0:
            return -((-accumulator) >> fractional_bits)
        return accumulator >> fractional_bits
    half = 1 << (fractional_bits - 1)
    return (accumulator + half) >> fractional_bits


def clamp(code: int, fmt: FixedFormat) -> int:
    return max(fmt.min_code, min(fmt.max_code, code))


def wrap(code: int, fmt: FixedFormat) -> int:
    return (code - fmt.min_code) % (1 << fmt.total_bits) + fmt.min_code


@dataclass(frozen=True)
class SoftmaxTableFormat:
    grid: FixedFormat
    saturate: bool

    @classmethod
    def parse(cls, text: str) -> SoftmaxTableFormat:
        match = re.fullmatch(r"ap_fixed<\s*(\d+),\s*(\d+)\s*(?:,\s*AP_(TRN|RND)\s*,\s*AP_(WRAP|SAT)\s*)?>", text)
        if match is None:
            raise FixedReferenceError("PRECISION_INVALID", "CONFIG_INVALID", f"invalid softmax table type: {text}")
        width, integer, rounding, overflow = match.groups()
        return cls(FixedFormat(int(width), int(integer), "round" if rounding == "RND" else "trunc"),
                   overflow == "SAT")

    def cast(self, code: int) -> int:
        return clamp(code, self.grid) if self.saturate else wrap(code, self.grid)

    def quantize(self, value: float) -> int:
        numerator, denominator = value.as_integer_ratio()
        scaled = numerator * self.grid.scale
        if self.grid.rounding == "round":
            return self.cast((2 * scaled + denominator) // (2 * denominator))
        return self.cast(scaled // denominator)


DEFAULT_SOFTMAX_TABLE_PRECISION = "ap_fixed<18,8,AP_RND,AP_SAT>"


def stable_table_values(size: int, integer_bits: int, *, reciprocal: bool) -> tuple[float, ...]:
    """Reproduce oneapi_writer's sign-prefixed MSB construction and decimal literals."""
    step = math.ldexp(1.0, integer_bits - size.bit_length())
    if reciprocal:
        return (float.fromhex("0x1.fffffffffffffp+1023"), *(
            round(1.0 / (i * step), 12) for i in range(1, size)
        ))
    return (1.0, *(round(math.exp((i - size) * step), 12) for i in range(1, size)))


def stable_index(code: int, fmt: FixedFormat, size: int) -> int:
    index = (code >> (fmt.total_bits - size.bit_length())) & (size - 1)
    return index or int(code != 0)


def tree_sum(codes: list[int], fmt: SoftmaxTableFormat) -> int:
    if len(codes) == 1:
        return codes[0]
    split = 1 << ((len(codes) - 1).bit_length() - 1)
    return fmt.cast(tree_sum(codes[:split], fmt) + tree_sum(codes[split:], fmt))


@dataclass(frozen=True)
class SoftmaxLut:
    table_size: int
    exp_table_t: str
    inv_table_t: str
    implementation: str
    input_format: FixedFormat
    exponential: SoftmaxTableFormat = field(init=False)
    inverse: SoftmaxTableFormat = field(init=False)
    exp_codes: tuple[int, ...] = field(init=False, repr=False)
    inv_codes: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.implementation != "stable":
            raise FixedReferenceError("UNSUPPORTED_ACTIVATION", "CONFIG_INVALID",
                                      f"unsupported oneAPI softmax implementation: {self.implementation}")
        exp = SoftmaxTableFormat.parse(self.exp_table_t)
        inv = SoftmaxTableFormat.parse(self.inv_table_t)
        size = self.table_size
        if (type(size) is not int or size < 2 or size & (size - 1)
                or size.bit_length() > min(self.input_format.total_bits, exp.grid.total_bits)):
            raise FixedReferenceError("LUT_INVALID", "CONFIG_INVALID",
                                      "softmax table size must be a power of two with room for the sign bit")
        object.__setattr__(self, "exponential", exp)
        object.__setattr__(self, "inverse", inv)
        object.__setattr__(self, "exp_codes", tuple(
            exp.quantize(v) for v in stable_table_values(size, self.input_format.integer_bits, reciprocal=False)
        ))
        object.__setattr__(self, "inv_codes", tuple(
            inv.quantize(v) for v in stable_table_values(size, exp.grid.integer_bits, reciprocal=True)
        ))

    def to_dict(self) -> dict:
        return {key: getattr(self, key) for key in ("table_size", "exp_table_t", "inv_table_t", "implementation")}

    def apply(self, codes: list[int], output: FixedFormat) -> list[int]:
        maximum = max(codes)
        size = self.table_size
        # AC_RND has no fractional bits to discard on this same-grid subtraction.
        exp = [self.exp_codes[stable_index(clamp(x - maximum, self.input_format), self.input_format, size)]
               for x in codes]
        total = tree_sum(exp, self.exponential)
        inverse = self.inv_codes[stable_index(total, self.exponential.grid, size)]
        shift = self.exponential.grid.fractional_bits + self.inverse.grid.fractional_bits - output.fractional_bits
        return [wrap(shift_code(x * inverse, shift), output) for x in exp]


def shift_code(code: int, shift: int) -> int:
    return code >> shift if shift >= 0 else code << -shift


@dataclass(frozen=True)
class SigmoidLut:
    """An explicit Sigmoid lookup table on the output grid."""

    depth: int
    table_format: FixedFormat
    x_min: float
    x_max: float
    values: tuple[float, ...]
    source: str
    source_sha256: str | None = None
    mode: str = "analytic_full"

    def __post_init__(self) -> None:
        if isinstance(self.depth, bool) or not isinstance(self.depth, int) or self.depth < 2:
            raise FixedReferenceError(
                "LUT_INVALID",
                "CONFIG_INVALID",
                f"sigmoid LUT depth must be an integer >= 2; got {self.depth!r}",
                field="sigmoid_lut.depth",
            )
        if not self.x_min < self.x_max:
            raise FixedReferenceError(
                "LUT_INVALID",
                "CONFIG_INVALID",
                f"sigmoid LUT range must be increasing; got [{self.x_min}, {self.x_max}]",
                field="sigmoid_lut.range",
            )
        if len(self.values) != self.depth:
            raise FixedReferenceError(
                "LUT_INVALID",
                "CONFIG_INVALID",
                f"sigmoid LUT has {len(self.values)} values, not {self.depth}",
                field="sigmoid_lut.values",
            )
        if any(not math.isfinite(value) for value in self.values):
            raise FixedReferenceError(
                "LUT_INVALID", "CONFIG_INVALID", "sigmoid LUT contains non-finite values"
            )

    @property
    def step(self) -> float:
        return (self.x_max - self.x_min) / self.depth

    def lookup(self, value: float) -> float:
        """Nearest-bin lookup with clipping at both ends of the declared range."""
        if self.mode == "oneapi_symmetric":
            x = float(value)
            abs_x = -x if x < 0.0 else x
            max_val = float(self.x_max)
            index = math.floor(abs_x * (self.depth / max_val))
            if abs_x > max_val or index >= self.depth:
                index = self.depth - 1
            elif index < 0:
                index = 0
            t2 = self.values[index]
            return (1.0 - t2) if x < 0.0 else t2
        position = (float(value) - self.x_min) / (self.x_max - self.x_min)
        index = math.floor(position * self.depth)
        index = max(0, min(self.depth - 1, index))
        return self.values[index]

    def to_dict(self) -> dict:
        table_sha = hashlib.sha256(
            json.dumps(list(self.values), separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        index_rule = (
            "oneAPI symmetric [0, x_max]: index = clip(floor(|x| * (depth / x_max)), 0, depth - 1); "
            "output = (1 - table[index]) if x < 0 else table[index]"
            if self.mode == "oneapi_symmetric"
            else "index = clip(floor((x - x_min) / (x_max - x_min) * depth), 0, depth - 1)"
        )
        return {
            "depth": self.depth,
            "mode": self.mode,
            "table_format": self.table_format.to_dict(),
            "range": [self.x_min, self.x_max],
            "step": self.step,
            "index_rule": index_rule,
            "value_rule": "bin-center sigmoid quantised to the table grid, if analytic",
            "source": self.source,
            "source_sha256": self.source_sha256,
            "table_values_sha256": table_sha,
        }


def analytic_sigmoid_table(
    depth: int,
    table_format: FixedFormat,
    x_min: float,
    x_max: float,
) -> tuple[float, ...]:
    """Sigmoid at each bin centre, quantised to the table grid."""
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 2:
        raise FixedReferenceError(
            "LUT_INVALID",
            "CONFIG_INVALID",
            f"sigmoid LUT depth must be an integer >= 2; got {depth!r}",
            field="sigmoid_lut.depth",
        )
    step = (x_max - x_min) / depth
    values = []
    for index in range(depth):
        centre = x_min + (index + 0.5) * step
        # exp(-x) is finite for the declared range; clipping keeps the analytic
        # table total even if a caller names an extreme range.
        clipped = max(-700.0, min(700.0, centre))
        raw = 1.0 / (1.0 + math.exp(-clipped))
        values.append(table_format.decode(table_format.to_code(raw)))
    return tuple(values)


def provided_sigmoid_table(
    path: Path,
    depth: int,
    table_format: FixedFormat,
    x_min: float,
    x_max: float,
    np: Any,
) -> tuple[float, ...]:
    """Load an observed table (e.g. from a generated project) and quantise it."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    values = payload.get("values") if isinstance(payload, dict) else payload
    if not isinstance(values, list):
        raise FixedReferenceError(
            "LUT_INVALID",
            "CONFIG_INVALID",
            f"{path}: expected a list of table values or {{'values': [...]}}",
        )
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size != depth or not np.isfinite(array).all():
        raise FixedReferenceError(
            "LUT_INVALID",
            "CONFIG_INVALID",
            f"{path}: expected {depth} finite table values; got shape {array.shape}",
        )
    codes = [table_format.to_code(float(value)) for value in array]
    return tuple(table_format.decode(code) for code in codes)


#: Keras layer classes accepted by this reference (fail-closed otherwise).
SUPPORTED_LAYERS = {
    "InputLayer", "Dense", "Activation", "Flatten", "BatchNormalization", "Softmax",
    "Conv1D", "Conv2D", "MaxPooling1D", "MaxPooling2D", "UpSampling2D", "Reshape", "Dropout",
    "QDense", "QConv2D", "QActivation",
}
DENSE_LAYERS = {"Dense", "QDense"}
CONV_LAYERS = {"Conv1D", "Conv2D", "QConv2D"}
QUANTIZED_LAYERS = {"QDense", "QConv2D", "QActivation"}
SPATIAL_LAYERS = CONV_LAYERS | {"MaxPooling1D", "MaxPooling2D", "UpSampling2D", "Reshape"}


@dataclass(frozen=True)
class LayerSpec:
    name: str
    class_name: str
    activation: str
    units: int | None = None
    input_shape: tuple[int, ...] = ()
    config: Mapping[str, Any] = field(default_factory=dict)


def parse_onnx_model(path):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from altera_onnx import Dense, OnnxModelError, Tensor, dense_chain, hls_name, read_graph, spatial_graph
    finally:
        sys.path.pop(0)
    try:
        graph = read_graph(path)
        if graph.spatial:
            input_name, output_name, shapes = spatial_graph(graph)
            specs, weights = [], {}
            for node in graph.nodes:
                name = hls_name(node.name, node.op)
                config = dict(node.attributes)
                data_inputs = node.inputs[:1] if node.op == "Conv" else node.inputs
                result = node.outputs[0]
                config.update(tensor_inputs=data_inputs, tensor_output=result)
                kind, units = node.op, None
                if kind == "Conv":
                    kind = "Conv2D"
                    kernel, bias = (graph.initializers[key] for key in node.inputs[1:])
                    units, height, width, channels = kernel.shape
                    # QONNX stores OHWI; im2col expects HWIO (output channel last).
                    taps = height * width * channels
                    hwio = tuple(kernel.values[o * taps + i] for i in range(taps) for o in range(units))
                    weights[name] = Tensor((height, width, channels, units), hwio), bias
                    config.update(kernel_size=(height, width), padding="same")
                specs.append(LayerSpec(name, kind, "linear", units, shapes[data_inputs[0]][1:], config))
            return specs, shapes[input_name][1:], shapes[output_name][1:], weights
        _, shape, output, chain = dense_chain(graph)
    except OnnxModelError as exc:
        raise FixedReferenceError("ONNX_MODEL_INVALID", "CONFIG_INVALID", str(exc)) from exc
    specs = []
    weights = {}
    for layer in chain:
        if isinstance(layer, Dense):
            specs.append(LayerSpec(layer.name, "Dense", "linear", layer.bias.shape[0]))
            weights[layer.name] = layer.kernel, layer.bias
        else:
            specs.append(LayerSpec(layer.name, "Activation", layer.op.lower()))
    return specs, shape[1:], output[1:], weights


def _activation_name(config: Mapping[str, Any]) -> str:
    activation = config.get("activation")
    if activation is None or activation == "":
        return "linear"
    if not isinstance(activation, str):
        raise FixedReferenceError("UNSUPPORTED_ACTIVATION", "CONFIG_INVALID", f"unsupported activation {activation!r}")
    return activation.strip().lower()


def model_layer_configs(payload: Mapping[str, Any]) -> tuple[dict, list[dict]]:
    """Read Keras layer configs, including legacy list-form Sequential."""
    if not isinstance(payload, Mapping):
        raise FixedReferenceError(
            "MODEL_UNREADABLE", "CONFIG_INVALID", "model JSON is not a mapping"
        )
    config = payload.get("config")
    if isinstance(config, list) and payload.get("class_name") == "Sequential":
        config = {"layers": config}
    if not isinstance(config, dict):
        raise FixedReferenceError(
            "MODEL_UNREADABLE", "CONFIG_INVALID", "model JSON has no config mapping"
        )
    raw_layers = config.get("layers")
    if not isinstance(raw_layers, list) or not raw_layers:
        raise FixedReferenceError(
            "MODEL_UNREADABLE", "CONFIG_INVALID", "model JSON has no layers"
        )
    if any(not isinstance(layer, dict) or "class_name" not in layer
           or not isinstance(layer.get("config"), dict) for layer in raw_layers):
        raise FixedReferenceError("MODEL_UNREADABLE", "CONFIG_INVALID", "invalid Keras layer entry")
    return config, raw_layers


def model_input_shape(payload: Mapping[str, Any], layers: list[dict]) -> tuple[int, ...]:
    inputs = [layer for layer in layers if layer.get("class_name") == "InputLayer"]
    if not inputs and payload.get("class_name") == "Sequential":
        inputs = layers[:1]
    if len(inputs) != 1:
        raise FixedReferenceError("UNSUPPORTED_GRAPH", "CONFIG_INVALID", "expected one Keras input")
    config = inputs[0]["config"]
    shape = config.get("batch_input_shape") or config.get("batch_shape")
    if not shape and inputs[0].get("class_name") == "InputLayer":
        shape = config.get("input_shape")
    if (not isinstance(shape, list) or len(shape) < 2
            or any(type(dim) is not int or dim <= 0 for dim in shape[1:])):
        raise FixedReferenceError("MODEL_UNREADABLE", "CONFIG_INVALID", "invalid Keras batch input shape")
    return tuple(shape[1:])


def parse_model_graph(payload: Mapping[str, Any]) -> tuple[list[LayerSpec], tuple[int, ...]]:
    """Parse a Keras JSON model into a validated linear layer chain."""
    config, raw_layers = model_layer_configs(payload)
    by_name: dict[str, dict] = {}
    order: list[str] = []
    for raw in raw_layers:
        name = raw.get("name") or raw["config"].get("name")
        if not isinstance(name, str) or not name:
            raise FixedReferenceError("MODEL_UNREADABLE", "CONFIG_INVALID", "layer entry is missing name")
        if name in by_name:
            raise FixedReferenceError(
                "MODEL_UNREADABLE", "CONFIG_INVALID", f"duplicate layer name {name!r}"
            )
        by_name[name] = raw
        order.append(name)

    predecessors: dict[str, str] = {}
    for name in order:
        inbound = by_name[name].get("inbound_nodes") or []
        if inbound and isinstance(inbound[0], dict):
            nodes = inbound
            inbound = []
            for node in nodes:
                args = node.get("args", [])
                kwargs = dict(node.get("kwargs", {}))
                if by_name[name]["class_name"] == "Dropout" and kwargs.get("training") is False:
                    kwargs.pop("training")
                if len(args) != 1 or set(kwargs) - {"mask"} or kwargs.get("mask") is not None:
                    raise ValueError("unsupported Keras 3 graph input")
                inbound.append([args[0]["config"]["keras_history"]])
        if not inbound:
            continue
        if len(inbound) != 1 or len(inbound[0]) != 1:
            raise FixedReferenceError(
                "UNSUPPORTED_GRAPH",
                "CONFIG_INVALID",
                f"layer {name!r} has a branched or merged input; this reference "
                "covers one linear chain only",
            )
        previous = str(inbound[0][0][0])
        if previous not in by_name:
            raise FixedReferenceError(
                "MODEL_UNREADABLE", "CONFIG_INVALID", f"layer {previous!r} not found"
            )
        predecessors[name] = previous
    if payload.get("class_name") == "Sequential" and not predecessors:
        predecessors.update(zip(order[1:], order))

    output_layers = config.get("output_layers") or []
    if output_layers and isinstance(output_layers[0], str):
        output_layers = [output_layers]
    if isinstance(output_layers, list) and output_layers:
        if len(output_layers) != 1:
            raise FixedReferenceError(
                "UNSUPPORTED_GRAPH",
                "CONFIG_INVALID",
                "model JSON declares multiple outputs; this reference supports one",
            )
        current = str(output_layers[0][0])
    else:
        # Sequential models may omit input/output_layers; the layer order is the chain.
        current = order[-1]
    if current not in by_name:
        raise FixedReferenceError(
            "MODEL_UNREADABLE", "CONFIG_INVALID", f"output layer {current!r} not found"
        )
    chain = [current]
    seen = {current}
    while chain[-1] in predecessors:
        previous = predecessors[chain[-1]]
        if previous in seen:
            raise FixedReferenceError(
                "UNSUPPORTED_GRAPH", "CONFIG_INVALID", f"cyclic layer chain at {previous!r}"
            )
        seen.add(previous)
        chain.append(previous)
    chain.reverse()
    if len(chain) != len(order):
        missing = [name for name in order if name not in seen]
        raise FixedReferenceError(
            "UNSUPPORTED_GRAPH",
            "CONFIG_INVALID",
            f"layers outside the input->output chain: {missing}; this reference "
            "covers one linear chain only",
        )
    if by_name[chain[0]]["class_name"] != "InputLayer" and not (
        payload.get("class_name") == "Sequential" and chain == order
        and all(layer["class_name"] != "InputLayer" for layer in raw_layers)
    ):
        raise FixedReferenceError(
            "UNSUPPORTED_GRAPH",
            "CONFIG_INVALID",
            f"chain starts at {chain[0]!r}, not an InputLayer",
        )

    specs: list[LayerSpec] = []
    input_shape = model_input_shape(payload, raw_layers)
    for name in chain:
        raw = by_name[name]
        class_name = str(raw["class_name"])
        if class_name not in SUPPORTED_LAYERS:
            raise FixedReferenceError(
                "UNSUPPORTED_LAYER",
                "CONFIG_INVALID",
                f"layer {name!r} class {class_name!r} is not supported; supported: "
                f"{sorted(SUPPORTED_LAYERS)}",
                field=f"layers[{name}].class_name",
                missing_evidence={"supported_layers": sorted(SUPPORTED_LAYERS)},
            )
        layer_config = raw["config"]
        if class_name == "InputLayer":
            specs.append(LayerSpec(name=name, class_name=class_name, activation="linear"))
            continue
        activation = {"Softmax": "softmax", "QActivation": "linear"}.get(class_name)
        if activation is None:
            activation = _activation_name(layer_config)
        if class_name in {"BatchNormalization", "Softmax"} and layer_config.get("axis", -1) not in (
            -1, 1, [-1], [1]
        ):
            raise FixedReferenceError("UNSUPPORTED_LAYER", "CONFIG_INVALID", f"unsupported axis for {name!r}")
        if activation not in SUPPORTED_ACTIVATIONS:
            raise FixedReferenceError(
                "UNSUPPORTED_ACTIVATION",
                "CONFIG_INVALID",
                f"layer {name!r} activation {activation!r} is not supported; "
                f"supported: {sorted(SUPPORTED_ACTIVATIONS)}",
                field=f"layers[{name}].config.activation",
                missing_evidence={"supported_activations": sorted(SUPPORTED_ACTIVATIONS)},
            )
        units = None
        if class_name in {"Conv2D", "QConv2D"} and "kernel_size" not in layer_config:
            raise FixedReferenceError("UNSUPPORTED_LAYER", "CONFIG_INVALID", f"{name}: missing kernel_size")
        if class_name in DENSE_LAYERS | CONV_LAYERS:
            units = layer_config.get("units" if class_name in DENSE_LAYERS else "filters")
            if isinstance(units, bool) or not isinstance(units, int) or units <= 0:
                raise FixedReferenceError(
                    "MODEL_UNREADABLE",
                    "CONFIG_INVALID",
                    f"{class_name} layer {name!r} has invalid output channels {units!r}",
                )
        specs.append(
            LayerSpec(name=name, class_name=class_name, activation=activation, units=units, config=layer_config)
        )
    return specs, input_shape


def keras_h5_metadata(h5file):
    version = h5file.attrs.get("keras_version")
    if isinstance(version, bytes):
        version = version.decode("utf-8", errors="replace")
    version_pattern = r"[23]\.\d+\.\d+(?:(?:a|b|rc)\d+)?(?:\.post\d+)?(?:\.dev\d+)?(?:\+[\w.-]+)?"
    if not isinstance(version, str) or not re.fullmatch(version_pattern, version, flags=re.ASCII):
        raise ValueError("missing, malformed, or unsupported HDF5 keras_version")
    config = h5file.attrs.get("model_config")
    if not isinstance(config, (str, bytes)) or not hasattr(h5file.get("model_weights"), "keys"):
        raise ValueError("keras_h5 requires embedded model_config and model_weights")
    model = json.loads(config)
    if not isinstance(model, dict):
        raise ValueError("HDF5 model_config must be a Keras model object")
    return version, model


def _dataset_kind(name: str) -> str | None:
    lowered = name.rsplit("/", 1)[-1].lower()
    if lowered in {"kernel:0", "kernel", "weight", "weights", "w"}:
        return "kernel"
    if lowered in {"bias:0", "bias", "b"}:
        return "bias"
    return None


def load_dense_weights(h5file: Any, layer_name: str, h5py: Any, *, kernel_rank: int = 2) -> dict[str, Any]:
    """Locate a named Keras 2 or Keras 3 Dense or convolution kernel and bias."""
    if "layers" in h5file:
        matches = []
        for group in h5file["layers"].values():
            variables = group.get("vars")
            if variables is None:
                continue
            name = variables.attrs.get("name")
            if isinstance(name, bytes):
                name = name.decode("utf-8")
            if name == layer_name and "0" in variables and "1" in variables:
                matches.append(variables)
        if len(matches) == 1:
            kernel, bias = matches[0]["0"][()], matches[0]["1"][()]
            if kernel.ndim != kernel_rank or bias.shape != (kernel.shape[-1],):
                raise FixedReferenceError("WEIGHTS_SHAPE", "CONFIG_INVALID", f"invalid weights for {layer_name!r}")
            return {"kernel": kernel, "bias": bias}
        if matches:
            raise FixedReferenceError("WEIGHTS_INVALID", "CONFIG_INVALID", f"ambiguous weights for {layer_name!r}")
    candidates = (
        (layer_name, layer_name),
        (layer_name,),
        ("model_weights", layer_name, layer_name),
        ("model_weights", layer_name),
    )
    group = None
    for parts in candidates:
        node = h5file
        try:
            for part in parts:
                node = node[part]
        except (KeyError, TypeError):
            continue
        if isinstance(node, h5py.Group):
            group = node
            break
    if group is None:
        raise FixedReferenceError(
            "WEIGHTS_MISSING",
            "CONFIG_INVALID",
            f"weights for layer {layer_name!r} not found in the H5 file",
            field=f"weights[{layer_name}]",
        )
    declared = [name.decode("utf-8") if isinstance(name, bytes) else str(name)
                for name in group.attrs.get("weight_names", [])]
    found: dict[str, Any] = {}
    if declared:
        for name in declared:
            dataset = group.get(name)
            if dataset is None:
                dataset = group.get(name.split("/")[-1])
            kind = _dataset_kind(name)
            if dataset is not None and kind is not None:
                found[kind] = dataset[()]
    if not found:
        collected: dict[str, Any] = {}

        def visitor(name: str, obj: Any) -> None:
            kind = _dataset_kind(name)
            if kind is not None and isinstance(obj, h5py.Dataset):
                collected.setdefault(kind, obj[()])

        group.visititems(visitor)
        found = collected
    if "kernel" not in found or "bias" not in found:
        raise FixedReferenceError(
            "WEIGHTS_MISSING",
            "CONFIG_INVALID",
            f"layer {layer_name!r} is missing kernel/bias (found {sorted(found)})",
            field=f"weights[{layer_name}]",
        )
    return {"kernel": found["kernel"], "bias": found["bias"]}


def load_batchnorm_weights(h5file: Any, spec: LayerSpec, h5py: Any, np: Any) -> tuple[Any, Any]:
    """Read Keras 2 weights and compute the affine coefficients in their stored dtype."""
    root = h5file.get("model_weights", h5file)
    group = root.get(spec.name)
    found = {}

    def visitor(name: str, obj: Any) -> None:
        key = name.rsplit("/", 1)[-1].split(":", 1)[0]
        if isinstance(obj, h5py.Dataset) and key in {"gamma", "beta", "moving_mean", "moving_variance"}:
            if key in found:
                raise ValueError(f"duplicate BatchNormalization weight {spec.name}.{key}")
            found[key] = np.asarray(obj[()])

    if isinstance(group, h5py.Group):
        group.visititems(visitor)
    required = {"moving_mean", "moving_variance"}
    required.update(key for key, flag in (("gamma", "scale"), ("beta", "center")) if spec.config.get(flag, True))
    if required - found.keys():
        raise FixedReferenceError("WEIGHTS_MISSING", "CONFIG_INVALID",
                                  f"BatchNormalization {spec.name!r} missing {sorted(required - found.keys())}")
    mean, variance = found["moving_mean"], found["moving_variance"]
    if mean.ndim != 1 or not mean.size or any(v.shape != mean.shape for v in found.values()):
        raise FixedReferenceError("WEIGHTS_SHAPE", "CONFIG_INVALID",
                                  f"BatchNormalization {spec.name!r} needs matching channel vectors")
    variance = variance + float(spec.config.get("epsilon", 0.001))
    if not (variance > 0).all():
        raise FixedReferenceError("WEIGHTS_INVALID", "CONFIG_INVALID",
                                  f"BatchNormalization {spec.name!r} requires positive variance plus epsilon")
    gamma = found["gamma"] if "gamma" in required else 1.0
    beta = found["beta"] if "beta" in required else 0.0
    scale = gamma / np.sqrt(variance)
    return scale, beta - mean * scale


def softmax_lut(args: Any, config: Mapping[str, Any], input_format: FixedFormat) -> SoftmaxLut:
    precision = config.get("Precision", {})
    precision = precision if isinstance(precision, Mapping) else {}
    return SoftmaxLut(
        getattr(args, "softmax_table_size", None) if getattr(args, "softmax_table_size", None) is not None
        else config.get("table_size", config.get("TableSize", 1024)),
        getattr(args, "softmax_exp_table_precision", None)
        or config.get("exp_table_t", precision.get("exp_table", DEFAULT_SOFTMAX_TABLE_PRECISION)),
        getattr(args, "softmax_inv_table_precision", None)
        or config.get("inv_table_t", precision.get("inv_table", DEFAULT_SOFTMAX_TABLE_PRECISION)),
        getattr(args, "softmax_implementation", None) or config.get("implementation", config.get("Implementation", "stable")),
        input_format,
    )


@dataclass(frozen=True)
class BoundedActivationLut:
    activation: str
    input_format: FixedFormat
    size: int
    table_format: FixedFormat
    values: tuple[int, ...] = field(repr=False)

    @classmethod
    def from_config(cls, activation, config, input_format):
        size = config.get("table_size", config.get("TableSize", 1024))
        minimum = 8 if activation == "elu" else 16
        if type(size) is not int or not minimum <= size <= 32768 or size & (size - 1):
            raise ValueError(f"unsupported oneAPI {activation} table size: {size}")
        precision = config.get("Precision", {})
        table = config.get("table_t", precision.get("table", "ap_fixed<18,8>")
                           if isinstance(precision, Mapping) else "ap_fixed<18,8>")
        table_format = FixedFormat(*parse_precision(table), "trunc")
        quantize = SoftmaxTableFormat(table_format, False).quantize
        points = (lo + (hi - lo) * (i + 0.5) / bins
                  for lo, hi, _, bins in cls.segments(activation, size) for i in range(bins))
        values = (math.expm1(-x) if activation == "elu" else x / (1 + x) for x in points)
        return cls(activation, input_format, size, table_format, tuple(map(quantize, values)))

    @staticmethod
    def segments(activation, size):
        if activation == "elu":
            return ((0, 1, 0, size // 2), (1, 2, size // 2, size // 4),
                    (2, 4, 3 * size // 4, size // 8), (4, 8, 7 * size // 8, size // 8))
        return ((0, 2, 0, size // 2), (2, 4, size // 2, size // 4), (4, 8, 3 * size // 4, size // 8),
                (8, 16, 7 * size // 8, size // 16), (16, 32, 15 * size // 16, size // 16))

    def apply(self, codes, result):
        fractional = self.input_format.fractional_bits
        elu = self.activation == "elu"
        unit = 1 << fractional
        limit = (8 if elu else 32) * unit
        table_frac = self.table_format.fractional_bits
        segments = self.segments(self.activation, self.size)
        outputs = []
        for code in codes:
            if elu and code >= 0:
                outputs.append(cast_code(code, fractional, result))
                continue
            if code <= -limit or code >= limit:
                index = self.size - 1
            else:
                magnitude = abs(code)
                lo, hi, offset, bins = next(segment for segment in segments if magnitude < segment[1] * unit)
                index = offset + (magnitude - lo * unit) * bins // ((hi - lo) * unit)
            value = cast_code(self.values[index], table_frac, result)
            outputs.append(wrap(-value, result) if not elu and code < 0 else value)
        return outputs

    def to_dict(self):
        return {
            "table_size": self.size,
            "input_format": self.input_format.to_dict(),
            "table_format": self.table_format.to_dict(),
            "domain": [-8, 0] if self.activation == "elu" else [-32, 32],
            "sampling": "bin_center",
            "index_policy": "signed_bounds_before_index",
            "segments": [list(s) for s in self.segments(self.activation, self.size)],
            **({"alpha": 1.0} if self.activation == "elu" else {}),
        }


def reshape_dimensions(shape, target):
    if (not isinstance(target, (list, tuple)) or not target
            or any(type(dim) is not int or dim == 0 or dim < -1 for dim in target)
            or target.count(-1) > 1):
        raise FixedReferenceError("INPUT_SHAPE_MISMATCH", "CONFIG_INVALID", f"invalid Reshape target {target!r}")
    size = math.prod(shape)
    known = math.prod(dim for dim in target if dim != -1)
    if (size % known if -1 in target else size != known):
        raise FixedReferenceError("INPUT_SHAPE_MISMATCH", "CONFIG_INVALID", f"cannot reshape {shape} to {target}")
    return tuple(size // known if dim == -1 else dim for dim in target)


def window_geometry(spec, shape):
    """Return (output width, taps, stride, left pad, right pad) for channels-last windows."""
    config = spec.config
    if len(shape) != 2 or config.get("data_format") not in (None, "channels_last"):
        raise FixedReferenceError("UNSUPPORTED_GRAPH", "CONFIG_INVALID", f"{spec.name}: expected (time, channels)")
    conv = spec.class_name == "Conv1D"

    def size(key, default=None):
        value = config.get(key, default)
        if isinstance(value, (list, tuple)) and len(value) == 1:
            value = value[0]
        if type(value) is not int or value <= 0:
            raise FixedReferenceError("UNSUPPORTED_LAYER", "CONFIG_INVALID", f"{spec.name}: invalid {key}")
        return value

    taps = size("kernel_size" if conv else "pool_size")
    stride = size("strides", 1 if conv else taps) if config.get("strides") is not None else (1 if conv else taps)
    padding = config.get("padding", "valid")
    if conv and (size("dilation_rate", 1) != 1 or config.get("groups", 1) != 1):
        raise FixedReferenceError("UNSUPPORTED_LAYER", "CONFIG_INVALID", f"{spec.name}: requires unit dilation and groups")
    return window_axis(spec.name, shape[0], taps, stride, padding, allow_same=conv)


def window_axis(name, extent, taps, stride, padding, *, allow_same):
    if padding == "same" and allow_same:
        width = (extent + stride - 1) // stride
        pad = max(0, (width - 1) * stride + taps - extent)
        return width, taps, stride, pad // 2, pad - pad // 2
    if padding != "valid" or extent < taps:
        raise FixedReferenceError("UNSUPPORTED_LAYER", "CONFIG_INVALID", f"{name}: invalid window or padding {padding}")
    return (extent - taps) // stride + 1, taps, stride, 0, 0


def conv2d_windows(spec, shape):
    """Build channels-last im2col gathers with -1 as the zero padding index."""
    config = spec.config
    if len(shape) != 3 or config.get("data_format") not in (None, "channels_last"):
        raise FixedReferenceError("UNSUPPORTED_GRAPH", "CONFIG_INVALID", f"{spec.name}: expected (height, width, channels)")

    def pair(key, default=None):
        values = config.get(key, default)
        if type(values) is int:
            values = (values, values)
        if (not isinstance(values, (list, tuple)) or len(values) != 2
                or any(type(value) is not int or value <= 0 for value in values)):
            raise FixedReferenceError("UNSUPPORTED_LAYER", "CONFIG_INVALID", f"{spec.name}: invalid {key}")
        return tuple(values)

    if pair("dilation_rate", 1) != (1, 1) or config.get("groups", 1) != 1:
        raise FixedReferenceError("UNSUPPORTED_LAYER", "CONFIG_INVALID", f"{spec.name}: requires unit dilation and groups")
    if spec.activation not in {"linear", "relu"}:
        raise FixedReferenceError("UNSUPPORTED_ACTIVATION", "CONFIG_INVALID", f"{spec.name}: requires linear or relu")
    height, width, channels = shape
    kernel_h, kernel_w = pair("kernel_size")
    stride_h, stride_w = pair("strides", 1)
    padding = config.get("padding", "valid")
    out_h, _, _, top, _ = window_axis(spec.name, height, kernel_h, stride_h, padding, allow_same=True)
    out_w, _, _, left, _ = window_axis(spec.name, width, kernel_w, stride_w, padding, allow_same=True)
    windows = [
        tuple((row * width + col) * channels + channel if 0 <= row < height and 0 <= col < width else -1
              for row in range(y * stride_h - top, y * stride_h - top + kernel_h)
              for col in range(x * stride_w - left, x * stride_w - left + kernel_w)
              for channel in range(channels))
        for y in range(out_h) for x in range(out_w)
    ]
    return (out_h, out_w, spec.units), (kernel_h, kernel_w, channels, spec.units), windows


def inferred_accumulator(input_fmt, weight_fmt, bias_fmt, terms):
    integer = max(input_fmt.integer_bits + weight_fmt.integer_bits + (terms - 1).bit_length(),
                  bias_fmt.integer_bits) + 1
    frac = max(input_fmt.fractional_bits + weight_fmt.fractional_bits, bias_fmt.fractional_bits)
    # Inferred internal AC types can be wider than the supported transport grids.
    return integer + frac, integer


def qkeras_quantizer(raw):
    """Decode the supported deterministic QKeras 0.9.0 quantizer declarations."""
    if isinstance(raw, str):
        match = re.fullmatch(r"quantized_relu\(\s*(\d+)\s*(?:,\s*(\d+)\s*)?\)", raw)
        if match:
            return "quantized_relu", {"bits": int(match[1]), "integer": int(match[2] or 0)}
    if isinstance(raw, Mapping) and isinstance(raw.get("config"), Mapping):
        kind, cfg = raw.get("class_name"), raw["config"]
        if (kind in {"quantized_relu", "quantized_bits", "quantized_po2"}
                and not cfg.get("use_stochastic_rounding") and cfg.get("qnoise_factor", 1) == 1):
            return kind, cfg
    raise ValueError(f"unsupported QKeras quantizer {raw!r}")


def qkeras_relu_grid(raw, rounding):
    kind, cfg = qkeras_quantizer(raw)
    bits, integer = cfg["bits"], cfg.get("integer", 0)
    if (kind != "quantized_relu" or not 0 <= integer < bits < 63
            or cfg.get("negative_slope", 0) or cfg.get("use_sigmoid", 0)
            or cfg.get("relu_upper_bound") is not None or not cfg.get("is_quantized_clip", True)):
        raise ValueError(f"unsupported QKeras activation {raw!r}")
    # The extra sign bit represents the unsigned generated grid in FixedFormat.
    return FixedFormat(bits + 1, integer + 1, rounding)


def qkeras_coefficients(values, raw, np, rounding):
    """Quantize original H5 coefficients before casting to the emitted oneAPI grid."""
    kind, cfg = qkeras_quantizer(raw)
    bits = cfg["bits"]
    values = np.asarray(values, dtype=np.float32)
    if not 2 <= bits <= 16 or not np.isfinite(values).all():
        raise ValueError("invalid QKeras coefficient width or values")
    if kind == "quantized_po2":
        max_value = cfg.get("max_value")
        if (not isinstance(max_value, (int, float)) or not 0 < max_value <= 1 or bits > 5
                or cfg.get("quadratic_approximation") or cfg.get("log2_rounding", "rnd") != "rnd"):
            raise ValueError("PO2 requires deterministic nearest rounding and a positive max_value <= 1")
        # max_value <= 1 leaves the quantizer's exponent sign bit available for magnitude.
        min_exp = -(1 << (bits - 1))
        magnitude = np.abs(values)
        epsilon = np.float32(1e-7)
        clipped = np.clip(magnitude, min(epsilon, max_value), max_value)
        exponents = np.rint(np.log(clipped) / np.float32(math.log(2))).astype(np.int64)
        exponents = np.where(magnitude < epsilon, min_exp, np.maximum(exponents, min_exp))
        return np.ldexp(np.where(values < 0, -1.0, 1.0), exponents), FixedFormat(2 - min_exp, 2, rounding)
    if kind != "quantized_bits":
        raise ValueError(f"unsupported QKeras coefficient quantizer {kind}")
    integer, signed = cfg.get("integer", 0), int(bool(cfg.get("keep_negative", True)))
    alpha = cfg.get("alpha")
    alpha = 1 if alpha is None else alpha
    if not 0 <= integer < bits or not isinstance(alpha, (int, float)) or not math.isfinite(alpha):
        raise ValueError("quantized_bits requires a fixed integer width and numeric alpha")
    scale = 1 << (bits - signed)
    fractional = bits - signed - integer
    minimum = signed * (-scale + int(bool(cfg.get("symmetric", 0))))
    quantized = np.ldexp(np.clip(np.rint(np.ldexp(values, fractional)), minimum, scale - 1), -fractional)
    return quantized * alpha, FixedFormat(bits, integer + 1, rounding)


def oneapi_batch_layers(specs, h5file, h5py, np, args, fmt, contract, layer_precisions, input_shape=(),
                        *, onnx_weights=None):
    """Prepare the optimized oneAPI chain and quantize folded weights once."""
    configs = (contract.get("hls_config") or {}).get("LayerName") or {}
    layers, formats = [], {}
    lut = None
    current_fmt = fmt
    is_onnx = onnx_weights is not None
    spatial = len(input_shape) > 1 or any(spec.class_name in SPATIAL_LAYERS for spec in specs)
    bounded = any(spec.activation in BOUNDED_ACTIVATIONS for spec in specs)
    is_qkeras = any(spec.class_name in QUANTIZED_LAYERS for spec in specs)
    array_math = spatial or is_onnx or bounded or is_qkeras
    shape = input_shape
    if (spatial or bounded or is_qkeras) and contract.get("io_type", "io_parallel") != "io_parallel":
        raise FixedReferenceError("UNSUPPORTED_GRAPH", "CONFIG_INVALID", "array G2 requires oneAPI io_parallel")
    specs = [spec for spec in specs if spec.class_name not in {"InputLayer", "Dropout"}
             and (spatial or spec.class_name != "Flatten")
             and (spec.class_name != "Activation" or spec.activation != "linear")]
    fused = set()
    vectorized_spatial = any(s.class_name in {"MaxPooling2D", "UpSampling2D", "Transpose"} for s in specs)
    tensor_formats = {}
    if specs and "tensor_inputs" in specs[0].config:
        tensor_formats[specs[0].config["tensor_inputs"][0]] = fmt

    def activation_result(name):
        precision = configs.get(name, {}).get("Precision", {})
        default = layer_precisions.get(name, fmt.format_text())
        result = precision.get("result", default) if isinstance(precision, Mapping) else precision
        return FixedFormat(*parse_precision(result), fmt.rounding)

    for index, spec in enumerate(specs):
        name = spec.name
        if name in fused:
            continue
        tensor_output = spec.config.get("tensor_output")
        if tensor_output:
            shape = spec.input_shape
            current_fmt = tensor_formats[spec.config["tensor_inputs"][0]]
        config = configs.get(name, {})
        precision = config.get("Precision", {})
        if isinstance(precision, str):
            precision = {"result": precision, "weight": precision, "bias": precision, "scale": precision}
        default = layer_precisions.get(name, fmt.format_text())

        def grid(role, default=default, precision=precision):
            return FixedFormat(*parse_precision(precision.get(role, default)), fmt.rounding)

        if spec.class_name in {"Reshape", "Flatten"}:
            if spec.config.get("data_format") not in (None, "channels_last"):
                raise FixedReferenceError("UNSUPPORTED_LAYER", "CONFIG_INVALID", f"{name}: requires channels_last")
            shape = reshape_dimensions(shape, spec.config.get("target_shape", (-1,)) if
                                       spec.class_name == "Reshape" else (-1,))
            layers.append((name, "alias", None, None, None))
        elif spec.class_name == "MaxPooling1D":
            width, taps, stride, _, _ = window_geometry(spec, shape)
            accum_fmt = fmt if precision.get("accum") == "auto" else grid("accum")
            result_fmt = current_fmt if precision.get("result") == "auto" else grid("result")
            layers.append((name, "pool", result_fmt, (width, taps, stride, shape[1]), accum_fmt))
            shape, current_fmt = (width, shape[1]), result_fmt
        elif spec.class_name in {"MaxPooling2D", "UpSampling2D"}:
            if len(shape) != 3 or spec.config.get("data_format") not in (None, "channels_last"):
                raise ValueError(f"{name}: expected a channels-last image")
            height, width, channels = shape
            pooling = spec.class_name == "MaxPooling2D"
            if pooling:
                pool = tuple(spec.config.get("pool_size", (2, 2)))
                stride = tuple(spec.config.get("strides") or pool)
                if pool != (2, 2) or stride != pool or spec.config.get("padding", "valid") != "valid":
                    raise ValueError(f"{name}: requires valid 2x2 max pooling with stride 2")
                if min(height, width) < 2:
                    raise ValueError(f"{name}: max pooling window exceeds the input")
                shape = (height // 2, width // 2, channels)
                operation = "pool2d"
            else:
                if (tuple(spec.config.get("size", (2, 2))) != (2, 2)
                        or spec.config.get("interpolation", "nearest") != "nearest"):
                    raise ValueError(f"{name}: requires nearest-neighbor 2x2 resize")
                shape = (height * 2, width * 2, channels)
                operation = "resize"
            result_fmt = current_fmt if precision.get("result", "auto" if is_qkeras else None) == "auto" else grid("result")
            accum = fmt if precision.get("accum") == "auto" else grid("accum")
            layers.append((name, operation, result_fmt, (height, width, channels), accum if pooling else None))
            current_fmt = result_fmt
        elif spec.class_name in {"LeakyRelu", "Transpose", "Concat"}:
            result_fmt = grid("result")
            if spec.class_name == "LeakyRelu":
                alpha = spec.config["alpha"]
                param_precision = precision.get("param", "auto")
                if param_precision == "auto":
                    # hls4ml 1.3.1 uses up to 8 magnitude bits plus a sign bit
                    # on the smallest binary grid that spans the literal.
                    numerator, denominator = alpha.as_integer_ratio()
                    limit = numerator + 1 if numerator > 0 else -numerator
                    integer = (limit - 1).bit_length() - (denominator.bit_length() - 1)
                    fraction = min(8 - integer, denominator.bit_length() - 1) if numerator else 0
                    operand = (math.floor(math.ldexp(alpha, fraction)), fraction)
                else:
                    param = grid("param")
                    operand = (SoftmaxTableFormat(param, False).quantize(alpha), param.fractional_bits)
                operation = "leaky_relu"
            elif spec.class_name == "Transpose":
                perm = tuple(i - 1 for i in spec.config["perm"][1:])
                operand = np.arange(math.prod(shape)).reshape(shape).transpose(perm).ravel().tolist()
                operation = "transpose"
            else:
                operand = spec.config["tensor_inputs"][1]
                operation = "concat"
            layers.append((name, operation, result_fmt, operand, None))
            current_fmt = result_fmt
        elif spec.class_name == "QActivation":
            if "result" in precision or name in layer_precisions:
                raise ValueError(f"{name}: QActivation result is quantizer-owned")
            current_fmt = qkeras_relu_grid(spec.config["activation"], fmt.rounding)
            layers.append((name, "quantized_relu", current_fmt, None, None))
        elif spec.class_name in DENSE_LAYERS | CONV_LAYERS:
            conv = spec.class_name in CONV_LAYERS
            conv2d = spec.class_name in {"Conv2D", "QConv2D"}
            quantized = spec.class_name in QUANTIZED_LAYERS
            kernel_rank = 4 if conv2d else 3 if conv else 2
            if is_onnx:
                kernel_data, bias_data = onnx_weights[name]
                weights = {role: np.asarray(tensor.values, dtype=np.float32).reshape(tensor.shape)
                           for role, tensor in (("kernel", kernel_data), ("bias", bias_data))}
            else:
                weights = load_dense_weights(h5file, name, h5py, kernel_rank=kernel_rank)
            # hls4ml folds BN with NumPy on the arrays loaded from Keras. Keep
            # their dtype until the fixed-point cast to match the emitted coefficients.
            kernel = np.asarray(weights["kernel"])
            bias = np.asarray(weights["bias"])
            windows = None
            output_shape = (spec.units,)
            if conv:
                implementation = config.get("implementation", config.get("Implementation", "im2col")).lower()
                if implementation != "im2col" or config.get("Strategy", contract.get("strategy", "Resource")).lower() != "resource":
                    raise FixedReferenceError("UNSUPPORTED_LAYER", "CONFIG_INVALID", f"{name}: requires Resource im2col")
                if conv2d:
                    output_shape, expected, windows = conv2d_windows(spec, shape)
                else:
                    width, taps, stride, left, _ = window_geometry(spec, shape)
                    channels = shape[1]
                    expected = (taps, channels, spec.units)
                    output_shape = (width, spec.units)
                    windows = (width, taps, stride, left, channels)
            else:
                expected = (*shape, spec.units) if array_math and len(shape) == 1 else None
            if ((expected is not None and kernel.shape != expected)
                    or kernel.ndim != kernel_rank or kernel.shape[-1] != spec.units
                    or bias.shape != (spec.units,) or (spatial and not conv and len(shape) != 1)):
                raise FixedReferenceError("WEIGHTS_SHAPE", "CONFIG_INVALID", f"weights do not match {name!r}")
            # A fixed Dense result suppresses the upstream FuseBatchNormalization pass.
            explicit_result = precision.get("result")
            followers = specs[index + 1:]
            next_activation = next((s.activation for s in followers if s.class_name != "BatchNormalization"
                                    and (s.class_name != "Activation" or s.activation != "linear")), None)
            fixed_result = explicit_result != "auto" if explicit_result else (
                spec.activation == "softmax" or (spec.activation == "linear" and next_activation == "softmax")
                or name in layer_precisions or not followers
                or (conv and (spec.activation != "linear" or followers[0].class_name != "BatchNormalization"))
            )
            if is_onnx and not explicit_result:
                fixed_result = bool(tensor_output) or not followers or followers[0].activation == "softmax"
            result_fmt = grid("result") if fixed_result else None
            if not conv2d and spec.activation == "linear" and result_fmt is None and followers:
                for follower in followers:
                    if follower.class_name != "BatchNormalization":
                        break
                    scale, offset = load_batchnorm_weights(h5file, follower, h5py, np)
                    if scale.shape != bias.shape:
                        raise FixedReferenceError("WEIGHTS_SHAPE", "CONFIG_INVALID",
                                                  f"BatchNormalization channels do not match {name!r}")
                    kernel = kernel * scale
                    bias = bias * scale + offset
                    fused.add(follower.name)
            if quantized:
                if {"weight", "bias"} & precision.keys():
                    raise ValueError(f"{name}: QKeras weight and bias types are quantizer-owned")
                kernel_quantizer, bias_quantizer = (spec.config[f"{role}_quantizer"] for role in ("kernel", "bias"))
                for raw in (kernel_quantizer, bias_quantizer):
                    _, settings = qkeras_quantizer(raw)
                    if settings.get("alpha") not in (1, None):
                        raise ValueError(f"{name}: hls4ml ApplyAlpha is outside the supported QKeras graph")
                kernel, weight_fmt = qkeras_coefficients(kernel, kernel_quantizer, np, fmt.rounding)
                bias, bias_fmt = qkeras_coefficients(bias, bias_quantizer, np, fmt.rounding)
            else:
                weight_fmt, bias_fmt = grid("weight"), grid("bias")
            formats[name] = weight_fmt
            if array_math:
                filters = kernel.reshape(-1, spec.units).T
                inferred = inferred_accumulator(current_fmt, weight_fmt, bias_fmt, filters.shape[1])
                accum_fmt = (grid("accum") if precision.get("accum", "auto") != "auto"
                             else FixedFormat(*inferred, fmt.rounding))
                if result_fmt is None:
                    result_fmt = FixedFormat(*inferred, fmt.rounding)
                weights_codes = _weight_codes(filters, weight_fmt)
                bias_codes = _weight_codes(bias, bias_fmt)
                operation = "dot2d" if conv2d else "dot"
                product_bits = current_fmt.total_bits + weight_fmt.total_bits
                shift = accum_fmt.fractional_bits - current_fmt.fractional_bits - weight_fmt.fractional_bits
                if (vectorized_spatial and conv2d and fmt.rounding == "trunc" and product_bits <= 62
                        and 0 <= shift < 63 and accum_fmt.total_bits < 63 and result_fmt.total_bits < 63
                        and abs(accum_fmt.fractional_bits - result_fmt.fractional_bits) < 63):
                    operation = "dot2d_int64"
                    weights_codes = np.asarray(weights_codes[0], dtype=np.int64).T, weights_codes[1]
                    windows = np.asarray(windows, dtype=np.intp)
                layers.append((name, operation, result_fmt, (weights_codes, accum_fmt, windows), bias_codes))
                shape = output_shape
            else:
                layers.append((name, "dense", result_fmt, _weight_codes(kernel.T, weight_fmt),
                               _weight_codes(bias, bias_fmt)))
            current_fmt = result_fmt
            if (not is_onnx and not quantized and (not conv or conv2d)
                    and spec.activation == "linear" and fixed_result and result_fmt is not None):
                # Keras 2 splits embedded activations into separate nodes. hls4ml
                # retains the linear node when its explicitly sized input needs a cast.
                linear_name = f"{name}_linear"
                linear_fmt = activation_result(linear_name)
                if linear_fmt != result_fmt:
                    layers.append((linear_name, "linear", linear_fmt, None, None))
                    current_fmt = linear_fmt
        elif spec.class_name == "BatchNormalization":
            if spatial:
                raise FixedReferenceError("UNSUPPORTED_GRAPH", "CONFIG_INVALID", "spatial BatchNormalization is unsupported")
            scale, bias = load_batchnorm_weights(h5file, spec, h5py, np)
            current_fmt = grid("result")
            layers.append((name, "normalize", current_fmt, _weight_codes(scale, grid("scale")),
                           _weight_codes(bias, grid("bias"))))
        if tensor_output:
            tensor_formats[tensor_output] = current_fmt
        if spec.activation == "softmax":
            if lut is not None or current_fmt is None or (spatial and len(shape) != 1):
                raise FixedReferenceError("LUT_INVALID", "CONFIG_INVALID",
                                          "oneAPI stable softmax needs one explicitly sized input grid")
            generated_name = f"{name}_softmax" if spec.class_name in DENSE_LAYERS else name
            lut = softmax_lut(args, configs.get(generated_name, {}), current_fmt)
            current_fmt = activation_result(generated_name)
            layers.append((generated_name, "softmax", current_fmt, lut, None))
        elif spec.activation in BOUNDED_ACTIVATIONS:
            if current_fmt is None:
                raise ValueError(f"{name}: {spec.activation} requires a fixed-point input grid")
            generated_name = f"{name}_{spec.activation}" if spec.class_name in {"Dense", *CONV_LAYERS} else name
            table = BoundedActivationLut.from_config(spec.activation, configs.get(generated_name, {}), current_fmt)
            current_fmt = activation_result(generated_name)
            layers.append((generated_name, spec.activation, current_fmt, table, None))
        elif spec.activation != "linear":
            activation_fmt = (activation_result(f"{name}_{spec.activation}")
                              if spatial and (spec.class_name == "Dense" or spec.class_name in CONV_LAYERS)
                              else fmt if spec.class_name == "Dense" else grid("result"))
            layers.append((spec.name, spec.activation, activation_fmt, None, None))
            current_fmt = activation_fmt
    return layers, formats, lut


def _weight_codes(values, fmt):
    # hls4ml prints fixed weights with one decimal place per fractional bit
    # before C++ casts each literal to AC_TRN/AC_WRAP.
    table_format = SoftmaxTableFormat(fmt, False)
    places = fmt.fractional_bits

    def quantize(value):
        return table_format.quantize(float(f"{float(value):.{places}f}"))

    if values.ndim == 1:
        return [quantize(value) for value in values], places
    return [[quantize(value) for value in row] for row in values], places


def cast_code(code, fractional, fmt, mode="floor"):
    shift = fractional - fmt.fractional_bits
    return wrap(rescale(code, shift, fmt.rounding, mode) if shift >= 0 else shift_code(code, shift), fmt)


def eval_oneapi_batch(row, layers, fmt, sigmoid, dense_rescale, trace, *, spatial=False, bindings=None, np=None):
    # The oneAPI arrays wrap on input assignment, as does the transport packing.
    quantize = SoftmaxTableFormat(fmt, False).quantize if spatial else fmt.to_code
    codes = [quantize(value) for value in row]
    fractional = fmt.fractional_bits
    tensors = {next(iter(bindings.values()))[0]: (codes, fractional)} if bindings else {}
    for name, operation, result, weights, bias in layers:
        if bindings:
            source, target = bindings[name]
            codes, fractional = tensors[source]
        if operation == "alias":
            pass  # Reshape and Flatten emit aliases over the same C-order codes.
        elif operation == "dot2d_int64":
            (coefficients, w_frac), accum, windows = weights
            offsets, b_frac = bias
            shift = accum.fractional_bits - fractional - w_frac
            values = np.asarray([*codes, 0], dtype=np.int64)[windows] @ coefficients
            # Int64 overflow preserves the low bits needed by the narrower AC_WRAP accumulator.
            values = (values << shift) + [cast_code(code, b_frac, accum) for code in offsets]
            sign = 1 << (accum.total_bits - 1)
            values = ((values + sign) & (2 * sign - 1)) - sign
            shift = accum.fractional_bits - result.fractional_bits
            values = values >> shift if shift >= 0 else values << -shift
            sign = 1 << (result.total_bits - 1)
            codes = (((values + sign) & (2 * sign - 1)) - sign).ravel().tolist()
            fractional = result.fractional_bits
        elif operation in {"dot", "dot2d"}:
            (coefficients, w_frac), accum, geometry = weights
            offsets, b_frac = bias
            if geometry is None:
                windows = [codes]
            elif operation == "dot2d":
                padded = [*codes, 0]
                windows = ([padded[index] for index in window] for window in geometry)
            else:
                width, taps, stride, left, channels = geometry
                positions = [codes[i:i + channels] for i in range(0, len(codes), channels)]
                zero = [0] * channels
                windows = ([code for t in range(out * stride - left, out * stride - left + taps)
                            for code in (positions[t] if 0 <= t < len(positions) else zero)]
                           for out in range(width))
            initial = [cast_code(offset, b_frac, accum) for offset in offsets]
            product_frac = fractional + w_frac
            mode = "floor" if operation == "dot2d" else dense_rescale
            codes = [
                cast_code(wrap(offset + sum(cast_code(a * b, product_frac, accum) for a, b in zip(window, coeff)),
                               accum), accum.fractional_bits, result, mode)
                for window in windows for offset, coeff in zip(initial, coefficients)
            ]
            fractional = result.fractional_bits
        elif operation == "pool":
            width, taps, stride, channels = weights
            codes = [
                cast_code(cast_code(max(codes[(out * stride + tap) * channels + channel] for tap in range(taps)),
                                    fractional, bias), bias.fractional_bits, result)
                for out in range(width) for channel in range(channels)
            ]
            fractional = result.fractional_bits
        elif operation in {"pool2d", "resize"}:
            height, width, channels = weights
            image = np.asarray(codes).reshape(height, width, channels)
            if operation == "pool2d":
                out_h, out_w = height // 2, width // 2
                selected = image[:2*out_h, :2*out_w].reshape(out_h, 2, out_w, 2, channels).max(axis=(1, 3))
            else:
                selected = image.repeat(2, axis=0).repeat(2, axis=1)
            codes = selected.ravel().tolist()
            if operation == "pool2d":
                codes = [cast_code(code, fractional, bias) for code in codes]
                fractional = bias.fractional_bits
            codes = [cast_code(code, fractional, result) for code in codes]
            fractional = result.fractional_bits
        elif operation == "leaky_relu":
            alpha, alpha_frac = weights
            codes = [cast_code(code, fractional, result) if code > 0 else
                     cast_code(code * alpha, fractional + alpha_frac, result) for code in codes]
            fractional = result.fractional_bits
        elif operation == "quantized_relu":
            shift = fractional - result.fractional_bits
            if shift > 0:
                # Round ties to even, matching AC_RND_CONV on the unsigned result.
                half = 1 << (shift - 1)
                codes = [(code + half - 1 + ((code >> shift) & 1)) >> shift for code in codes]
            else:
                codes = [shift_code(code, shift) for code in codes]
            codes = [max(0, min(result.max_code, code)) for code in codes]
            fractional = result.fractional_bits
        elif operation == "transpose":
            codes = [cast_code(codes[i], fractional, result) for i in weights]
            fractional = result.fractional_bits
        elif operation == "concat":
            other, other_frac = tensors[weights]
            codes = ([cast_code(code, fractional, result) for code in codes]
                     + [cast_code(code, other_frac, result) for code in other])
            fractional = result.fractional_bits
        elif operation in {"softmax", *BOUNDED_ACTIVATIONS}:
            codes = weights.apply(codes, result)
            fractional = result.fractional_bits
        elif operation in {"dense", "normalize"}:
            coefficients, w_frac = weights
            offsets, b_frac = bias
            product_frac = fractional + w_frac
            acc_frac = max(product_frac, b_frac)
            if operation == "dense":
                if len(codes) != len(coefficients[0]):
                    raise FixedReferenceError("WEIGHTS_SHAPE", "CONFIG_INVALID", f"Dense input width changed at {name!r}")
                products = [sum(a * b for a, b in zip(codes, coeff)) for coeff in coefficients]
            else:
                if len(codes) != len(coefficients):
                    raise FixedReferenceError("WEIGHTS_SHAPE", "CONFIG_INVALID", f"BatchNormalization input width changed at {name!r}")
                products = [value * scale for value, scale in zip(codes, coefficients)]
            codes = [(product << (acc_frac - product_frac)) + (offset << (acc_frac - b_frac))
                     for product, offset in zip(products, offsets)]
            fractional = acc_frac
            if result is not None:
                shift = fractional - result.fractional_bits
                mode = dense_rescale if operation == "dense" else "floor"
                codes = [wrap(rescale(code, shift, result.rounding, mode) if shift >= 0
                              else shift_code(code, shift), result) for code in codes]
                fractional = result.fractional_bits
        else:
            if operation == "relu":
                codes = [max(0, code) for code in codes]
            codes = [wrap(shift_code(code, fractional - result.fractional_bits), result) for code in codes]
            codes = _apply_activation(operation, codes, result, sigmoid)
            fractional = result.fractional_bits
        if bindings:
            tensors[target] = (codes, fractional)
        if trace is not None:
            trace.setdefault(name, []).append(list(codes))
    return [wrap(shift_code(code, fractional - fmt.fractional_bits), fmt) for code in codes]


def _as_rows(payload: Any, field: str = "inputs", *, sample_shape=None) -> list[list[float]]:
    """Validate each declared sample shape and flatten it in C-order, including HWC."""
    if isinstance(payload, dict):
        payload = next(
            (payload[key] for key in ("inputs", "samples", "data") if key in payload),
            None,
        )
    if not isinstance(payload, list) or not payload:
        raise FixedReferenceError(
            "INPUT_INVALID", "CONFIG_INVALID", f"{field}: expected a nonempty sample list"
        )
    def flatten(sample, shape):
        if not shape:
            if not isinstance(sample, (int, float)) or isinstance(sample, bool) or not math.isfinite(sample):
                raise ValueError("expected a finite numeric scalar")
            return [float(sample)]
        if not isinstance(sample, list) or len(sample) != shape[0]:
            raise ValueError(f"expected dimension {shape[0]}")
        return [value for part in sample for value in flatten(part, shape[1:])]

    rows: list[list[float]] = []
    for index, row in enumerate(payload):
        if not isinstance(row, list) or not row:
            raise FixedReferenceError(
                "INPUT_INVALID",
                "CONFIG_INVALID",
                f"{field}[{index}]: expected a nonempty numeric list",
            )
        try:
            values = flatten(row, sample_shape if sample_shape is not None else (len(row),))
        except (TypeError, ValueError) as exc:
            raise FixedReferenceError(
                "INPUT_INVALID",
                "CONFIG_INVALID",
                f"{field}[{index}]: {exc}",
            ) from exc
        rows.append(values)
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise FixedReferenceError(
            "INPUT_INVALID", "CONFIG_INVALID", f"{field}: ragged sample rows"
        )
    return rows


def compare_with_g1(
    values: Sequence[Sequence[float]],
    reference: Sequence[Sequence[float]],
    *,
    atol: float,
    rtol: float,
) -> dict:
    """Diagnostic comparison of G2 values against the original-model output (G1)."""
    if len(values) != len(reference) or any(
        len(left) != len(right) for left, right in zip(values, reference, strict=True)
    ):
        raise FixedReferenceError(
            "G1_REFERENCE_INVALID",
            "CONFIG_INVALID",
            "G1 reference shape differs from the fixed reference output",
        )
    errors = [
        abs(left - right)
        for row_a, row_b in zip(values, reference, strict=True)
        for left, right in zip(row_a, row_b, strict=True)
    ]
    tolerances = [
        atol + rtol * abs(right)
        for row_b in reference
        for right in row_b
    ]
    violations = [
        index for index, (error, tolerance) in enumerate(zip(errors, tolerances, strict=True))
        if error > tolerance
    ]
    first = []
    for index in violations[:20]:
        sample = index // max(1, len(reference[0]))
        output = index % max(1, len(reference[0]))
        first.append(
            {
                "sample": sample,
                "output": output,
                "value": values[sample][output],
                "reference": reference[sample][output],
                "abs_error": errors[index],
                "tolerance": tolerances[index],
            }
        )
    return {
        "status": "PASS" if not violations else "FAIL",
        "diagnostic": True,
        "rule": "abs(error) <= atol + rtol * abs(reference)",
        "atol": atol,
        "rtol": rtol,
        "values": len(errors),
        "violations": len(violations),
        "max_abs_error": max(errors),
        "first_failing": first,
    }


def _deployment_lut_defaults(contract: Mapping[str, Any]) -> tuple[dict, dict]:
    """Read Sigmoid table depth/table precision from the deployment's hls_config."""
    defaults: dict[str, Any] = {"source": "cli_default"}
    layer_config = ((contract.get("hls_config") or {}).get("LayerName") or {})
    if not isinstance(layer_config, dict):
        return defaults, {}
    for layer, config in layer_config.items():
        if not isinstance(config, dict) or "TableSize" not in config:
            continue
        depth = config.get("TableSize")
        if isinstance(depth, bool) or not isinstance(depth, int) or depth < 2:
            continue
        precision = config.get("Precision")
        table_precision = None
        if isinstance(precision, dict):
            table_precision = precision.get("table")
        elif isinstance(precision, str):
            table_precision = precision
        defaults = {
            "depth": depth,
            "table_precision": table_precision,
            "layer": layer,
            "source": f"deployment.hls_config.LayerName.{layer}.TableSize",
        }
        return defaults, config
    return defaults, {}


def run(
    args: argparse.Namespace,
    *,
    dependency_loader: Callable[[], Any] | None = None,
) -> dict:
    """Execute the G2 reference computation and return its evidence report."""
    report: dict = {
        "schema_version": SCHEMA_VERSION,
        "stage": "altera_fixed_reference_g2",
        "skill": SKILL_NAME,
        "status": "FAILED",
        "error_code": None,
        "reasons": [],
        "missing_evidence": {},
        "model": None,
        "inputs": None,
        "quantization": None,
        "sigmoid_lut": None,
        "outputs": None,
        "g1_comparison": None,
        "numerical_verdict": "NOT_A_BOARD_OR_ACCEPTANCE_CLAIM",
    }
    output_dir = args.output.resolve()
    evidence_path = output_dir / "fixed-reference.json"
    codes_path = output_dir / "g2-codes.json"
    try:
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FixedReferenceError(
                "OUTPUT_NOT_EMPTY",
                "CONFIG_INVALID",
                f"output directory is not empty: {output_dir}",
                field="--output",
            )
        try:
            deps = (dependency_loader or _load_dependencies)()
        except ImportError as exc:
            raise FixedReferenceError(
                "DEPENDENCY_MISSING",
                "BLOCKED",
                f"the fixed reference needs numpy and h5py: {exc}",
                missing_evidence={"python_modules": ["numpy", "h5py"],
                                  "import_error": str(exc)},
            ) from exc
        np = deps.numpy
        h5py = deps.h5py

        archive = getattr(args, "keras_archive", None)
        keras_h5 = getattr(args, "keras_h5", None)
        onnx_model = getattr(args, "onnx_model", None)
        model_json, weights_h5 = args.model_json, args.weights_h5
        if not (archive or keras_h5 or onnx_model or model_json or weights_h5) and args.deployment:
            import yaml
            deployment_config = yaml.safe_load(args.deployment.read_text(encoding="utf-8-sig"))
            model = deployment_config["model"]
            source = args.deployment.parent / model["path"]
            if model["frontend"] == "keras_archive":
                archive = source
            elif model["frontend"] == "onnx":
                onnx_model = source
            elif model["frontend"] == "keras_h5":
                keras_h5 = source
            elif model["frontend"] == "qkeras_json_weights":
                associated = model.get("associated_files")
                if (source.suffix.lower() != ".json" or not isinstance(associated, list)
                        or len(associated) != 1 or not associated[0].endswith("_weights.h5")):
                    raise ValueError("QKeras requires JSON and one _weights.h5")
                model_json, weights_h5 = source, args.deployment.parent / associated[0]
        if sum(map(bool, (archive, keras_h5, onnx_model, model_json or weights_h5))) != 1:
            raise ValueError("provide exactly one model source (ONNX, Keras archive, Keras H5, or JSON/H5)")
        if not (archive or keras_h5 or onnx_model or (model_json and weights_h5)):
            raise ValueError("Keras JSON requires weights H5")
        model_path = (onnx_model or archive or keras_h5 or model_json).resolve()
        if keras_h5 and model_path.suffix.lower() != ".h5":
            raise ValueError("keras_h5 requires a .h5 file")
        weights_path = model_path if archive or keras_h5 or onnx_model else weights_h5.resolve()
        inputs_path = args.inputs.resolve()
        for path, field in (
            (model_path, "--onnx-model" if onnx_model else "--keras-h5" if keras_h5 else "--model-json"),
            (weights_path, "--weights-h5"),
            (inputs_path, "--inputs"),
        ):
            if not path.is_file():
                raise FixedReferenceError(
                    "INPUT_FILE_MISSING",
                    "CONFIG_INVALID",
                    f"{field} not found: {path}",
                    field=field,
                )

        precision_text = args.precision
        total_bits, integer_bits = parse_precision(precision_text)
        fmt = FixedFormat(total_bits, integer_bits, args.rounding)

        contract: dict = {}
        if args.deployment:
            deployment_path = args.deployment.resolve()
            if not deployment_path.is_file():
                raise FixedReferenceError(
                    "DEPLOYMENT_MISSING",
                    "CONFIG_INVALID",
                    f"deployment not found: {deployment_path}",
                    field="--deployment",
                )
            try:
                import yaml

                contract = yaml.safe_load(
                    deployment_path.read_text(encoding="utf-8-sig")
                ) or {}
            except ImportError as exc:  # pragma: no cover - declared dependency
                raise FixedReferenceError(
                    "DEPENDENCY_MISSING", "BLOCKED", f"PyYAML is required: {exc}"
                ) from exc
            if not isinstance(contract, dict):
                raise FixedReferenceError(
                    "DEPLOYMENT_INVALID", "CONFIG_INVALID", "deployment is not a mapping"
                )
            if keras_h5 and (contract.get("model") or {}).get("associated_files", []) != []:
                raise ValueError("keras_h5 requires an empty associated_files list")
            declared = contract.get("precision")
            if declared is not None and str(declared).strip() != precision_text.strip():
                raise FixedReferenceError(
                    "PRECISION_CONFLICT",
                    "CONFIG_INVALID",
                    f"--precision {precision_text!r} contradicts deployment precision "
                    f"{declared!r}; the reference must use the deployment grid",
                    field="precision",
                )
            report["deployment"] = {
                "path": str(deployment_path),
                "sha256": sha256_file(deployment_path),
            }

        layer_precisions: dict[str, str] = {}
        for entry in args.layer_precision or []:
            if "=" not in entry:
                raise FixedReferenceError(
                    "PRECISION_INVALID",
                    "CONFIG_INVALID",
                    f"--layer-precision expects LAYER=ap_fixed<W,I>; got {entry!r}",
                )
            layer, text = entry.split("=", 1)
            parse_precision(text, f"layer_precision.{layer}")
            layer_precisions[layer] = text.strip()

        lut_defaults, _ = _deployment_lut_defaults(contract)
        depth = (
            args.sigmoid_lut_depth
            if args.sigmoid_lut_depth is not None
            else lut_defaults.get("depth", DEFAULT_SIGMOID_DEPTH)
        )
        table_precision_text = (
            args.sigmoid_table_precision
            or lut_defaults.get("table_precision")
            or precision_text
        )
        table_total, table_integer = parse_precision(
            table_precision_text, "sigmoid_table_precision"
        )
        table_fmt = FixedFormat(table_total, table_integer, args.rounding)
        sigmoid_mode = getattr(args, "sigmoid_mode", "analytic_full") or "analytic_full"
        dense_rescale = getattr(args, "dense_rescale", "floor") or "floor"
        if args.sigmoid_range:
            parts = args.sigmoid_range.split(",")
            if len(parts) != 2:
                raise FixedReferenceError(
                    "LUT_INVALID",
                    "CONFIG_INVALID",
                    "--sigmoid-range expects MIN,MAX",
                )
            x_min, x_max = (float(part) for part in parts)
        else:
            x_min, x_max = (
                (0.0, 8.0) if sigmoid_mode == "oneapi_symmetric" else DEFAULT_SIGMOID_RANGE
            )
        if args.lut_table:
            lut_path = args.lut_table.resolve()
            if not lut_path.is_file():
                raise FixedReferenceError(
                    "LUT_INVALID", "CONFIG_INVALID", f"LUT table not found: {lut_path}"
                )
            values = provided_sigmoid_table(lut_path, depth, table_fmt, x_min, x_max, np)
            lut = SigmoidLut(
                depth=depth,
                table_format=table_fmt,
                x_min=x_min,
                x_max=x_max,
                values=values,
                source=f"provided:{lut_path.name}",
                source_sha256=sha256_file(lut_path),
                mode=sigmoid_mode,
            )
        else:
            values = analytic_sigmoid_table(depth, table_fmt, x_min, x_max)
            lut = SigmoidLut(
                depth=depth,
                table_format=table_fmt,
                x_min=x_min,
                x_max=x_max,
                values=values,
                source="analytic:bin_center",
                mode=sigmoid_mode,
            )

        onnx_weights = None
        if onnx_model:
            specs, input_shape, onnx_output_shape, onnx_weights = parse_onnx_model(model_path)
            weights_source = nullcontext()
        elif archive:
            with zipfile.ZipFile(model_path) as bundle:
                model_payload = json.loads(bundle.read("config.json"))
                weights_source = h5py.File(io.BytesIO(bundle.read("model.weights.h5")), "r")
        elif keras_h5:
            weights_source = h5py.File(model_path, "r")
        else:
            model_payload = json.loads(model_path.read_text(encoding="utf-8"))
            weights_source = h5py.File(weights_path, "r")
        with weights_source as h5file:
            if keras_h5:
                keras_version, model_payload = keras_h5_metadata(h5file)
            if not onnx_model:
                specs, input_shape = parse_model_graph(model_payload)
            rows = _as_rows(json.loads(inputs_path.read_text(encoding="utf-8")), sample_shape=input_shape)
            if args.expected_samples is not None and len(rows) != args.expected_samples:
                raise FixedReferenceError(
                    "SAMPLE_COVERAGE", "CONFIG_INVALID",
                    f"inputs have {len(rows)} samples; deployment requires {args.expected_samples}",
                )
            spatial = any(s.class_name in SPATIAL_LAYERS for s in specs) or len(input_shape) > 1
            bounded = any(s.activation in BOUNDED_ACTIVATIONS for s in specs)
            batch_path = onnx_model or spatial or bounded or any(
                s.class_name in QUANTIZED_LAYERS | {"BatchNormalization"} or s.activation == "softmax" for s in specs
            )
            batch_layers, batch_lut = [], None
            layer_formats: dict[str, FixedFormat] = {}
            layer_weights: dict[str, dict[str, Any]] = {}
            if batch_path:
                batch_layers, layer_formats, batch_lut = oneapi_batch_layers(
                    specs, h5file, h5py, np, args, fmt, contract, layer_precisions, input_shape,
                    onnx_weights=onnx_weights,
                )
            for spec in ([] if batch_path else specs):
                if spec.class_name != "Dense":
                    continue
                text = layer_precisions.get(spec.name, precision_text)
                layer_total, layer_integer = parse_precision(text, f"layer_precision.{spec.name}")
                layer_formats[spec.name] = FixedFormat(layer_total, layer_integer, args.rounding)
                layer_weights[spec.name] = load_dense_weights(h5file, spec.name, h5py)

        codes_rows: list[list[int]] = []
        trace: dict[str, list[list[int]]] = {} if args.trace else {}
        if batch_path:
            bindings = {s.name: (s.config["tensor_inputs"][0], s.config["tensor_output"])
                        for s in specs if "tensor_output" in s.config}
            codes_rows = [eval_oneapi_batch(row, batch_layers, fmt, lut, dense_rescale,
                                          trace if args.trace else None,
                                          spatial=spatial or bounded or bool(onnx_model or keras_h5)
                                          or any(s.class_name in QUANTIZED_LAYERS for s in specs),
                                          bindings=bindings, np=np)
                          for row in rows]
        for row in ([] if batch_path else rows):
            current = [fmt.to_code(value) for value in row]
            current_fmt = fmt
            for spec in specs:
                if spec.class_name in {"InputLayer", "Flatten", "Dropout"}:
                    if args.trace:
                        trace.setdefault(spec.name, []).append(list(current))
                    continue
                if spec.class_name == "Dense":
                    layer_fmt = layer_formats[spec.name]
                    weights = layer_weights[spec.name]
                    kernel = np.asarray(weights["kernel"], dtype=np.float64)
                    bias = np.asarray(weights["bias"], dtype=np.float64)
                    if kernel.ndim != 2 or kernel.shape[0] != len(current):
                        raise FixedReferenceError(
                            "WEIGHTS_SHAPE",
                            "CONFIG_INVALID",
                            f"Dense layer {spec.name!r} kernel shape {kernel.shape} "
                            f"does not accept {len(current)} inputs",
                        )
                    if kernel.shape[1] != spec.units or bias.shape != (spec.units,):
                        raise FixedReferenceError(
                            "WEIGHTS_SHAPE",
                            "CONFIG_INVALID",
                            f"Dense layer {spec.name!r} bias/units mismatch: "
                            f"bias {bias.shape}, units {spec.units}",
                        )
                    # The Dense inputs live on the previous layer's grid; move them
                    # onto this layer's declared grid explicitly instead of assuming
                    # every layer shares one format.
                    input_codes = [layer_fmt.to_code(current_fmt.decode(code))
                                   for code in current]
                    # Dense kernels are stored [input][output]; keep that indexing
                    # explicitly instead of transposing by accident.
                    input_count, output_count = kernel.shape
                    kernel_codes = [
                        [
                            layer_fmt.to_code(float(kernel[input_index][output_index]))
                            for output_index in range(output_count)
                        ]
                        for input_index in range(input_count)
                    ]
                    bias_codes = [layer_fmt.to_code(value) for value in bias]
                    fractional = layer_fmt.fractional_bits
                    outputs = []
                    for output_index in range(spec.units):
                        accumulator = bias_codes[output_index] << fractional
                        for input_index, code in enumerate(input_codes):
                            accumulator += code * kernel_codes[input_index][output_index]
                        outputs.append(
                            clamp(
                                rescale(accumulator, fractional, args.rounding, dense_rescale),
                                layer_fmt,
                            )
                        )
                    current = _apply_activation(spec.activation, outputs, layer_fmt, lut)
                    current_fmt = layer_fmt
                elif spec.class_name == "Activation":
                    text = layer_precisions.get(spec.name, precision_text)
                    activation_total, activation_integer = parse_precision(
                        text, f"layer_precision.{spec.name}"
                    )
                    activation_fmt = FixedFormat(
                        activation_total, activation_integer, args.rounding
                    )
                    current = [
                        activation_fmt.to_code(current_fmt.decode(code)) for code in current
                    ]
                    current = _apply_activation(
                        spec.activation, current, activation_fmt, lut
                    )
                    current_fmt = activation_fmt
                if args.trace:
                    trace.setdefault(spec.name, []).append(list(current))
            codes_rows.append(current)

        values_rows = [[fmt.decode(code) for code in row] for row in codes_rows]
        g1_comparison = None
        if args.g1_reference:
            g1_path = args.g1_reference.resolve()
            if not g1_path.is_file():
                raise FixedReferenceError(
                    "G1_REFERENCE_INVALID",
                    "CONFIG_INVALID",
                    f"G1 reference not found: {g1_path}",
                )
            declared_output = output_sample_shape(contract)
            if onnx_model and declared_output is not None and declared_output != onnx_output_shape:
                raise ValueError("deployment output shape differs from ONNX output shape")
            reference = reference_rows(
                json.loads(g1_path.read_text(encoding="utf-8")),
                onnx_output_shape if onnx_model else declared_output,
            )
            verification = contract.get("verification") or {}
            atol = args.atol if args.atol is not None else float(
                verification.get("atol", 0.001)
            )
            rtol = args.rtol if args.rtol is not None else float(
                verification.get("rtol", 0.001)
            )
            g1_comparison = compare_with_g1(
                values_rows, reference, atol=atol, rtol=rtol
            )
            g1_comparison["reference"] = {
                "path": str(g1_path),
                "sha256": sha256_file(g1_path),
                "samples": len(reference),
            }
            report["g1_comparison"] = g1_comparison

        output_dir.mkdir(parents=True, exist_ok=True)
        formats = {
            "dense_rescale": dense_rescale,
            "default": fmt.to_dict(),
            "layers": {
                name: layer_fmt.to_dict() for name, layer_fmt in layer_formats.items()
            },
            "per_layer_override": dict(layer_precisions),
            "accumulator": (
                "exact integer accumulation of quantised products plus bias on the "
                "same grid, one rescale per Dense layer"
            ),
        }
        report.update(
            {
                "status": "PASS",
                "model": {
                    ("onnx" if onnx_model else "keras_h5" if keras_h5 else "json"): {
                        "path": str(model_path), "sha256": sha256_file(model_path),
                        **({"keras_version": keras_version} if keras_h5 else {}),
                    },
                    "weights": {
                        "path": str(weights_path),
                        "sha256": sha256_file(weights_path),
                        **({"embedded": True} if onnx_model or keras_h5 else {}),
                    },
                    "input_shape": list(input_shape),
                    "layers": [
                        {
                            "name": spec.name,
                            "class_name": spec.class_name,
                            "activation": spec.activation,
                            "units": spec.units,
                        }
                        for spec in specs
                    ],
                },
                "inputs": {
                    "path": str(inputs_path),
                    "sha256": sha256_file(inputs_path),
                    "samples": len(rows),
                    "columns": len(rows[0]),
                },
                "quantization": formats,
                "sigmoid_lut": lut.to_dict() if any(s.activation == "sigmoid" for s in specs) else None,
                "outputs": {
                    "samples": len(codes_rows),
                    "columns": len(codes_rows[0]),
                    "codes": codes_rows,
                    "values": values_rows,
                    "trace": trace or None,
                },
            }
        )
        report["reasons"].append(
            "G2 reference computed with the independent scalar fixed-point model"
        )
        codes_payload = {
            "schema_version": SCHEMA_VERSION,
            "stage": "altera_fixed_reference_g2",
            "skill": SKILL_NAME,
            "status": "PASS",
            "format": {**fmt.to_dict(), "dense_rescale": dense_rescale},
            "sigmoid_lut": lut.to_dict() if any(s.activation == "sigmoid" for s in specs) else None,
            "samples": len(codes_rows),
            "columns": len(codes_rows[0]),
            "codes": codes_rows,
            "source": {
                **({"onnx_model_sha256": sha256_file(model_path)} if onnx_model else
                   {"keras_h5_sha256": sha256_file(model_path)} if keras_h5 else {
                    "model_json_sha256": sha256_file(model_path), "weights_h5_sha256": sha256_file(weights_path),
                }),
                "inputs_sha256": sha256_file(inputs_path),
                "precision": precision_text,
                "rounding": args.rounding,
            },
        }
        if batch_lut:
            report["softmax_lut"] = codes_payload["softmax_lut"] = batch_lut.to_dict()
        quantizers = {
            spec.name: {role: spec.config[role] for role in ("kernel_quantizer", "bias_quantizer", "activation")
                        if role in spec.config and (role != "activation" or spec.class_name == "QActivation")}
            for spec in specs if spec.class_name in QUANTIZED_LAYERS
        }
        if quantizers:
            report["qkeras_quantizers"] = codes_payload["qkeras_quantizers"] = quantizers
        for activation in sorted(BOUNDED_ACTIVATIONS):
            metadata = {name: table.to_dict() for name, op, _, table, _ in batch_layers if op == activation}
            if metadata:
                report[f"{activation}_lut"] = codes_payload[f"{activation}_lut"] = metadata
        write_json(codes_path, codes_payload)
        report["artifacts"] = {
            "fixed_reference": {"path": str(evidence_path)},
            "g2_codes": {
                "path": str(codes_path),
                "sha256": sha256_file(codes_path),
            },
        }
        return report
    except FixedReferenceError as error:
        report["status"] = error.status
        report["error_code"] = error.code
        report["reasons"].append(error.message)
        report["missing_evidence"].update(error.missing_evidence)
        if error.field:
            report["failed_field"] = error.field
        return report
    except Exception as error:  # noqa: BLE001 - never fake a successful reference
        report["status"] = "FAILED"
        report["error_code"] = "UNEXPECTED_ERROR"
        report["reasons"].append(f"unexpected {type(error).__name__}: {error}")
        report["traceback_tail"] = traceback.format_exc().splitlines()[-5:]
        return report
    finally:
        try:
            write_json(evidence_path, report)
        except OSError:
            pass


def _apply_activation(
    activation: str,
    codes: Sequence[int],
    fmt: FixedFormat,
    lut: SigmoidLut,
) -> list[int]:
    if activation in {"linear", ""}:
        return list(codes)
    if activation == "relu":
        return [max(0, code) for code in codes]
    if activation == "sigmoid":
        outputs = []
        for code in codes:
            value = fmt.decode(code)
            table_value = lut.lookup(value)
            outputs.append(fmt.to_code(table_value))
        return outputs
    raise FixedReferenceError(
        "UNSUPPORTED_ACTIVATION",
        "CONFIG_INVALID",
        f"activation {activation!r} is not supported by the G2 reference",
    )


def _load_dependencies() -> Any:
    import h5py
    import numpy

    return SimpleNamespace(numpy=numpy, h5py=h5py)


def main(
    argv: list[str] | None = None,
    *,
    dependency_loader: Callable[[], Any] | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        prog="fixed_reference.py",
        description="Independent fixed-point G2 reference from Keras JSON + H5.",
    )
    parser.add_argument("--model-json", type=Path)
    parser.add_argument("--weights-h5", type=Path)
    parser.add_argument("--keras-archive", type=Path)
    parser.add_argument("--keras-h5", type=Path)
    parser.add_argument("--onnx-model", type=Path)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="new output directory for G2 evidence")
    parser.add_argument("--precision", default=DEFAULT_PRECISION)
    parser.add_argument("--rounding", choices=SUPPORTED_ROUNDING, default="trunc")
    parser.add_argument("--layer-precision", action="append", default=None)
    parser.add_argument("--sigmoid-lut-depth", type=int, default=None)
    parser.add_argument("--sigmoid-table-precision", default=None)
    parser.add_argument("--sigmoid-range", default=None, help="MIN,MAX")
    parser.add_argument("--softmax-table-size", type=int)
    parser.add_argument("--softmax-exp-table-precision")
    parser.add_argument("--softmax-inv-table-precision")
    parser.add_argument("--softmax-implementation")
    parser.add_argument(
        "--sigmoid-mode",
        choices=SUPPORTED_SIGMOID_MODES,
        default="analytic_full",
        help="LUT lookup geometry (analytic_full or oneapi_symmetric [0, x_max])",
    )
    parser.add_argument(
        "--dense-rescale",
        choices=SUPPORTED_DENSE_RESCALE,
        default="floor",
        help="Dense accumulator rescale rule for negative values (floor or trunc_zero)",
    )
    parser.add_argument("--lut-table", type=Path, default=None,
                        help="observed table JSON: [values] or {'values': [...]}")
    parser.add_argument("--g1-reference", type=Path, default=None)
    parser.add_argument("--atol", type=float, default=None)
    parser.add_argument("--rtol", type=float, default=None)
    parser.add_argument("--deployment", type=Path, default=None)
    parser.add_argument("--expected-samples", type=int, default=None)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args(argv)
    report = run(args, dependency_loader=dependency_loader)
    status = report["status"]
    summary = {
        "status": status,
        "error_code": report["error_code"],
        "reasons": report["reasons"],
        "missing_evidence": report["missing_evidence"] or None,
        "sigmoid_lut": (
            {
                "depth": (report.get("sigmoid_lut") or {}).get("depth"),
                "table_format": (report.get("sigmoid_lut") or {}).get("table_format"),
            }
            if report.get("sigmoid_lut")
            else None
        ),
        "g1_comparison": report.get("g1_comparison"),
        "artifacts": report.get("artifacts"),
        "numerical_verdict": report["numerical_verdict"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return {
        "PASS": EXIT_OK,
        "CONFIG_INVALID": EXIT_CONFIG_INVALID,
        "BLOCKED": EXIT_BLOCKED,
        "FAILED": EXIT_FAILED,
    }.get(status, EXIT_FAILED)


if __name__ == "__main__":
    raise SystemExit(main())
