"""Tensor-level integer oracle. No access to emitted instructions or RTL."""

from dataclasses import dataclass
from math import prod

import numpy as np


@dataclass(frozen=True)
class Grid:
    w: int
    i: int
    entries: int

    def __post_init__(self):
        if not 1 <= self.i <= self.w <= 52 or self.entries < 2:
            raise ValueError("require 1 <= I <= W <= 52 and at least two LUT entries")

    @property
    def f(self):
        return self.w - self.i

    @property
    def unit(self):
        return 1 << self.f

    def clip(self, x):
        return np.clip(x, -(1 << (self.w - 1)), (1 << (self.w - 1)) - 1)

    def quant(self, x, inputs=False):
        scaled = np.asarray(x, dtype=np.float64) * self.unit
        if not np.isfinite(scaled).all():
            raise ValueError("non-finite coefficient or input")
        return self.clip(np.floor(scaled) if inputs else np.rint(scaled)).astype(
            np.int64
        )

    def table(self, fn):
        domain = np.arange(self.entries) * (16.0 / self.entries)
        vals = 1 / (1 + np.exp(8 - domain)) if fn == "sigmoid" else np.exp(-domain)
        # Unsigned exp table includes exactly 1 even with I=1.
        return np.rint(vals * self.unit).astype(np.int64)

    def wide_segments(self):
        # Each octave has equal spacing. The first interval starts at zero.
        limit = 1 << (self.w - 1)
        if self.entries < self.w + 1:
            intervals = 1 << ((self.entries - 1).bit_length() - 1)
            shift = max(0, self.w - 1 - (intervals.bit_length() - 1))
            yield 0, limit, shift, 0
            return
        bins = 1
        while bins < limit:
            trial = bins * 2
            if trial * (limit // trial).bit_length() + 1 > self.entries:
                break
            bins = trial
        start, shift, base = 0, 0, 0
        while start < limit:
            stop = min(limit, start + (bins << shift))
            yield start, stop, shift, base
            base += (stop - start) >> shift
            start = stop
            if start > bins:
                shift += 1

    def wide_table(self, fn, alpha):
        points = [
            raw
            for start, stop, shift, _ in self.wide_segments()
            for raw in range(start, stop, 1 << shift)
        ]
        points.append(1 << (self.w - 1))
        mag = np.asarray(points, dtype=float) / self.unit
        values = alpha * np.expm1(-mag) if fn == "elu" else mag / (1 + mag)
        if fn == "leaky_relu":
            values = -mag * alpha
        return self.quant(values)

    def wide_lookup(self, x, fn, alpha):
        magnitude = np.abs(x)
        table = self.wide_table(fn, alpha)
        result = np.empty_like(x)
        for start, stop, shift, base in self.wide_segments():
            mask = (magnitude >= start) & (magnitude < stop)
            offset = magnitude[mask] - start
            index = (base + (offset >> shift)).astype(int)
            fraction = offset & ((1 << shift) - 1)
            result[mask] = table[index] + (
                (table[index + 1] - table[index]) * fraction >> shift
            )
        result[magnitude == 1 << (self.w - 1)] = table[-1]
        if fn in ("elu", "leaky_relu"):
            return np.where(x >= 0, x, result)
        return self.clip(np.where(x < 0, -result, result))

    def lookup(self, raw, fn):
        offset = raw + 8 * self.unit if fn == "sigmoid" else -raw
        idx = (offset * self.entries + 8 * self.unit) // (16 * self.unit)
        return self.table(fn)[np.clip(idx, 0, self.entries - 1).astype(int)]


def evaluate(ir, rows, grid):
    # Bound every dot product, affine bias and softmax numerator before choosing int64.
    fan = max(prod(layer["input_shape"]) for layer in ir["layers"])
    wide = (
        2 * grid.w + fan.bit_length() + 2 >= 63
        or grid.w + grid.entries.bit_length() + 5 >= 63
    )
    dtype = object if wide else np.int64
    x = grid.quant(rows, inputs=True).astype(dtype)
    tensors = {ir.get("input_tensor"): x}
    for layer in ir["layers"]:
        if "sources" in layer:
            x = tensors[layer["sources"][0]]
        op = layer["op"]
        # Normalize stored W-bit codes before padding. Object padding can
        # otherwise inject bounded NumPy scalars into an arbitrary-width dot.
        x = x.astype(np.int64, copy=False).reshape(len(rows), *layer["input_shape"])
        if op in ("Dense", "Conv1D", "Conv2D"):
            k = grid.quant(layer["kernel"]).astype(dtype)
            b = grid.quant(layer["bias"]).astype(dtype)
            if op == "Conv1D":
                length = layer["output_shape"][0]
                stride = layer["stride"]
                padding = (
                    max(0, (length - 1) * stride + len(k) - x.shape[1])
                    if layer["padding"] == "same"
                    else 0
                )
                padded = np.pad(
                    x, ((0, 0), (padding // 2, padding - padding // 2), (0, 0))
                )
                x = np.stack(
                    [
                        padded[:, j * stride : j * stride + len(k)].reshape(
                            len(rows), -1
                        )
                        for j in range(length)
                    ],
                    axis=1,
                )
                k = k.reshape(-1, k.shape[-1])
            elif op == "Conv2D":
                oh, ow, _ = layer["output_shape"]
                sy, sx = layer["stride"]
                kh, kw, _, _ = k.shape
                ph = (
                    max(0, (oh - 1) * sy + kh - x.shape[1])
                    if layer["padding"] == "same"
                    else 0
                )
                pw = (
                    max(0, (ow - 1) * sx + kw - x.shape[2])
                    if layer["padding"] == "same"
                    else 0
                )
                t, left, btm, r = layer.get("pads", (ph//2, pw//2, ph-ph//2, pw-pw//2))
                padded = np.pad(
                    x,
                    ((0, 0), (t, btm), (left, r), (0, 0)),
                )
                x = np.stack(
                    [
                        padded[:, y * sy : y * sy + kh, j * sx : j * sx + kw].reshape(
                            len(rows), -1
                        )
                        for y in range(oh)
                        for j in range(ow)
                    ],
                    axis=1,
                )
                k = k.reshape(-1, k.shape[-1])
            x = grid.clip(((x.astype(dtype, copy=False) @ k) + b * grid.unit) >> grid.f)
        elif op == "BatchNormalization":
            dims = [1] * x.ndim
            dims[1 + layer["axis"]] = -1
            k = grid.quant(layer["scale"]).astype(dtype).reshape(dims)
            b = grid.quant(layer["offset"]).astype(dtype).reshape(dims)
            x = grid.clip((x.astype(dtype, copy=False) * k + b * grid.unit) >> grid.f)
        elif op == "Conv2DTranspose":
            kernel = grid.quant(layer["kernel"]).astype(dtype)
            bias = grid.quant(layer["bias"]).astype(dtype)
            kh, kw, channels, _ = kernel.shape
            sy, sx = layer["stride"]
            oh, ow, _ = layer["output_shape"]
            height = (x.shape[1]-1)*sy + kh
            width = (x.shape[2]-1)*sx + kw
            top = max(0, height-oh)//2 if layer["padding"] == "same" else 0
            left = max(0, width-ow)//2 if layer["padding"] == "same" else 0
            acc = np.zeros((len(x), max(height,oh), max(width,ow), channels), dtype=dtype)
            for ky in range(kh):
                for kx in range(kw):
                    acc[:, ky:ky+x.shape[1]*sy:sy, kx:kx+x.shape[2]*sx:sx] += (
                        x.astype(dtype, copy=False) @ kernel[ky,kx].T)
            x = grid.clip((acc[:,top:top+oh,left:left+ow] + bias*grid.unit) >> grid.f)
        elif op == "UpSampling2D":
            sy, sx = layer["size"]
            x = x.repeat(sy, axis=1).repeat(sx, axis=2)
        elif op == "Transpose":
            x = x.transpose(0, *(i+1 for i in layer["axes"]))
        elif op == "Concat":
            x = np.concatenate([tensors[s] for s in layer["sources"]], axis=1+layer["axis"])
        elif op in ("Add", "BiasAdd"):
            rhs = (tensors[layer["sources"][1]] if op == "Add"
                   else grid.quant(layer["bias"])[None, ...])
            def broadcast_batch(tensor):
                pad = len(layer["output_shape"]) - (tensor.ndim-1)
                return tensor.reshape((len(tensor),) + (1,)*pad + tensor.shape[1:])
            x = grid.clip(broadcast_batch(x) + broadcast_batch(rhs))
        elif op == "MaxPooling2D":
            sy, sx = layer["stride"]
            ph, pw = layer["pool"]
            windows = np.lib.stride_tricks.sliding_window_view(x, (ph, pw), axis=(1, 2))
            x = windows[:, ::sy, ::sx].max(axis=(-2, -1))
        elif op == "MaxPooling1D":
            x = np.stack(
                [
                    x[:, j * layer["stride"] : j * layer["stride"] + layer["pool"]].max(
                        axis=1
                    )
                    for j in range(layer["output_shape"][0])
                ],
                axis=1,
            )
        activation = layer.get("activation")
        if activation == "quantizer":
            boundaries, values = np.asarray(layer["transitions"], dtype=np.int64).T
            x = values[np.searchsorted(boundaries, x, side="right") - 1]
        elif activation == "relu":
            x = np.maximum(x, 0)
        elif activation in ("elu", "leaky_relu", "softsign"):
            x = grid.wide_lookup(
                x.astype(dtype, copy=False), activation, layer.get("alpha", 1.0)
            )
        elif activation == "sigmoid":
            x = grid.clip(grid.lookup(x, "sigmoid")).astype(dtype)
        elif activation == "softmax":
            x = x.astype(dtype, copy=False)
            ex = grid.lookup(x - x.max(axis=-1, keepdims=True), "exp").astype(dtype)
            x = grid.clip(ex * grid.unit // ex.sum(axis=-1, keepdims=True))
        x = x.reshape(len(rows), *layer["output_shape"])
        if "sources" in layer:
            tensors[layer["name"]] = x
    if "output_tensor" in ir:
        x = tensors[ir["output_tensor"]]
    return x.reshape(len(rows), -1).astype(np.int64)
