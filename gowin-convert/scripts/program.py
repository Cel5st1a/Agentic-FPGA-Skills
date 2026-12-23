"""Lower tensor operations into a static issue stream for the shared MAC array."""

from math import prod

import numpy as np

DOT, COPY, MAX, SETMAX, EXP, DIV = range(6)
LINEAR, RELU, SIGMOID = range(3)
FRAME_RAM_MIN_BITS = 4096


class Program:
    def __init__(self, ir, grid, lanes, stable_input=False, input_bits=None):
        self.stable_input = stable_input
        self.grid = grid
        self.input_bits = grid.w if input_bits is None else input_bits
        if not grid.f < self.input_bits <= grid.w:
            raise ValueError("input width must preserve the signed grid's fractional bits")
        self.lanes = lanes
        self.inputs = prod(ir["input_shape"])
        self.outputs = prod(ir["output_shape"])
        self.stream_output = self.outputs >= 512 and grid.w >= 8
        self.frame_ram = stable_input and self.inputs * self.input_bits >= FRAME_RAM_MIN_BITS
        self.depth = self.inputs
        views = {"InputLayer", "Reshape", "Dropout", "Flatten"}
        sizes = [
            self.inputs,
            *(prod(r["output_shape"]) for r in ir["layers"] if r["op"] not in views),
        ]
        self.bank_stride = 0
        self.next_bank = 1
        if sum(sizes) > 8192 and "input_tensor" not in ir:
            # Each quantizer reads its element once and has a writeback barrier.
            # Reuse that tensor in place so a second image-sized bank is unnecessary.
            sizes = [self.inputs, *(prod(r["output_shape"]) for r in ir["layers"]
                     if r["op"] not in views and not self.in_place(r))]
            self.bank_stride = max(sizes[::2])
            self.depth = self.bank_stride + max(sizes[1::2], default=0)
        self.scratch = self.depth
        if self.outputs >= 512:
            self.depth += max((prod(self.padded_shape(r)) for r in ir["layers"]
                               if r["op"] == "Conv2D"), default=0)
        # A deep cascaded activation RAM needs a registered address and an
        # extra data register before its multiplier. Align the writeback drain.
        self.deep_pipeline = self.bank_stride > 0 and self.depth > 16384 and self.stream_output
        self.code = []
        self.loops = []
        self.row_wraps = {}
        self.dst_wraps = {}
        self.dense_ranges = []
        self.dense_po2 = True
        self.dense_weights = []
        self.dense_biases = []
        self.cycles = 0
        self.features = set()
        self.wide = []
        self.quantizers = []
        self.extended = []
        self.drain = (lanes - 1).bit_length() + 9 + 2*int(self.deep_pipeline)
        activations = {r.get("activation") for r in ir["layers"]}
        self.pipeline_tables = "quantizer" in activations and not activations.intersection(("elu", "leaky_relu", "softsign"))
        if self.pipeline_tables:
            self.drain += 3
        if activations.intersection(("elu", "leaky_relu", "softsign")):
            self.drain += 5
        src = 0
        self.tensors = {ir.get("input_tensor"): (0, ir["input_shape"])}
        for layer in ir["layers"]:
            if "sources" in layer:
                src = self.tensors[layer["sources"][0]][0]
            if self.outputs >= 512 and layer["op"] == "Conv2D" and layer["padding"] != "valid":
                src, layer = self.pad_conv(src, layer)
            begin = len(self.code)
            src = self.layer(layer, src)
            if "sources" in layer:
                self.tensors[layer["name"]] = (src, layer["output_shape"])
            self.cycles += len(self.code) - begin
            if layer["op"] == "Dense" and len(layer["input_shape"]) == 1:
                self.fold_dense(layer, begin)
            elif (layer["op"] in ("Conv2D", "MaxPooling2D")
                  and layer.get("padding", "valid") == "valid"):
                oh, ow, channels = layer["output_shape"]
                if oh * ow > 1 and layer.get("activation") != "softmax":
                    period = (len(self.code) - begin - self.drain) // (oh * ow)
                    del self.code[begin + period : begin + oh * ow * period]
                    sy, sx = layer["stride"]
                    _, width, cin = layer["input_shape"]
                    end = begin + period - 1
                    self.loops.append((begin, end, oh * ow, sx * cin, channels))
                    if oh > 1:
                        self.row_wraps[end] = (ow, (sy * width - (ow - 1) * sx) * cin)
            elif layer["op"] == "Conv1D" and len(self.code) - begin > 4096:
                self.fold_positions(layer, begin)
            elif layer["op"] in ("Activation", "MaxPooling1D", "BatchNormalization"):
                channels = layer["output_shape"][-1]
                repeat = prod(layer["output_shape"]) // channels
                if repeat >= 32 and (
                    layer["op"] != "BatchNormalization"
                    or layer["axis"] == len(layer["output_shape"]) - 1
                ):
                    period = channels * layer.get("pool", 1)
                    del self.code[begin + period : begin + period * repeat]
                    self.loops.append(
                        (
                            begin,
                            begin + period - 1,
                            repeat,
                            channels * layer.get("stride", 1),
                            channels,
                        )
                    )
        self.result = self.tensors[ir["output_tensor"]][0] if "output_tensor" in ir else src
        if self.stable_input and len(self.code) > 2048:
            self.fold_barriers()
        # A negative two's-complement value needs one sign bit plus the width of ~k.
        self.dense_weight_bits = 1 + max(
            ((k if k >= 0 else ~k).bit_length() for group in self.dense_weights for k in group),
            default=-1,
        )

        # A signed exponent ROM encodes 0 as a padding lane, and +/- (shift + 1)
        # as a signed power of two. A coarse candidate may have clipped a weight.
        self.dense_po2 = self.dense_po2 and not self.deep_pipeline and bool(self.dense_weights) and all(
            abs(k) & (abs(k) - 1) == 0 for group in self.dense_weights for k in group
        )
        if self.dense_po2:
            self.dense_weight_bits = 1 + grid.w.bit_length()

    @staticmethod
    def padding(row):
        if "pads" in row:
            return row["pads"]
        if row["padding"] == "valid":
            return [0]*4
        h, w, _ = row["input_shape"]
        oh, ow, _ = row["output_shape"]
        sy, sx = row["stride"]
        py = max(0, (oh-1)*sy + len(row["kernel"]) - h)
        px = max(0, (ow-1)*sx + len(row["kernel"][0]) - w)
        return [py//2, px//2, py-py//2, px-px//2]

    @classmethod
    def padded_shape(cls, row):
        t, left, b, r = cls.padding(row)
        h, w, c = row["input_shape"]
        return [t+h+b, left+w+r, c]

    def pad_conv(self, src, row):
        # Pad once in shared scratch RAM, then repeat a single valid window.
        h, w, c = row["input_shape"]
        top, left, bottom, right = self.padding(row)
        shape = self.padded_shape(row)
        pitch = shape[1] * c
        base = self.scratch

        def zeros(offset, width, rows, stride):
            if width == 0 or rows == 0:
                return
            pc = len(self.code)
            self.issue(DOT, base+offset, [(src, 0)])
            if width*rows > 1:
                self.loops.append((pc, pc, width*rows, 0, 1))
                if rows > 1:
                    self.dst_wraps[pc] = (width, stride-width+1)
            self.cycles += width*rows

        zeros(0, top*pitch, 1, 0)
        zeros(top*pitch, left*c, h, pitch)
        zeros(top*pitch+(left+w)*c, right*c, h, pitch)
        zeros((top+h)*pitch, bottom*pitch, 1, 0)
        pc = len(self.code)
        self.issue(COPY, base+top*pitch+left*c, [(src, 0)])
        if h*w*c > 1:
            self.loops.append((pc, pc, h*w*c, 1, 1))
            self.dst_wraps[pc] = (w*c, pitch-w*c+1)
        self.cycles += h*w*c
        self.barrier()
        self.cycles += self.drain
        return self.scratch, dict(row, padding="valid", pads=[0]*4, input_shape=shape)

    def fold_barriers(self):
        # Keep the original drain latency while storing just one idle word per
        # barrier. Existing spatial loops cover active instructions only.
        compact = []
        addresses = {}
        idle_loops = []
        pc = 0
        while pc < len(self.code):
            address = len(compact)
            addresses[pc] = address
            compact.append(self.code[pc])
            if self.code[pc] is not None:
                pc += 1
                continue
            end = pc + 1
            while end < len(self.code) and self.code[end] is None:
                end += 1
            # Leave the final slot outside any loop: reaching it starts readout.
            repeat = end - pc - int(end == len(self.code))
            if repeat > 1:
                idle_loops.append((address, address, repeat, 0, 0))
            if end == len(self.code) and end - pc > 1:
                compact.append(None)
            pc = end
        self.loops = [
            (addresses[a], addresses[b], n, ds, dd) for a, b, n, ds, dd in self.loops
        ]
        self.row_wraps = {addresses[k]: v for k, v in self.row_wraps.items()}
        self.dst_wraps = {addresses[k]: v for k, v in self.dst_wraps.items()}
        self.loops.extend(idle_loops)
        self.dense_ranges = [(addresses[a], addresses[b]) for a, b in self.dense_ranges]
        self.code = compact

    def fold_dense(self, row, begin):
        # Every output reads the same activation addresses in the same order.
        # Repeat that schedule, streaming independent weights and one bias per output.
        fan = row["input_shape"][0]
        outputs = row["output_shape"][0]
        groups = (fan + self.lanes - 1) // self.lanes
        if outputs < 2 or groups * outputs < 1024:
            return
        end = begin + groups * outputs
        quantizer = row.get("kernel_quantizer") or {}
        self.dense_po2 &= isinstance(quantizer, dict) and quantizer.get("class_name") == "quantized_po2"
        for ins in self.code[begin:end]:
            _, _, first, _, _, bias, pairs = ins
            weights = [k for _, k in pairs]
            self.dense_weights.append(weights + [0] * (self.lanes - len(weights)))
            if first:
                self.dense_biases.append(bias)
        for pc in range(begin, begin + groups):
            op, act, first, last, dest, _, pairs = self.code[pc]
            self.code[pc] = (op, act, first, last, dest, 0, [(a, 0) for a, _ in pairs])
        del self.code[begin + groups : end]
        last_pc = begin + groups - 1
        self.dense_ranges.append((begin, last_pc))
        self.loops.append((begin, last_pc, outputs, 0, 1))

    def fold_positions(self, row, begin):
        # Identical interior windows share coefficients. Keep edge instructions and
        # the post-activation sequence verbatim.
        channels = row["output_shape"][-1]
        length = row["output_shape"][0]
        width = len(row["kernel"])
        step = row["stride"]
        pad = (
            max(0, (length - 1) * step + width - row["input_shape"][0]) // 2
            if row["padding"] == "same"
            else 0
        )
        first = (pad + step - 1) // step
        end = min(length, (row["input_shape"][0] + pad - width) // step + 1)
        if end - first < 2:
            return
        start = begin
        outputs = 0
        while outputs < first * channels:
            outputs += self.code[start][3]
            start += 1
        fan = width * row["input_shape"][-1]
        period = channels * ((fan + self.lanes - 1) // self.lanes)
        del self.code[start + period : start + (end - first) * period]
        self.loops.append(
            (
                start,
                start + period - 1,
                end - first,
                step * row["input_shape"][-1],
                channels,
            )
        )

    @staticmethod
    def in_place(row):
        return row["op"] == "Activation" and row.get("activation") == "quantizer"

    def allocate(self, count):
        if self.bank_stride:
            base = self.bank_stride if self.next_bank else 0
            self.next_bank ^= 1
            return base
        base = self.depth
        self.depth += count
        return base

    def barrier(self, count=None):
        self.code.extend([None] * (count if count is not None else self.drain))

    def issue(self, op, dest, pairs, bias=0, act=LINEAR):
        width = self.lanes if op == DOT else 1
        self.features.update((("op", op), ("act", act)))
        for start in range(0, len(pairs), width):
            chunk = pairs[start : start + width]
            self.code.append(
                (
                    op,
                    act,
                    start == 0,
                    start + width >= len(pairs),
                    dest,
                    int(bias),
                    chunk,
                )
            )

    def layer(self, row, src):
        op = row["op"]
        if op in ("InputLayer", "Reshape", "Dropout", "Flatten"):
            return src
        dst_shape = row["output_shape"]
        size = prod(dst_shape)
        dest = src if self.bank_stride and self.in_place(row) else self.allocate(size)
        channels = dst_shape[-1]
        activation = row.get("activation", "linear")
        act = {"relu": RELU, "sigmoid": SIGMOID}.get(activation, LINEAR)
        if activation in ("elu", "leaky_relu", "softsign"):
            spec = (activation, row.get("alpha", 1.0))
            if spec not in self.wide:
                self.wide.append(spec)
            if spec not in self.extended:
                self.extended.append(spec)
            act = 3 + self.extended.index(spec)
        elif activation == "quantizer":
            spec = tuple(map(tuple, row["transitions"]))
            if spec not in self.quantizers:
                self.quantizers.append(spec)
                self.extended.append(spec)
            act = 3 + self.extended.index(spec)
        shape = row["input_shape"]
        if op in ("Conv1D", "Dense"):
            kernel = self.grid.quant(row["kernel"]).reshape(-1, channels)
            bias = self.grid.quant(row["bias"])
            step = shape[-1] * row.get("stride", 1)
            padding = 0
            if row.get("padding") == "same":
                pad = max(
                    0,
                    (dst_shape[0] - 1) * row["stride"]
                    + len(kernel) // shape[-1]
                    - shape[0],
                )
                padding = (pad // 2) * shape[-1]
            for j in range(size):
                pos, ch = divmod(j, channels)
                first = pos * step - padding
                pairs = [
                    (src + first + t, int(kernel[t, ch]))
                    for t in range(len(kernel))
                    if 0 <= first + t < prod(shape)
                ]
                self.issue(DOT, dest + j, pairs, bias[ch], act)
        elif op == "Conv2D":
            kernel = self.grid.quant(row["kernel"])
            bias = self.grid.quant(row["bias"])
            kh, kw, cin, _ = kernel.shape
            oh, ow, _ = dst_shape
            h, w, _ = shape
            sy, sx = row["stride"]
            top = max(0, (oh - 1) * sy + kh - h) // 2 if row["padding"] == "same" else 0
            left = (
                max(0, (ow - 1) * sx + kw - w) // 2 if row["padding"] == "same" else 0
            )
            top, left = row.get("pads", (top, left))[:2]
            for y in range(oh):
                for x in range(ow):
                    for ch in range(channels):
                        pairs = []
                        for ky in range(kh):
                            iy = y * sy + ky - top
                            for kx in range(kw):
                                ix = x * sx + kx - left
                                if 0 <= iy < h and 0 <= ix < w:
                                    base = src + (iy * w + ix) * cin
                                    pairs.extend(
                                        (base + c, int(kernel[ky, kx, c, ch]))
                                        for c in range(cin)
                                    )
                        self.issue(
                            DOT,
                            dest + (y * ow + x) * channels + ch,
                            pairs,
                            bias[ch],
                            act,
                        )
        elif op == "Conv2DTranspose":
            kernel = self.grid.quant(row["kernel"])
            bias = self.grid.quant(row["bias"])
            kh, kw, _, cin = kernel.shape
            sy, sx = row["stride"]
            h, w, _ = shape
            oh, ow, _ = dst_shape
            top = max(0, (h-1)*sy+kh-oh)//2 if row["padding"] == "same" else 0
            left = max(0, (w-1)*sx+kw-ow)//2 if row["padding"] == "same" else 0
            for j in range(size):
                pos, ch = divmod(j, channels)
                y, x = divmod(pos, ow)
                pairs = []
                for ky in range(kh):
                    iy, yrem = divmod(y+top-ky, sy)
                    for kx in range(kw):
                        ix, xrem = divmod(x+left-kx, sx)
                        if not (yrem or xrem) and 0 <= iy < h and 0 <= ix < w:
                            base = src+(iy*w+ix)*cin
                            pairs.extend((base+c, int(kernel[ky,kx,ch,c])) for c in range(cin))
                self.issue(DOT, dest+j, pairs or [(src, 0)], bias[ch], act)
        elif op == "UpSampling2D":
            sy, sx = row["size"]
            for y in range(dst_shape[0]):
                begin = len(self.code)
                source = src+(y//sy)*shape[1]*channels
                target = dest+y*dst_shape[1]*channels
                period = sx*channels
                for j in range(period):
                    self.issue(COPY, target+j, [(source+j%channels, 0)])
                if shape[1] > 1:
                    self.loops.append((begin, len(self.code)-1, shape[1], channels, period))
                    self.cycles += (shape[1]-1)*period
        elif op in ("Transpose", "Concat"):
            arrays = [np.arange(base, base+prod(dims)).reshape(dims)
                      for base, dims in (self.tensors[s] for s in row["sources"])]
            order = (arrays[0].transpose(row["axes"]) if op == "Transpose"
                     else np.concatenate(arrays, axis=row["axis"]))
            for j, address in enumerate(order.flat):
                self.issue(COPY, dest+j, [(int(address), 0)])
        elif op in ("Add", "BiasAdd"):
            def addresses(name):
                base, dims = self.tensors[name]
                return np.broadcast_to(np.arange(base, base+prod(dims)).reshape(dims), dst_shape).flat

            operands = [addresses(name) for name in row["sources"]]
            biases = np.broadcast_to(self.grid.quant(row.get("bias", 0)), dst_shape).flat
            # With a single integer bit, +1 is outside the coefficient grid.
            # Two half-unit terms preserve an exact copy in the MAC accumulator.
            copies = 2 if self.grid.i == 1 else 1
            if self.grid.unit < copies:
                raise ValueError("addition requires a representable positive coefficient")
            for j, values in enumerate(zip(*operands)):
                pairs = [(int(address), self.grid.unit//copies) for address in values for _ in range(copies)]
                self.issue(DOT, dest+j, pairs, biases[j])
        elif op == "MaxPooling2D":
            ph, pw = row["pool"]
            sy, sx = row["stride"]
            for j in range(size):
                pos, ch = divmod(j, channels)
                y, x = divmod(pos, dst_shape[1])
                self.issue(MAX, dest + j, [
                    (src + ((y * sy + dy) * shape[1] + x * sx + dx) * channels + ch, 0)
                    for dy in range(ph) for dx in range(pw)
                ])
        elif op == "MaxPooling1D":
            for j in range(size):
                pos, ch = divmod(j, channels)
                self.issue(
                    MAX,
                    dest + j,
                    [
                        (src + (pos * row["stride"] + k) * channels + ch, 0)
                        for k in range(row["pool"])
                    ],
                )
        elif op == "BatchNormalization":
            axis = row["axis"]
            k, b = (self.grid.quant(row[key]) for key in ("scale", "offset"))
            for j in range(size):
                ch = (j // prod(shape[axis + 1 :])) % shape[axis]
                self.issue(DOT, dest + j, [(src + j, int(k[ch]))], b[ch])
        elif op == "Activation":
            for j in range(size):
                self.issue(COPY, dest + j, [(src + j, 0)], act=act)
        else:
            raise ValueError(op)
        self.barrier()
        if activation == "softmax":
            # A group shares its maximum and denominator. Drain before reusing either.
            for offset in range(0, size, channels):
                addrs = list(range(dest + offset, dest + offset + channels))
                self.issue(SETMAX, 0, [(a, 0) for a in addrs])
                self.barrier()
                for a in addrs:
                    self.issue(EXP, a, [(a, 0)])
                self.barrier()
                for a in addrs:
                    self.issue(DIV, a, [(a, 0)])
                    self.barrier(self.drain + self.grid.f + 2)
        return dest


def mem(path, words, bits):
    mask = (1 << bits) - 1
    digits = (bits + 3) // 4
    with path.open("w", encoding="ascii") as stream:
        for word in words:
            stream.write(f"{int(word) & mask:0{digits}x}\n")


def write_roms(p, out):
    aw = max(1, (p.depth - 1).bit_length())
    w = p.grid.w
    # Each lane reads its own {coefficient, activation address} ROM once per clock.
    for lane in range(p.lanes):

        def words():
            for ins in p.code:
                if ins is None:
                    addr, k = 0, 0
                elif lane < len(ins[-1]):
                    addr, k = ins[-1][lane]
                else:
                    # Read a defined operand even in a partial group. A folded
                    # offset could otherwise address uninitialized RAM and X*0 is X.
                    addr, k = ins[-1][0][0], 0
                yield (k << aw) | addr

        mem(out / f"lane{lane}.mem", words(), w + aw)

    if p.dense_weights:
        for lane in range(p.lanes):
            mem(
                out / f"dense{lane}.mem",
                ((abs(group[lane]).bit_length() * (-1 if group[lane] < 0 else 1)
                  if p.dense_po2 else group[lane]) for group in p.dense_weights),
                p.dense_weight_bits,
            )
        mem(out / "dense_bias.mem", p.dense_biases, w)

    def controls():
        for ins in p.code:
            if ins is None:
                yield 0
                continue
            op, act, first, last, dest, bias, _ = ins
            flags = (op << 5) | (min(act, 3) << 3) | (first << 2) | (last << 1) | 1
            extra = max(0, act - 3) << (aw + w + 8)
            yield extra | ((((bias & ((1 << w) - 1)) << aw) | dest) << 8) | flags

    mem(
        out / "control.mem",
        controls(),
        w + aw + 8 + max(0, len(p.extended) - 1).bit_length(),
    )
    for fn, used in (("sigmoid", ("act", SIGMOID)), ("exp", ("op", EXP))):
        if used in p.features:
            table = p.grid.table(fn)
            mem(
                out / (fn + ".mem"), p.grid.clip(table) if fn == "sigmoid" else table, w
            )
    return aw
