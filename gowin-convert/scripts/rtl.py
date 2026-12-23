"""Emit synthesizable, synchronous ROM/RAM and registered reduction stages."""

from math import prod

from program import EXP, SIGMOID, mem, write_roms


def threshold_tree(transitions, signal, width):
    """Emit a balanced threshold selector; tensor oracle uses searchsorted."""
    if len(transitions) == 1:
        return f"{width}'h{transitions[0][1] & ((1 << width) - 1):x}"
    middle = len(transitions) // 2
    boundary = transitions[middle][0]
    low = threshold_tree(transitions[:middle], signal, width)
    high = threshold_tree(transitions[middle:], signal, width)
    return f"($signed({signal}) < {boundary} ? {low} : {high})"


def quantizer_expression(transitions, signal, width):
    # Recognize a uniform, nonnegative, nearest-even grid only when every
    # native transition agrees, including the saturation and tie endpoints.
    if len(transitions) > 1 and transitions[0][1] == 0:
        step = transitions[1][1]
        if step > 0 and step & (step - 1) == 0:
            expected = [
                (n * step - step // 2 + int(step > 1 and n % 2 == 1), n * step)
                for n in range(1, len(transitions))
            ]
            if list(transitions[1:]) == expected:
                shift = step.bit_length() - 1
                rounded = signal
                if shift:
                    sticky = f"(|{signal}[{shift-2}:0]) || " if shift > 1 else ""
                    up = f"({signal}[{shift-1}] && ({sticky}{signal}[{shift}]))"
                    rounded = f"((({signal} >> {shift}) + {up}) << {shift})"
                last, limit = transitions[-1]
                return (f"({signal}[{width-1}] ? {width}'d0 : {signal} >= {last} ? "
                        f"{width}'d{limit} : {rounded})")
    return threshold_tree(transitions, signal, width)


def render(p, ir, out):
    aw = write_roms(p, out)
    w, f, count = p.grid.w, p.grid.f, len(p.code)
    iw = p.input_bits
    iw_expr = "W" if iw == w else str(iw)
    iw_range = f"[{iw_expr}-1:0]"
    acc = 2 * w + max(prod(r["input_shape"]) for r in ir["layers"]).bit_length() + 2
    cw = w + aw + 8 + max(0, len(p.extended) - 1).bit_length()
    ni, no = p.inputs, p.outputs
    pw = max(1, count.bit_length())
    load_word = "bus_word" if p.stable_input else f"input_shift{iw_range}"
    load_en = "load_valid_q" if p.stable_input else "state == LOAD"
    load_addr = "load_addr_q" if p.stable_input else "index_word"
    ports = [f"result_{i}" for i in range(no)]
    stages = (p.lanes - 1).bit_length()
    issue_stage = 2 + 2*int(p.deep_pipeline)
    last = issue_stage + 1 + stages
    delay = 5 if p.wide else (3 if p.pipeline_tables else 0)
    shifted = "a0" if no == 1 else f"{{a0, output_shift[{no * w - 1}:W]}}"
    frame_ports = "frame_byte, frame_valid, frame_commit, " if p.frame_ram else ""
    stream_output = p.stream_output
    sideband = "result_data, result_index, result_valid, " if stream_output else ""
    lines = [
        f"""module inference(ap_clk, ap_rst, ap_start, ap_done, ap_idle, sample, sample_vld, {frame_ports}{sideband}{", ".join(ports)});
{"parameter FRAME_INPUT=0; input [7:0] frame_byte; input frame_valid, frame_commit;" if p.frame_ram else ""}
{f"parameter STREAM_OUTPUT=0; output [{w-1}:0] result_data; output [{(no-1).bit_length()-1}:0] result_index; output result_valid;" if stream_output else ""}
input ap_clk, ap_rst, ap_start, sample_vld;
input [{ni * iw - 1}:0] sample;
output ap_idle, ap_done;
output [{w - 1}:0] {", ".join(ports)};
localparam W={w}, F={f}, AW={aw}, ACC={acc}, CW={cw};
localparam IDLE=0, LOAD=1, RUN=2, READOUT=3, FINISH=4, RELEASE=5, LOAD_DRAIN=6, CAPTURE=7;
reg [2:0] state;
reg [{pw - 1}:0] pc;
reg [{max(ni, no).bit_length() - 1}:0] index_word;
reg [{ni * iw - 1}:0] input_shift;
reg [{no * w - 1}:0] output_shift;
assign ap_idle = state == IDLE;
assign ap_done = state == FINISH;
reg [{4 * ((cw + 3) // 4) - 1}:0] ctrl [0:{count - 1}];
initial $readmemh("control.mem",ctrl);
reg [CW-1:0] c [0:{last + 2 + delay}];
wire signed [W-1:0] bias = c[{last}][AW+8 +: W];
reg signed [W-1:0] scaled;
function signed [W-1:0] saturate(input signed [ACC-1:0] value);
begin
  if (value > {2 ** (w - 1) - 1}) saturate = {w}'h{2 ** (w - 1) - 1:x};
  else if (value < -{2 ** (w - 1)}) saturate = {w}'h{2 ** (w - 1):x};
  else saturate = value[W-1:0];
end
endfunction
wire [CW-1:0] post = c[{last + 1 + delay}];
reg [W-1:0] value;
wire [CW-1:0] wb = c[{last + 2 + delay}];
wire retiring = wb[1] && wb[0];
wire [2:0] mode = wb[7:5];
"""
    ]
    if p.stable_input:
        # Full-address selects limit each registered enable to one input word.
        # Pipeline the OR tree together with its RAM address and write enable.
        lines.append(f"reg [{ni - 1}:0] bus_select;")
        terms = []
        for word in range(ni):
            lines.append(
                f"always @(posedge ap_clk) bus_select[{word}] <= index_word == {word};"
            )
            terms.append(
                f"(sample[{word * iw} +: {iw_expr}] & {{{iw_expr}{{bus_select[{word}]}}}})"
            )
        level = 0
        while len(terms) > 1:
            next_level = []
            for start in range(0, len(terms), 4):
                node = f"bus_group_{level}_{start // 4}"
                lines.append(f"reg {iw_range} {node};")
                lines.append(
                    f"always @(posedge ap_clk) {node} <= "
                    + " | ".join(terms[start : start + 4])
                    + ";"
                )
                next_level.append(node)
            terms = next_level
            level += 1
        if p.frame_ram:
            payload = (ni * iw + 7) // 8
            addr_bits = (payload + 1).bit_length()
            byte_lanes = (iw + 14) // 8
            # A request ends in two CRC bytes. The validated launch snapshots
            # the location of its payload, even across ring-address wrap.
            lines.append(f"""
reg [{addr_bits-1}:0] wr_ptr, origin, byte_addr;
reg [{addr_bits+2}:0] bit_addr;
reg [2:0] offset1, offset2;
wire frame_write = frame_valid && state == IDLE && !ap_start && !ap_rst;
always @(posedge ap_clk) begin
  if (ap_rst) wr_ptr <= 0; else if (frame_write) wr_ptr <= wr_ptr + 1'b1;
  if (frame_commit) origin <= wr_ptr - {payload+2};
  bit_addr <= index_word * {iw};
  byte_addr <= origin + (bit_addr >> 3);
  offset1 <= bit_addr[2:0]; offset2 <= offset1;
end
wire [{8*byte_lanes-1}:0] byte_window;
genvar b;
generate for (b=0;b<{byte_lanes};b=b+1) begin : frame_bank
  reg [7:0] bytes [0:{(1<<addr_bits)-1}];
  reg [7:0] rd;
  wire [{addr_bits-1}:0] address = byte_addr + b;
  always @(posedge ap_clk) begin
    if (frame_write) bytes[wr_ptr] <= frame_byte;
    rd <= bytes[address];
  end
  assign byte_window[8*b +: 8] = rd;
end endgenerate
reg [{iw-1}:0] ring_word;
always @(posedge ap_clk) ring_word <= byte_window >> offset2;
""")
            # The packed parallel loader has a registered select followed by
            # one register per OR-tree level. Align both read ports to it.
            for stage in range(3, level):
                src = "ring_word" if stage == 3 else f"ring_delay{stage-1}"
                lines.append(f"reg {iw_range} ring_delay{stage}; always @(posedge ap_clk) ring_delay{stage} <= {src};")
            if level < 3:
                raise ValueError("frame RAM requires at least three input mux levels")
            src = "ring_word" if level == 3 else f"ring_delay{level-1}"
            lines.append(f"wire {iw_range} bus_word = FRAME_INPUT ? {src} : {terms[0]};")
        else:
            lines.append(f"wire {iw_range} bus_word = {terms[0]};")
        lines.append(f"reg [AW-1:0] bus_addr [0:{level}]; reg [{level}:0] bus_valid;")
        lines.append("always @(posedge ap_clk) begin bus_addr[0] <= index_word;")
        for stage in range(1, level + 1):
            lines.append(f"bus_addr[{stage}] <= bus_addr[{stage - 1}];")
        lines.append(
            "if (ap_rst) bus_valid <= 0; else bus_valid <= (bus_valid << 1) | (state == LOAD); end"
        )
        lines.append(
            f"wire [AW-1:0] load_addr_q = bus_addr[{level}]; wire load_valid_q = bus_valid[{level}];"
        )
    fetch = "pc <= pc+1'b1;"
    if p.loops:
        lines.append("reg [AW-1:0] src_delta, dst_delta, src_q, dst_q;")
        repeat_bits = max(n - 1 for _, _, n, _, _ in p.loops).bit_length()
        lines.append(f"reg [{max(1, repeat_bits) - 1}:0] iteration;")
        lines.append(
            "always @(posedge ap_clk) begin src_q <= src_delta; dst_q <= dst_delta; end"
        )
        choices = []
        wraps = p.row_wraps | p.dst_wraps
        if wraps:
            width = max(n for n, _ in wraps.values()).bit_length()
            lines.append(f"reg [{width-1}:0] column;")
        for start, end, repeat, src_step, dst_step in p.loops:
            advance = f"src_delta <= src_delta+{src_step};"
            dest_advance = f"dst_delta <= dst_delta+{dst_step};"
            if end in wraps:
                columns, row_step = wraps[end]
                target = "src_delta" if end in p.row_wraps else "dst_delta"
                normal = advance if end in p.row_wraps else dest_advance
                wrap = (f"if (column == {columns-1}) begin column <= 0; "
                        f"{target} <= {target}+{row_step}; end else begin "
                        f"column <= column+1'b1; {normal} end")
                if end in p.row_wraps:
                    advance = wrap
                else:
                    dest_advance = wrap
            clear_column = "column <= 0;" if end in wraps else ""
            choices.append(
                f"{end}: if (iteration == {repeat - 1}) begin pc <= pc+1'b1; iteration <= 0; {clear_column} src_delta <= 0; dst_delta <= 0; end else begin pc <= {start}; iteration <= iteration+1'b1; {advance} {dest_advance} end"
            )
        fetch = "case (pc) " + " ".join(choices) + " default: pc <= pc+1'b1; endcase"
    if p.dense_ranges:
        dense_decode = " || ".join(
            f"(pc >= {a} && pc <= {b})" for a, b in p.dense_ranges
        )
        output_end = " || ".join(f"pc == {b}" for _, b in p.dense_ranges)
        weights = len(p.dense_weights)
        biases = len(p.dense_biases)
        weight_bits = p.dense_weight_bits
        lines.append(f"""
wire dense_fetch = {dense_decode};
wire dense_output_end = {output_end};
reg dense_q;
reg [{(weights - 1).bit_length() - 1}:0] weight_addr;
reg [{(biases - 1).bit_length() - 1}:0] bias_addr;
reg [W-1:0] dense_bias [0:{biases - 1}];
reg [W-1:0] dense_bias_q;
initial $readmemh("dense_bias.mem",dense_bias);
always @(posedge ap_clk) begin
  dense_q <= !ap_rst && state == RUN && dense_fetch;
  dense_bias_q <= dense_bias[bias_addr];
  if (ap_rst || state != RUN) begin weight_addr <= 0; bias_addr <= 0; end
  else begin
    if (dense_fetch) weight_addr <= weight_addr+1'b1;
    if (dense_output_end) bias_addr <= bias_addr+1'b1;
  end
end""")
    for i, port in enumerate(ports):
        lines.append(f"assign {port} = output_shift[{i * w} +: W];")
    soft = ("op", EXP) in p.features
    if soft:
        channels = max(layer["output_shape"][-1] for layer in ir["layers"]
                       if layer.get("activation") == "softmax")
        # exp(x-max) is at most one. Reserve one more bit for twice the
        # remainder, and a zero sign bit on the quotient passed to saturate.
        division_bits = (channels * p.grid.unit).bit_length() + 1
        lines.append(f"""
reg signed [W-1:0] group_max;
reg [{division_bits-1}:0] denominator, remainder_reg;
reg [F+1:0] quotient;
reg [AW-1:0] division_dest;
reg [{max(1, (f + 1).bit_length()) - 1}:0] steps;
reg division_done;
wire [{division_bits-1}:0] twice_rem = remainder_reg << 1;
always @(posedge ap_clk) begin
  division_done <= 0;
  if (ap_rst) steps <= 0;
  else if (retiring && mode == 3) begin group_max <= value; denominator <= 0; end
  else if (retiring && mode == 4) denominator <= denominator + value;
  else if (retiring && mode == 5) begin
    division_dest <= wb[8 +: AW];
    quotient <= value >= denominator;
    remainder_reg <= value >= denominator ? value-denominator : value;
    steps <= F;
    division_done <= F == 0;
  end else if (steps != 0) begin
    quotient <= (quotient << 1) | (twice_rem >= denominator);
    remainder_reg <= twice_rem >= denominator ? twice_rem-denominator : twice_rem;
    steps <= steps-1'b1;
    division_done <= steps == 1;
  end
end""")
    write_en = (
        "retiring && mode != 3 && mode != 5 || division_done" if soft else "retiring"
    )
    write_addr = "division_done ? division_dest : " if soft else ""
    write_data = "division_done ? saturate($signed(quotient)) : " if soft else ""
    if iw < w:
        lines.append(f"wire signed [{iw - 1}:0] input_code = {load_word};")
        lines.append("wire [W-1:0] expanded_input_code = input_code;")
        load_word = "expanded_input_code"
    lines.append(f"""
wire writing = {load_en} || ({write_en});
wire [AW-1:0] write_address = {load_en} ? {load_addr} : {write_addr}wb[8 +: AW];
wire [W-1:0] write_value = {load_en} ? {load_word} : {write_data}value;
""")
    for lane in range(p.lanes):
        coefficient = f"word{lane}[AW +: W]"
        if p.dense_ranges:
            lines.append(f"""
reg signed [{weight_bits - 1}:0] dense{lane} [0:{weights - 1}];
reg signed [{weight_bits - 1}:0] dense_weight{lane};
initial $readmemh("dense{lane}.mem",dense{lane});
always @(posedge ap_clk) dense_weight{lane} <= dense{lane}[weight_addr];""")
            coefficient = f"dense_q ? dense_weight{lane} : $signed({coefficient})"
        product = f"a{lane} * k{lane}"
        if p.dense_po2:
            # Pipeline the exponent beside the ordinary coefficient. Preserve the
            # full product scale until all lanes and all issue groups are reduced.
            lines.append(f"""
reg po2_use{lane}, po2_zero{lane}, po2_negative{lane};
reg [{weight_bits - 2}:0] shift{lane};
always @(posedge ap_clk) begin
    po2_use{lane} <= dense_q;
    po2_zero{lane} <= dense_weight{lane} == 0;
    po2_negative{lane} <= dense_weight{lane} < 0;
    shift{lane} <= (dense_weight{lane} < 0 ? -dense_weight{lane} : dense_weight{lane}) - 1'b1;
end""")
            shifted_product = f"($signed(a{lane}) <<< shift{lane})"
            product = (f"po2_use{lane} ? (po2_zero{lane} ? $signed({2*w}'d0) : "
                       f"po2_negative{lane} ? -{shifted_product} : {shifted_product}) : {product}")
            coefficient = f"word{lane}[AW +: W]"
        addr = f"word{lane}[AW-1:0]"
        if p.loops:
            addr = f"({addr}+src_q)"
        extra_regs = ""
        capture = ""
        operand = f"a{lane}"
        if p.deep_pipeline:
            extra_regs = f"""reg [AW-1:0] exec_addr{lane};
reg signed [W-1:0] coef_addr{lane}, coef_ram{lane}, operand_q{lane};"""
            capture = f"""exec_addr{lane} <= {addr};
  coef_addr{lane} <= {coefficient}; coef_ram{lane} <= coef_addr{lane};
  operand_q{lane} <= a{lane};"""
            addr, coefficient = f"exec_addr{lane}", f"coef_ram{lane}"
            operand = f"operand_q{lane}"
            product = f"{operand} * k{lane}"
        if lane == 0:
            readout = "(state == READOUT || state == CAPTURE)" if p.stable_input or stream_output else "state == READOUT"
            addr = f"({readout} ? {p.result}+index_word : {addr})"
        lines.append(f"""
reg [{4 * ((aw + w + 3) // 4) - 1}:0] lane{lane} [0:{count - 1}];
initial $readmemh("lane{lane}.mem",lane{lane});
reg [AW+W-1:0] word{lane};
reg signed [W-1:0] ram{lane} [0:{p.depth - 1}];
reg signed [W-1:0] a{lane}, k{lane};
{extra_regs}
reg signed [2*W-1:0] product{lane}, operand{lane};
reg signed [ACC-1:0] sum{lane};
always @(posedge ap_clk) begin
  {capture}
  word{lane} <= lane{lane}[pc][AW+W-1:0];
  a{lane} <= ram{lane}[{addr}];
  if (writing) ram{lane}[write_address] <= write_value;
  k{lane} <= {coefficient};
  product{lane} <= {product};
  operand{lane} <= {operand} <<< F;
  if (c[{issue_stage}][0]) begin
    if (c[{issue_stage}][7:5] == 0)
      sum{lane} <= c[{issue_stage}][2] ? $signed(product{lane}) : sum{lane} + product{lane};
    else if ({lane} != 0) sum{lane} <= 0;
    else if (c[{issue_stage}][2] || $signed(operand{lane}) > sum{lane}) sum{lane} <= operand{lane};
  end
end""")
    nodes = [f"sum{i}" for i in range(p.lanes)]
    for level in range(stages):
        group = []
        for j in range(0, len(nodes), 2):
            name = f"add_{level}_{j // 2}"
            terms = " + ".join(nodes[j : j + 2])
            lines.append(
                f"reg signed [ACC-1:0] {name};\nalways @(posedge ap_clk) {name} <= {terms};"
            )
            group.append(name)
        nodes = group
    lines.append(
        f"always @(posedge ap_clk) scaled <= saturate(({nodes[0]} >>> F) + bias);"
    )
    aligned = "x3" if p.wide else "scaled"
    if p.wide:
        lines.append("reg signed [W-1:0] x0,x1,x2,x3;")
    if p.pipeline_tables:
        lines.append("reg signed [W-1:0] raw0, raw1, raw2;")
        lines.append("always @(posedge ap_clk) begin raw0<=scaled; raw1<=raw0; raw2<=raw1; end")
    for fn, active in (("sigmoid", ("act", SIGMOID)), ("exp", ("op", EXP))):
        if active not in p.features:
            continue
        n = p.grid.entries
        expr = f"{aligned} + OFFSET" if fn == "sigmoid" else f"group_max - {aligned}"
        delta_bits = w + n.bit_length() + 5
        delta = (f"reg signed [{delta_bits}:0] {fn}_delta; always @(posedge ap_clk) {fn}_delta <= {expr};"
                 if p.pipeline_tables else f"wire signed [{delta_bits}:0] {fn}_delta = {expr};")
        lines.append(
            f"""
reg [W-1:0] {fn}_rom [0:{n - 1}];
initial $readmemh("{fn}.mem",{fn}_rom);
{delta}
wire signed [{w + n.bit_length() + 5}:0] {fn}_idx = ({fn}_delta * {n} + OFFSET) >>> {f + 4};
wire [{max(1, (n - 1).bit_length()) - 1}:0] {fn}_addr =
    {fn}_idx < 0 ? {max(1, (n - 1).bit_length())}'d0 : {fn}_idx >= {n} ? {max(1, (n - 1).bit_length())}'d{n - 1} : {fn}_idx[{max(1, (n - 1).bit_length()) - 1}:0];
""".replace("OFFSET", f"{w + 5}'sd{8 * p.grid.unit}")
        )
        if p.pipeline_tables:
            lines.append(f"reg [{max(1,(n-1).bit_length())-1}:0] {fn}_address_q; reg [W-1:0] {fn}_q;")
            lines.append(f"always @(posedge ap_clk) begin {fn}_address_q <= {fn}_addr; {fn}_q <= {fn}_rom[{fn}_address_q]; end")
    if p.pipeline_tables:
        aligned = "raw2"
    if p.wide:
        lines.append("reg [W-1:0] magnitude; reg signed [W-1:0] x_mag;")
        lines.append(
            "always @(posedge ap_clk) begin magnitude <= scaled < 0 ? -scaled : scaled; x_mag <= scaled; end"
        )
        segments = list(p.grid.wide_segments())
        last_start, limit, max_shift, last_base = segments[-1]
        endpoint = last_base + ((limit - last_start) >> max_shift)
        index_bits = endpoint.bit_length()
        index_terms = [f"(magnitude[W-1] ? {endpoint} : 0)"]
        frac_terms = []
        shifts = []
        for n, (start, stop, shift, base) in enumerate(segments):
            bins = (stop - start) >> shift
            lines.append(
                f"wire band{n} = magnitude >= {w}'d{start} && magnitude < {w}'d{stop};"
            )
            # The interval count is a power of two. Its base is aligned.
            index_terms.append(
                f"(band{n} ? ({base} | ((magnitude >> {shift}) & {bins - 1})) : 0)"
            )
            if shift:
                frac_terms.append(f"(band{n} ? (magnitude & {(1 << shift) - 1}) : 0)")
            shifts.extend([shift] * bins)
        lines.append(f"reg [{index_bits - 1}:0] index_q;")
        lines.append(f"reg [{max(1, max_shift) - 1}:0] frac_q, frac_rom;")
        lines.append(
            "always @(posedge ap_clk) begin index_q <= " + " | ".join(index_terms) + ";"
        )
        lines.append(
            "frac_q <= " + (" | ".join(frac_terms) or "0") + "; frac_rom <= frac_q;"
        )
        lines.append("x0 <= x_mag; x1 <= x0; x2 <= x1; x3 <= x2; end")
        for n, (fn, alpha) in enumerate(p.wide):
            table = p.grid.wide_table(fn, alpha)
            # A common binary point removes the variable barrel shift after the multiplier.
            slopes = [
                (int(b) - int(a)) << (max_shift - shift)
                for a, b, shift in zip(table[:-1], table[1:], shifts)
            ] + [0]
            slope_bits = max(abs(v).bit_length() for v in slopes) + 1
            pair_bits = w + slope_bits
            words = [
                (int(v) & ((1 << w) - 1)) | (m << w) for v, m in zip(table, slopes)
            ]
            mem(out / f"wide{n}.mem", words, pair_bits)
            lines.append(f"""
reg [{pair_bits - 1}:0] wide{n} [0:{endpoint}];
initial $readmemh("wide{n}.mem",wide{n});
reg [{pair_bits - 1}:0] pair{n};
reg signed [W-1:0] base{n}, v{n};
reg signed [{slope_bits + max_shift}:0] interp{n};
always @(posedge ap_clk) begin
    pair{n} <= wide{n}[index_q];
    base{n} <= pair{n}[W-1:0];
    interp{n} <= $signed(pair{n}[{pair_bits - 1}:W]) * $signed({{1'b0,frac_rom}});
    v{n} <= base{n} + (interp{n} >>> {max_shift});
end""")
    if stream_output:
        lines.append("assign result_data = a0; assign result_index = index_word; assign result_valid = state == CAPTURE;")
    if p.pipeline_tables:
        for n, spec in enumerate(p.quantizers):
            expr = quantizer_expression(spec, "scaled", w)
            lines.append(f"reg [W-1:0] quant{n}_0, quant{n}_1, quant{n}_2;")
            lines.append(f"always @(posedge ap_clk) begin quant{n}_0 <= {expr}; quant{n}_1 <= quant{n}_0; quant{n}_2 <= quant{n}_1; end")
    lines.append("always @(posedge ap_clk) begin")
    for n, spec in enumerate(p.quantizers):
        tag = p.extended.index(spec)
        select = f" && post[CW-1:AW+W+8] == {tag}" if len(p.extended) > 1 else ""
        expr = f"quant{n}_2" if p.pipeline_tables else quantizer_expression(spec, aligned, w)
        lines.append(f"if (post[4:3] == 3{select}) value <= {expr}; else")
    for n, spec in enumerate(p.wide):
        fn, _ = spec
        tag = p.extended.index(spec)
        select = f" && post[CW-1:AW+W+8] == {tag}" if len(p.extended) > 1 else ""
        expr = f"x3 >= 0 ? x3 : v{n}" if fn in ("elu", "leaky_relu") else f"x3 < 0 ? -v{n} : v{n}"
        lines.append(f"if (post[4:3] == 3{select}) value <= {expr}; else")

    if soft:
        exp_value = "exp_q" if p.pipeline_tables else "exp_rom[exp_addr]"
        lines.append(f"  if (post[7:5] == 4) value <= {exp_value}; else")
    if ("act", SIGMOID) in p.features:
        # Clamp unrepresentable +1 at ROM generation when I=1.
        sig_value = "sigmoid_q" if p.pipeline_tables else "sigmoid_rom[sigmoid_addr]"
        lines.append(f"  if (post[4:3] == 2) value <= {sig_value}; else")
    if p.stable_input or stream_output:
        # Hold each synchronous RAM address through a separate capture clock.
        # Write the addressed result field directly, including field zero.
        captures = "\n".join(f"          {j}: output_shift[{j*w} +: W] <= a0;" for j in range(no))
        if stream_output:
            captures = "if (!STREAM_OUTPUT) begin case (index_word)\n" + captures + "\nendcase end"
        else:
            captures = "case (index_word)\n" + captures + "\nendcase"
        readout_states = f"""READOUT: state <= CAPTURE;
      CAPTURE: begin
        {captures}
        if (index_word == {no-1}) state <= FINISH;
        else begin index_word <= index_word+1'b1; state <= READOUT; end
      end"""
    else:
        readout_states = f"""READOUT: begin
        if (index_word != 0) output_shift <= {shifted};
        if (index_word == {no}) state <= FINISH;
        else index_word <= index_word+1'b1;
      end"""
    lines.append(f"""  value <= post[4:3] == 1 && {aligned} < 0 ? {w}'d0 : {aligned};
end
integer stage;
always @(posedge ap_clk) begin
  if (ap_rst) begin
    state <= IDLE;
    pc <= 0;
    {"iteration <= 0; src_delta <= 0; dst_delta <= 0;" if p.loops else ""}
    {"column <= 0;" if p.row_wraps or p.dst_wraps else ""}
    index_word <= 0;
    output_shift <= 0;
    for (stage=0; stage<={last + 2 + delay}; stage=stage+1) c[stage] <= 0;
  end else begin
    c[0] <= state == RUN ? ctrl[pc][CW-1:0] : {cw}'d0;
    for (stage=1; stage<={last + 2 + delay}; stage=stage+1) c[stage] <= c[stage-1];
    {"c[1][8 +: AW] <= c[0][8 +: AW] + dst_q;" if p.loops else ""}
    {"if (dense_q) c[1][AW+8 +: W] <= dense_bias_q;" if p.dense_ranges else ""}
    case (state)
      IDLE: if (ap_start && sample_vld) begin
        input_shift <= sample; index_word <= 0; state <= LOAD;
      end
      LOAD: begin
        input_shift <= input_shift >> {iw_expr};
        index_word <= index_word+1'b1;
        if (index_word == {ni - 1}) begin pc <= 0; state <= {"LOAD_DRAIN" if p.stable_input else "RUN"}; end
      end
      {f"LOAD_DRAIN: if (load_valid_q && load_addr_q == {ni - 1}) state <= RUN;" if p.stable_input else ""}
      RUN: if (pc == {count - 1}) begin
        state <= READOUT; index_word <= 0;
      end else {fetch}
      {readout_states}
      FINISH: state <= RELEASE;
      RELEASE: if (!ap_start) state <= IDLE;
      default: state <= IDLE;
    endcase
  end
end
endmodule""")
    (out / "inference.sv").write_text("\n".join(lines) + "\n", encoding="ascii")
    return ports
