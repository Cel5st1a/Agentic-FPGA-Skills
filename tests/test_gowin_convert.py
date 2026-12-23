import binascii
import json
import sys
from pathlib import Path

import numpy as np
import pytest

SKILLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILLS / "gowin-convert/scripts"))
from convert_gowin import comparison  # noqa: E402
from fixed import Grid, evaluate  # noqa: E402
from line import gowin_lock  # noqa: E402
from program import Program  # noqa: E402
from rtl import render  # noqa: E402
from simulation import invoke, simulate  # noqa: E402


def test_gowin_lock_excludes_other_stages_and_releases_on_failure(
    tmp_path, monkeypatch
):
    lock = tmp_path / ".eda-gowin.lock"
    monkeypatch.setattr(gowin_lock, "LOCK_PATH", lock)
    with pytest.raises(RuntimeError, match="stage failed"), gowin_lock.exclusive():
        with pytest.raises(OSError), gowin_lock.exclusive():
            pytest.fail("two stages acquired the same lock")
        raise RuntimeError("stage failed")
    assert not lock.exists()
    with gowin_lock.exclusive():
        pass
    assert not lock.exists()


def test_rounding_and_saturation():
    grid = Grid(5, 3, 19)
    np.testing.assert_array_equal(
        grid.quant([-8, -0.12, 0.125, 0.375, 8], inputs=True), [-16, -1, 0, 1, 15]
    )
    np.testing.assert_array_equal(grid.quant([0.125, 0.375, -0.375]), [0, 2, -2])
    row = dict(
        op="Dense",
        input_shape=[2, 2],
        output_shape=[2, 1],
        kernel=[[2.5], [-3.5]],
        bias=[-0.25],
        activation="linear",
    )
    x = [[[2, -1], [-1, 3.75]]]
    np.testing.assert_array_equal(evaluate(dict(layers=[row]), x, grid), [[15, -16]])


def test_asymmetric_padding_stride_and_pool():
    # SAME with kernel 3 and stride 2 puts its odd padding at the right.
    conv = dict(
        op="Conv1D",
        input_shape=[4, 1],
        output_shape=[2, 1],
        stride=2,
        padding="same",
        kernel=[[[1]], [[2]], [[3]]],
        bias=[0],
        activation="linear",
    )
    pool = dict(
        op="MaxPooling1D", input_shape=[2, 1], output_shape=[1, 1], stride=2, pool=2
    )
    np.testing.assert_array_equal(
        evaluate(dict(layers=[conv, pool]), [[1, 2, 3, 4]], Grid(12, 8, 32)),
        [[14 * 16]],
    )


def test_violation_evidence_and_boundary():
    ref = np.array([[0.0, 0.5], [-0.5, 1.0]])
    actual = np.array([[0.25, 1.0], [-1.5, 1.0]])
    result = comparison(actual, ref, 0.25, 0.5)
    assert result["violations"] == 1
    assert result["differences"] == [
        dict(sample=1, output=0, expected=-0.5, actual=-1.5, error=1.0, limit=0.5)
    ]


@pytest.mark.parametrize("width,integer,lanes", [(11, 4, 3), (8, 1, 2)])
def test_rom_pipeline_and_softmax(tmp_path, width, integer, lanes):
    runtime_path = SKILLS.parents[1] / "runtime-gowin.json"
    if not runtime_path.is_file():
        pytest.skip("XSim runtime not configured")
    runtime = json.loads(runtime_path.read_text())
    if not Path(runtime["simulator"]).is_file():
        pytest.skip("XSim unavailable")
    grid = Grid(width, integer, 37)
    bn = dict(
        op="BatchNormalization",
        input_shape=[2, 3],
        output_shape=[2, 3],
        axis=0,
        scale=[1.25, -0.5],
        offset=[-0.25, 0.75],
    )
    dense = dict(
        op="Dense",
        input_shape=[2, 3],
        output_shape=[2, 2],
        kernel=[[0.5, -0.5], [-0.25, 0.5], [0.125, -1]],
        bias=[0, 0.125],
        activation="sigmoid",
    )
    softmax = dict(
        op="Activation", input_shape=[2, 2], output_shape=[2, 2], activation="softmax"
    )
    ir = dict(input_shape=[2, 3], output_shape=[2, 2], layers=[bn, dense, softmax])
    rows = np.array([[-2, -0.4, 1, 0.125, 1, -1], [3, -1, 2, 1.25, -3, 0.4], [0] * 6])
    expected = evaluate(ir, rows, grid)
    program = Program(ir, grid, lanes)
    rtl = tmp_path / "rtl"
    rtl.mkdir()
    render(program, ir, rtl)
    raw, stats = simulate(program, grid.quant(rows, inputs=True), tmp_path, runtime)
    np.testing.assert_array_equal(raw, expected)
    assert stats["backpressure_ok"] and stats["reset_reuse_ok"]
    assert stats["sim_cycles_min"] == stats["sim_cycles_max"]


def test_compact_dense_rom_pipeline(tmp_path):
    runtime_path = SKILLS.parents[1] / "runtime-gowin.json"
    if not runtime_path.is_file():
        pytest.skip("XSim runtime not configured")
    runtime = json.loads(runtime_path.read_text())
    if not Path(runtime["simulator"]).is_file():
        pytest.skip("XSim unavailable")
    grid = Grid(24, 8, 1024)
    rng = np.random.default_rng(17)
    layers = [
        dict(
            op="Dense",
            input_shape=[fan],
            output_shape=[outputs],
            kernel=rng.uniform(-0.25, 0.25, size=(fan, outputs)),
            bias=rng.uniform(-0.25, 0.25, size=outputs),
            activation=activation,
        )
        for fan, outputs, activation in [
            (33, 67, "relu"),
            (67, 35, "relu"),
            (35, 5, "softmax"),
        ]
    ]
    ir = dict(input_shape=[33], output_shape=[5], layers=layers)
    rows = rng.uniform(-1, 1, size=(3, 33))
    program = Program(ir, grid, 2, stable_input=True)
    assert len(program.dense_ranges) == 2
    assert len(program.code) < program.cycles / 5
    assert len(program.dense_biases) == 67 + 35
    rtl = tmp_path / "rtl"
    rtl.mkdir()
    render(program, ir, rtl)
    assert max(map(len, (rtl / "dense0.mem").read_text().splitlines())) <= 4
    raw, stats = simulate(program, grid.quant(rows, inputs=True), tmp_path, runtime)
    np.testing.assert_array_equal(raw, evaluate(ir, rows, grid))
    assert stats["backpressure_ok"] and stats["reset_reuse_ok"]


@pytest.mark.parametrize("stable_input,input_bits", [(0, 10), (1, 10), (1, 8)])
def test_two_uart_frames_through_frozen_transport(tmp_path, stable_input, input_bits):
    runtime_path = SKILLS.parents[1] / "runtime-gowin.json"
    if not runtime_path.is_file():
        pytest.skip("XSim runtime not configured")
    runtime = json.loads(runtime_path.read_text())
    if not Path(runtime["simulator"]).is_file():
        pytest.skip("XSim unavailable")
    # Exercise byte padding at both ends: 3 x 10 input bits and 2 x 10 output bits.
    grid = Grid(10, 4, 64)
    dense = dict(
        op="Dense",
        input_shape=[3],
        output_shape=[2],
        activation="linear",
        kernel=[[1, 0], [0, 1], [1, -1]],
        bias=[0, 0.5],
    )
    ir = dict(input_shape=[3], output_shape=[2], layers=[dense])
    program = Program(ir, grid, 2, stable_input=bool(stable_input), input_bits=input_bits)
    render(program, ir, tmp_path)
    rows = [[1, -2, 0.5], [-0.75, 0.25, -0.125]]
    payload_bytes = (input_bits * program.inputs + 7) // 8
    request_bytes = 8 + payload_bytes
    requests = []
    for seq, row in enumerate(grid.quant(rows, inputs=True)):
        bits = sum((int(v) & ((1 << input_bits) - 1)) << (input_bits * j) for j, v in enumerate(row))
        header = bytes([0xA5, 0x5A, seq, 0, payload_bytes, 0]) + bits.to_bytes(payload_bytes, "little")
        requests.extend(header + binascii.crc_hqx(header, 65535).to_bytes(2, "little"))
    (tmp_path / "requests.mem").write_text("\n".join(f"{v:02x}" for v in requests))
    bench = f"""`timescale 1ns/1ps
module frames;
reg clk=0, rst_n=0, valid=0, ready=1;
always #5 clk=~clk;
reg [7:0] rx, request[0:{2 * request_bytes - 1}];
wire [7:0] tx;
wire txv, start, done, cs, cd, idle, cv;
wire [{payload_bytes * 8 - 1}:0] inbus;
wire [23:0] outbus;
wire [{input_bits * program.inputs - 1}:0] ci;
wire [19:0] co;
integer pause_count=0, sent=0, fd, n, k;
cnn_uart_transport #(.PAYLOAD_BYTES({payload_bytes}),.RESPONSE_BYTES(3),.INPUT_BITS({payload_bytes * 8}),.OUTPUT_BITS(24)) transport(
 .clk(clk),.rst_n(rst_n),.uart_rx_data(rx),.uart_rx_valid(valid),.uart_tx_data(tx),
 .uart_tx_valid(txv),.uart_tx_ready(ready),.input_words(inbus),.output_words(outbus),.start(start),.done(done));
host_avld_adapter #(.INPUT_WORDS_BITS({payload_bytes * 8}),.CORE_INPUT_BITS({input_bits * program.inputs}),.OUTPUT_WORDS_BITS(24),
 .CORE_OUTPUT_BITS(20),.STABLE_TRANSPORT_INPUT({stable_input})) adapter(
 .clk(clk),.rst_n(rst_n),.start(start),.done(done),.input_words(inbus),.output_words(outbus),
 .core_input(ci),.core_input_vld(cv),.ap_start(cs),.ap_done(cd),.ap_idle(idle),.core_output(co));
inference core(.ap_clk(clk),.ap_rst(!rst_n),.ap_start(cs),.ap_done(cd),.ap_idle(idle),
 .sample(ci),.sample_vld(cv),.result_0(co[9:0]),.result_1(co[19:10]));
always @(posedge clk) begin
 if(ready && txv) begin
   $fdisplay(fd,"%02x",tx); sent<=sent+1; ready<=0; pause_count<=7;
 end else if(pause_count!=0) pause_count<=pause_count-1;
 else ready<=1;
end
initial begin
 $readmemh("requests.mem",request); fd=$fopen("responses.txt","w");
 repeat(3) @(negedge clk); rst_n=1;
 for(n=0;n<2;n=n+1) begin
   for(k=0;k<{request_bytes};k=k+1) begin valid=1; rx=request[n*{request_bytes}+k]; @(negedge clk); end
   valid=0; wait(sent==(n+1)*15); repeat(12) @(negedge clk);
 end
 $fclose(fd); $finish;
end
initial begin repeat(2000) @(posedge clk); $fatal(1,"UART frame timeout"); end
endmodule
"""
    (tmp_path / "frames.sv").write_text(bench, encoding="ascii")
    assets = SKILLS / "board-host-io/assets"
    invoke(
        [
            runtime["xvlog"],
            "--sv",
            "inference.sv",
            assets / "transport.v",
            assets / "host_avld_adapter.v",
            "frames.sv",
        ],
        tmp_path,
        tmp_path / "compile.log",
    )
    invoke(
        [runtime["xelab"], "frames", "-s", "frames_sim"],
        tmp_path,
        tmp_path / "elab.log",
    )
    invoke(
        [runtime["simulator"], "frames_sim", "-runall"], tmp_path, tmp_path / "run.log"
    )
    observed = bytes.fromhex((tmp_path / "responses.txt").read_text())
    assert len(observed) == 30
    for seq, row in enumerate(evaluate(ir, rows, grid)):
        response = observed[seq * 15 : (seq + 1) * 15]
        assert response[:6] == bytes([0x5A, 0xA5, seq, 0, 7, 0])
        assert int.from_bytes(response[6:10], "little") > 0
        packed = (int(row[0]) & 1023) | ((int(row[1]) & 1023) << 10)
        assert int.from_bytes(response[10:13], "little") == packed
        assert int.from_bytes(response[13:], "little") == binascii.crc_hqx(
            response[:-2], 65535
        )


@pytest.mark.parametrize("activation,alpha", [("elu", 1.75), ("softsign", 1.0)])
def test_wide_activation(activation, alpha):
    grid = Grid(28, 11, 4096)
    raw = np.linspace(-1024, 1023, 5001)
    x = grid.quant(raw)
    expected = (
        np.where(raw >= 0, raw, alpha * np.expm1(np.minimum(0, raw)))
        if activation == "elu"
        else raw / (1 + np.abs(raw))
    )
    assert len(grid.wide_table(activation, alpha)) <= grid.entries
    np.testing.assert_allclose(
        grid.wide_lookup(x, activation, alpha) / grid.unit,
        expected,
        atol=2e-5,
        rtol=1e-6,
    )


@pytest.mark.parametrize(
    "padding,expected", [("same", [37, 47, 21, 23, 26, 9]), ("valid", [37, 47])]
)
def test_conv2d_stride_boundaries(padding, expected):
    grid = Grid(16, 8, 128)
    # Odd bottom/right padding and a non-square stride exercise row boundaries.
    row = dict(
        op="Conv2D",
        input_shape=[3, 3, 1],
        output_shape=[2, 3, 1] if padding == "same" else [1, 2, 1],
        stride=[2, 1],
        padding=padding,
        kernel=np.arange(1, 5).reshape(2, 2, 1, 1),
        bias=[0],
        activation="linear",
    )
    values = np.arange(1, 10).reshape(1, 3, 3, 1)
    actual = evaluate(dict(layers=[row]), values, grid)
    np.testing.assert_array_equal(actual, np.array([expected]) * grid.unit)


def test_wide_padded_dot_preserves_python_integer_reduction():
    grid = Grid(31, 11, 4096)
    row = dict(
        op="Conv1D",
        input_shape=[2, 1],
        output_shape=[2, 1],
        stride=1,
        padding="same",
        kernel=[[[1]], [[1]], [[1]]],
        bias=[0],
    )
    actual = evaluate(dict(layers=[row]), [[[100], [2]]], grid)
    np.testing.assert_array_equal(actual, [[102 * grid.unit, 102 * grid.unit]])


def test_conv2d_wide_pipeline(tmp_path):
    runtime_path = SKILLS.parents[1] / "runtime-gowin.json"
    if not runtime_path.is_file():
        pytest.skip("XSim runtime not configured")
    runtime = json.loads(runtime_path.read_text())
    if not Path(runtime["simulator"]).is_file():
        pytest.skip("XSim unavailable")
    grid = Grid(25, 11, 8192)
    conv = dict(
        op="Conv2D",
        input_shape=[3, 4, 2],
        output_shape=[2, 4, 2],
        kernel=np.arange(-12, 12).reshape(2, 3, 2, 2) / 12,
        stride=[2, 1],
        padding="same",
        bias=[0.125, -0.25],
        activation="elu",
        alpha=1.5,
    )
    soft = dict(
        op="Activation",
        input_shape=[2, 4, 2],
        output_shape=[2, 4, 2],
        activation="softsign",
    )
    ir = dict(
        layers=[conv, soft],
        input_shape=conv["input_shape"],
        output_shape=soft["output_shape"],
    )
    x = np.arange(-36, 36).reshape(3, 3, 4, 2) * 3.25
    expected = evaluate(ir, x, grid)
    p = Program(ir, grid, 3, stable_input=True)
    rtl = tmp_path / "rtl"
    rtl.mkdir()
    render(p, ir, rtl)
    actual, stats = simulate(p, grid.quant(x, inputs=True), tmp_path, runtime)
    np.testing.assert_array_equal(actual, expected)
    assert stats["backpressure_ok"] and stats["reset_reuse_ok"]


def test_partial_lane_in_folded_windows(tmp_path):
    from program import write_roms

    grid = Grid(20, 8, 4096)
    row = dict(
        op="Conv1D",
        input_shape=[260, 3],
        output_shape=[260, 4],
        stride=1,
        kernel=np.ones((5, 3, 4)),
        bias=[0] * 4,
        padding="same",
    )
    program = Program(
        dict(
            input_shape=row["input_shape"],
            output_shape=row["output_shape"],
            layers=[row],
        ),
        grid,
        2,
    )
    assert program.loops
    address_bits = write_roms(program, tmp_path)
    lane = [int(word, 16) for word in (tmp_path / "lane1.mem").read_text().splitlines()]
    partials = [
        (pc, ins[-1][0][0])
        for pc, ins in enumerate(program.code)
        if ins and len(ins[-1]) == 1
    ]
    assert partials
    for pc, address in partials:
        assert lane[pc] >> address_bits == 0
        assert lane[pc] & ((1 << address_bits) - 1) == address


def test_folded_barriers_preserve_issue_cycles():
    row = dict(
        op="Conv1D",
        input_shape=[600, 4],
        output_shape=[600, 6],
        kernel=np.ones((7, 4, 6)),
        bias=[0] * 6,
        padding="same",
        stride=1,
    )
    dense = dict(
        op="Dense",
        input_shape=[3600],
        output_shape=[3],
        kernel=np.ones((3600, 3)),
        bias=[0] * 3,
    )
    ir = dict(input_shape=row["input_shape"], output_shape=[3], layers=[row, dense])

    def issued(program):
        loops = {end: (start, repeat) for start, end, repeat, _, _ in program.loops}
        pc = iteration = 0
        while pc < len(program.code):
            yield program.code[pc]
            if pc in loops:
                start, repeat = loops[pc]
                iteration += 1
                if iteration < repeat:
                    pc = start
                    continue
                iteration = 0
            pc += 1

    grid = Grid(28, 11, 1024)
    plain = Program(ir, grid, 2)
    packed = Program(ir, grid, 2, stable_input=True)
    assert len(packed.code) < len(plain.code)
    assert list(issued(plain)) == list(issued(packed))


@pytest.mark.parametrize(("name", "samples"), [("qkeras", 256), ("qcnn", 100)])
def test_native_quantized_graph_against_archive(tmp_path, name, samples):
    import subprocess

    from records import model_runtime, read_inputs

    root = SKILLS.parents[1]
    home = next((root / "models").glob(f"*/models/{name}"))
    model = next((home / "original").glob("*.json"))
    weights = next((home / "original").glob("*.h5"))
    inputs = home / "inputs.json"
    runtime = json.loads((root / "runtime-gowin.json").read_text(encoding="utf-8-sig"))
    assert model_runtime(model) == "python_qkeras"
    subprocess.run([runtime["python_qkeras"], str(SKILLS / "gowin-convert/scripts/native_model.py"),
                    json.dumps(list(map(str, (model, weights, inputs, tmp_path)))), "24", "8"],
                   check=True)
    ref = np.load(tmp_path / "g1/reference.npy")
    assert ref.shape == (samples, 10)
    np.testing.assert_array_equal(ref, json.loads((home / "evidence/python-output.json").read_bytes()))
    ir = json.loads((tmp_path / "model_ir.json").read_bytes())
    layers = ir["layers"]
    assert any(layer.get("transitions") for layer in layers)
    if name == "qkeras":
        po2 = next(layer for layer in layers if layer.get("kernel_quantizer", {}).get("class_name") == "quantized_po2")
        mantissa, _ = np.frexp(np.abs(po2["kernel"]))
        assert np.all(mantissa == 0.5)
    grid = Grid(24, 8, 4096)
    fixed = evaluate(ir, read_inputs(inputs), grid)
    assert comparison(fixed / grid.unit, ref, 0.001, 0.001)["violations"] == 0


def test_input_count_from_file(tmp_path):
    from records import read_inputs

    inputs = tmp_path / "inputs.json"
    inputs.write_text('{"samples": [[[1, 2]], [[3, 4]], [[5, 6]]]}')
    assert read_inputs(inputs).shape == (3, 1, 2)
    inputs.write_text("[]")
    with pytest.raises(ValueError, match="nonempty"):
        read_inputs(inputs)


def test_folded_power_of_two_shift_products(tmp_path):
    runtime = json.loads((SKILLS.parents[1] / "runtime-gowin.json").read_bytes())
    grid = Grid(18, 6, 512)
    rng = np.random.default_rng(53)
    kernel = rng.choice([-1, -0.5, -1/256, 1/256, 0.25, 1], size=(65, 33))
    layer = dict(op="Dense", input_shape=[65], output_shape=[33], kernel=kernel,
                 kernel_quantizer={"class_name": "quantized_po2"}, bias=np.zeros(33))
    ir = dict(input_shape=[65], output_shape=[33], layers=[layer])
    rows = rng.uniform(-1, 1, size=(3, 65))
    program = Program(ir, grid, 2, stable_input=True)
    assert program.dense_po2
    assert program.dense_weight_bits < grid.w
    rtl = tmp_path / "rtl"
    rtl.mkdir()
    render(program, ir, rtl)
    raw, _ = simulate(program, grid.quant(rows, inputs=True), tmp_path, runtime)
    np.testing.assert_array_equal(raw, evaluate(ir, rows, grid))


@pytest.mark.parametrize("count", [321, 633])
def test_uart_byte_ram_wrap_and_packed_signed_words(tmp_path, count):
    runtime = json.loads((SKILLS.parents[1] / "runtime-gowin.json").read_bytes())
    grid = Grid(18, 7, 128)
    rng = np.random.default_rng(100)
    layer = dict(op="Dense", input_shape=[count], output_shape=[3],
                 kernel=rng.choice([-0.25, 0.25], (count, 3)), bias=[0, 0, 0])
    ir = dict(input_shape=[count], output_shape=[3], layers=[layer])
    p = Program(ir, grid, 2, stable_input=True, input_bits=13)
    assert p.frame_ram
    rows = rng.uniform(-1, 1, (4, count))
    rtl = tmp_path / "rtl"
    rtl.mkdir()
    render(p, ir, rtl)
    raw, stats = simulate(p, grid.quant(rows, inputs=True), tmp_path, runtime)
    np.testing.assert_array_equal(raw, evaluate(ir, rows, grid))
    assert stats["reset_reuse_ok"]


def test_dag_shared_source_leaky_concat_and_add():
    shape = [2]
    layers = [
        dict(op="Activation", name="a", sources=["x"], input_shape=shape, output_shape=shape,
             activation="leaky_relu", alpha=.25),
        dict(op="Add", name="b", sources=["a", "x"], input_shape=shape, output_shape=shape),
        dict(op="Concat", name="y", sources=["a", "b"], input_shape=shape, output_shape=[4], axis=0),
    ]
    ir = dict(layers=layers, input_shape=shape, output_shape=[4], input_tensor="x", output_tensor="y")
    grid = Grid(16, 5, 512)
    np.testing.assert_array_equal(evaluate(ir, [[-2, 1]], grid), grid.quant([[-.5, 1, -2.5, 2]]))
    p = Program(ir, grid, 1)
    assert p.tensors["x"][0] != p.tensors["a"][0]
    assert p.result == p.tensors["y"][0]


def test_nearest_upsampling_after_pool_and_transposed_conv():
    grid = Grid(16, 8, 256)
    pool = dict(op="MaxPooling2D", input_shape=[2, 4, 1], output_shape=[1, 2, 1],
                pool=[2, 2], stride=[2, 2])
    up = dict(op="UpSampling2D", input_shape=pool["output_shape"], output_shape=[2, 4, 1], size=[2, 2])
    rows = [[1, 3, -1, -5, 2, 0, -3, -4]]
    expected = [[3, 3, -1, -1]*2]
    np.testing.assert_array_equal(evaluate(dict(layers=[pool, up]), rows, grid), grid.quant(expected))
    conv = dict(op="Conv2DTranspose", input_shape=[1, 2, 1], output_shape=[2, 4, 1],
                kernel=np.ones((2, 2, 1, 1)), bias=[0], stride=[2, 2], padding="valid")
    np.testing.assert_array_equal(evaluate(dict(layers=[conv]), [[3, -1]], grid), grid.quant(expected))


def test_wide_response_ram_byte_order_and_crc(tmp_path):
    # Odd word width exercises cross-word reads and final byte padding.
    runtime = json.loads((SKILLS.parents[1] / "runtime-gowin.json").read_bytes())
    module = SKILLS / "gowin-manager/assets/gowin_result_stream.v"
    count, width = 513, 19
    rng = np.random.default_rng(8)
    words = rng.integers(0, 1 << width, count).tolist()
    data = sum(word << (i*width) for i, word in enumerate(words))
    header = bytes.fromhex("5aa50900") + ((count*width+7)//8+4).to_bytes(2, "little") + bytes(range(4))
    frame = header + data.to_bytes((count*width+7)//8, "little")
    frame += binascii.crc_hqx(frame, 65535).to_bytes(2, "little")
    (tmp_path/"expected.mem").write_text("".join(f"{b:02x}\n" for b in frame))
    (tmp_path/"words.mem").write_text("".join(f"{v:05x}\n" for v in words))
    tb = tmp_path/"tb.sv"
    tb.write_text(f"""module tb;
reg clk=0, rst=0, start=0, valid=0, ready=0, we=0; always #5 clk=~clk;
reg [9:0] addr; reg [18:0] word_data, words[0:{count-1}];
reg [7:0] header, expected[0:{len(frame)-1}]; wire [7:0] tx;
gowin_result_stream #(.N({count}),.W({width})) dut(clk,rst,start,word_data,addr,we,header,valid,ready,tx);
integer i;
initial begin
  $readmemh("expected.mem",expected); $readmemh("words.mem",words);
  repeat(2) @(negedge clk); rst=1; start=1; @(negedge clk); start=0;
  for(i=0;i<{count};i=i+1) begin we=1; addr=i; word_data=words[i]; @(negedge clk); end
  we=0;
  for(i=0;i<{len(frame)};i=i+1) begin
    valid=0; ready=0; header=i<10 ? expected[i] : 8'h00;
    repeat(5) @(negedge clk); valid=1; repeat(2) @(negedge clk);
    if(tx !== expected[i]) $fatal(1,"byte %d got %h expected %h",i,tx,expected[i]);
    ready=1; @(negedge clk);
  end
  $display("PASS_RESULT_STREAM"); $finish;
end endmodule""")
    for key, args in (("xvlog", ["--sv", module, tb]), ("xelab", ["tb", "-s", "response"]),
                      ("simulator", ["response", "-runall"])):
        invoke([runtime[key], *args], tmp_path, tmp_path/f"{key}.log")
    assert "PASS_RESULT_STREAM" in (tmp_path/"simulator.log").read_text()


def test_native_onnx_weight_folding_and_dag(tmp_path):
    import subprocess

    root = SKILLS.parents[1]
    runtime = json.loads((root/"runtime-gowin.json").read_bytes())
    model = tmp_path/"test.onnx"
    inputs = tmp_path/"inputs.json"
    inputs.write_text("[[[-1]], [[2]]]")
    # A standard NCHW Conv consumes a QONNX unsigned narrow weight (max 2).
    script = """
import sys
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
v=lambda name,shape: h.make_tensor_value_info(name,T.FLOAT,shape)
constants=[nh.from_array(np.asarray(a,np.float32),n) for n,a in [
    ('w',[[[[3.0]]]]),('s',1.0),('z',0.0),('bits',2.0)]]
nodes=[h.make_node('Quant',['w','s','z','bits'],['k'],domain='qonnx.custom_op.general',signed=0,narrow=1),
       h.make_node('Conv',['x','k'],['a']),h.make_node('LeakyRelu',['a'],['b'],alpha=.5),
       h.make_node('Add',['x','b'],['c']),h.make_node('Concat',['b','c'],['y'],axis=1)]
g=h.make_graph(nodes,'weighted_branch',[v('x',[1,1,1,1])],[v('y',[1,2,1,1])],constants)
onnx.save(h.make_model(g,opset_imports=[h.make_opsetid('',17),h.make_opsetid('qonnx.custom_op.general',1)],ir_version=9),sys.argv[1])
"""
    subprocess.run([runtime["python_onnx"], "-c", script, model], check=True)
    subprocess.run([runtime["python_onnx"], SKILLS/"gowin-convert/scripts/native_model.py",
                    json.dumps([str(model), None, str(inputs), str(tmp_path)]),
                    "--profile"], check=True)
    expected = [[-1., -2.], [4., 6.]]
    np.testing.assert_array_equal(np.load(tmp_path/"g1/reference.npy"), expected)
    profile = json.loads((tmp_path/"profile.json").read_bytes())
    assert profile["input_peak"] == 2
    assert profile["layer_peaks"]["a"] == 4
    assert profile["layer_peaks"]["y"] == 6
    grid = Grid(20, 5, 4096)
    ir = json.loads((tmp_path/"model_ir.json").read_bytes())
    np.testing.assert_array_equal(evaluate(ir, [[-1], [2]], grid), grid.quant(expected))


def test_transposed_convolution_rtl_with_overlap_and_crop(tmp_path):
    grid = Grid(18, 8, 256)
    # Two overlapping 3x3 kernels, SAME stride two crops the last row and column.
    row = dict(op="Conv2DTranspose", input_shape=[1, 2, 1], output_shape=[2, 4, 1],
               kernel=np.arange(1, 10).reshape(3, 3, 1, 1), bias=[1],
               stride=[2, 2], padding="same", activation="linear")
    ir = dict(input_shape=row["input_shape"], output_shape=row["output_shape"], layers=[row])
    data = np.array([[1., 2.], [-1., 1.]])
    expected = grid.quant([[2, 3, 6, 5, 5, 6, 15, 11], [0, -1, -1, 3, -3, -4, -1, 6]])
    np.testing.assert_array_equal(evaluate(ir, data, grid), expected)
    p = Program(ir, grid, 2)
    (tmp_path/"rtl").mkdir()
    render(p, ir, tmp_path/"rtl")
    runtime = json.loads((SKILLS.parents[1]/"runtime-gowin.json").read_bytes())
    actual, _ = simulate(p, grid.quant(data, inputs=True), tmp_path, runtime)
    np.testing.assert_array_equal(actual, expected)
