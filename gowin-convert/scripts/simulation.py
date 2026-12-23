"""Run the HDL simulator and decode only its recorded observations."""

import subprocess

import numpy as np

from program import mem


def tb_source(p, samples, timeout):
    w = p.grid.w
    input_bus_bits = p.inputs * p.input_bits
    wires = ", ".join(f".result_{j}(result[{j * w} +: {w}])" for j in range(p.outputs))
    frame_ports = ""
    prepare_frame = ""
    if p.frame_ram:
        frame_ports = ".frame_byte(frame_byte),.frame_valid(frame_valid),.frame_commit(frame_commit),"
        payload = (input_bus_bits + 7) // 8
        prepare_frame = f"""
    for (j=0;j<{payload+2};j=j+1) begin
      frame_valid=1; frame_byte = (j < {payload}) ? (sample >> (8*j)) : 0; @(negedge clk);
    end
    sample=0; frame_valid=0; frame_commit=1; @(negedge clk); frame_commit=0;"""
    parameters = [".FRAME_INPUT(1)"] if p.frame_ram else []
    result_decl = f"wire [{p.outputs*w-1}:0] result;"
    if p.stream_output:
        parameters.append(".STREAM_OUTPUT(1)")
        wires = ".result_data(word_data), .result_valid(word_valid), .result_index(word_index)"
        result_decl = f"""reg [{p.outputs*w-1}:0] result;
wire [{w-1}:0] word_data; wire word_valid; wire [{(p.outputs-1).bit_length()-1}:0] word_index;
always @(posedge clk) if (word_valid) result[word_index*{w} +: {w}] <= word_data;"""
    instance_params = "#(" + ",".join(parameters) + ")" if parameters else ""
    return f"""`timescale 1ns/1ps
module tb;
reg clk=0, rst=1, start=0, vld=0;
always #5 clk=~clk;
reg [{input_bus_bits - 1}:0] sample;
reg [{input_bus_bits - 1}:0] stimulus [0:{samples - 1}];
wire done, idle;
{result_decl}
reg [{p.outputs * w - 1}:0] held, first;
integer fd, n, cycles, stall_ok=1, reset_ok=1;
reg [7:0] frame_byte=0; reg frame_valid=0, frame_commit=0; integer j;
inference {instance_params} dut({frame_ports}.ap_clk(clk), .ap_rst(rst), .ap_start(start), .ap_done(done), .ap_idle(idle),
              .sample(sample), .sample_vld(vld), {wires});
initial begin
  $readmemh("stimulus.mem",stimulus);
  fd=$fopen("observed.txt","w");
  repeat(3) @(negedge clk);
  rst=0;
  for(n=0;n<={samples};n=n+1) begin
    if(n=={samples}) begin
      rst=1; repeat(3) @(negedge clk); rst=0;
    end
    if(idle !== 1 || done !== 0) $fatal(1,"idle protocol");
    sample=stimulus[n % {samples}];{prepare_frame}
    start=1; vld=1;
    @(negedge clk); cycles=0;
    while(done !== 1 && cycles<{timeout}) begin @(negedge clk); cycles=cycles+1; end
    if(done !== 1 || (^result === 1'bx)) $fatal(1,"timeout or unknown result");
    held=result;
    if(n==0) first=result;
    start=0; vld=0; sample=~sample;
    repeat(7) begin @(negedge clk); if(result !== held || done !== 0) stall_ok=0; end
    if(n<{samples}) $fdisplay(fd,"%0d %0d %h",n,cycles,result);
    else if(result !== first) reset_ok=0;
  end
  $fdisplay(fd,"END %0d %0d",stall_ok,reset_ok);
  $fclose(fd); $finish;
end
endmodule
"""


def invoke(cmd, cwd, log):
    with log.open("w", encoding="utf-8") as stream:
        subprocess.run(
            list(map(str, cmd)),
            cwd=cwd,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )


def simulate(p, rows, run, runtime):
    work = run / "g3"
    work.mkdir()
    rtl = run / "rtl"
    # The same relative ROM names are used by both vendor tools.
    for path in rtl.glob("*.mem"):
        (work / path.name).write_bytes(path.read_bytes())
    w = p.grid.w
    iw = p.input_bits
    mask = (1 << w) - 1
    input_mask = (1 << iw) - 1
    packed = (
        sum((int(v) & input_mask) << (i * iw) for i, v in enumerate(row))
        for row in rows.reshape(len(rows), -1)
    )
    mem(work / "stimulus.mem", packed, iw * p.inputs)
    tb = work / "tb.sv"
    tb.write_text(
        tb_source(p, len(rows), max(p.cycles, len(p.code)) + p.inputs + 2 * p.outputs + 32),
        encoding="ascii",
    )
    for key, args in (
        ("xvlog", ["--sv", rtl / "inference.sv", tb]),
        ("xelab", ["tb", "-s", "candidate"]),
        ("simulator", ["candidate", "-runall"]),
    ):
        invoke([runtime[key], *args], work, work / (key + "-console.log"))
    records = (work / "observed.txt").read_text().splitlines()
    if len(records) != len(rows) + 1 or not records[-1].startswith("END "):
        raise ValueError("incomplete XSim observations")
    cycles, outputs = [], []
    for index, record in enumerate(records[:-1]):
        seq, ticks, raw = record.split()
        if int(seq) != index or int(ticks) <= 0:
            raise ValueError("unexpected sample or latency")
        cycles.append(int(ticks))
        fields = [(int(raw, 16) >> (j * w)) & mask for j in range(p.outputs)]
        outputs.append([v - (1 << w) if v >> (w - 1) else v for v in fields])
    _, held, reset = records[-1].split()
    return np.asarray(outputs, dtype=np.int64), dict(
        simulator_type="rtl_xsim",
        sim_cycles=cycles,
        sim_cycles_min=min(cycles),
        sim_cycles_median=float(np.median(cycles)),
        sim_cycles_max=max(cycles),
        backpressure_ok=held == "1",
        reset_reuse_ok=reset == "1",
    )
