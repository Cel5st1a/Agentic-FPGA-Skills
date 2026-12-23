#!/usr/bin/env python
"""Generate DE25-Nano (Agilex 5) 100 MHz UART board top, QSF/SDC, and smoke TB.

Reuses the frozen board-host-io UART PHY and uses either the frozen parallel
transport or an M20K-backed scalar transport. Validates geometry through the
shared `host_geometry.geometry_for_wrapper()`, and reads all physical pins from
`board_facts.load_facts()` (fail-closed if any TBD or missing provenance exists).

Use `--sim-only` to generate the UART-wrapped top and 2-frame Questa smoke
testbench without physical pin constraints (never produces a board build QSF).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

SKILL_DIR = Path(__file__).resolve().parents[1]
SKILLS_ROOT = SKILL_DIR.parent
BOARD_HOST_IO = SKILLS_ROOT / "board-host-io"
BOARD_HOST_SCRIPTS = BOARD_HOST_IO / "scripts"
BOARD_HOST_ASSETS = BOARD_HOST_IO / "assets"

if str(BOARD_HOST_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(BOARD_HOST_SCRIPTS))

import board_facts  # noqa: E402
import host_geometry  # noqa: E402

SCHEMA_VERSION = 1
FROZEN_ASSETS = (
    "transport.v",
    "uart_rx.v",
    "uart_tx.v",
    "host_avld_adapter.v",
)
DEFAULT_IN_PIPE = "avm_channel_id_acl_c_Input1PipeID_pipe_channel_read"
DEFAULT_OUT_PIPE = "avm_channel_id_acl_c_Layer5OutPipeID_pipe_channel_write"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def render_core_adapter_sv(
    *,
    module_name: str,
    ip_top: str,
    input_elements: int,
    element_bits: int,
    output_bits: int,
    slot_bits: int = 32,
    output_elements: int = 1,
    in_element_bits: int | None = None,
    out_element_bits: int | None = None,
    in_slot_bits: int | None = None,
    out_slot_bits: int = 32,
    in_pipe_port: str = DEFAULT_IN_PIPE,
    out_pipe_port: str = DEFAULT_OUT_PIPE,
    serial_pipes: bool = False,
) -> str:
    """Render a zero-arithmetic packing/handshake adapter around HLS IP Gen `myproject_ip_di`."""
    element_bits = in_element_bits or element_bits
    slot_bits = in_slot_bits or slot_bits
    out_element_bits = out_element_bits or output_bits // output_elements
    if (min(input_elements, output_elements, element_bits, out_element_bits) < 1
            or slot_bits < element_bits or out_slot_bits < out_element_bits
            or output_bits != output_elements * out_element_bits):
        raise ValueError("invalid pipe geometry")
    in_total_bits = input_elements * element_bits
    pipe_in_elements = 1 if serial_pipes else input_elements
    pipe_out_elements = 1 if serial_pipes else output_elements
    pipe_in_bits = pipe_in_elements * slot_bits
    pad_bits = slot_bits - element_bits
    input_lane = "in_index" if serial_pipes else "gi"
    packed_input = f"latched_in[{input_lane}*{element_bits} +: {element_bits}]"
    if pad_bits:
        packed_input = "{{" + str(pad_bits) + "{1'b0}}, " + packed_input + "}"
    unpacked_output = "{" + ", ".join(
        f"pipe_out_data[{lane*out_slot_bits} +: {out_element_bits}]"
        for lane in reversed(range(output_elements))
    ) + "}"
    if output_elements == 1:
        unpacked_output = f"pipe_out_data[{output_bits - 1}:0]"
    pipe_counters = ""
    reset_counters = ""
    idle_counters = ""
    input_accepted = "if (pipe_in_valid && pipe_in_ready)       data_sent  <= 1'b1;"
    output_accepted = f"layer5_out <= {unpacked_output};\n                        out_seen   <= 1'b1;"
    input_complete = "(pipe_in_valid && pipe_in_ready)"
    output_complete = "(pipe_out_valid && pipe_out_ready)"
    if serial_pipes:
        in_index_bits = max(1, (input_elements - 1).bit_length())
        out_index_bits = max(1, (output_elements - 1).bit_length())
        pipe_counters = (f"\n    reg [{in_index_bits - 1}:0] in_index;"
                         f"\n    reg [{out_index_bits - 1}:0] out_index;")
        reset_counters = "\n            in_index <= 0;\n            out_index <= 0;"
        idle_counters = "\n                    in_index <= 0;\n                    out_index <= 0;"
        input_complete = f"(pipe_in_valid && pipe_in_ready && in_index == {in_index_bits}'d{input_elements - 1})"
        output_complete = f"(pipe_out_valid && pipe_out_ready && out_index == {out_index_bits}'d{output_elements - 1})"
        input_accepted = (
            "if (pipe_in_valid && pipe_in_ready) begin\n"
            f"                        if ({input_complete}) data_sent <= 1'b1;\n"
            "                        else in_index <= in_index + 1'b1;\n"
            "                    end"
        )
        output_accepted = (
            f"layer5_out[out_index*{out_element_bits} +: {out_element_bits}] <= pipe_out_data[{out_element_bits-1}:0];\n"
            f"                        if ({output_complete}) out_seen <= 1'b1;\n"
            "                        else out_index <= out_index + 1'b1;"
        )
    text = f"""`timescale 1ns/1ps
// Auto-generated pure wiring/packing adapter around HLS IP Gen exported `{ip_top}`.
// Zero arithmetic changes: unpacks {input_elements} x {element_bits}-bit signed inputs into
// {pipe_in_elements} x {slot_bits}-bit Avalon-ST slots and exposes low {output_bits}-bit output.
module {module_name} (
    input  wire                   ap_clk,
    input  wire                   ap_rst,
    input  wire                   ap_start,
    output wire                   ap_done,
    output wire                   ap_idle,
    output wire                   ap_ready,
    input  wire [{in_total_bits - 1}:0]         input_1,
    input  wire                   input_1_ap_vld,
    output reg  [{output_bits - 1}:0]          layer5_out,
    output reg                    layer5_out_ap_vld
);
    localparam [1:0] ST_IDLE = 2'd0;
    localparam [1:0] ST_SEND = 2'd1;
    localparam [1:0] ST_WAIT = 2'd2;
    localparam [1:0] ST_DONE = 2'd3;

    reg [1:0]                 state;
    reg [{in_total_bits - 1}:0] latched_in;
    reg                       start_sent;
    reg                       data_sent;
    reg                       out_seen;
    reg                       done_seen;{pipe_counters}

    wire [{pipe_in_bits - 1}:0] pipe_in_data;
    genvar gi;
    generate
        for (gi = 0; gi < {pipe_in_elements}; gi = gi + 1) begin : gen_pack
            assign pipe_in_data[gi*{slot_bits} +: {slot_bits}] = {packed_input};
        end
    endgenerate

    wire        core_start_ready;
    wire        core_done_valid;
    wire        pipe_in_ready;
    wire [{pipe_out_elements*out_slot_bits-1}:0] pipe_out_data;
    wire        pipe_out_valid;
    wire [63:0] device_exception_bus;

    wire core_start_valid = (state == ST_SEND) && !start_sent;
    wire pipe_in_valid    = (state == ST_SEND) && !data_sent;
    wire pipe_out_ready   = (state == ST_SEND || state == ST_WAIT) && !out_seen;
    wire core_done_ready  = (state == ST_SEND || state == ST_WAIT) && !done_seen;

    {ip_top} u_dut (
        .MyprojectID_streaming_start                                  (core_start_valid),
        .MyprojectID_streaming_ready_out                              (core_start_ready),
        .MyprojectID_streaming_done                                   (core_done_valid),
        .MyprojectID_streaming_ready_in                               (core_done_ready),
        .clock                                                        (ap_clk),
        .resetn                                                       (~ap_rst),
        .freeze                                                       (1'b0),
        .device_exception_bus                                         (device_exception_bus),
        .avm_channel_id_acl_c_Input1PipeID_pipe_channel_read_data     (pipe_in_data),
        .avm_channel_id_acl_c_Input1PipeID_pipe_channel_read_valid    (pipe_in_valid),
        .avm_channel_id_acl_c_Input1PipeID_pipe_channel_read_ready    (pipe_in_ready),
        .avm_channel_id_acl_c_Layer5OutPipeID_pipe_channel_write_data (pipe_out_data),
        .avm_channel_id_acl_c_Layer5OutPipeID_pipe_channel_write_valid(pipe_out_valid),
        .avm_channel_id_acl_c_Layer5OutPipeID_pipe_channel_write_ready(pipe_out_ready)
    );

    assign ap_idle  = (state == ST_IDLE);
    assign ap_done  = (state == ST_DONE);
    assign ap_ready = (state == ST_DONE);

    always @(posedge ap_clk) begin
        if (ap_rst) begin
            state             <= ST_IDLE;
            latched_in        <= {in_total_bits}'d0;
            start_sent        <= 1'b0;
            data_sent         <= 1'b0;
            out_seen          <= 1'b0;
            done_seen         <= 1'b0;
            layer5_out        <= {output_bits}'d0;
            layer5_out_ap_vld <= 1'b0;{reset_counters}
        end else begin
            layer5_out_ap_vld <= 1'b0;
            case (state)
                ST_IDLE: begin
                    start_sent <= 1'b0;
                    data_sent  <= 1'b0;
                    out_seen   <= 1'b0;
                    done_seen  <= 1'b0;{idle_counters}
                    if (ap_start && input_1_ap_vld) begin
                        latched_in <= input_1;
                        state      <= ST_SEND;
                    end
                end
                ST_SEND: begin
                    if (core_start_valid && core_start_ready) start_sent <= 1'b1;
                    {input_accepted}
                    if (pipe_out_valid && pipe_out_ready) begin
                        {output_accepted}
                    end
                    if (core_done_valid && core_done_ready) done_seen <= 1'b1;
                    if ((start_sent || (core_start_valid && core_start_ready)) &&
                        (data_sent  || {input_complete})) begin
                        state <= ST_WAIT;
                    end
                end
                ST_WAIT: begin
                    if (pipe_out_valid && pipe_out_ready) begin
                        {output_accepted}
                    end
                    if (core_done_valid && core_done_ready) done_seen <= 1'b1;
                    if ((out_seen || {output_complete}) &&
                        (done_seen || (core_done_valid && core_done_ready))) begin
                        layer5_out_ap_vld <= 1'b1;
                        state             <= ST_DONE;
                    end
                end
                ST_DONE: begin
                    state <= ST_IDLE;
                end
            endcase
        end
    end
endmodule
"""
    return text.replace(
        "avm_channel_id_acl_c_Input1PipeID_pipe_channel_read", in_pipe_port
    ).replace("avm_channel_id_acl_c_Layer5OutPipeID_pipe_channel_write", out_pipe_port)


def render_board_top_sv(
    *,
    top_name: str,
    core_adapter_name: str,
    clk_mhz: int,
    baudrate: int,
    payload_bytes: int,
    response_bytes: int,
    input_bits: int,
    output_bits: int,
    use_iopll_50_to_100: bool = False,
    scalar_body: str | None = None,
) -> str:
    """Render the common clock, reset and UART PHY around the selected host path."""
    clk_hz = clk_mhz * 1_000_000
    if use_iopll_50_to_100:
        clk_rst_block = """    // Generate 100 MHz core clock from onboard 50 MHz CLOCK1_50 via Agilex 5 IOPLL.
    wire core_clk;
    wire pll_locked;
    iopll_50_to_100 u_iopll (
        .refclk_clk   (sys_clk),
        .rst_reset    (~rst_n),
        .outclk_0_clk (core_clk),
        .locked_export(pll_locked)
    );

    // Two-stage synchronous reset release on core_clk after board reset & PLL lock.
    wire async_rst_n = rst_n & pll_locked;
    reg [1:0] rst_sync;
    always @(posedge core_clk or negedge async_rst_n) begin
        if (!async_rst_n)
            rst_sync <= 2'b00;
        else
            rst_sync <= {rst_sync[0], 1'b1};
    end
    wire core_rst_n = rst_sync[1];
    wire core_rst   = ~core_rst_n;"""
    else:
        clk_rst_block = """    wire core_clk = sys_clk;
    // Two-stage synchronous reset release on the core clock domain.
    reg [1:0] rst_sync;
    always @(posedge core_clk or negedge rst_n) begin
        if (!rst_n)
            rst_sync <= 2'b00;
        else
            rst_sync <= {rst_sync[0], 1'b1};
    end
    wire core_rst_n = rst_sync[1];
    wire core_rst   = ~core_rst_n;"""

    transport_comment = (
        "// Buffers UART payloads in M20K and streams signed scalar elements to/from HLS."
        if scalar_body is not None else
        "// Reuses frozen transport.v, uart_rx.v, uart_tx.v, and host_avld_adapter.v unchanged."
    )
    prefix = f"""`timescale 1ns/1ps
// DE25-Nano (Agilex 5) UART host top for Altera HLS IP Gen core.
{transport_comment}
module {top_name} #(
    parameter integer CLK_FRE_MHZ = {clk_mhz},
    parameter integer CLK_HZ      = {clk_hz},
    parameter integer BAUD_RATE   = {baudrate}
)(
    input  wire sys_clk,
    input  wire rst_n,
    input  wire uart_rx,
    output wire uart_tx
);
{clk_rst_block}

    wire [7:0] rx_data;
    wire       rx_valid;
    wire [7:0] tx_data;
    wire       tx_valid;
    wire       tx_ready;

    uart_rx #(
        .CLK_FRE  (CLK_FRE_MHZ),
        .BAUD_RATE(BAUD_RATE)
    ) u_uart_rx (
        .clk          (core_clk),
        .rst_n        (core_rst_n),
        .rx_data      (rx_data),
        .rx_data_valid(rx_valid),
        .rx_data_ready(1'b1),
        .rx_pin       (uart_rx)
    );

    uart_tx #(
        .CLK_FRE  (CLK_FRE_MHZ),
        .BAUD_RATE(BAUD_RATE)
    ) u_uart_tx (
        .clk          (core_clk),
        .rst_n        (core_rst_n),
        .tx_data      (tx_data),
        .tx_data_valid(tx_valid),
        .tx_data_ready(tx_ready),
        .tx_pin       (uart_tx)
    );

"""
    if scalar_body is not None:
        return prefix + scalar_body + "endmodule\n"

    return prefix + f"""\
    wire [{input_bits - 1}:0]  transport_in_words;
    wire                       transport_start;
    wire                       transport_done;
    wire [{output_bits - 1}:0] transport_out_words;

    cnn_uart_transport #(
        .CLK_HZ                (CLK_HZ),
        .RX_TIMEOUT_CYCLES     (CLK_HZ),
        .COMPUTE_TIMEOUT_CYCLES(CLK_HZ),
        .PAYLOAD_BYTES         ({payload_bytes}),
        .RESPONSE_BYTES        ({response_bytes}),
        .INPUT_BITS            ({input_bits}),
        .OUTPUT_BITS           ({output_bits})
    ) u_transport (
        .clk          (core_clk),
        .rst_n        (core_rst_n),
        .uart_rx_data (rx_data),
        .uart_rx_valid(rx_valid),
        .uart_tx_data (tx_data),
        .uart_tx_valid(tx_valid),
        .uart_tx_ready(tx_ready),
        .input_words  (transport_in_words),
        .start        (transport_start),
        .done         (transport_done),
        .output_words (transport_out_words)
    );

    wire [{input_bits - 1}:0]  core_input;
    wire                       core_input_vld;
    wire                       core_ap_start;
    wire                       core_ap_done;
    wire                       core_ap_idle;
    wire                       core_ap_ready;
    wire [{output_bits - 1}:0] core_output;
    wire                       core_output_vld;

    host_avld_adapter #(
        .INPUT_WORDS_BITS ({input_bits}),
        .CORE_INPUT_BITS  ({input_bits}),
        .OUTPUT_WORDS_BITS({output_bits}),
        .CORE_OUTPUT_BITS ({output_bits})
    ) u_host_adapter (
        .clk           (core_clk),
        .rst_n         (core_rst_n),
        .start         (transport_start),
        .input_words   (transport_in_words),
        .done          (transport_done),
        .output_words  (transport_out_words),
        .core_input    (core_input),
        .core_input_vld(core_input_vld),
        .ap_start      (core_ap_start),
        .ap_done       (core_ap_done),
        .ap_idle       (core_ap_idle),
        .core_output   (core_output)
    );

    {core_adapter_name} u_altera_core (
        .ap_clk           (core_clk),
        .ap_rst           (core_rst),
        .ap_start         (core_ap_start),
        .ap_done          (core_ap_done),
        .ap_idle          (core_ap_idle),
        .ap_ready         (core_ap_ready),
        .input_1          (core_input),
        .input_1_ap_vld   (core_input_vld),
        .layer5_out       (core_output),
        .layer5_out_ap_vld(core_output_vld)
    );
endmodule
"""


def render_scalar_host_body_sv(
    geom: host_geometry.Geometry,
    *,
    ip_top: str,
    in_pipe_port: str = DEFAULT_IN_PIPE,
    out_pipe_port: str = DEFAULT_OUT_PIPE,
    in_slot_bits: int = 32,
    out_slot_bits: int = 32,
) -> str:
    """Render the single-frame UART transport with one scalar HLS lane per direction."""
    if geom.framing != "single":
        raise ValueError("scalar UART host requires single-frame geometry")
    return f"""\
    localparam integer IN_ELEMENTS = {geom.in_elements}, OUT_ELEMENTS = {geom.out_elements};
    localparam integer IN_BITS = {geom.in_element_bits}, OUT_BITS = {geom.out_element_bits};
    localparam integer PAYLOAD_BYTES = {geom.payload_bytes}, RESPONSE_BYTES = {geom.response_bytes};
    localparam integer RESPONSE_TOTAL = RESPONSE_BYTES + 12;
    localparam [15:0] REQUEST_LENGTH = PAYLOAD_BYTES, RESPONSE_LENGTH = RESPONSE_BYTES + 4;
    localparam integer RX_ADDR_BITS = (PAYLOAD_BYTES > 1) ? $clog2(PAYLOAD_BYTES) : 1;
    localparam integer TX_ADDR_BITS = (RESPONSE_BYTES > 1) ? $clog2(RESPONSE_BYTES) : 1;
    localparam integer RX_WAIT_BITS = (CLK_HZ > 1) ? $clog2(CLK_HZ) : 1;
    typedef enum logic [3:0] {{
        SEEK_A5, SEEK_5A, HEADER, PAYLOAD, CRC_LO, CRC_HI, DISCARD,
        LAUNCH, COMPUTE, QUARANTINE, PACK_TAIL, TX_FETCH, TX_OFFER, TX_ACCEPT, TX_IDLE
    }} state_t;
    state_t state;

    reg [15:0] sequence_id, rx_crc, tx_crc;
    reg [7:0] length_low, received_crc_low;
    reg [1:0] header_index;
    reg [RX_WAIT_BITS-1:0] rx_wait;
    reg [RX_ADDR_BITS-1:0] rx_addr;
    reg [TX_ADDR_BITS-1:0] tx_write_addr;
    reg [$clog2(RESPONSE_TOTAL)-1:0] tx_index;
    reg [31:0] compute_count, start_count, captured_cycles;
    wire receiving = (state >= SEEK_5A && state <= DISCARD);
    wire active = state == COMPUTE || state == QUARANTINE;

    // RAM contents are overwritten on each transaction. Keep reset and all
    // frame control outside the synchronous single-port RAM processes.
    (* ramstyle = "M20K" *) reg [7:0] rx_mem [0:PAYLOAD_BYTES-1];
    (* ramstyle = "M20K" *) reg [7:0] tx_mem [0:RESPONSE_BYTES-1];
    reg [7:0] rx_byte, tx_byte;
    reg rx_pending;
    reg [IN_BITS+6:0] in_residue;
    reg [OUT_BITS+7:0] out_residue;
    reg [$clog2(IN_BITS+8)-1:0] in_count;
    reg [$clog2(OUT_BITS+9)-1:0] out_count;
    reg [$clog2(IN_ELEMENTS+1)-1:0] in_index;
    reg [$clog2(OUT_ELEMENTS+1)-1:0] out_index;
    reg start_seen, done_seen, rx_exhausted;

    wire core_start_ready, core_done_valid, pipe_in_ready, pipe_out_valid;
    wire core_start_valid = active && !start_seen;
    wire core_done_ready = active && !done_seen;
    wire pipe_in_valid = active && start_seen && in_index < IN_ELEMENTS && in_count >= IN_BITS;
    wire pipe_out_ready = active && out_index < OUT_ELEMENTS && out_count < 8;
    wire [{in_slot_bits - 1}:0] pipe_in_data = $signed(in_residue[IN_BITS-1:0]);
    wire [{out_slot_bits - 1}:0] pipe_out_data;
    wire start_fire = core_start_valid && core_start_ready;
    wire done_fire = core_done_ready && core_done_valid;
    wire in_fire = pipe_in_valid && pipe_in_ready;
    wire out_fire = pipe_out_ready && pipe_out_valid;
    wire complete = (start_seen || start_fire) && (done_seen || done_fire) &&
        (in_index == IN_ELEMENTS || (in_fire && in_index == IN_ELEMENTS-1)) &&
        (out_index == OUT_ELEMENTS || (out_fire && out_index == OUT_ELEMENTS-1));

    wire rx_write = core_rst_n && state == PAYLOAD && rx_valid;
    wire rx_read = active && !rx_pending && !rx_exhausted && in_index < IN_ELEMENTS && in_count < IN_BITS;
    wire tx_write = (active && out_count >= 8) || (state == PACK_TAIL && out_count != 0);
    wire tx_read = state == TX_FETCH && tx_index >= 10 && tx_index < RESPONSE_TOTAL-2;
    wire [TX_ADDR_BITS-1:0] tx_addr = tx_write ? tx_write_addr : tx_index - 10;
    always @(posedge core_clk) begin
        if (rx_write) rx_mem[rx_addr] <= rx_data;
        else if (rx_read) rx_byte <= rx_mem[rx_addr];
    end
    always @(posedge core_clk) begin
        if (tx_write) tx_mem[tx_addr] <= out_residue[7:0];
        else if (tx_read) tx_byte <= tx_mem[tx_addr];
    end

    // Append/consume at the low end of a bounded LSB-first bit stream.
    // The output reservoir drains during inference and zero-pads its final byte.
    always @(posedge core_clk) begin
        if (core_rst || state == LAUNCH) begin
            rx_pending <= 0;
            rx_exhausted <= 0;
            in_residue <= 0;
            out_residue <= 0;
            in_count <= 0;
            out_count <= 0;
            in_index <= 0;
            out_index <= 0;
            tx_write_addr <= 0;
            start_seen <= 0;
            done_seen <= 0;
        end else begin
            rx_pending <= rx_read;
            if (rx_read && rx_addr == PAYLOAD_BYTES-1) rx_exhausted <= 1;
            if (rx_pending) begin
                in_residue <= in_residue | ({{{{(IN_BITS-1){{1'b0}}}}, rx_byte}} << in_count);
                in_count <= in_count + 8;
            end else if (in_fire) begin
                in_residue <= in_residue >> IN_BITS;
                in_count <= in_count - IN_BITS;
                in_index <= in_index + 1'b1;
            end
            if (out_fire) begin
                out_residue <= out_residue | ({{8'b0, pipe_out_data[OUT_BITS-1:0]}} << out_count);
                out_count <= out_count + OUT_BITS;
                out_index <= out_index + 1'b1;
            end else if (tx_write) begin
                out_residue <= out_residue >> 8;
                out_count <= out_count > 8 ? out_count - 8 : 0;
                tx_write_addr <= tx_write_addr + 1'b1;
            end
            if (start_fire) start_seen <= 1;
            if (done_fire) done_seen <= 1;
        end
    end

    {ip_top} u_altera_core (
        .MyprojectID_streaming_start(core_start_valid),
        .MyprojectID_streaming_ready_out(core_start_ready),
        .MyprojectID_streaming_done(core_done_valid),
        .MyprojectID_streaming_ready_in(core_done_ready),
        .clock(core_clk),
        .resetn(core_rst_n),
        .freeze(1'b0),
        .device_exception_bus(),
        .{in_pipe_port}_data(pipe_in_data),
        .{in_pipe_port}_valid(pipe_in_valid),
        .{in_pipe_port}_ready(pipe_in_ready),
        .{out_pipe_port}_data(pipe_out_data),
        .{out_pipe_port}_valid(pipe_out_valid),
        .{out_pipe_port}_ready(pipe_out_ready)
    );

    function automatic [15:0] crc16_update(input [15:0] crc, input [7:0] data);
        reg [15:0] c;
        c = crc ^ {{data, 8'h00}};
        for (int i = 0; i < 8; i = i + 1)
            c = c[15] ? (c << 1) ^ 16'h1021 : (c << 1);
        crc16_update = c;
    endfunction

    reg [7:0] tx_frame_byte;
    always @* begin
        case (tx_index)
            0: tx_frame_byte = 8'h5a;
            1: tx_frame_byte = 8'ha5;
            2: tx_frame_byte = sequence_id[7:0];
            3: tx_frame_byte = sequence_id[15:8];
            4: tx_frame_byte = RESPONSE_LENGTH[7:0];
            5: tx_frame_byte = RESPONSE_LENGTH[15:8];
            6: tx_frame_byte = captured_cycles[7:0];
            7: tx_frame_byte = captured_cycles[15:8];
            8: tx_frame_byte = captured_cycles[23:16];
            9: tx_frame_byte = captured_cycles[31:24];
            RESPONSE_TOTAL-2: tx_frame_byte = tx_crc[7:0];
            RESPONSE_TOTAL-1: tx_frame_byte = tx_crc[15:8];
            default: tx_frame_byte = tx_byte;
        endcase
    end
    assign tx_data = tx_frame_byte;
    assign tx_valid = state == TX_ACCEPT;

    always @(posedge core_clk) begin
        if (core_rst) begin
            state <= SEEK_A5;
            rx_wait <= 0;
            rx_addr <= 0;
        end else begin
            if (!receiving || rx_valid) rx_wait <= 0;
            else rx_wait <= rx_wait + 1'b1;
            if (rx_read && rx_addr != PAYLOAD_BYTES-1) rx_addr <= rx_addr + 1'b1;

            // Match the frozen transport's sync search, CRC drop and idle-gap recovery.
            if (receiving && !rx_valid && rx_wait == CLK_HZ-1) state <= SEEK_A5;
            else case (state)
                SEEK_A5: if (rx_valid && rx_data == 8'ha5) begin
                    rx_crc <= crc16_update(16'hffff, rx_data);
                    state <= SEEK_5A;
                end
                SEEK_5A: if (rx_valid) begin
                    if (rx_data == 8'h5a) begin
                        rx_crc <= crc16_update(rx_crc, rx_data);
                        header_index <= 0;
                        state <= HEADER;
                    end else if (rx_data == 8'ha5) rx_crc <= crc16_update(16'hffff, rx_data);
                    else state <= SEEK_A5;
                end
                HEADER: if (rx_valid) begin
                    rx_crc <= crc16_update(rx_crc, rx_data);
                    header_index <= header_index + 1'b1;
                    case (header_index)
                        0: sequence_id[7:0] <= rx_data;
                        1: sequence_id[15:8] <= rx_data;
                        2: length_low <= rx_data;
                        3: begin
                            rx_addr <= 0;
                            state <= ({{rx_data, length_low}} == REQUEST_LENGTH) ? PAYLOAD : DISCARD;
                        end
                    endcase
                end
                PAYLOAD: if (rx_valid) begin
                    rx_crc <= crc16_update(rx_crc, rx_data);
                    if (rx_addr == PAYLOAD_BYTES-1) state <= CRC_LO;
                    else rx_addr <= rx_addr + 1'b1;
                end
                CRC_LO: if (rx_valid) begin
                    received_crc_low <= rx_data;
                    state <= CRC_HI;
                end
                CRC_HI: if (rx_valid)
                    state <= ({{rx_data, received_crc_low}} == rx_crc) ? LAUNCH : SEEK_A5;
                LAUNCH: begin
                    rx_addr <= 0;
                    compute_count <= 0;
                    state <= COMPUTE;
                end
                COMPUTE: begin
                    compute_count <= compute_count + 1'b1;
                    if (start_fire) start_count <= compute_count;
                    if (compute_count >= CLK_HZ) state <= complete ? DISCARD : QUARANTINE;
                    else if (complete) begin
                        // Start acceptance to the last required core handshake.
                        captured_cycles <= compute_count - start_count;
                        state <= PACK_TAIL;
                    end
                end
                // Keep servicing the current invocation until it can retire safely.
                QUARANTINE: if (complete) state <= DISCARD;
                DISCARD: begin end
                PACK_TAIL: if (out_count == 0) begin
                    tx_index <= 0;
                    tx_crc <= 16'hffff;
                    state <= TX_FETCH;
                end
                TX_FETCH: state <= TX_OFFER;
                TX_OFFER: if (tx_ready) state <= TX_ACCEPT;
                TX_ACCEPT: if (tx_ready) begin
                    if (tx_index < RESPONSE_TOTAL-2) tx_crc <= crc16_update(tx_crc, tx_data);
                    state <= TX_IDLE;
                end
                TX_IDLE: if (tx_ready) begin
                    if (tx_index == RESPONSE_TOTAL-1) state <= SEEK_A5;
                    else begin
                        tx_index <= tx_index + 1'b1;
                        state <= TX_FETCH;
                    end
                end
                default: state <= SEEK_A5;
            endcase
        end
    end
"""


def render_qpf(project_name: str) -> str:
    return f'PROJECT_REVISION = "{project_name}"\n'


def render_qsf(
    *,
    project_name: str,
    top_name: str,
    part: str,
    family: str,
    facts: board_facts.BoardFacts | None,
    qip_path: Path | None,
    pll_qip_path: Path | None,
    pll_ip_path: Path | None,
    rtl_sources: list[Path],
    sdc_path: Path,
    diagnostic_virtual_pins: bool = False,
) -> str:
    lines = [
        f'set_global_assignment -name FAMILY "{family}"',
        f"set_global_assignment -name DEVICE {part}",
        f"set_global_assignment -name TOP_LEVEL_ENTITY {top_name}",
        "set_global_assignment -name PROJECT_OUTPUT_DIRECTORY output_files",
        "set_global_assignment -name USE_CONF_DONE SDM_IO16",
        "set_global_assignment -name USE_HPS_COLD_RESET SDM_IO11",
        'set_global_assignment -name STRATIXV_CONFIGURATION_SCHEME "ACTIVE SERIAL X4"',
        "set_global_assignment -name ACTIVE_SERIAL_CLOCK AS_FREQ_125MHZ",
        "set_global_assignment -name DEVICE_INITIALIZATION_CLOCK OSC_CLK_1_125MHZ",
        'set_global_assignment -name PWRMGT_VOLTAGE_OUTPUT_FORMAT "LINEAR FORMAT"',
        'set_global_assignment -name PWRMGT_LINEAR_FORMAT_N "-12"',
        f'set_global_assignment -name SDC_FILE "{sdc_path.as_posix()}"',
    ]
    if pll_qip_path is not None:
        lines.append(f'set_global_assignment -name QIP_FILE "{pll_qip_path.as_posix()}"')
    if pll_ip_path is not None:
        lines.append(f'set_global_assignment -name IP_FILE "{pll_ip_path.as_posix()}"')
    if qip_path is not None:
        lines.append(f'set_global_assignment -name QIP_FILE "{qip_path.as_posix()}"')
        lines.append(f'set_global_assignment -name SEARCH_PATH "{qip_path.parent.as_posix()}"')
        khdl_root = qip_path.parent / "kernel_hdl"
        if khdl_root.is_dir():
            for sub in sorted(khdl_root.iterdir()):
                if sub.is_dir():
                    lines.append(f'set_global_assignment -name SEARCH_PATH "{sub.as_posix()}"')
    for src in rtl_sources:
        kind = "SYSTEMVERILOG_FILE" if src.suffix.lower() == ".sv" else "VERILOG_FILE"
        lines.append(f'set_global_assignment -name {kind} "{src.as_posix()}"')

    if diagnostic_virtual_pins:
        lines.extend([
            "# DIAGNOSTIC ONLY (non-board virtual pin build — NOT for hardware programming)",
            "set_instance_assignment -name VIRTUAL_PIN ON -to rst_n",
            "set_instance_assignment -name VIRTUAL_PIN ON -to uart_rx",
            "set_instance_assignment -name VIRTUAL_PIN ON -to uart_tx",
        ])
    elif facts is not None:
        if facts.clock_kind != "single_ended" or not facts.clock_pins:
            raise ValueError(
                f"DE25Nano board_profile must declare a single_ended clock pin; got {facts.clock_kind!r}"
            )
        clk_pin = facts.clock_pins[0]
        lines.extend([
            "# Board pin assignments strictly sourced from validated board_profile.yaml",
            f"set_location_assignment PIN_{clk_pin} -to sys_clk",
            f'set_instance_assignment -name IO_STANDARD "{facts.clock_iostandard}" -to sys_clk',
            f"set_location_assignment PIN_{facts.reset_pin} -to rst_n",
            f'set_instance_assignment -name IO_STANDARD "{facts.reset_iostandard}" -to rst_n',
            f"set_location_assignment PIN_{facts.uart_rx_pin} -to uart_rx",
            f'set_instance_assignment -name IO_STANDARD "{facts.uart_iostandard}" -to uart_rx',
            f"set_location_assignment PIN_{facts.uart_tx_pin} -to uart_tx",
            f'set_instance_assignment -name IO_STANDARD "{facts.uart_iostandard}" -to uart_tx',
        ])
    return "\n".join(lines) + "\n"


def render_sdc(clock_period_ns: float) -> str:
    return f"""# DE25-Nano 100 MHz timing constraints
create_clock -name sys_clk -period {clock_period_ns:.3f} [get_ports {{sys_clk}}]
derive_clock_uncertainty

# Asynchronous board reset and low-speed 115200 bps UART pins
set_false_path -from [get_ports {{rst_n}}]
set_false_path -from [get_ports {{uart_rx}}]
set_false_path -to   [get_ports {{uart_tx}}]
"""


def render_uart_smoke_tb_sv(
    *,
    top_name: str,
    payload_bytes: int,
    response_bytes: int,
    scalar_host: bool = False,
) -> str:
    """Render a Questa SV testbench driving real UART frames into the wrapped board top."""
    request_bytes = payload_bytes + 8
    response_total = response_bytes + 12
    # Use 10 Mbps at 100 MHz to exercise the real UART PHY with ten clocks per bit.
    sim_baud = 10_000_000
    bit_clocks = 10
    path_comment = (
        "Exercises UART PHY, M20K framing and scalar HLS pipes."
        if scalar_host else
        "Exercises frozen uart_rx -> cnn_uart_transport -> host_avld_adapter -> Altera core -> uart_tx."
    )
    bad_crc_declaration = "\n    int bad_crc_frame = -1;" if scalar_host else ""
    bad_crc_arg = '\n        void\'($value$plusargs("BAD_CRC_FRAME=%d", bad_crc_frame));' if scalar_host else ""
    skip_bad_crc = "\n            if (f == bad_crc_frame) continue;\n" if scalar_host else ""
    return f"""`timescale 1ns/1ps
// Full UART-wrapped board top smoke testbench (2 frames).
// {path_comment}
module uart_smoke_tb;
    localparam integer CLK_FRE_MHZ    = 100;
    localparam integer CLK_HZ         = 100000000;
    localparam integer SIM_BAUD       = {sim_baud};
    localparam integer BIT_CLKS       = {bit_clocks};
    localparam integer REQ_BYTES      = {request_bytes};
    localparam integer RESP_BYTES     = {response_total};

    reg  clk = 1'b0;
    reg  rst_n = 1'b0;
    reg  uart_rx = 1'b1;
    wire uart_tx;

    always #5 clk = ~clk;

    {top_name} #(
        .CLK_FRE_MHZ(CLK_FRE_MHZ),
        .CLK_HZ     (CLK_HZ),
        .BAUD_RATE  (SIM_BAUD)
    ) dut (
        .sys_clk(clk),
        .rst_n  (rst_n),
        .uart_rx(uart_rx),
        .uart_tx(uart_tx)
    );

    task automatic send_uart_byte(input [7:0] b);
        integer bi;
        begin
            uart_rx = 1'b0; // start bit
            repeat (BIT_CLKS) @(posedge clk);
            for (bi = 0; bi < 8; bi = bi + 1) begin
                uart_rx = b[bi];
                repeat (BIT_CLKS) @(posedge clk);
            end
            uart_rx = 1'b1; // stop bit
            repeat (BIT_CLKS + 2) @(posedge clk);
        end
    endtask

    task automatic recv_uart_byte(output [7:0] b, output integer ok);
        integer bi, guard;
        begin
            ok = 1;
            guard = 0;
            while (uart_tx === 1'b1) begin
                @(posedge clk);
                guard = guard + 1;
                if (guard > 200000) begin
                    $display("ERROR: timeout waiting for uart_tx start bit");
                    ok = 0;
                    return;
                end
            end
            // Sample at middle of start bit, then every BIT_CLKS
            repeat (BIT_CLKS / 2) @(posedge clk);
            for (bi = 0; bi < 8; bi = bi + 1) begin
                repeat (BIT_CLKS) @(posedge clk);
                b[bi] = uart_tx;
            end
            repeat (BIT_CLKS) @(posedge clk); // stop bit center
        end
    endtask

    string req_file, resp_file;
    int frame_count = 2;{bad_crc_declaration}

    initial begin
        int fr, fw, f, i, rc, ok;
        int byte_val;
        reg [7:0] tx_buf [0:REQ_BYTES-1];
        reg [7:0] rx_buf [0:RESP_BYTES-1];

        if (!$value$plusargs("REQ_HEX=%s", req_file)) begin
            $display("ERROR: missing +REQ_HEX");
            $fatal(1);
        end
        if (!$value$plusargs("RESP_HEX=%s", resp_file)) begin
            $display("ERROR: missing +RESP_HEX");
            $fatal(1);
        end
        void'($value$plusargs("FRAMES=%d", frame_count));{bad_crc_arg}

        fr = $fopen(req_file, "r");
        fw = $fopen(resp_file, "w");
        if (fr == 0 || fw == 0) begin
            $display("ERROR: failed to open REQ_HEX/RESP_HEX");
            $fatal(1);
        end

        rst_n = 1'b0;
        uart_rx = 1'b1;
        repeat (30) @(posedge clk);
        rst_n = 1'b1;
        repeat (20) @(posedge clk);

        for (f = 0; f < frame_count; f = f + 1) begin
            for (i = 0; i < REQ_BYTES; i = i + 1) begin
                rc = $fscanf(fr, "%x", byte_val);
                if (rc != 1) begin
                    $display("ERROR: short request hex at frame %0d byte %0d", f, i);
                    $fatal(1);
                end
                tx_buf[i] = byte_val[7:0];
            end

            for (i = 0; i < REQ_BYTES; i = i + 1) begin
                send_uart_byte(tx_buf[i]);
            end
{skip_bad_crc}
            for (i = 0; i < RESP_BYTES; i = i + 1) begin
                recv_uart_byte(rx_buf[i], ok);
                if (!ok) $fatal(1);
                $fwrite(fw, "%02x%s", rx_buf[i], (i == RESP_BYTES - 1) ? "\\n" : " ");
            end
            $display("UART_SMOKE_FRAME_DONE frame=%0d hdr=%02x%02x seq=%02x%02x",
                     f, rx_buf[0], rx_buf[1], rx_buf[2], rx_buf[3]);
            repeat (50) @(posedge clk);
        end

        $fclose(fr);
        $fclose(fw);
        $display("UART_SMOKE_TB_DONE frames=%0d", frame_count);
        $finish;
    end
endmodule
"""


def _resolve_geometry(
    wrapper: dict[str, Any],
    deployment_arg: Path | None,
    board_profile_dict: dict[str, Any] | None = None,
) -> host_geometry.Geometry:
    dep_path = deployment_arg.resolve() if deployment_arg else None
    if dep_path is None:
        raw_contract = wrapper.get("contract")
        if raw_contract:
            dep_path = Path(str(raw_contract)).resolve()
    if dep_path is None or not dep_path.is_file():
        raise ValueError(
            f"DEPLOYMENT_REQUIRED: provide --deployment or valid wrapper.contract (got {dep_path})"
        )
    contract = yaml.safe_load(dep_path.read_text(encoding="utf-8-sig"))
    return host_geometry.geometry_for_wrapper(
        dep_path, contract, wrapper, board_profile=board_profile_dict
    )


def build_board(args: argparse.Namespace) -> dict[str, Any]:
    wrapper_path = args.wrapper.resolve()
    out_dir = args.output.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise RuntimeError(f"OUTPUT_NOT_EMPTY: {out_dir}")

    wrapper = json.loads(wrapper_path.read_text(encoding="utf-8"))

    profile_dict: dict[str, Any] | None = None
    facts: board_facts.BoardFacts | None = None
    part = str(wrapper.get("part") or "").strip()
    family = args.family

    if not args.sim_only and not args.diagnostic_virtual_pins:
        if args.board_profile is None:
            raise ValueError("BOARD_PROFILE_REQUIRED: --board-profile is mandatory for board build")
        profile_dict, facts = board_facts.load_profile(args.board_profile.resolve())
        if facts.eda_vendor != "altera":
            raise ValueError(
                f"EDA_VENDOR_MISMATCH: expected eda_vendor='altera', got {facts.eda_vendor!r}"
            )
        part = facts.part
    elif not part or "tbd" in part.lower():
        raise ValueError(f"PART_UNRESOLVED: invalid part {part!r}")

    geom = _resolve_geometry(wrapper, args.deployment, board_profile_dict=profile_dict)

    # Verify frozen board-host-io assets exist and hash them
    frozen_hashes: dict[str, str] = {}
    asset_paths: list[Path] = []
    for name in FROZEN_ASSETS:
        p = (BOARD_HOST_ASSETS / name).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"FROZEN_ASSET_MISSING: {p}")
        frozen_hashes[name] = sha256_file(p)
        asset_paths.append(p)

    out_dir.mkdir(parents=True, exist_ok=True)
    rtl_dir = out_dir / "rtl"
    rtl_dir.mkdir(parents=True, exist_ok=True)

    pipe_options = {}
    pipe_widths = {}
    ip_sv = getattr(args, "ip_sv", None)
    if ip_sv is None and args.qip:
        direct = args.qip.parent / f"{args.ip_top}.sv"
        candidate = args.qip.parent / "kernel_hdl" / f"{args.ip_top}.sv"
        if direct.is_file():
            ip_sv = direct
        elif candidate.is_file():
            ip_sv = candidate
        elif candidate.parent.is_dir():
            matches = sorted(candidate.parent.rglob(f"{args.ip_top}.sv"))
            if len(matches) == 1:
                ip_sv = matches[0]
            elif matches:
                raise ValueError("ambiguous exported IP SystemVerilog file")
    if ip_sv is not None:
        source = ip_sv.read_text(encoding="utf-8")
        header = re.search(rf"\bmodule\s+{re.escape(args.ip_top)}\b.*?\);", source, re.S)
        scope = header.group(0) if header else source
        for direction in ("in", "out"):
            suffix = "read" if direction == "in" else "write"
            matches = sorted(set(re.findall(
                rf"\[\s*(\d+)\s*:\s*0\s*\]\s+(avm_\w+_pipe_channel_{suffix})_data\b",
                scope,
            )))
            if len(matches) != 1:
                raise ValueError(f"ambiguous {direction} pipe geometry in {ip_sv}")
            maximum, port = matches[0]
            pipe_options[f"{direction}_pipe_port"] = port
            pipe_widths[direction] = int(maximum) + 1

    # A named spatial lane is scalar even for tiny tensors. A port narrower than
    # the packed tensor also identifies a scalar lane in exports with other names.
    directions = (
        ("in", geom.in_elements, geom.in_bits, "SpatialInputLanePipeID"),
        ("out", geom.out_elements, geom.out_bits, "SpatialOutputLanePipeID"),
    )
    scalar_directions = set()
    for direction, _, bits, lane_name in directions:
        key = f"{direction}_pipe_port"
        port = getattr(args, key, None) or pipe_options.get(key, "")
        width = pipe_widths.get(direction)
        if f"_{lane_name}_pipe_channel_" in port or (width is not None and width < bits):
            scalar_directions.add(direction)
    serial_pipes = bool(scalar_directions)
    for direction, elements, _, _ in directions:
        if serial_pipes and elements > 1 and direction not in scalar_directions:
            raise ValueError(f"mixed scalar and parallel {direction} pipe geometry")
        if direction in pipe_widths:
            ports = 1 if serial_pipes else elements
            width = pipe_widths[direction]
            if width % ports:
                raise ValueError(f"invalid {direction} pipe geometry in {ip_sv}")
            pipe_options[f"{direction}_slot_bits"] = width // ports
    for option in ("in_pipe_port", "out_pipe_port", "in_slot_bits", "out_slot_bits"):
        value = getattr(args, option, None)
        if value is not None:
            pipe_options[option] = value
    core_adapter_path = rtl_dir / "altera_hls_core_adapter.sv"
    core_adapter_path.write_text(
        render_core_adapter_sv(
            module_name="altera_hls_core_adapter",
            ip_top=args.ip_top,
            input_elements=geom.in_elements,
            element_bits=geom.in_element_bits,
            output_bits=geom.out_bits,
            output_elements=geom.out_elements,
            out_element_bits=geom.out_element_bits,
            serial_pipes=serial_pipes,
            **pipe_options,
        ),
        encoding="utf-8",
    )

    use_pll = bool(args.pll_qip)
    scalar_host = serial_pipes and (
        pipe_widths.get("in", pipe_options.get("in_slot_bits", 32)) < geom.in_bits
        or pipe_widths.get("out", pipe_options.get("out_slot_bits", 32)) < geom.out_bits
        or geom.payload_bytes + geom.response_bytes >= 512
    )
    scalar_body = None
    if scalar_host:
        scalar_body = render_scalar_host_body_sv(
            geom,
            ip_top=args.ip_top,
            **pipe_options,
        )
    top_name = args.top_name
    top_sv_path = rtl_dir / f"{top_name}.sv"
    top_sv_path.write_text(
        render_board_top_sv(
            top_name=top_name,
            core_adapter_name="altera_hls_core_adapter",
            clk_mhz=args.core_clock_mhz,
            baudrate=geom.baudrate,
            payload_bytes=geom.payload_bytes,
            response_bytes=geom.response_bytes,
            input_bits=geom.in_bits,
            output_bits=geom.out_bits,
            use_iopll_50_to_100=use_pll,
            scalar_body=scalar_body,
        ),
        encoding="utf-8",
    )

    tb_sv_path = rtl_dir / "uart_smoke_tb.sv"
    tb_sv_path.write_text(
        render_uart_smoke_tb_sv(
            top_name=top_name,
            payload_bytes=geom.payload_bytes,
            response_bytes=geom.response_bytes,
            scalar_host=scalar_host,
        ),
        encoding="utf-8",
    )

    ref_mhz = float(args.ref_clock_mhz) if args.ref_clock_mhz else (50.0 if use_pll else float(args.core_clock_mhz))
    sdc_path = out_dir / f"{top_name}.sdc"
    sdc_path.write_text(render_sdc(1000.0 / ref_mhz), encoding="utf-8")

    qpf_path: Path | None = None
    qsf_path: Path | None = None
    if not args.sim_only:
        qpf_path = out_dir / f"{top_name}.qpf"
        qsf_path = out_dir / f"{top_name}.qsf"
        qip_path = args.qip.resolve() if args.qip else None
        if qip_path is not None and not qip_path.is_file():
            raise FileNotFoundError(f"QIP_MISSING: {qip_path}")
        pll_qip_path = args.pll_qip.resolve() if args.pll_qip else None
        if pll_qip_path is not None and not pll_qip_path.is_file():
            raise FileNotFoundError(f"PLL_QIP_MISSING: {pll_qip_path}")
        pll_ip_path = args.pll_ip.resolve() if args.pll_ip else None
        if pll_ip_path is not None and not pll_ip_path.is_file():
            raise FileNotFoundError(f"PLL_IP_MISSING: {pll_ip_path}")
        qpf_path.write_text(render_qpf(top_name), encoding="utf-8")
        qsf_path.write_text(
            render_qsf(
                project_name=top_name,
                top_name=top_name,
                part=part,
                family=family,
                facts=facts,
                qip_path=qip_path,
                pll_qip_path=pll_qip_path,
                pll_ip_path=pll_ip_path,
                rtl_sources=(
                    [p for p in asset_paths if p.name in ("uart_rx.v", "uart_tx.v")] + [top_sv_path]
                    if scalar_host else [*asset_paths, core_adapter_path, top_sv_path]
                ),
                sdc_path=sdc_path,
                diagnostic_virtual_pins=args.diagnostic_virtual_pins,
            ),
            encoding="utf-8",
        )

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "GENERATED",
        "mode": (
            "sim_only"
            if args.sim_only
            else ("diagnostic_virtual_pins_only" if args.diagnostic_virtual_pins else "board_build")
        ),
        "board_programmable": not args.sim_only and not args.diagnostic_virtual_pins,
        "top_name": top_name,
        "ip_top": args.ip_top,
        "part": part,
        "family": family,
        "core_clock_mhz": args.core_clock_mhz,
        "geometry": geom.to_dict(),
        "frozen_transport_assets": frozen_hashes,
        "board_facts": facts.to_record() if facts is not None else None,
        "files": {
            "core_adapter_sv": str(core_adapter_path),
            "top_sv": str(top_sv_path),
            "uart_smoke_tb_sv": str(tb_sv_path),
            "sdc": str(sdc_path),
            "qpf": str(qpf_path) if qpf_path else None,
            "qsf": str(qsf_path) if qsf_path else None,
            "qip": str(args.qip.resolve()) if args.qip else None,
        },
    }
    write_json(out_dir / "build-manifest.json", manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="make_quartus_board.py",
        description="Generate DE25-Nano 100 MHz UART board top, QSF/SDC, and smoke TB.",
    )
    parser.add_argument("--wrapper", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deployment", type=Path, default=None)
    parser.add_argument("--board-profile", type=Path, default=None)
    parser.add_argument("--qip", type=Path, default=None)
    parser.add_argument("--ip-sv", type=Path)
    parser.add_argument("--in-pipe-port")
    parser.add_argument("--out-pipe-port")
    parser.add_argument("--in-slot-bits", type=int)
    parser.add_argument("--out-slot-bits", type=int)
    parser.add_argument("--pll-qip", type=Path, default=None)
    parser.add_argument("--pll-ip", type=Path, default=None)
    parser.add_argument("--ip-top", default="myproject_ip_di")
    parser.add_argument("--top-name", default="de25_uart_host_top")
    parser.add_argument("--family", default="Agilex 5")
    parser.add_argument("--ref-clock-mhz", type=float, default=None)
    parser.add_argument("--core-clock-mhz", type=int, default=100)
    parser.add_argument("--sim-only", action="store_true")
    parser.add_argument(
        "--diagnostic-virtual-pins",
        action="store_true",
        help="Non-board virtual-pin Quartus synthesis/fitter diagnostic only (never programmable)",
    )
    args = parser.parse_args(argv)
    try:
        manifest = build_board(args)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "REJECTED", "error": str(exc)}, indent=2, ensure_ascii=False))
        return 2
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
