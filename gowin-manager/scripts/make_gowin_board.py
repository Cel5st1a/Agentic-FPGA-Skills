import argparse
import shutil
from pathlib import Path
from string import Template

from common import HOST, PROFILE, digest, read, save
from board_facts import load_profile, require_recorded_board
from host_geometry import geometry_for_wrapper, protocol_record
from make_host_board import core_ports, validate_interface


def make(source, out):
    source = source.resolve()
    w = read(source)
    profile, facts = load_profile(PROFILE)
    require_recorded_board(w["board"], facts)
    contract = Path(w["contract"])
    g = geometry_for_wrapper(contract, read(contract), w, profile)
    core = Path(w["core_verilog"])
    iface = w["interface"]
    if (
        validate_interface(w, core_ports(core, w["top"]), g) != "parallel"
        or g.framing != "single"
        or g.baudrate != 115200
        or w["clock"]["core_mhz"] != 100
        or facts.reference_mhz != 50
        or facts.core_frequency_mhz != 100
        or read(source.parent / "summary.json").get("verdict") != "PASS"
    ):
        raise ValueError("unsupported core or transport")
    out.mkdir(parents=True, exist_ok=False)
    for name, sha in w["core_source_manifest"].items():
        if Path(name).name != name or digest(core.parent / name) != sha:
            raise ValueError(f"core input differs: {name}")
        shutil.copyfile(core.parent / name, out / name)
    assets = ["transport.v", "host_avld_adapter.v", "uart_rx.v", "uart_tx.v"]
    ring = iface.get("byte_ring_input", False)
    for name in assets:
        shutil.copyfile(HOST / "assets" / name, out / name)
    template = Path(__file__).resolve().parents[1] / "assets/board_top.v.in"
    results = ", ".join(
        f".{name}(core_output[{i * g.out_element_bits} +: {g.out_element_bits}])"
        for i, name in enumerate(iface["result_outputs"])
    )
    stream = iface.get("stream_output", False)
    parameters = [".FRAME_INPUT(1)"] if ring else []
    sideband = ".frame_byte(frame_rx_data), .frame_valid(frame_rx_valid), .frame_commit(start), " if ring else ""
    stream_module = ""
    if stream:
        module = template.with_name("gowin_result_stream.v")
        shutil.copyfile(module, out / module.name)
        assets.append(module.name)
        parameters.append(".STREAM_OUTPUT(1)")
        sideband += ".result_data(result_data), .result_index(result_index), .result_valid(result_valid), "
        n = len(iface["result_outputs"])
        stream_module = f"""
    wire [7:0] transport_byte;
    wire [{g.out_element_bits-1}:0] result_data;
    wire [{(n-1).bit_length()-1}:0] result_index;
    wire result_valid;
    gowin_result_stream #(.W({g.out_element_bits}), .N({n})) response (
        .clk(clk), .rst_n(ready_n), .start(start), .write_data(result_data),
        .write_index(result_index), .write_valid(result_valid), .transport_byte(transport_byte),
        .valid(tx_valid), .ready(tx_ready), .tx_byte(tx_data));"""
    top = Template(template.read_text()).substitute(
        g.to_dict(),
        core=w["top"],
        sample=iface["input"],
        valid=iface["valid"],
        results=results,
        pipeline_rx=int(bool(iface.get("stable_until_done"))),
        core_parameters="#(" + ", ".join(parameters) + ")" if parameters else "",
        transport_tx="transport_byte" if stream else "tx_data",
        result_stream=stream_module,
        frame_ports=sideband,
        capture_connection="" if ring else "input_words",
        frame_capture="assign input_words = 0;" if ring else "",
    )
    (out / "board_top.v").write_text(top)
    ports = {
        facts.clock_ports[0]: (
            facts.clock_pins[0],
            facts.clock_iostandard,
            profile["board_pins"]["clock"]["pull_mode"],
        ),
        "rst_n": (facts.reset_pin, facts.reset_iostandard, facts.gowin.reset_pull_mode),
        "uart_rx": (facts.uart_rx_pin, facts.uart_iostandard, "NONE"),
        "uart_tx": (facts.uart_tx_pin, facts.uart_iostandard, "NONE"),
    }
    (out / "board.cst").write_text(
        "".join(
            f'IO_LOC "{port}" {pin};\nIO_PORT "{port}" IO_TYPE={standard} PULL_MODE={pull};\n'
            for port, (pin, standard, pull) in ports.items()
        )
    )
    (out / "board.sdc").write_text(
        "create_clock -name sys_clk -period 20 [get_ports {sys_clk}]\n"
        "create_generated_clock -name core_clk -source [get_ports {sys_clk}] "
        "-multiply_by 2 [get_pins {pll/CLKOUT0}]\n"
    )
    w.update(
        source_wrapper=str(source),
        source_wrapper_sha256=digest(source),
        host_geometry=g.to_dict(),
        host_protocol=protocol_record(g),
        top="board_top",
        top_ports=list(ports),
        routed_pin_contract=ports,
        clks_per_bit=868,
        pll_primitive="PLL",
        rtl=[core.name, *assets, "board_top.v"],
        rom=[name for name in w["core_source_manifest"] if name.endswith(".mem")],
    )
    w["build_inputs"] = {p.name: digest(p) for p in out.iterdir()}
    save(out / "wrapper.json", w)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-wrapper", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    make(args.source_wrapper, args.out)
