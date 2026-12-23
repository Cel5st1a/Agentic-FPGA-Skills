"""Gate only routed Gowin reports bound to the build and SRAM image."""

import re
from pathlib import Path

from common import PROFILE, board_arg, digest, read, save
from board_facts import load_profile
from program_gowin import validate_inputs


def section(text, heading):
    pattern = rf"^{re.escape(heading)}[ \t]*\n(.*?)(?=^\d+\.\d*|\Z)"
    match = re.search(pattern, text, re.M | re.S)
    if not match:
        raise ValueError(f"missing {heading}")
    return match[1]


def timing(text):
    slacks = {}
    for index, kind in enumerate(("Setup", "Hold", "Recovery", "Removal"), 1):
        table = section(text, f"3.1.{index} {kind} Paths Table")
        rows = [
            line.split() for line in table.splitlines() if re.match(r"^\s*\d", line)
        ]
        if not rows or any(
            len(row) != 9 or not re.fullmatch(r"-?\d+\.\d+", row[1]) for row in rows
        ):
            raise ValueError(f"missing or malformed {kind} paths")
        worst = min(float(row[1]) for row in rows)
        if worst < 0:
            raise ValueError(f"{kind} slack {worst} ns")
        slacks[kind] = worst
    return slacks


def clock_network(text):
    table = section(text, "6. Global Clock Signals")
    row = re.search(r"^\s*clk\s*\|\s*PRIMARY\s*\|[ \t]+(\S[^\n]*)$", table, re.M)
    if not row:
        raise ValueError(
            "core PLL output is missing from the primary global clock network"
        )
    return row[1].strip()


def coverage(text):
    clocks = section(text, "2.2 Clock Summary")
    constraints = section(text, "3.8 Timing Constraints Report")
    for name, period, freq in [("sys_clk", 20, 50), ("core_clk", 10, 100)]:
        if not re.search(
            rf"^\s*\d+\s+{name}\s+\S+\s+{period}\.000\s+{freq}\.000MHz\b", clocks, re.M
        ):
            raise ValueError(f"missing constrained {name}")
    commands = [
        line.split(None, 2)
        for line in constraints.splitlines()
        if line.strip().startswith("TC_")
    ]
    if (
        len(commands) != 2
        or any(state != "Actived" for _, state, _ in commands)
        or {cmd.split()[0] for _, _, cmd in commands}
        != {"create_clock", "create_generated_clock"}
        or text.count("No timing exceptions to report!") != 4
    ):
        raise ValueError("clock constraints or timing exceptions differ")
    for kind in ("Setup", "Hold"):
        if f"<Numbers of {kind} Violated Endpoints>:0\n" not in text:
            raise ValueError(f"{kind} endpoint violations")
    for number, kind in enumerate(("Setup", "Hold", "Recovery", "Removal"), 1):
        paths = section(text, f"3.1.{number} {kind} Paths Table")
        if "core_clk:[" not in paths:
            raise ValueError(f"no analyzed core clock {kind} path")
    return dict(clock_summary=clocks.strip(), constraints=commands)


def resources(text, caps):
    table = section(text, "3. Resource Usage Summary")
    result = {}
    for key, label in [
        ("lut", "Logic"),
        ("ff", "Register"),
        ("bram", "BSRAM"),
        ("dsp", "DSP"),
    ]:
        amount = r"\d+(?:\.\d+)?" if key == "dsp" else r"\d+"
        match = re.search(rf"^ +{label}\s*\|\s*({amount})/(\d+)\s*\|", table, re.M)
        if not match:
            raise ValueError(f"missing routed {label}")
        used = float(match[1]) if "." in match[1] else int(match[1])
        capacity = int(match[2])
        if capacity != caps[key] or used > capacity:
            raise ValueError(f"{label} capacity {used}/{capacity}")
        result[key] = dict(
            used=used,
            capacity=capacity,
            percent=100 * used / capacity,
            above_80_percent=used * 5 > capacity * 4,
        )
    dsp = re.search(r"^ +DSP\s*\|[^\n]+\n((?: +--[^\n]+\n)+)", table, re.M)
    if not dsp:
        raise ValueError("missing DSP primitive detail")
    result["dsp"]["primitives"] = {
        name: int(count) for name, count in re.findall(r"--(\w+)\s*\|\s*(\d+)", dsp[1])
    }
    lut_detail = re.search(r"\((\d+) LUT, (\d+) ALU, (\d+) ROM16\)", table)
    ff_counts = re.findall(r"--(?:Logic|I/O) Register as FF\s*\|\s*(\d+)/", table)
    if not lut_detail or len(ff_counts) != 2:
        raise ValueError("missing mapped logic or FF detail")
    result["lut"]["lut4"], result["lut"]["alu"], result["lut"]["rom16"] = map(
        int, lut_detail.groups()
    )
    result["ff"]["flip_flops"] = sum(map(int, ff_counts))
    return result


def pins(text, facts):
    table = text.split('name="Pinout_by_Port_Name"', 1)[-1].split("</table>", 1)[0]
    rows = re.findall(r"<tr>(.*?)</tr>", table, re.S)
    expected = {
        "sys_clk": (facts.clock_pins[0], "IN", facts.clock_iostandard),
        "rst_n": (facts.reset_pin, "IN", facts.reset_iostandard),
        "uart_rx": (facts.uart_rx_pin, "IN", facts.uart_iostandard),
        "uart_tx": (facts.uart_tx_pin, "OUT", facts.uart_iostandard),
    }
    ports = {}
    for row in rows[1:]:
        cells = re.findall(r"<td[^>]*>([^<]*)</td>", row)
        if len(cells) < 10:
            raise ValueError("malformed routed pin")
        name, pin, direction, standard = (
            cells[0],
            cells[2].split("/")[0],
            cells[4].upper(),
            cells[7],
        )
        if (
            name in ports
            or expected.get(name) != (pin, direction, standard)
            or cells[3] != "Y"
            or (name == "rst_n" and cells[9] != "UP")
        ):
            raise ValueError(f"unexpected routed pin {name} {pin}")
        ports[name] = dict(
            pin=pin, direction=direction, iostandard=standard, pull_mode=cells[9]
        )
    if ports.keys() != expected.keys():
        raise ValueError("incomplete routed pin report")
    return ports


def routed_evidence(board):
    wrapper = board / "wrapper.json"
    w = read(wrapper)
    build = read(board / "build-summary.json")
    fs = Path(w["fs"])
    if (
        build["status"] != "PASS"
        or fs.parent != board / "impl/pnr"
        or digest(wrapper) != build["wrapper_sha256"]
        or not digest(fs) == build["fs_sha256"] == w["fs_sha256"]
    ):
        raise ValueError("build identity mismatch")
    for name, sha in w["build_inputs"].items():
        if digest(board / name) != sha:
            raise ValueError(f"input changed: {name}")
    reports = {}
    for ext in (".tr", ".pin.html", ".rpt.txt"):
        path = fs.with_suffix(ext)
        if digest(path) != build["reports"][path.name]:
            raise ValueError(f"report changed: {path}")
        reports[ext] = path.read_text(encoding="utf-8")
    _, facts = load_profile(PROFILE)
    slacks = timing(reports[".tr"])
    clocks = coverage(reports[".tr"])
    clocks["primary_global_clock_locations"] = clock_network(reports[".rpt.txt"])
    usage = resources(reports[".rpt.txt"], facts.gowin.caps)
    ports = pins(reports[".pin.html"], facts)
    scope_record = dict(
        fs_sha256=w["fs_sha256"],
        wrapper_sha256=digest(wrapper),
        ports=ports,
        host_input_output_available=True,
        wrapper_ports_match=True,
        hardware_verified=False,
        verification_scope="host-path-present-unverified",
        on_board_numerical="NOT_RUN",
    )
    return scope_record, dict(
        status="PASS",
        fs_sha256=w["fs_sha256"],
        slacks_ns=slacks,
        coverage=clocks,
        resources=usage,
        ports=ports,
    )


def signoff(board):
    wrapper = board / "wrapper.json"
    scope = board / "io-scope.json"
    scope.unlink(missing_ok=True)
    verdict = board / "signoff.json"
    save(verdict, {"status": "FAIL"})
    scope_record, record = routed_evidence(board)
    _, facts = load_profile(PROFILE)
    fs = Path(read(wrapper)["fs"])
    save(scope, scope_record)
    try:
        validate_inputs(fs, wrapper, scope, facts, {})
    except Exception:
        scope.unlink()
        raise
    save(verdict, dict(record, scope_sha256=digest(scope)))


if __name__ == "__main__":
    signoff(board_arg())
