"""Compile one fresh fixed-point candidate and apply the G1/G2/G3 gates."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from fixed import Grid, evaluate
from program import Program
from records import digest, model_runtime, native_backend, read_inputs, save_json
from rtl import render
from simulation import invoke, simulate

SCRIPTS = Path(__file__).resolve().parent
SKILLS = SCRIPTS.parents[1]
ROOT = SKILLS.parents[1]
sys.path.insert(0, str(SKILLS / "scripts"))
from line.gowin_lock import exclusive  # noqa: E402


def comparison(actual, ref, atol, rtol):
    if actual.shape != ref.shape or not np.isfinite(actual).all():
        raise ValueError("comparison shape or finiteness mismatch")
    error = np.abs(actual - ref)
    limit = atol + rtol * np.abs(ref.astype(np.float64))
    bad = np.argwhere(error > limit)
    return dict(
        samples=len(ref),
        values=ref.size,
        max_abs_error=float(error.max()),
        atol=atol,
        rtol=rtol,
        violations=len(bad),
        differences=[
            dict(
                sample=int(i),
                output=int(j),
                expected=float(ref[i, j]),
                actual=float(actual[i, j]),
                error=float(error[i, j]),
                limit=float(limit[i, j]),
            )
            for i, j in bad
        ],
    )


def geometry(p, ports, run, args, ir):
    sys.path.insert(0, str(SKILLS / "board-host-io/scripts"))
    import host_geometry
    import make_host_board
    import board_facts

    grid = dict(total_bits=p.grid.w, integer_bits=p.grid.i, signed=True)
    input_grid = dict(total_bits=p.input_bits, integer_bits=p.input_bits - p.grid.f, signed=True)
    core = run / "rtl/inference.sv"
    iface = dict(
        style=host_geometry.AP_VLD_STYLE,
        input="sample",
        valid="sample_vld",
        input_bits=p.inputs * p.input_bits,
        elements=p.inputs,
        stable_until_done=p.stable_input,
        byte_ring_input=p.frame_ram,
        stream_output=p.stream_output,
        result_outputs=ports,
        control=["ap_start", "ap_done", "ap_idle"],
        output_bits=dict.fromkeys(ports, p.grid.w),
    )
    wrapper = dict(
        top="inference",
        core_verilog=str(core),
        clock=dict(core_mhz=100),
        interface=iface,
        rom_image=dict(grid=input_grid),
        output_grid=grid,
        input_layout=dict(flatten="c_order", elements=p.inputs),
        output_layout=dict(flatten="c_order", elements=p.outputs, ports=ports),
    )
    profile_path = SKILLS / "board-profiles/TangMega138K/board_profile.yaml"
    profile = host_geometry.load_board_profile(profile_path)
    facts = board_facts.load_facts(profile, profile_path)
    board = facts.to_record()
    board.update(
        pins=dict(clk_p=facts.clock_pins[0], clk_mhz=facts.reference_mhz),
        clock_pair=dict(iostandard=facts.clock_iostandard),
    )
    model = dict(
        path=str(args.model.resolve()),
        input_shape=[1, *ir["input_shape"]],
        output_shape=[1, *ir["output_shape"]],
        associated_files=[str(args.weights.resolve())] if args.weights else [],
    )
    contract = dict(
        precision=f"ap_fixed<{p.grid.w},{p.grid.i}>",
        model=model,
        board=facts.board_id,
        board_profile=str(profile_path),
        parallelism=p.lanes,
        clock_period_ns=10,
        verification=dict(
            inputs=str(args.inputs.resolve()),
            references="g1/outputs.json",
            atol=args.atol,
            rtol=args.rtol,
            samples=len(read_inputs(args.inputs)),
        ),
    )
    if p.input_bits != p.grid.w:
        contract["input_precision"] = f"ap_fixed<{p.input_bits},{p.input_bits - p.grid.f}>"
    deployment = run / "deployment.json"
    save_json(deployment, contract)
    wrapper.update(
        contract=str(deployment),
        contract_sha256=digest(deployment),
        board=board,
        part=facts.part,
        core_verilog_sha256=digest(core),
        core_source_manifest=make_host_board.core_sources(core),
    )
    wrapper["clock"].update(reference_mhz=facts.reference_mhz)
    geom = host_geometry.geometry_for_wrapper(deployment, contract, wrapper, profile)
    make_host_board.validate_interface(
        wrapper, make_host_board.core_ports(core, "inference"), geom
    )
    save_json(run / "host_geometry.json", geom.to_dict())
    save_json(run / "wrapper.json", wrapper)


def synthesize(runtime, run):
    work = run / "synthesis"
    work.mkdir()
    for path in (run / "rtl").iterdir():
        (work / path.name).write_bytes(path.read_bytes())
    script = f"""if {{[catch {{
    set_device -device_version {runtime["device_version"]} {runtime["part"]}
    set_option -synthesis_tool gowinsynthesis
    set_option -top_module inference
    add_file -type verilog inference.sv
    run syn
}} msg]}} {{ puts stderr $msg; exit 1 }}
exit
"""
    (work / "synth.tcl").write_text(script, encoding="ascii")
    with exclusive():
        invoke([runtime["gw_sh"], "synth.tcl"], work, work / "gw_sh.log")
    report = work / "impl/gwsynthesis/project_syn.rpt.html"
    if not report.is_file():
        raise RuntimeError("missing Gowin synthesis report")
    log = (work / "gw_sh.log").read_text(errors="replace")
    if re.search(r"^\s*ERROR\b", log, re.M) or "GowinSynthesis finish" not in log:
        raise RuntimeError("Gowin synthesis failed; see gw_sh.log")
    resources = dict(re.findall(r"(MULT\w+)</td>\s*<td>(\d+)</td>", report.read_text()))
    save_json(
        work / "summary.json",
        dict(
            part=runtime["part"],
            device_version=runtime["device_version"],
            primitive_counts={k: int(v) for k, v in resources.items()},
            report_sha256=digest(report),
            warnings=len(re.findall(r"^WARN\s", log, re.M)),
            errors=0,
        ),
    )


def candidate(args):
    # cmd.exe (the XSim batch launcher) cannot use Win32 extended paths as cwd.
    run = args.out.absolute()
    run.mkdir(parents=True, exist_ok=False)
    runtime = json.loads(args.runtime.read_text(encoding="utf-8-sig"))
    native = args.model.suffix.lower() == ".json"
    if native != bool(args.weights):
        raise ValueError(
            "Keras 2 JSON requires --weights; supply a standalone Keras 3 model otherwise"
        )
    grid = Grid(args.total_bits, args.int_bits, args.lut_entries)
    if args.mac_lanes < 1 or not all(
        np.isfinite(x) and x >= 0 for x in (args.atol, args.rtol)
    ):
        raise ValueError("invalid lanes or tolerances")
    path_args = [
        str(x.resolve()) if x else None
        for x in (args.model, args.weights, args.inputs, run)
    ]
    subprocess.run(
        [
            runtime[model_runtime(args.model, runtime)],
            str(SCRIPTS / "native_model.py"),
            json.dumps(path_args),
            str(grid.w), str(grid.i),
        ],
        env=dict(os.environ, KERAS_BACKEND=native_backend(args.model, runtime)),
        check=True,
    )
    ir = json.loads((run / "model_ir.json").read_text())
    rows = read_inputs(args.inputs)
    g1 = np.load(run / "g1/reference.npy")
    p = Program(ir, grid, args.mac_lanes, stable_input=args.stable_input, input_bits=args.input_bits)
    if not p.code:
        p.barrier()
    rtl = run / "rtl"
    rtl.mkdir()
    ports = render(p, ir, rtl)
    geometry(p, ports, run, args, ir)
    files = {q.relative_to(run).as_posix(): digest(q) for q in sorted(rtl.iterdir())}
    identity = dict(
        files=files,
        total_bits=grid.w,
        int_bits=grid.i,
        input_bits=p.input_bits,
        lut_entries=grid.entries,
        mac_lanes=p.lanes,
        model_ir_sha256=digest(run / "model_ir.json"),
        effective_sha256=hashlib.sha256(
            json.dumps(files, sort_keys=True).encode()
        ).hexdigest(),
    )
    save_json(run / "arithmetic_identity.json", identity)
    fixed = np.concatenate([evaluate(ir, batch, grid) for batch in np.array_split(
        rows, (len(rows)+7)//8 if p.outputs >= 512 else 1)])
    g2 = fixed / grid.unit
    result = comparison(g2, g1, args.atol, args.rtol)
    input_codes = grid.quant(rows, inputs=True)
    input_bound = 1 << (p.input_bits - 1)
    input_mismatches = int(np.count_nonzero((input_codes < -input_bound) | (input_codes >= input_bound)))
    result["input_code_mismatches"] = input_mismatches
    result["verdict"] = "REJECTED_G2" if result["violations"] or input_mismatches else "PASS"
    save_json(run / "g2/summary.json", result)
    save_json(run / "g2/outputs.json", g2.tolist())
    np.save(run / "g2/fixed_raw_int.npy", fixed)
    np.save(run / "g2/fixed_reference.npy", g2)
    if result["verdict"] == "REJECTED_G2":
        return 2, dict(
            verdict="REJECTED_G2", xsim_executed=False, violations=result["violations"],
            input_code_mismatches=input_mismatches,
        )
    try:
        with exclusive():
            raw, stats = simulate(p, input_codes, run, runtime)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        stats = dict(simulator_type="rtl_xsim", verdict="REJECTED_G3", reason=str(exc))
        save_json(run / "g3/summary.json", stats)
        return 3, stats
    sim = raw / grid.unit
    errors = comparison(sim, g1, args.atol, args.rtol)
    mismatches = int(np.count_nonzero(raw != fixed))
    ok = (
        not (errors["violations"] or mismatches)
        and stats["backpressure_ok"]
        and stats["reset_reuse_ok"]
    )
    stats.update(
        samples=len(rows),
        g3_vs_g2_bit_mismatches=mismatches,
        g3_vs_g1_max_abs_error=errors["max_abs_error"],
        g3_vs_g1_violations=errors["violations"],
        verdict="PASS" if ok else "REJECTED_G3",
    )
    save_json(run / "g3/summary.json", stats)
    save_json(run / "g3/outputs.json", sim.tolist())
    np.save(run / "g3/rtl_raw_int.npy", raw)
    np.save(run / "g3/rtl_sim.npy", sim)
    identity["simulation_files"] = {
        q.relative_to(run).as_posix(): digest(q)
        for q in sorted((run / "g3").iterdir())
        if q.suffix in (".sv", ".mem", ".v")
    }
    save_json(run / "arithmetic_identity.json", identity)
    if ok and args.synthesis:
        try:
            synthesize(runtime, run)
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            return 4, dict(verdict="SYNTHESIS_FAILED", g3_verdict="PASS", reason=str(exc))
    return (0 if ok else 3), dict(verdict=stats["verdict"], xsim_executed=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "inputs", "out", "weights"):
        parser.add_argument("--" + name, type=Path, required=name != "weights")
    parser.add_argument("--runtime", type=Path, default=ROOT / "runtime-gowin.json")
    for name, default in (
        ("total-bits", 24),
        ("int-bits", 8),
        ("lut-entries", 4096),
        ("mac-lanes", 1),
    ):
        parser.add_argument("--" + name, type=int, default=default)
    for name in ("atol", "rtol"):
        parser.add_argument("--" + name, type=float, default=0.001)
    parser.add_argument("--stable-input", action="store_true")
    parser.add_argument("--input-bits", type=int)
    parser.add_argument("--synthesis", action="store_true")
    args = parser.parse_args()
    code, summary = candidate(args)
    save_json(args.out / "summary.json", summary)
    print(json.dumps(summary))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
