"""Explore, verify and rank 100 MHz TangMega138K deployments."""

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from odatix_batch import file_digest, read_json, write_json

SKILLS = Path(__file__).resolve().parents[2]
ROOT = SKILLS.parents[1]
MANAGER = SKILLS / "gowin-manager/scripts"
CONVERT = SKILLS / "gowin-convert/scripts/convert_gowin.py"


def automatic_parameters(profile, atol, rtol):
    peak = max(
        profile["input_peak"],
        profile["coefficient_peak"],
        max(profile["layer_peaks"].values(), default=0.0),
    )
    # The positive endpoint is exclusive. Keep 12.5% headroom for rounding
    # and propagated fixed-point error, with the established Q8 baseline.
    integer = max(8, math.frexp(peak * 1.125)[1] + 1)
    tolerance = atol or rtol
    fractional = max(16, math.ceil(6 - math.log2(tolerance))) if tolerance else 16
    # Input amplitude scales the first layer's coefficient error. Beyond
    # the baseline amplitude budget, halve the LSB for each extra octave.
    fractional += max(0, math.frexp(profile["input_peak"])[1] - 9)
    # A nearest-bin sigmoid table has at most 2/N sampling error. Reserve
    # half the error budget, within the supported planning budget for ROMs.
    lut_bits = (
        min(13, max(12, math.ceil(2 - math.log2(tolerance)))) if tolerance else 13
    )
    input_elements = profile["input_elements"]
    large = (
        input_elements >= 256
        or profile["activation_elements"] > 8192
        or profile["output_elements"] >= 512
    )
    # Large memories and wide operands put more pressure on DSP packing
    # and routing. Keep the lane sweep narrow in either case.
    lanes = [1, 2, 3, 4] if large or integer + fractional > 24 else [1, 4, 2, 3]
    return integer, fractional, lanes, 1 << lut_bits


def native_profile(config, runtime, output):
    from records import native_backend

    with TemporaryDirectory(prefix="gowin-g1-", dir=output) as temp:
        scratch = Path(temp)
        paths = [config[key] for key in ("model", "weights", "inputs")] + [temp]
        env = stage_environment()
        env["KERAS_BACKEND"] = native_backend(Path(config["model"]), runtime)
        result = subprocess.run(
            [
                runtime[config["model_python"]],
                str(CONVERT.with_name("native_model.py")),
                json.dumps(paths),
                "--profile",
            ],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode:
            raise ValueError(f"G1 range probe exited {result.returncode}: {result.stderr}")
        profile = read_json(scratch / "profile.json")
        profile["g1"] = read_json(scratch / "g1/summary.json")
        profile["reference_sha256"] = file_digest(scratch / "g1/reference.npy")
        return profile


def candidate_matrix(
    minimum=2, dsp_cap=None, total_bits=24, int_bits=8, mac_lanes=None, input_bits=None
):
    if not 1 <= int_bits <= total_bits <= 52:
        raise ValueError("require 1 <= int_bits <= total_bits <= 52")
    lanes = [1, 2, 3, 4] if dsp_cap is not None and dsp_cap < 8 else [1, 4, 2, 3]
    if mac_lanes is not None:
        if (
            len(mac_lanes) != minimum
            or len(set(mac_lanes)) != minimum
            or min(mac_lanes) < 1
        ):
            raise ValueError(
                "supply one distinct positive lane count per required candidate"
            )
        lanes = mac_lanes
    designs = [(12, 6, 1), *((total_bits, int_bits, p) for p in lanes[:minimum])]
    matrix = [
        dict(id=f"candidate-{i:02}", total_bits=w, int_bits=k, mac_lanes=p)
        for i, (w, k, p) in enumerate(designs, 1)
    ]
    if input_bits is not None:
        if not total_bits - int_bits < input_bits <= total_bits:
            raise ValueError("input width must preserve the signed grid's fractional bits")
        for case in matrix[1:]:
            case["input_bits"] = input_bits
    return matrix


def plan(args):
    model = args.model.resolve()
    if model.is_dir():
        home = model
        folder = home / "original" if (home / "original").is_dir() else home
        models = sorted(
            p for p in folder.iterdir() if p.suffix.lower() in {".json", ".keras", ".onnx"}
        )
        if not models:
            models = sorted(folder.glob("*.h5"))
        if len(models) != 1:
            raise ValueError(
                "directory must contain exactly one model; supply the model file"
            )
        model = models[0]
    else:
        home = model.parent.parent if model.parent.name == "original" else model.parent
    weights = args.weights.resolve() if args.weights else None
    if model.suffix.lower() == ".json":
        if weights is None:
            matches = sorted(model.parent.glob(f"{model.stem}*.h5"))
            if len(matches) != 1:
                raise ValueError(
                    "Keras JSON requires an unambiguous --weights companion"
                )
            weights = matches[0]
    elif model.suffix.lower() not in {".keras", ".h5", ".onnx"} or weights:
        raise ValueError("use Keras 2 JSON with weights or a standalone Keras 3 model")
    inputs = args.inputs
    if inputs is None:
        inputs = next(
            (
                p
                for p in (home / "verification/inputs.json", home / "inputs.json")
                if p.is_file()
            ),
            None,
        )
    if inputs is None:
        raise ValueError("supply --inputs")
    inputs = inputs.resolve()
    runtime_path = args.runtime.resolve()
    runtime = read_json(runtime_path)
    if runtime["eda_vendor"] != "gowin" or runtime["board_id"] != args.board:
        raise ValueError("runtime does not match the Gowin board")
    native = Path(runtime["odatix"]).with_name("python.exe")
    import sys

    sys.path.insert(0, str(CONVERT.parent))
    from program import FRAME_RAM_MIN_BITS
    from records import model_runtime, read_inputs

    model_python = model_runtime(model, runtime)
    tools = ("control_python", model_python, "xvlog", "xelab", "simulator")
    required = [Path(runtime[key]) for key in tools]
    if not args.skip_board and not args.dry_run:
        required += [
            Path(runtime[key]) for key in ("gw_sh", "programmer_cli", "odatix")
        ]
        required.append(native)
    for path in required:
        if not path.is_file():
            raise ValueError(f"missing local runtime tool: {path}")
    config = dict(
        model=str(model),
        model_sha256=file_digest(model),
        model_name=(
            args.model_name
            or ("asymmetric_cnn_fc" if home.name == "cnn" else home.name)
        ),
        weights=str(weights) if weights else None,
        weights_sha256=file_digest(weights) if weights else None,
        inputs=str(inputs),
        inputs_sha256=file_digest(inputs),
        board=args.board,
        runtime=str(runtime_path),
        runtime_sha256=file_digest(runtime_path),
        model_python=model_python,
        samples=len(read_inputs(inputs)),
        native_python=str(native),
        clock_mhz=args.clock_mhz,
        atol=args.atol,
        rtol=args.rtol,
        dsp_cap=args.dsp_cap,
        min_candidates=args.min_candidates,
        route_option=args.route_option,
        build_timeout_sec=args.build_timeout_sec,
    )
    profile = native_profile(config, runtime, args.output.resolve())
    preflight_sources(config)
    integer, fractional, lanes, lut_entries = automatic_parameters(profile, args.atol, args.rtol)
    integer = integer if args.int_bits is None else args.int_bits
    total = integer + fractional if args.total_bits is None else args.total_bits
    if args.dsp_cap is not None and args.dsp_cap < 8:
        lanes = [1, 2, 3, 4]
    matrix = candidate_matrix(
        args.min_candidates,
        args.dsp_cap,
        total,
        integer,
        args.mac_lanes or lanes[:args.min_candidates],
        args.input_bits,
    )
    if args.lut_entries is not None:
        lut_entries = args.lut_entries
    if lut_entries < 2:
        raise ValueError("--lut-entries must be at least two")
    frame_bits = profile["input_elements"] * (args.input_bits or total)
    frame_ram = frame_bits >= FRAME_RAM_MIN_BITS
    config.update(
        range_profile=profile,
        matrix=matrix,
        stable_input=args.stable_input or frame_ram,
        frame_ram=frame_ram,
        lut_entries=lut_entries,
    )
    return config


def stage_environment():
    return {
        k: v
        for k, v in os.environ.items()
        if not any(
            word in k.upper() for word in ("API_KEY", "TOKEN", "PASSWORD", "SECRET")
        )
    }


def run_stage(output, folder, stage, argv):
    from run_workflow import command

    log = folder / f"{stage}.log"
    args = list(map(str, argv))
    code = command(args, folder, log, stage_environment())
    event = dict(
        stage=stage,
        exit_code=code,
        command=args,
        log=log.relative_to(output).as_posix(),
    )
    with (output / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event) + "\n")
    return code


def preflight_sources(config):
    for key in ("model", "weights", "inputs", "runtime"):
        if config[key] and file_digest(Path(config[key])) != config[f"{key}_sha256"]:
            raise ValueError(f"original {key} changed")


def execute(args):
    from gowin_workflow_audit import (
        audit_measured,
        finalize,
        screen,
        seal,
        write_report,
    )

    output = args.output.resolve()
    output.mkdir(parents=True)
    if args.dry_run:
        try:
            config = plan(args)
        finally:
            output.rmdir()
        print(json.dumps(config, indent=2))
        return "DRY_RUN"
    started = time.monotonic()
    config = plan(args)
    write_json(output / "plan.json", config)
    runtime = read_json(Path(config["runtime"]))
    py = runtime["control_python"]
    eligible, measured = [], []
    for case in config["matrix"]:
        folder = output / case["id"]
        folder.mkdir()
        command = [
            py,
            CONVERT,
            "--model",
            config["model"],
            "--inputs",
            config["inputs"],
            "--runtime",
            config["runtime"],
            "--out",
            folder / "convert",
            "--total-bits",
            case["total_bits"],
            "--int-bits",
            case["int_bits"],
            "--mac-lanes",
            case["mac_lanes"],
            "--atol",
            config["atol"],
            "--rtol",
            config["rtol"],
        ]
        if "lut_entries" in config:
            command.extend(["--lut-entries", config["lut_entries"]])
        if config.get("stable_input"):
            command.append("--stable-input")
        if "input_bits" in case:
            command.extend(["--input-bits", case["input_bits"]])
        if config["weights"]:
            command += ["--weights", config["weights"]]
        preflight_sources(config)
        if (
            run_stage(output, folder, "convert", command) == 0
            and screen(folder, config) is None
        ):
            eligible.append(case)
    if not args.skip_board:
        for case in eligible:
            folder = output / case["id"]
            board = folder / "board"
            build_command = [
                py, MANAGER / "run_gowin.py", "--board", board, "--runtime", config["runtime"],
                "--timeout-sec", config.get("build_timeout_sec", 900),
            ]
            if config.get("route_option") is not None:
                build_command += ["--route-option", config["route_option"]]
            stages = [
                (
                    "wrapper",
                    [
                        py,
                        MANAGER / "make_gowin_board.py",
                        "--source-wrapper",
                        folder / "convert/wrapper.json",
                        "--out",
                        board,
                    ],
                ),
                ("build", build_command),
                ("signoff", [py, MANAGER / "signoff_gowin.py", "--board", board]),
            ]
            if any(run_stage(output, folder, stage, cmd) for stage, cmd in stages):
                continue
            dsp = read_json(board / "signoff.json")["resources"]["dsp"]["used"]
            if config["dsp_cap"] is not None and dsp > config["dsp_cap"]:
                continue
            preflight_sources(config)
            command = [
                py,
                MANAGER / "run_gowin_uart.py",
                "--board",
                folder / "board",
                "--runtime",
                config["runtime"],
                "--program-dir",
                "hardware-program",
            ]
            if config["dsp_cap"] is not None:
                command += ["--dsp-cap", config["dsp_cap"]]
            if run_stage(output, folder, "uart", command) == 0:
                measured.append(audit_measured(folder, case, config))
    write_json(output / "ranking-input.json", measured)
    if measured and run_stage(
        output,
        output,
        "native-ranking",
        [
            config["native_python"],
            __file__,
            "--native-rank",
            output / "ranking-input.json",
            output / "odatix-ranking.json",
        ],
    ):
        raise ValueError("native Odatix ranking failed")
    write_json(
        output / "execution.json", dict(wall_clock_sec=time.monotonic() - started)
    )
    seal(output)
    if len(measured) >= config["min_candidates"]:
        return finalize(output)["verdict"]
    verdict = "PARTIAL" if eligible else "FAILED"
    ranking = read_json(output / "odatix-ranking.json") if measured else None
    screened = args.skip_board and len(eligible) >= config["min_candidates"]
    write_report(
        output, config, measured, ranking, verdict, cli_exit=0 if screened else 1
    )
    return "SCREENED" if screened else verdict


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-rank", nargs=2, type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--finalize", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--model-name")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--board", choices=["TangMega138K"], default="TangMega138K")
    parser.add_argument("--clock-mhz", type=float, choices=[100.0], default=100.0)
    parser.add_argument("--atol", type=float, default=0.001)
    parser.add_argument("--rtol", type=float, default=0.001)
    parser.add_argument("--min-candidates", type=int, choices=range(2, 5), default=2)
    parser.add_argument("--lut-entries", type=int)
    parser.add_argument("--stable-input", action="store_true")
    parser.add_argument("--mac-lanes", type=int, nargs="+")
    parser.add_argument("--total-bits", type=int)
    parser.add_argument("--int-bits", type=int)
    parser.add_argument("--input-bits", type=int)
    parser.add_argument("--dsp-cap", type=int)
    parser.add_argument("--route-option", type=int, choices=(0, 1, 2))
    parser.add_argument("--build-timeout-sec", type=int, default=900)
    parser.add_argument("--runtime", type=Path, default=ROOT / "runtime-gowin.json")
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--skip-board", action="store_true")
    args = parser.parse_args(argv)
    if args.native_rank:
        from gowin_workflow_audit import native_rank

        write_json(args.native_rank[1], native_rank(args.native_rank[0]))
        return 0
    if args.finalize:
        from gowin_workflow_audit import finalize

        status = finalize(args.finalize.resolve())["verdict"]
    else:
        if not args.model:
            parser.error("--model is required")
        if args.output is None:
            args.output = ROOT / "runs" / f"gowin-{uuid4().hex[:12]}"
            if not args.dry_run:
                print(f"Output {args.output}", flush=True)
        if not all(math.isfinite(x) and x >= 0 for x in (args.atol, args.rtol)):
            parser.error("tolerances must be finite and nonnegative")
        if args.dsp_cap is not None and args.dsp_cap < 0:
            parser.error("--dsp-cap must be nonnegative")
        if args.build_timeout_sec <= 0:
            parser.error("--build-timeout-sec must be positive")
        status = execute(args)
    print(status, flush=True)
    return 0 if status in {"PASS", "DRY_RUN", "SCREENED"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
