import argparse
from pathlib import Path

from common import ROOT, digest, read, save
from line.gowin_lock import exclusive
from line.process_scope import ProcessDeadlineExceeded, run_owned


def build(
    board, optimize=True, runtime_path=ROOT / "runtime-gowin.json", *,
    route_option=None, timeout=900,
):
    if timeout <= 0:
        raise ValueError("Gowin build timeout must be positive")
    with exclusive():
        w = read(board / "wrapper.json")
        if (board / "impl").exists():
            raise ValueError("use a fresh build directory")
        for name, sha in w["build_inputs"].items():
            if digest(board / name) != sha:
                raise ValueError(f"build input differs: {name}")
        lines = [
            "set_device -device_version B GW5AST-LV138PG484AC1/I0",
            "set_option -synthesis_tool gowinsynthesis",
            "set_option -top_module board_top",
        ]
        stable_input = w.get("interface", {}).get("stable_until_done")
        if optimize:
            router = route_option
            if router is None:
                router = 2 if stable_input else 1
            lines.extend(
                [
                    "set_option -timing_driven 1",
                    # The wide UART frame and banked core compete for routing.
                    # SUG100 placement mode 1 prioritizes routability.
                    "set_option -place_option 1"
                    if stable_input
                    else "set_option -place_option 2",
                    # SUG100 selects router 2 by default on GW5AST-138.
                    # Router 1 trades compile speed for search on wide packed buses.
                    f"set_option -route_option {router}",
                    "set_option -replicate_resources 1",
                ]
            )
            if stable_input:
                # SUG1220 synthesis fanout control. Localize replicated address
                # and data decode for the UART frame register bank.
                lines.append("set_option -max_fanout 32")
        elif route_option is not None:
            lines.append(f"set_option -route_option {route_option}")
        for name in w["rtl"]:
            lines.append(f"add_file -type verilog {{{name}}}")
        lines.extend(f"add_file {{{name}}}" for name in w["rom"])
        lines += [
            "add_file -type cst board.cst",
            "add_file -type sdc board.sdc",
            "run syn",
            "run pnr",
        ]
        tcl = (
            "if {[catch {\n"
            + "\n".join(lines)
            + "\n} msg]} { puts stderr $msg; exit 1 }\nexit\n"
        )
        (board / "build.tcl").write_text(tcl)
        with (board / "build.log").open("wb") as log:
            try:
                code = run_owned(
                    [read(runtime_path)["gw_sh"], "build.tcl"],
                    cwd=board,
                    console=log,
                    timeout=timeout,
                )
            except ProcessDeadlineExceeded as exc:
                log.write(f"\n{exc}\n".encode("utf-8"))
                code = 124
        images = list((board / "impl/pnr").glob("*.fs"))
        if code or len(images) != 1:
            save(
                board / "build-summary.json",
                dict(
                    status="TIMEOUT" if code == 124 else "FAIL",
                    exit_code=code,
                    timeout_sec=timeout,
                    fs_sha256=None,
                    log_sha256=digest(board / "build.log"),
                ),
            )
            raise ValueError(f"Gowin build failed ({code}); see {board / 'build.log'}")
        fs = images[0]
        w.update(fs=str(fs), fs_sha256=digest(fs))
        save(board / "wrapper.json", w)
        save(
            board / "build-summary.json",
            dict(
                status="PASS",
                fs=str(fs),
                fs_sha256=w["fs_sha256"],
                reports={p.name: digest(p) for p in fs.parent.iterdir() if p.is_file()},
                wrapper_sha256=digest(board / "wrapper.json"),
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--board", type=Path, required=True)
    parser.add_argument(
        "--optimize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="prioritize routed timing",
    )
    parser.add_argument("--runtime", type=Path, default=ROOT / "runtime-gowin.json")
    parser.add_argument("--route-option", type=int, choices=(0, 1, 2))
    parser.add_argument("--timeout-sec", type=int, default=900)
    args = parser.parse_args()
    build(args.board.resolve(), args.optimize, args.runtime, route_option=args.route_option,
          timeout=args.timeout_sec)
