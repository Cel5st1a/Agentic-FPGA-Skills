"""Program a signed Tang image into SRAM and qualify its live UART responses."""

import argparse
import json
import secrets
import subprocess
import sys
from pathlib import Path

import numpy as np
from serial import Serial

from common import HOST, ROOT, digest, read, save
from host_geometry import geometry_for_wrapper
from line.geometry import sample_rows
from line.gowin_lock import exclusive
from line.workflow_verify import compare_levels
from protocol import decode_response, encode_request, exchange
from signoff_gowin import signoff
from verify_board import require_selected_bridge, utc_now


def capture(folder, port, rows, geometry):
    folder.mkdir()
    base = secrets.randbelow(65536)
    with (folder / "events.jsonl").open("x", encoding="utf-8") as stream:

        def record(kind, index, **values):
            event = dict(kind=kind, sample=index, observed_at_utc=utc_now(), **values)
            stream.write(json.dumps(event) + "\n")
            stream.flush()

        with Serial(
            port=None,
            baudrate=geometry.baudrate,
            bytesize=8,
            parity="N",
            stopbits=1,
            timeout=0.1,
            write_timeout=2,
        ) as uart:
            uart.close()
            uart.port = port
            uart.dtr = uart.rts = False
            uart.open()
            for i, row in enumerate(rows):
                seq = (base + i) % 65536
                record(
                    "request",
                    i,
                    sequence=seq,
                    tx_hex=encode_request(row, seq, geometry).hex(),
                )
                try:
                    _, rx, cycles, _ = exchange(
                        uart,
                        row,
                        seq,
                        geometry,
                        on_transmit=lambda b: record(
                            "host_write_accepted", i, tx_hex=b.hex()
                        ),
                        on_receive=lambda b: record(
                            "response_chunk", i, rx_hex=b.hex()
                        ),
                    )
                except Exception as exc:
                    record("error", i, reason=str(exc))
                    raise
                record(
                    "validated_response",
                    i,
                    sequence=seq,
                    cycles=cycles,
                    rx_hex=rx.hex(),
                )
    return replay(folder, rows, geometry)


def replay(folder, rows, geometry, *, persist=True):
    events = [
        json.loads(line)
        for line in (folder / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    groups = [[] for _ in rows]
    for event in events:
        sample = event["sample"]
        if type(sample) is not int or not 0 <= sample < len(rows):
            raise ValueError("invalid sample index in UART events")
        groups[sample].append(event)
    if [event for group in groups for event in group] != events:
        raise ValueError("UART events are out of order")
    raw, elapsed = [], []
    for i, group in enumerate(groups):
        req, write, *chunks, resp = group
        seq = req["sequence"]
        expected = encode_request(rows[i], seq, geometry).hex()
        if (
            [req["kind"], write["kind"], resp["kind"]]
            != ["request", "host_write_accepted", "validated_response"]
            or seq != (groups[0][0]["sequence"] + i) % 65536
            or resp["sequence"] != seq
            or expected != req["tx_hex"]
            or expected != write["tx_hex"]
            or any(e["kind"] != "response_chunk" for e in chunks)
            or "".join(e["rx_hex"] for e in chunks) != resp["rx_hex"]
        ):
            raise ValueError(f"raw frame evidence differs at sample {i}")
        cycles, values = decode_response(bytes.fromhex(resp["rx_hex"]), seq, geometry)
        if resp["cycles"] != cycles:
            raise ValueError("cycle evidence differs")
        raw.append([int(value * geometry.scale_out) for value in values])
        elapsed.append(cycles)
    codes = np.asarray(raw, dtype=np.int64)
    if not persist:
        return codes, elapsed
    np.save(folder / "board_raw_int.npy", codes)
    np.save(folder / "board_float.npy", codes / geometry.scale_out)
    save(
        folder / "frames.json",
        dict(
            received=len(rows),
            retries=0,
            timeouts=0,
            bad_frames=0,
            cycles=elapsed,
            min=min(elapsed),
            median=float(np.median(elapsed)),
            max=max(elapsed),
            events_sha256=digest(folder / "events.jsonl"),
        ),
    )
    return codes


def run(
    board, runtime=ROOT / "runtime-gowin.json", dsp_cap=None, program_dir="program"
):
    with exclusive():
        signoff(board)
        dsp = read(board / "signoff.json")["resources"]["dsp"]["used"]
        if dsp_cap is not None and dsp > dsp_cap:
            raise ValueError("signed implementation exceeds the DSP cap")
        wrapper = board / "wrapper.json"
        w = read(wrapper)
        contract = Path(w["contract"])
        deployment = read(contract)
        geometry = geometry_for_wrapper(contract, deployment, w)
        source = Path(w["source_wrapper"]).parent
        if digest(source / "wrapper.json") != w["source_wrapper_sha256"]:
            raise ValueError("WO2 wrapper changed")
        inputs = contract.parent / deployment["verification"]["inputs"]
        rows = sample_rows(read(inputs))
        if len(rows) != deployment["verification"]["samples"] or any(len(row) != geometry.in_elements for row in rows):
            raise ValueError("incomplete input set")
        reference = np.load(source / "g1/reference.npy")
        fixed = np.load(source / "g2/fixed_raw_int.npy")
        sim = np.load(source / "g3/rtl_raw_int.npy")
        if (
            reference.shape != (len(rows), geometry.out_elements)
            or fixed.shape != reference.shape
            or not np.isfinite(reference).all()
            or not np.array_equal(fixed, sim)
        ):
            raise ValueError("invalid WO2 reference levels")
        port = w["board"]["uart"]["host_bridge"]["port"]
        serial = require_selected_bridge(wrapper, port)
        attempt = board / "hardware"
        attempt.mkdir()
        scope = board / "io-scope.json"
        program = attempt / program_dir
        subprocess.run(
            [
                sys.executable,
                str(HOST / "scripts/program_gowin.py"),
                "--runtime",
                str(runtime.resolve()),
                "--operation_index",
                "2",
                "--fs",
                w["fs"],
                "--wrapper",
                str(wrapper),
                "--io-scope",
                str(scope),
                "--output",
                str(program),
            ],
            check=True,
            stdout=(attempt / "program.log").open("wb"),
        )
        receipt = read(program / "summary.json")
        if (
            receipt["programmed"] is not True
            or receipt["attempt_complete"] is not True
            or receipt["fs_sha256"] != w["fs_sha256"]
            or receipt["io_scope_sha256"] != digest(scope)
        ):
            raise ValueError("SRAM programming evidence mismatch")
        probe = capture(attempt / "probe", port, rows[:2], geometry)
        if not np.array_equal(probe, sim[:2]):
            raise ValueError("probe codes differ")
        codes = capture(attempt / "g4", port, rows, geometry)
        result = compare_levels(
            dict(
                G1=reference,
                G2=fixed / geometry.scale_out,
                G3=sim / geometry.scale_out,
                G4=codes / geometry.scale_out,
            ),
            atol=deployment["verification"]["atol"],
            rtol=deployment["verification"]["rtol"],
        )
        mismatches = int(np.count_nonzero(codes != sim))
        result.update(
            raw_mismatches=mismatches,
            fs_sha256=w["fs_sha256"],
            port=port,
            uart_serial=serial,
            program_summary_sha256=digest(program / "summary.json"),
            inputs_sha256=digest(inputs),
        )
        result["pass"] &= mismatches == 0
        save(attempt / "comparison.json", result)
        if not result["pass"]:
            raise ValueError("G4 comparison failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", required=True, type=Path)
    parser.add_argument("--runtime", type=Path, default=ROOT / "runtime-gowin.json")
    parser.add_argument("--dsp-cap", type=int)
    parser.add_argument(
        "--program-dir", choices=("program", "hardware-program"), default="program"
    )
    args = parser.parse_args()
    run(args.board.resolve(), args.runtime, args.dsp_cap, args.program_dir)
