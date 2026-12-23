"""Read-only evidence replay and reporting for the Gowin candidate workflow."""

import hashlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path
from statistics import median

from odatix_batch import file_digest, read_json, write_json
from run_gowin_workflow import MANAGER, SKILLS, preflight_sources


def native_rank(source):
    import odatix.dse.objectives as implementation
    from odatix.dse.objectives import Objective, Objectives, non_dominated_sort

    version = importlib.metadata.version("odatix")
    if version != "4.0.0":
        raise ValueError(f"expected Odatix 4.0.0, found {version}")
    rows = read_json(source)
    fields = ("g4_latency_cycles_median", "dsp_18x18_equiv")
    objectives = Objectives([Objective(field) for field in fields])
    costs = [objectives.costs({field: row[field] for field in fields}) for row in rows]
    return dict(
        odatix_version=version,
        method="odatix.dse.objectives.non_dominated_sort",
        implementation_sha256=file_digest(Path(implementation.__file__)),
        input_sha256=file_digest(source),
        costs=[list(cost) for cost in costs],
        fronts=[[rows[i]["id"] for i in front] for front in non_dominated_sort(costs)],
    )


def exit_code(folder, stage):
    evidence = folder / f"{stage}.command.json"
    return read_json(evidence)["exit"] if evidence.exists() else None


def screen(folder, config):
    import numpy as np

    source = folder / "convert"
    code = exit_code(folder, "convert")
    verdict = (
        read_json(source / "summary.json")["verdict"]
        if (source / "summary.json").exists()
        else None
    )
    names = {0: "PASS", 2: "REJECTED_G2", 3: "REJECTED_G3"}
    if code not in names or verdict != names[code]:
        return "g1" if code not in names else "error"
    g1 = read_json(source / "g1/summary.json")
    expected = {config["model"]: config["model_sha256"]}
    if config["weights"]:
        expected[config["weights"]] = config["weights_sha256"]
    if (
        g1["model_sha256"] != expected
        or g1["inputs_sha256"] != config["inputs_sha256"]
        or g1["verdict"] != "PASS"
        or g1["samples"] != config.get("samples", 256)
    ):
        raise ValueError("G1 provenance differs from the run plan")
    reference = np.load(source / "g1/reference.npy", allow_pickle=False)
    fixed = np.load(source / "g2/fixed_reference.npy", allow_pickle=False)
    if (
        fixed.shape != reference.shape
        or reference.ndim != 2
        or len(reference) != g1["samples"]
        or not np.isfinite(reference).all()
        or not np.isfinite(fixed).all()
    ):
        raise ValueError("invalid G1 or G2 coverage")
    violations = int(
        np.count_nonzero(
            np.abs(fixed - reference)
            > config["atol"] + config["rtol"] * np.abs(reference)
        )
    )
    g2 = read_json(source / "g2/summary.json")
    case = next((row for row in config.get("matrix", ()) if row["id"] == folder.name), {})
    input_mismatches = 0
    if "input_bits" in case:
        from geometry import sample_rows

        rows = np.asarray(sample_rows(read_json(Path(config["inputs"]))))
        full_bound = 1 << (case["total_bits"] - 1)
        narrow_bound = 1 << (case["input_bits"] - 1)
        unit = 1 << (case["total_bits"] - case["int_bits"])
        codes = np.clip(np.floor(rows * unit), -full_bound, full_bound - 1)
        input_mismatches = int(np.count_nonzero((codes < -narrow_bound) | (codes >= narrow_bound)))
    rejected = bool(violations or input_mismatches)
    if (
        g2["violations"] != violations
        or g2.get("input_code_mismatches", 0) != input_mismatches
        or rejected != (code == 2)
        or g2["verdict"] != ("REJECTED_G2" if rejected else "PASS")
    ):
        raise ValueError("G2 early gate disagrees with raw data")
    if code == 2:
        if (source / "g3").exists():
            raise ValueError("G2 rejection reached G3")
        return "g2"
    g3 = read_json(source / "g3/summary.json")
    if g3["verdict"] != verdict or g3["simulator_type"] != "rtl_xsim":
        raise ValueError("G3 early gate evidence differs")
    return "g3" if code == 3 else None


def audit_measured(folder, case, config):
    import numpy as np

    sys.path.insert(0, str(MANAGER))
    sys.path.insert(0, str(SKILLS / "board-host-io/scripts"))
    from host_geometry import geometry_for_wrapper
    from line.geometry import sample_rows
    from run_gowin_uart import replay
    from signoff_gowin import routed_evidence
    from workflow_verify import compare_levels

    if screen(folder, config) is not None or any(
        exit_code(folder, stage) != 0
        for stage in ("wrapper", "build", "signoff", "uart")
    ):
        raise ValueError("board candidate lacks successful stage evidence")
    source, board = folder / "convert", folder / "board"
    wrapper_path = board / "wrapper.json"
    wrapper = read_json(wrapper_path)
    source_wrapper = source / "wrapper.json"
    contract = source / "deployment.json"
    deployment = read_json(contract)
    identity = read_json(source / "arithmetic_identity.json")
    files = identity["files"]
    if (
        Path(wrapper["source_wrapper"]) != source_wrapper
        or wrapper["source_wrapper_sha256"] != file_digest(source_wrapper)
        or Path(wrapper["contract"]) != contract
        or wrapper["contract_sha256"] != file_digest(contract)
        or deployment["model"]["path"] != config["model"]
        or deployment["verification"]["inputs"] != config["inputs"]
        or deployment["clock_period_ns"] != 10
        or any(
            identity[key] != case[key]
            for key in ("total_bits", "int_bits", "mac_lanes")
        )
        or identity.get("input_bits", case["total_bits"]) != case.get("input_bits", case["total_bits"])
        or any(file_digest(source / k) != v for k, v in files.items())
        or any(file_digest(board / Path(k).name) != v for k, v in files.items())
        or hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        != identity["effective_sha256"]
        or any(
            file_digest(source / k) != v
            for k, v in identity["simulation_files"].items()
        )
    ):
        raise ValueError("candidate model, RTL or bitstream build inputs differ")
    scope, signoff = routed_evidence(board)
    scope_path = board / "io-scope.json"
    if read_json(scope_path) != scope or read_json(board / "signoff.json") != dict(
        signoff,
        scope_sha256=file_digest(scope_path),
    ):
        raise ValueError("saved IO scope or signoff differs from routed reports")
    dsp = signoff["resources"]["dsp"]["used"]
    if config["dsp_cap"] is not None and dsp > config["dsp_cap"]:
        raise ValueError("candidate exceeds the DSP cap")

    geo = geometry_for_wrapper(contract, deployment, wrapper)
    if geo.in_element_bits != case.get("input_bits", case["total_bits"]):
        raise ValueError("routed input width differs from the candidate plan")
    attempt = board / "hardware"
    receipt_path = attempt / "hardware-program/summary.json"
    receipt = read_json(receipt_path)
    program = receipt["program"]
    operation = program["command"]
    port = wrapper["board"]["uart"]["host_bridge"]
    jtag = wrapper["board"]["jtag"]
    if (
        receipt["status"] != "PASSED"
        or receipt["mode"] != "volatile_sram_only"
        or receipt["attempt_complete"] is not True
        or receipt["programmed"] is not True
        or program["exit_code"] != 0
        or receipt["scan"]["exit_code"] != 0
        or operation.count("--operation_index") != 1
        or operation[operation.index("--operation_index") + 1] != "2"
        or 'Operation "SRAM Program"' not in program["stdout"]
        or "Finished." not in program["stdout"]
        or receipt["idcode"] != jtag["idcode"]
        or receipt["scan"]["idcodes"] != [jtag["idcode"]]
        or receipt["jtag_serial"] != jtag["cable_serial"]
        or Path(receipt["fs"]) != Path(wrapper["fs"])
        or receipt["expected_fs_sha256"] != signoff["fs_sha256"]
        or receipt["fs_sha256"] != signoff["fs_sha256"]
        or receipt["wrapper_sha256"] != file_digest(wrapper_path)
        or receipt["io_scope_sha256"] != file_digest(scope_path)
    ):
        raise ValueError("SRAM programming evidence differs from the signed build")
    rows = sample_rows(read_json(Path(config["inputs"])))
    if len(rows) != config.get("samples", 256) or any(len(row) != geo.in_elements for row in rows):
        raise ValueError("UART inputs have incomplete coverage")
    probe, _ = replay(attempt / "probe", rows[:2], geo, persist=False)
    raw, cycles = replay(attempt / "g4", rows, geo, persist=False)
    g1 = np.load(source / "g1/reference.npy", allow_pickle=False)
    fixed = np.load(source / "g2/fixed_raw_int.npy", allow_pickle=False)
    sim = np.load(source / "g3/rtl_raw_int.npy", allow_pickle=False)
    records = (source / "g3/observed.txt").read_text().splitlines()
    width = case["total_bits"]
    mask = (1 << width) - 1
    sim_unsigned = []
    if len(records) != len(rows) + 1 or records[-1] != "END 1 1":
        raise ValueError("XSim protocol or coverage audit failed")
    for i, line in enumerate(records[:-1]):
        seq, ticks, packed = line.split()
        if int(seq) != i or int(ticks) <= 0:
            raise ValueError("XSim sample sequence differs")
        sim_unsigned.append(
            [(int(packed, 16) >> (j * width)) & mask for j in range(geo.out_elements)]
        )
    if (
        not np.array_equal(sim & mask, sim_unsigned)
        or not np.array_equal(fixed, sim)
        or not np.array_equal(raw, sim)
        or not np.array_equal(probe, sim[:2])
        or not np.array_equal(
            fixed / geo.scale_out, read_json(source / "g2/outputs.json")
        )
        or not np.array_equal(
            sim / geo.scale_out, read_json(source / "g3/outputs.json")
        )
        or not np.array_equal(g1, read_json(source / "g1/outputs.json"))
        or not np.array_equal(
            fixed / geo.scale_out, np.load(source / "g2/fixed_reference.npy")
        )
        or any(cycle <= 0 for cycle in cycles)
    ):
        raise ValueError("G1/G2/G3/G4 evidence mismatch")
    levels = dict(
        G1=g1, G2=fixed / geo.scale_out, G3=sim / geo.scale_out, G4=raw / geo.scale_out
    )
    comparison = compare_levels(levels, config["atol"], config["rtol"])
    saved = read_json(attempt / "comparison.json")
    if (
        not comparison["pass"]
        or any(saved[k] != v for k, v in comparison.items())
        or saved["inputs_sha256"] != config["inputs_sha256"]
        or saved["fs_sha256"] != signoff["fs_sha256"]
        or saved["raw_mismatches"] != 0
        or saved["port"] != port["port"]
        or saved["uart_serial"] != port["serial_number"]
        or saved["program_summary_sha256"] != file_digest(receipt_path)
        or read_json(attempt / "g4/frames.json")["cycles"] != cycles
    ):
        raise ValueError("live comparison differs from UART replay")
    return dict(
        **case,
        comparison=comparison,
        adapter_cycles=cycles,
        g4_samples=len(raw),
        g4_latency_cycles_median=median(cycles),
        dsp_18x18_equiv=dsp,
        resources=signoff["resources"],
        slacks_ns=signoff["slacks_ns"],
        bitstream_sha256=signoff["fs_sha256"],
        effective_sha256=identity["effective_sha256"],
    )


def archived_files(output):
    for path in sorted(output.rglob("*")):
        relative = path.relative_to(output)
        if (
            path.is_file()
            and relative.parts[0] != "report"
            and relative.as_posix()
            not in {"evidence-sha256.json", "SHA256SUMS.txt", "meta.json"}
        ):
            yield path


def seal(output):
    with (output / "evidence-sha256.json").open("x", encoding="utf-8") as stream:
        records = {
            p.relative_to(output).as_posix(): file_digest(p)
            for p in archived_files(output)
        }
        json.dump(records, stream, indent=2)


def check_seal(output):
    sealed = read_json(output / "evidence-sha256.json")
    current = {
        p.relative_to(output).as_posix(): file_digest(p) for p in archived_files(output)
    }
    if not sealed or current != sealed:
        raise ValueError("missing, added or changed run evidence")


def finalize(output):
    check_seal(output)
    config = read_json(output / "plan.json")
    preflight_sources(config)
    measured = [
        audit_measured(output / case["id"], case, config)
        for case in config["matrix"]
        if exit_code(output / case["id"], "uart") == 0
    ]
    if (
        len({row["effective_sha256"] for row in measured}) < config["min_candidates"]
        or len({row["bitstream_sha256"] for row in measured}) < config["min_candidates"]
        or read_json(output / "ranking-input.json") != measured
    ):
        raise ValueError(
            "incomplete distinct measured evidence or ranking input differs"
        )
    if not command_trace_complete(output):
        raise ValueError("archived command trace is incomplete")
    source = output / "ranking-input.json"
    result = subprocess.run(
        [config["native_python"], __file__, str(source)],
        capture_output=True,
        text=True,
        check=True,
    )
    fresh = json.loads(result.stdout)
    if fresh != read_json(output / "odatix-ranking.json"):
        raise ValueError("fresh native ranking differs from the archived ranking")
    return write_report(output, config, measured, fresh, "PASS")


def command_trace_complete(output):
    trace = output / "events.jsonl"
    if not trace.is_file():
        return False
    observed = {}
    for line in trace.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        log = output / event["log"]
        command_file = log.with_suffix(".command.json")
        if not log.is_file() or not command_file.is_file() or command_file in observed:
            return False
        record = read_json(command_file)
        if (
            record["command"] != event["command"]
            or record["exit"] != event["exit_code"]
        ):
            return False
        observed[command_file] = event
    folders = [output, *(p for p in output.glob("candidate-*") if p.is_dir())]
    return bool(observed) and observed.keys() == {
        p for folder in folders for p in folder.glob("*.command.json")
    }


def write_report(output, config, measured, ranking, verdict, *, cli_exit=None):
    candidates = []
    for case in config["matrix"]:
        folder = output / case["id"]
        rejected = screen(folder, config)
        build = exit_code(folder, "build")
        uart = exit_code(folder, "uart")
        candidates.append(
            dict(
                **case,
                early_stage=rejected,
                build_exit=build,
                uart_exit=uart,
                signoff_exit=exit_code(folder, "signoff"),
            )
        )
    rejected = [row for row in candidates if row["early_stage"] is not None]
    eligible = len(candidates) - len(rejected)
    wasted = sum(
        row["build_exit"] is not None
        or (output / row["id"] / "convert/synthesis").exists()
        or (output / row["id"] / "board/impl").exists()
        for row in rejected
    )
    if wasted:
        raise ValueError("rejected candidate reached Gowin synthesis")
    selected = None
    if ranking:
        front = set(ranking["fronts"][0])
        fields = ["g4_latency_cycles_median", "dsp_18x18_equiv"]
        if config["dsp_cap"] is not None:
            fields.reverse()
        selected = min(
            (row for row in measured if row["id"] in front),
            key=lambda row: tuple(row[field] for field in fields) + (row["id"],),
        )
    selected = selected or {}
    usage = selected.get("resources")
    pair = selected.get("comparison", {}).get("pairs", {}).get("G1-G4", {})
    cycles = selected.get("g4_latency_cycles_median")
    record = dict(
        schema_version="rdtm-playbook-v1",
        exp_id=None,
        prompt_variant=None,
        vendor="gowin",
        board=config["board"],
        agent_harness=None,
        llm_model=None,
        skills_enabled=None,
        memory_mode="disabled",
        model=config["model_name"],
        model_sha256=config["model_sha256"],
        model_weights_sha256=config["weights_sha256"],
        inputs_sha256=config["inputs_sha256"],
        candidates_explored=len(candidates),
        candidates_rejected_early_gate=len(rejected),
        candidates_rejected_stages=[row["early_stage"] for row in rejected],
        wasted_synth_on_invalid_candidates=wasted,
        candidates_eligible=eligible,
        candidates_g4_verified=len(measured),
        valid_candidate_completion_rate=len(measured) / eligible if eligible else None,
        selected_candidate=selected.get("id"),
        clock_mhz=config["clock_mhz"],
        g3_simulator_type="rtl_xsim"
        if any(exit_code(output / row["id"], "convert") in {0, 3} for row in candidates)
        else "unknown",
        g4_samples=selected.get("g4_samples"),
        g4_latency_cycles_median=cycles,
        g4_latency_us_median=cycles / config["clock_mhz"]
        if cycles is not None
        else None,
        dsp_18x18_equiv=selected.get("dsp_18x18_equiv"),
        resources=dict(
            logic_unit="LUT",
            logic_used=usage["lut"]["used"],
            logic_pct=usage["lut"]["percent"],
            mem_unit="BSRAM",
            mem_used=usage["bram"]["used"],
            mem_pct=usage["bram"]["percent"],
            dsp_used=usage["dsp"]["used"],
            dsp_pct=usage["dsp"]["percent"],
            registers_used=usage["ff"]["used"],
        )
        if usage
        else None,
        **{
            f"{kind.lower()}_slack_ns": selected.get("slacks_ns", {}).get(kind)
            for kind in ("Setup", "Hold", "Removal", "Recovery")
        },
        g4_vs_g1_max_abs_error=pair.get("max_abs_error"),
        g4_vs_g1_violations=pair.get("violations"),
        g4_vs_g3_mismatches=0 if selected else None,
        bitstream_sha256=selected.get("bitstream_sha256"),
        human_interventions=None,
        wall_clock_sec=read_json(output / "execution.json")["wall_clock_sec"],
        tokens=dict.fromkeys(("input", "cached_input", "output", "reasoning")),
        skills_prohibition_violations=None,
        cross_run_artifact_reuse=False,
        subprocess_exit_capture_complete=command_trace_complete(output),
        pin_audit="PASS" if selected else None,
        verdict=verdict,
        finalized=verdict == "PASS",
        hardware_verified=bool(measured),
        scheduler="serial_gowin_eda_lock",
        dsp_cap=config["dsp_cap"],
        candidates=candidates,
        measured=measured,
        native_ranking=ranking,
        comparison=selected.get("comparison"),
    )
    report = output / "report"
    report.mkdir(exist_ok=True)
    write_json(report / "deployment-report.json", record)
    write_json(
        output / "meta.json",
        dict(
            agent_harness=record["agent_harness"],
            llm_model=record["llm_model"],
            wall_clock_sec=record["wall_clock_sec"],
            input_tokens=record["tokens"]["input"],
            cached_input_tokens=record["tokens"]["cached_input"],
            output_tokens=record["tokens"]["output"],
            reasoning_output_tokens=record["tokens"]["reasoning"],
            human_interventions=record["human_interventions"],
            skills_enabled=record["skills_enabled"],
            exit_code=(0 if verdict == "PASS" else 1) if cli_exit is None else cli_exit,
        ),
    )
    lines = [
        "# Gowin deployment report",
        "",
        f"- Verdict **{verdict}**",
        f"- Independent finalization **{record['finalized']}**",
        f"- Explored {len(candidates)}, early rejected {len(rejected)}, eligible {eligible}, "
        f"G4 verified {len(measured)}",
        f"- Clock {config['clock_mhz']} MHz",
        f"- Selected {record['selected_candidate']}",
        "",
        "| Candidate | G4 samples | Median adapter cycles | DSP 18x18 equivalent |",
        "| --- | ---: | ---: | ---: |",
    ]
    lines.extend(
        f"| {row['id']} | {row['g4_samples']} | {row['g4_latency_cycles_median']} | "
        f"{row['dsp_18x18_equiv']} |"
        for row in measured
    )
    if ranking:
        lines.extend(
            [
                "",
                f"- Native Odatix {ranking['odatix_version']} fronts {ranking['fronts']}",
            ]
        )
    if selected:
        lines += [
            "",
            f"- Timing slacks in ns {selected['slacks_ns']}",
            f"- G4 versus G1 maximum absolute error {pair['max_abs_error']}",
            f"- Bitstream SHA-256 `{selected['bitstream_sha256']}`",
        ]
        lines += [
            "",
            "| Comparison | Maximum absolute error | Violations |",
            "| --- | ---: | ---: |",
        ]
        lines.extend(
            f"| {name} | {values['max_abs_error']:.9g} | {values['violations']} |"
            for name, values in selected["comparison"]["pairs"].items()
        )
    (report / "deployment-report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    paths = [
        *archived_files(output),
        output / "evidence-sha256.json",
        output / "meta.json",
        *sorted(report.iterdir()),
    ]
    (output / "SHA256SUMS.txt").write_text(
        "".join(
            f"{file_digest(path)}  {path.relative_to(output).as_posix()}\n"
            for path in paths
            if path.is_file()
        ),
        encoding="utf-8",
    )
    return record


if __name__ == "__main__":
    print(json.dumps(native_rank(Path(sys.argv[1]))))
