"""Render an evidence-backed DE25-Nano deployment report."""

import argparse
import itertools
import io
import json
import re
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import yaml
from altera_workflow import (
    ROOT,
    SKILLS,
    fixed,
    localize_path,
    quartus,
    resolve_contract_path,
    validate_live_capture,
    verify_candidate,
)
from odatix_batch import file_digest, read_json, write_json
from run_altera_candidate import STAGES, deployment_limits
from workflow_verify import LEVELS, choose, tolerances

NUMERICAL_PAIRS = tuple(f"{a}-{b}" for a, b in itertools.combinations(LEVELS, 2))
MEMORY_WRITER = SKILLS / "workflow-memory/scripts/record_workflow.py"


def optional_json(path):
    return read_json(path) if path.is_file() else {}


def read_contract(path):
    return yaml.safe_load(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def evidence_hash(path, expected=None):
    actual = file_digest(path) if path.is_file() else None
    return dict(sha256=actual, expected_sha256=expected,
                matches=actual == expected if expected is not None else None)


def bitstream_record(run, program, summary):
    archive = run / "p4-quartus-board"
    streams = sorted((archive / "output_files").glob("*.sof"))
    path = streams[0] if len(streams) == 1 else None
    sums = archive / "SHA256SUMS.txt"
    expected = None
    if path and sums.is_file():
        matches = []
        for line in sums.read_text(encoding="utf-8-sig").splitlines():
            parts = line.split(maxsplit=1)
            if (len(parts) == 2 and re.fullmatch(r"[a-fA-F0-9]{64}", parts[0])
                    and parts[1].replace("\\", "/").removeprefix("*") in {path.name, f"output_files/{path.name}"}):
                matches.append(parts[0].lower())
        if len(matches) == 1:
            expected = matches[0]
    info = evidence_hash(path, expected) if path else evidence_hash(archive / "missing.sof")
    programmed = (program.get("sof") or {}).get("sha256")
    finalized = summary.get("sof_sha256")
    conflict = any(value != info["sha256"] for value in (programmed, finalized) if value is not None)
    info.update(path=str(path) if path else None, programmed_sha256=programmed, finalized_sha256=finalized,
                verified=info["matches"] is True and not conflict)
    return info


def gate_summary(gate):
    first = gate.get("first_differences", gate.get("first_failing", gate.get("first")))
    if isinstance(first, list):
        first = next(iter(first), None)
    return dict(status=gate.get("status"), max_abs_error=gate.get("max_abs_error"),
                mismatches=gate.get("violations", gate.get("mismatches")),
                compared=gate.get("values", gate.get("compared")), first_failing_sample=first)


def candidate_report(run, case, summary, comparison_path, fallback_contract):
    diagnostics = []

    def artifact(path):
        try:
            return optional_json(path)
        except (ValueError, OSError) as exc:
            diagnostics.append(f"{path.name}: {exc}")
            return {}

    contract = localize_path(case["contract_path"]) if case.get("contract_path") else run / "deployment.yaml"
    if not contract.is_absolute():
        contract = ROOT / contract
    if not contract.is_file() or ("contract_path" not in case and summary.get("configuration_sha256")
                                  and fallback_contract.is_file()
                                  and file_digest(fallback_contract) == summary["configuration_sha256"]):
        contract = fallback_contract
    cfg = read_contract(contract)
    result = artifact(run / "candidate-result.json")
    g1 = artifact(run / "g1/reference.json")
    g2_path = run / "evidence/g2-official/fixed-reference.json"
    if not g2_path.is_file():
        g2_path = run / "g2/fixed-reference.json"
    g2 = artifact(g2_path)
    g3 = artifact(run / "evidence/g3-evidence.json")
    q = artifact(run / "evidence/quartus.json")
    program = artifact(run / "hardware-program/summary.json")
    g4 = artifact(run / "hardware-uart-g4/g4-audit.json")
    sweep = g4.get("full_sweep") or {}
    bitstream = bitstream_record(run, program, summary)
    hashes = {}
    paths = {
        "deployment.yaml": (contract, summary.get("configuration_sha256")),
        "g1/reference.npy": (run / "g1/reference.npy", g1.get("reference")),
        "g2/fixed-reference.json": (g2_path, None),
        "g2/g2-codes.json": (g2_path.with_name("g2-codes.json"),
                              ((g3.get("inputs") or {}).get("g2_codes") or {}).get("sha256")),
        "hardware-uart-g4/events.jsonl": (run / "hardware-uart-g4/events.jsonl", sweep.get("events_jsonl_sha256")),
        "hardware-program/summary.json": (run / "hardware-program/summary.json",
                                         ((g4.get("provenance") or {}).get("program_summary") or {}).get("sha256")),
        "comparison.json": (comparison_path, None),
    }
    for name in ("candidate-result.json", "candidate-plan.json", "g1/reference.json", "evidence/g3-evidence.json",
                 "evidence/quartus.json", "hardware-uart-g4/g4-audit.json", "p4-quartus-board/SHA256SUMS.txt",
                 "p4-quartus-board/io-scope.json"):
        paths[name] = (run / name, None)
    for kind in ("fit", "sta", "pin"):
        archive = run / "p4-quartus-board/output_files"
        for path in sorted(archive.glob(f"*.{kind}*")):
            paths[path.relative_to(run).as_posix()] = (path, None)
    for name, (path, expected) in paths.items():
        hashes[name] = evidence_hash(path, expected)
        if hashes[name]["matches"] is False:
            diagnostics.append(f"Evidence hash mismatch: {name}")
    integrity_ok = not diagnostics
    if (bitstream["path"] or bitstream["programmed_sha256"]) and not bitstream["verified"]:
        diagnostics.append("Bitstream SHA-256 could not be verified against the run archive")
        integrity_ok = False

    quartus_gates = q.get("gates") or {}
    resource_gate = quartus_gates.get("resources") or {}
    timing_gate = quartus_gates.get("timing") or {}
    fraction, dsp_cap, _ = deployment_limits(cfg.get("constraints") or {})
    archive = run / "p4-quartus-board/output_files"

    def postfit(kind):
        files = sorted(archive.glob(f"*.{kind}.summary")) or sorted(archive.glob(f"*.{kind}.rpt"))
        return "\n".join(file.read_text(encoding="utf-8", errors="replace") for file in files)

    if text := postfit("fit"):
        resource_gate = quartus.parse_fitter_resources(text, max_fraction=fraction, dsp_cap=dsp_cap)
    if text := postfit("sta"):
        timing_gate = quartus.parse_timing_report(text)
    metrics = resource_gate.get("metrics") or {}
    numerical = {pair: gate_summary({}) for pair in NUMERICAL_PAIRS}
    for pair, gate in {
        "G1-G2": g2.get("g1_comparison"),
        "G1-G3": (g3.get("gates") or {}).get("G3_vs_G1"),
        "G2-G3": (g3.get("gates") or {}).get("G3_vs_G2"),
        "G1-G4": (g4.get("gates") or {}).get("G4_vs_G1"),
        "G3-G4": (g4.get("gates") or {}).get("G4_vs_G3"),
    }.items():
        if gate:
            numerical[pair] = gate_summary(gate)
            if gate.get("bit_exact") is True:
                numerical[pair]["max_abs_error"] = 0.0
    saved = artifact(comparison_path) or summary.get("comparison") or {}
    if saved:
        for pair, gate in saved.get("pairs", {}).items():
            if pair in numerical:
                numerical[pair] = gate_summary(dict(gate, status="PASS" if gate["violations"] == 0 else "FAIL"))
    for stage, doc in (("G2", g2), ("G3", g3), ("Quartus", q), ("Program", program), ("G4", g4)):
        if doc and doc.get("status") not in {"PASS", "PASSED", "COMPLETED"}:
            diagnostics.extend(f"{stage}: {reason}" for reason in doc.get("reasons", []))
            if doc.get("error_code"):
                diagnostics.append(f"{stage}: {doc['error_code']}")
    if result.get("failed_stage"):
        diagnostics.append(f"Candidate failed at {result['failed_stage']}")
    stages = {
        "G1": dict(status="PASS" if g1.get("reference") and hashes["g1/reference.npy"]["matches"] is True else None,
                   coverage=None),
        "G2": dict(status=g2.get("status"), coverage=(g2.get("outputs") or {}).get("samples")),
        "G3": dict(status=g3.get("status"), coverage=(g3.get("coverage") or {}).get("simulated_samples")),
        "G4": dict(status=g4.get("status"), coverage=sweep.get("received_samples")),
    }
    clock_ns = cfg.get("clock_period_ns")
    verification = cfg.get("verification") or {}
    requirements = dict(cfg.get("constraints") or {})
    atol, rtol = tolerances(verification) if cfg else (None, None)
    requirements.update(atol=atol, rtol=rtol, samples=verification.get("samples"),
                        clock_mhz=1000 / clock_ns if clock_ns else None)
    requirements.setdefault("resource_fraction_max", 1.0 if cfg else None)
    for key in ("dsp_cap", "max_cycles"):
        requirements.setdefault(key, None)
    uart = {k: sweep.get(k) for k in ("requested_samples", "received_samples", "timeouts", "bad_frames",
                                     "retries", "rtt_ms_median")}
    uart["smoke_indices"] = (g4.get("smoke") or {}).get("indices")
    core = g3.get("cycles") or {}
    adapter = (sweep.get("cycles") or {}).get("max")
    cap, limit = requirements["dsp_cap"], requirements["max_cycles"]
    dsp_used = (metrics.get("dsp") or {}).get("used")
    signoff = dict(
        numerical=numerical["G1-G4"]["status"],
        resource_fraction=resource_gate.get("status"),
        dsp_cap=(dsp_used <= cap if dsp_used is not None else None) if cap is not None else None,
        max_cycles=(max(core["max"], adapter) <= limit if core.get("max") is not None and adapter is not None
                    else None) if limit is not None else None,
        timing=timing_gate.get("status"),
    )
    return dict(id=case["id"], run_dir=str(run), contract=str(contract), board=cfg.get("board"),
                requirements=requirements, model=cfg.get("model"), status=result.get("status") or summary.get("status"),
                hardware_verified=False, evidence_integrity=integrity_ok,
                reported_hardware_verified=g4.get("hardware_verified"), stages=stages, numerical=numerical,
                precision=cfg.get("precision") or case.get("precision"),
                reuse_factor=cfg.get("reuse_factor") or case.get("reuse_factor"),
                layer_reuse_factors=case.get("layer_reuse_factors"), effective_sha256=summary.get("effective_sha256"),
                resources={key: metrics.get(key) for key in ("alm", "m20k", "dsp", "registers")},
                slacks=timing_gate.get("worst_slack_ns"), timing_status=timing_gate.get("status"),
                resource_status=resource_gate.get("status"), core_cycles=core.get("median"),
                core_cycles_max=core.get("max"), adapter_cycles=adapter, signoff=signoff, uart=uart, bitstream=bitstream, evidence_hashes=hashes, diagnostics=diagnostics)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_live_candidate(item, case, deployment, output, g1):
    run = Path(item["run_dir"])
    result = optional_json(run / "candidate-result.json")
    program = optional_json(run / "hardware-program/summary.json")
    g3 = optional_json(run / "evidence/g3-evidence.json")
    g4 = optional_json(run / "hardware-uart-g4/g4-audit.json")
    require(not result or (result.get("status") == "COMPLETED" and result.get("hardware_verified") is True
                           and result.get("stages") == STAGES), "candidate execution is not finalized")
    require(item["board"] == "DE25Nano" and item["evidence_integrity"] and item["bitstream"]["verified"],
            "candidate evidence integrity failed")
    require((g3.get("stability") or {}).get("outputs_bit_identical") is True
            and (g3.get("stability") or {}).get("cycles_identical") is True
            and (g3.get("stability") or {}).get("runs", 0) >= 2,
            "missing RTL repeat stability evidence")
    validate_live_capture(run, item["requirements"]["samples"], program, g4)
    proof = read_json(run / "g1/reference.json")
    fresh_path = run / "g1/reference.npy"
    require(file_digest(fresh_path) == proof["reference"], "candidate G1 reference hash mismatch")
    require(all(file_digest(localize_path(path)) == digest for path, digest in proof["source_sha256"].items()),
            "candidate G1 source hash mismatch")
    fresh = np.load(fresh_path, allow_pickle=False)
    recorded = np.asarray(g1, dtype=np.float64)
    qkeras = (item["model"] or {}).get("frontend") == "qkeras_json_weights"
    require(fresh.shape == recorded.shape and np.isfinite(fresh).all()
            and (np.max(np.abs(fresh - recorded)) < 1e-6 if qkeras
                 else np.allclose(fresh, recorded, atol=1e-7, rtol=1e-7)), "candidate G1 differs from frozen reference")
    with redirect_stdout(io.StringIO()):
        return verify_candidate(case, deployment, output, g1)


def build_report(run):
    run = run.resolve()
    workflow_path = run / "workflow.json"
    workflow = optional_json(workflow_path)
    single = not workflow
    if single:
        result = read_json(run / "candidate-result.json")
        cases = [dict(id=run.name, run_dir=str(run))]
        status = result.get("status")
        verdict = "PASS" if status == "COMPLETED" and result.get("hardware_verified") is True else (
            "FAILED" if status == "FAILED" else "PARTIAL")
        finalized = status == "COMPLETED" and result.get("stages") == STAGES
        deployment = run / "deployment.yaml"
        selected = None
    else:
        require(workflow.get("backend") == "altera", "expected an Altera workflow directory")
        cases = workflow["cases"]
        status = workflow.get("status")
        verdict = "PASS" if status == "PASS" else "FAILED" if status in {"FAIL", "FAILED", "ERROR"} else "PARTIAL"
        finalized = verdict == "PASS" and workflow.get(
            "finalized", bool(list(run.glob("ranking-check-*.json")))
        ) is True
        deployment = localize_path(workflow["deployment"])
        selected = (workflow.get("selection") or {}).get("selected")
    summaries = {item["id"]: item for item in workflow.get("measured", [])}
    candidates, audited = [], []
    diagnostics = list(workflow.get("failures", []))
    for case in cases:
        identifier = case["id"]
        require(re.fullmatch(r"[A-Za-z0-9_.-]+", identifier) and identifier not in {".", ".."},
                "unsafe candidate ID")
        candidate_run = localize_path(case.get("run_dir") or run / "candidates" / identifier)
        candidate_run = (ROOT / candidate_run).resolve()
        comparison = run / identifier / "comparison.json"
        item = candidate_report(candidate_run, case, summaries.get(identifier, {}), comparison, deployment)
        candidates.append(item)
        if ((single and (not finalized or verdict != "PASS"))
                or (not single and identifier not in summaries)):
            continue
        try:
            if single:
                cfg = read_contract(deployment)
                ref_path = resolve_contract_path(deployment.parent, cfg["verification"]["references"])
                g1 = fixed.reference_rows(read_json(ref_path), fixed.output_sample_shape(cfg))
            else:
                proof = read_json(run / "g1/reference.json")
                require(all(file_digest(localize_path(p)) == sha for p, sha in proof["sources"].items()),
                        "workflow G1 source hash mismatch")
                require(file_digest(run / "g1/reference.npy") == proof["reference"], "workflow G1 hash mismatch")
                g1 = np.load(run / "g1/reference.npy", allow_pickle=False).tolist()
            with tempfile.TemporaryDirectory(prefix="deployment-audit-") as directory:
                row = audit_live_candidate(
                    item, {**case, "run_dir": str(candidate_run), "precision": item["precision"]},
                    deployment, Path(directory), g1,
                )
            if not single:
                saved = summaries[identifier]
                require(all(row.get(key) == value for key, value in saved.items()), "finalized measurement changed")
                require(read_json(comparison) == row["comparison"], "archived numerical comparison changed")
            item["hardware_verified"] = True
            item["stages"]["G1"]["coverage"] = len(g1)
            item["effective_sha256"] = row["effective_sha256"]
            item["core_cycles"] = row["core_cycles"]
            item["adapter_cycles"] = row["adapter_cycles"]
            item["numerical"] = {key: gate_summary(dict(gate, status="PASS" if not gate["violations"] else "FAIL"))
                                 for key, gate in row["comparison"]["pairs"].items()}
            audited.append(row)
        except (ValueError, OSError, KeyError, TypeError, StopIteration, fixed.FixedReferenceError) as exc:
            item["diagnostics"].append(str(exc))

    distinct = {row["effective_sha256"] for row in audited}
    verified = finalized and (bool(audited) if single else len(distinct) >= 2)
    if verified and not single:
        try:
            require(workflow.get("hardware_verified", True) is True, "workflow hardware verification flag is false")
            ranking = read_json(run / "odatix-ranking.json")
            ranking_input = read_json(run / "ranking-input.json")
            require(len(ranking_input) == len(audited)
                    and all(any(row["id"] == saved["id"] and all(row.get(k) == v for k, v in saved.items())
                                for row in audited) for saved in ranking_input),
                    "Pareto ranking input differs from audited candidates")
            require(ranking["input_sha256"] == file_digest(run / "ranking-input.json")
                    and ranking["odatix_version"] == "4.0.0"
                    and ranking["method"] == "odatix.dse.objectives.non_dominated_sort"
                    and ranking["costs"] == [[row["adapter_cycles"], row["resources"]["dsp"]] for row in ranking_input],
                    "Pareto ranking provenance changed")
            checks = sorted(run.glob("ranking-check-*.json"))
            require(bool(checks), "missing independent Pareto finalization")
            check = read_json(checks[-1])
            require(all(ranking[key] == check[key] for key in ("fronts", "costs", "input_sha256",
                                                              "method", "odatix_version")),
                    "independently finalized Pareto ranking differs")
            require(choose(audited, ranking["fronts"]) == workflow["selection"], "Pareto selection changed")
        except (ValueError, OSError, KeyError, TypeError) as exc:
            diagnostics.append(dict(error=str(exc)))
            verified = False
    if verdict == "PASS" and not verified:
        verdict = "FAILED" if finalized else "PARTIAL"
    if single and verified:
        selected = candidates[0]["id"]
    if not verified:
        selected = None
    report_hashes = {name: evidence_hash(run / name) for name in (
        "workflow.json", "ranking-input.json", "odatix-ranking.json", "g1/reference.json"
    )} if not single else {}
    if workflow.get("error"):
        diagnostics.append(dict(error=workflow["error"]))
    requirements = read_contract(deployment)
    verification = requirements.get("verification") or {}
    requested = dict(requirements.get("constraints") or {})
    if requirements:
        requested.setdefault("resource_fraction_max", 1.0)
    requested.update(atol=verification.get("atol", 0.001 if requirements else None),
                     rtol=verification.get("rtol", 0.001 if requirements else None),
                     samples=verification.get("samples"),
                     clock_mhz=1000 / requirements["clock_period_ns"] if requirements.get("clock_period_ns") else None)
    for key in ("resource_fraction_max", "dsp_cap", "max_cycles"):
        requested.setdefault(key, None)
    return dict(schema_version=1, run_dir=str(run), kind="candidate" if single else "workflow",
                source_status=status, verdict=verdict, finalized=finalized, hardware_verified=verified,
                requirements=requested, candidates=candidates, selected=selected,
                pareto=workflow.get("selection") if verified else None, diagnostics=diagnostics,
                screening=workflow.get("screening", []), evidence_hashes=report_hashes)


def markdown(report):
    def cell(value):
        if value is None:
            return "unknown"
        if isinstance(value, (dict, list, bool)):
            value = json.dumps(value, ensure_ascii=False)
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = ["# FPGA Deployment Report / 部署报告", "", "## Summary & Verdict / 摘要与结论", "",
             f"- Verdict / 结论 **{report['verdict']}**",
             f"- Live hardware verified / 实板验证 {cell(report['hardware_verified'])}",
             f"- Selected candidate / 入选候选 {cell(report['selected'])}", "",
             "## User Requirements vs Measured Signoff / 需求与签核", "",
             "| Requirement / 需求 | Limit / 限制 |", "|---|---|"]
    lines += [f"| {key} | {cell(value)} |" for key, value in report["requirements"].items()]
    lines += ["", "## Pareto Candidates / 帕累托候选", "",
              "| Candidate | Precision | Reuse | G4 live | Timing | Resources | Core max cycles | Adapter max cycles |",
              "|---|---|---:|---|---|---|---:|---:|"]
    for item in report["candidates"]:
        fields = ("id", "precision", "reuse_factor", "hardware_verified", "timing_status",
                  "resource_status", "core_cycles_max", "adapter_cycles")
        lines.append("| " + " | ".join(cell(item[key]) for key in fields) + " |")
    for item in report["candidates"]:
        lines += ["", f"### {item['id']}", "", "#### G1 / G2 / G3 / G4 Numerical Comparison / 四级数值比对", "",
                  "| Level | Status | Samples |", "|---|---|---:|"]
        lines += [f"| {level} | {cell(info['status'])} | {cell(info['coverage'])} |"
                  for level, info in item["stages"].items()]
        lines += ["", "| Pair | Status | Max absolute error | Mismatches | First failing sample |",
                  "|---|---|---:|---:|---|"]
        lines += [f"| {key} | {cell(v['status'])} | {cell(v['max_abs_error'])} | {cell(v['mismatches'])} | "
                  f"{cell(v['first_failing_sample'])} |" for key, v in item["numerical"].items()]
        lines += ["", "#### Post-Fit Timing, Resources & Latency / 布局布线后时序、资源与延迟", "",
                  f"- ALM / M20K / DSP / Registers {cell(item['resources'])}",
                  f"- Setup / Hold / Removal / Recovery slack (ns) {cell(item['slacks'])}",
                  f"- Core median / maximum, adapter maximum cycles {cell(item['core_cycles'])} / "
                  f"{cell(item['core_cycles_max'])}, {cell(item['adapter_cycles'])}", "",
                  "#### UART Health / 串口状态", "", f"- {cell(item['uart'])}", "",
                  "#### Bitstream & Evidence SHA-256 / 位流与证据哈希", "",
                  f"- .sof {cell(item['bitstream']['sha256'])}",
                  f"- Archive SHA-256 {cell(item['bitstream']['expected_sha256'])}",
                  f"- Archive hash verified {cell(item['bitstream']['verified'])}", "",
                  "| Evidence | SHA-256 | Expected | Match |", "|---|---|---|---|"]
        lines += [f"| {key} | {cell(v['sha256'])} | {cell(v['expected_sha256'])} | {cell(v['matches'])} |"
                  for key, v in item["evidence_hashes"].items()]
        if item["diagnostics"]:
            lines += ["", "#### Failure Diagnostics / 失败诊断", "",
                      *(f"- {cell(msg)}" for msg in item["diagnostics"])]
    if report["diagnostics"]:
        lines += ["", "## Workflow Diagnostics / 工作流诊断", "",
                  *(f"- {cell(msg)}" for msg in report["diagnostics"])]
    return "\n".join(lines) + "\n"


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--record-memory", action="store_true")
    cli.add_argument("--memory-dir", type=Path)
    args = cli.parse_args(argv)
    try:
        report = build_report(args.run)
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output / "deployment-report.json", report)
        (args.output / "deployment-report.md").write_text(markdown(report), encoding="utf-8")
        if args.record_memory:
            require(report["finalized"] and report["verdict"] == "PASS" and report["hardware_verified"],
                    "memory recording requires finalized live-hardware PASS evidence")
            command = [sys.executable, str(MEMORY_WRITER), "--run", str(args.run)]
            if args.memory_dir:
                command += ["--out-dir", str(args.memory_dir)]
            return subprocess.run(command, check=False).returncode
    except (ValueError, OSError, KeyError, TypeError, yaml.YAMLError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
