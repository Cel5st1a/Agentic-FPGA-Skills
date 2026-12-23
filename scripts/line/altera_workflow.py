"""Local, read-only Altera evidence audit and native Odatix selection."""

import csv
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import fields
from pathlib import Path, PurePosixPath

import numpy as np
import yaml
from odatix_batch import file_digest, read_json, write_json
from run_altera_candidate import STAGES, deployment_limits, measured_core_max, require_cycle_limit
from workflow_verify import choose, compare_levels, tolerances

SKILLS = Path(__file__).resolve().parents[2]
ROOT = SKILLS.parents[1]
sys.path.insert(0, str(SKILLS / "board-host-io/scripts"))
import board_facts  # noqa: E402
import host_geometry  # noqa: E402
import protocol  # noqa: E402


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fixed = load_script("altera_fixed_auditor", SKILLS / "altera-hls-convert/scripts/fixed_reference.py")
quartus = load_script("altera_quartus_auditor", SKILLS / "quartus-manager/scripts/run_quartus.py")


def localize_path(value):
    text = str(value)
    match = re.match(r"^/mnt/([a-zA-Z])/(.*)$", text)
    if os.name == "nt" and match:
        return Path(f"{match[1].upper()}:/{match[2]}")
    return Path(text)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def resolve_contract_path(base: Path, raw: str) -> Path:
    path = localize_path(raw)
    return (path if path.is_absolute() else base / path).resolve()


def owned_path(value, run):
    path = localize_path(value)
    if not path.is_absolute():
        path = run / path
    if not path.exists():
        parts = str(value).replace("\\", "/").split("/")
        if run.name in parts:
            path = run.joinpath(*parts[parts.index(run.name) + 1:])
    if not path.resolve().is_relative_to(run.resolve()):
        raise ValueError("source outside candidate run")
    return path


def wsl_path(value):
    text = str(value).replace("\\", "/")
    return f"/mnt/{text[0].lower()}/{text[3:]}" if re.match(r"^[A-Za-z]:/", text) else text


def native_ranking(runtime, source, destination):
    executable = runtime.get("odatix_python")
    if not executable:
        executable = str(PurePosixPath(runtime["odatix"]).with_name("python")) if str(
            runtime["odatix"]
        ).startswith("/") else str(Path(runtime["odatix"]).with_name(
            "python.exe" if os.name == "nt" else "python"))
    arguments = [str(Path(__file__).with_name("run_workflow.py")), "--native-rank",
                 str(source), str(destination)]
    if os.name == "nt" and executable.startswith("/"):
        command = ["wsl", "-d", runtime.get("eda_host_wsl", {}).get("distro", "Ubuntu-24.04"),
                   "--", executable, *map(wsl_path, arguments)]
    else:
        command = [executable, *arguments]
    lock = Path(runtime.get("single_eda_lock_file", source.parent / ".eda.lock"))
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("x"):
        pass
    try:
        env = os.environ.copy()
        env.update(runtime.get("env", {}))
        subprocess.run(command, check=True, env=env, capture_output=True)
    finally:
        lock.unlink()
    return read_json(destination)


def reference_paths(deployment, cfg):
    model = cfg["model"]
    return [resolve_contract_path(deployment.parent, model["path"]), *[
        resolve_contract_path(deployment.parent, p) for p in model.get("associated_files", [])]]


def qkeras_g1(run, deployment, cfg, frozen):
    inputs = resolve_contract_path(deployment.parent, cfg["verification"]["inputs"])
    reference = resolve_contract_path(deployment.parent, cfg["verification"]["references"])
    sources = [*reference_paths(deployment, cfg), inputs, reference]
    proof = read_json(run / "g1/reference.json")
    hashes = {localize_path(path).resolve(): digest for path, digest in proof["source_sha256"].items()}
    _require(hashes == {path: file_digest(path) for path in sources}, "QKeras G1 sources changed")
    array, rows = run / "g1/reference.npy", run / "g1/reference-output.json"
    _require(file_digest(array) == proof["reference"] and file_digest(rows) == proof["reference_json_sha256"],
             "QKeras G1 output changed")
    fresh = np.load(array, allow_pickle=False)
    original = np.asarray(frozen, dtype=np.float64)
    _require(fresh.shape == original.shape and np.isfinite(fresh).all()
             and np.array_equal(fresh, read_json(rows)), "invalid QKeras G1 shape or values")
    error = float(np.max(np.abs(fresh - original)))
    _require(error < 1e-6 and error == proof["frozen_max_abs_error"], "QKeras G1 differs from the frozen output")
    return fresh.tolist(), file_digest(rows)


def effective_firmware(run):
    firmware = sorted((run / "p2-convert").rglob("firmware"))
    if len(firmware) != 1:
        raise ValueError("candidate must have one emitted firmware directory")
    files = sorted(p for p in firmware[0].rglob("*") if p.is_file())
    if not files:
        raise ValueError("empty firmware")
    effective = hashlib.sha256("\n".join(
        f"{p.relative_to(firmware[0]).as_posix()}:{file_digest(p)}" for p in files
    ).encode()).hexdigest()
    return effective, firmware[0]


def validate_live_capture(run, samples, program, g4):
    """Bind current programming and UART evidence before trusting live flags."""
    _require(program.get("jtag_mode") == "volatile_sof_only"
             and (program.get("sof") or {}).get("sha256_verified") is True
             and (program.get("program") or {}).get("dry_run") is False,
             "missing live volatile JTAG proof")
    sweep = g4.get("full_sweep") or {}
    _require(type(samples) is int and samples > 0
             and g4.get("status") == "PASSED" and g4.get("hardware_verified") is True
             and g4.get("numerical_verdict") == "G4_PASSED"
             and g4.get("port") and g4["port"] != "injected_exchange"
             and (g4.get("gates", {}).get("G4_vs_G3") or {}).get("bit_exact") is True
             and (g4.get("smoke") or {}).get("status") == "PASS"
             and sweep.get("received_samples") == sweep.get("requested_samples") == samples
             and all(sweep.get(key) == 0 for key in ("timeouts", "bad_frames", "retries"))
             and file_digest(run / "hardware-uart-g4/events.jsonl") == sweep.get("events_jsonl_sha256")
             and file_digest(run / "hardware-program/summary.json") ==
             ((g4.get("provenance") or {}).get("program_summary") or {}).get("sha256"),
             "missing full live UART proof")


def verify_candidate(case, deployment, output, g1, audit=False):
    requested = deployment
    if case.get("contract_path"):
        candidate_contract = localize_path(case["contract_path"])
        deployment = candidate_contract if candidate_contract.is_absolute() else ROOT / candidate_contract
    cfg = yaml.safe_load(deployment.read_text(encoding="utf-8-sig"))
    run = localize_path(case["run_dir"])
    if not run.is_absolute():
        run = ROOT / run
    run = run.resolve()
    precision = case["precision"]
    folder = output / case["id"]
    effective, generated = effective_firmware(run)
    inputs_path = resolve_contract_path(deployment.parent, cfg["verification"]["inputs"])
    inputs = read_json(inputs_path)
    verification = cfg["verification"]
    count = verification["samples"]
    if requested != deployment and case.get("require_live_capture"):
        base = yaml.safe_load(requested.read_text(encoding="utf-8-sig"))
        original = base["verification"]
        _require(tolerances(verification) == tolerances(original) and count == original["samples"]
                 and deployment_limits(cfg.get("constraints") or {}) == deployment_limits(base.get("constraints") or {})
                 and file_digest(inputs_path) == file_digest(resolve_contract_path(requested.parent, original["inputs"]))
                 and [file_digest(path) for path in reference_paths(deployment, cfg)] ==
                 [file_digest(path) for path in reference_paths(requested, base)],
                 "candidate contract changed the workflow requirements or data")
    atol, rtol = tolerances(verification)
    saved = read_json(folder / "four-levels.json") if audit else None
    is_qkeras = cfg["model"]["frontend"] == "qkeras_json_weights"
    try:
        g2dir = run / "evidence/g2-official"
        if not g2dir.exists():
            g2dir = run / "g2"
        summary = read_json(g2dir / "fixed-reference.json")
        codes_doc = read_json(g2dir / "g2-codes.json")
        fmt = codes_doc["format"]
        lut = summary.get("sigmoid_lut")
        softmax = summary.get("softmax_lut")
        if is_qkeras:
            g1, g1_digest = qkeras_g1(run, deployment, cfg, g1)
            if summary["g1_comparison"]["reference"]["sha256"] != g1_digest or not softmax:
                raise ValueError("QKeras G2 requires fresh G1 and stable Softmax evidence")
            patcher = load_script("altera_oneapi_lut_auditor",
                                  SKILLS / "altera-hls-convert/scripts/patch_oneapi_project.py")
            tables = patcher.stable_softmax_tables(generated, (generated / "defines.h").read_text(encoding="utf-8"))
            if not tables or any(
                f"[{softmax['table_size']}]" not in expected or path.read_bytes() != expected.encode()
                for path, expected in tables.items()
            ):
                raise ValueError("generated QKeras Softmax LUT differs from the stable table geometry")
        with tempfile.TemporaryDirectory(prefix="g2-", dir=output) as temporary:
            target = Path(temporary) / "recomputed"
            g1path = Path(temporary) / "g1.json"
            write_json(g1path, g1)
            arguments = ["--inputs", str(inputs_path), "--output", str(target),
                         "--precision", precision, "--rounding", fmt["rounding"],
                         "--dense-rescale", summary["quantization"].get("dense_rescale", "trunc_zero"),
                         "--g1-reference", str(g1path), "--expected-samples", str(count),
                         "--deployment", str(deployment), "--atol", str(atol), "--rtol", str(rtol)]
            for layer, text in summary["quantization"].get("per_layer_override", {}).items():
                arguments += ["--layer-precision", f"{layer}={text}"]
            models = reference_paths(deployment, cfg)
            if cfg["model"]["frontend"] == "onnx":
                arguments += ["--onnx-model", str(models[0])]
            elif cfg["model"]["frontend"] == "keras_archive":
                arguments += ["--keras-archive", str(models[0])]
            elif cfg["model"]["frontend"] == "keras_h5":
                if len(models) != 1:
                    raise ValueError("keras_h5 requires one model file")
                arguments += ["--keras-h5", str(models[0])]
            else:
                arguments += ["--model-json", str(models[0]), "--weights-h5", str(models[1])]
            if softmax:
                if softmax != codes_doc.get("softmax_lut"):
                    raise ValueError("G2 Softmax LUT metadata differs between artifacts")
                if not is_qkeras:
                    arguments += ["--softmax-table-size", str(softmax["table_size"]),
                                  "--softmax-exp-table-precision", softmax["exp_table_t"],
                                  "--softmax-inv-table-precision", softmax["inv_table_t"],
                                  "--softmax-implementation", softmax["implementation"]]
            if lut:
                arguments += ["--sigmoid-mode", lut["mode"], "--sigmoid-lut-depth", str(lut["depth"]),
                              "--sigmoid-range=" + ",".join(map(str, lut["range"])),
                              "--sigmoid-table-precision", lut["table_format"]["text"]]
                if lut.get("source", "").startswith("provided:"):
                    table = owned_path(lut["source"].removeprefix("provided:"), run)
                    arguments += ["--lut-table", str(table)]
            if fixed.main(arguments):
                raise ValueError("independent fixed reference failed")
            recomputed = read_json(target / "fixed-reference.json")
        metadata = ["elu_lut", "softsign_lut"]
        if is_qkeras:
            metadata.extend(("softmax_lut", "qkeras_quantizers"))
        for key in metadata:
            if not (summary.get(key) == codes_doc.get(key) == recomputed.get(key)):
                raise ValueError(f"G2 {key} metadata differs from the deployment replay")
        g2 = recomputed["outputs"]["values"]
        codes = recomputed["outputs"]["codes"]
        if (codes != codes_doc["codes"] or codes != summary["outputs"]["codes"] or len(codes) != count
                or codes_doc["samples"] != count or codes_doc["columns"] != len(codes[0])
                or summary["status"] != "PASS"
                or summary["g1_comparison"]["status"] != "PASS"
                or recomputed["g1_comparison"]["status"] != "PASS"
                or abs(summary["g1_comparison"]["max_abs_error"] -
                       recomputed["g1_comparison"]["max_abs_error"]) > 1e-9
                or (saved and saved["G2"] != g2)):
            raise ValueError("saved G2 differs from raw model")
    except (ValueError, KeyError, OSError) as exc:
        raise ValueError(f"G2_FORGED_SUMMARY: {exc}") from exc
    try:
        doc = read_json(run / "evidence/g3-evidence.json")
        gate = doc["license"].get("gate", doc["license"])
        _require(doc["status"] == "PASSED" and doc["numerical_verdict"] == "G3_PASSED", 'evidence integrity check failed')
        _require(gate["method"] == "real_rtl_simulation", 'evidence integrity check failed')
        _require(gate.get("accepted", True) and not gate.get("version_query_used", False), 'evidence integrity check failed')
        _require(doc["inputs"]["g2_codes"]["sha256"] == file_digest(g2dir / "g2-codes.json"), 'evidence integrity check failed')
        if is_qkeras:
            _require(doc["inputs"]["g1_reference"]["sha256"] == g1_digest, "G3 QKeras G1 source changed")
        rtl = owned_path(doc["rtl"]["dir"], run)
        _require(doc["rtl"]["files"], 'evidence integrity check failed')
        for name, digest in doc["rtl"]["files"].items():
            _require(file_digest(owned_path(rtl / name, run)) == digest, 'evidence integrity check failed')
        if "batches" in doc:
            from run_altera_candidate import read_g3_batch_codes

            g3codes = read_g3_batch_codes(run, doc["batches"])
        else:
            # Earlier evidence can predate the batch inventory.
            raw = run / "p3-sim-questa/batch-01/outputs.codes"
            g3codes = np.loadtxt(raw, dtype=np.int64, ndmin=2).tolist() if raw.exists() else read_json(
                run / "evidence/g3-codes.json")["codes"]
        _require(g3codes == codes, 'evidence integrity check failed')
    except (AssertionError, ValueError, KeyError, OSError) as exc:
        raise ValueError(f"G3_SOURCE_REPLACED: {exc}") from exc
    qdir = run / "p4-quartus-board"
    if cfg.get("clock_period_ns") != 10.0:
        raise ValueError("100 MHz deployment contract required")
    def report_text(kind):
        paths = sorted((qdir / "output_files").glob(f"*.{kind}.summary"))
        return "\n".join(p.read_text() for p in (paths or sorted(
            (qdir / "output_files").glob(f"*.{kind}.rpt"))))
    timing = quartus.parse_timing_report(report_text("sta"))
    fraction, dsp_cap, max_cycles = deployment_limits(cfg.get("constraints") or {})
    resources = quartus.parse_fitter_resources(
        report_text("fit"),
        max_fraction=fraction, dsp_cap=dsp_cap,
        dsp_total_expected=376,
    )
    profile = resolve_contract_path(deployment.parent, cfg.get("board_profile", SKILLS / "board-profiles/DE25Nano/board_profile.yaml"))
    _, facts = board_facts.load_profile(profile)
    pin = next((qdir / "output_files").glob("*.pin"))
    pinout = quartus.audit_pinout(pin.read_text(), facts)
    _require(not resources["violations"], "; ".join(resources["violations"]))
    _require(timing["status"] == resources["status"] == pinout["status"] == "PASS", 'evidence integrity check failed')
    scope = read_json(qdir / "io-scope.json")
    _require(scope["status"] == "PASS" and scope["part"] == facts.part, 'evidence integrity check failed')
    sof = next((qdir / "output_files").glob("*.sof"))
    sof_sha = file_digest(sof)
    _require(any(line.split()[0] == sof_sha and line.split()[-1].lstrip("*").endswith(sof.name)
               for line in (qdir / "SHA256SUMS.txt").read_text().splitlines() if line.strip()), 'evidence integrity check failed')
    try:
        program = read_json(run / "hardware-program/summary.json")
        _require(program["status"] == "PASSED" and program["flash_write_allowed"] is False, 'evidence integrity check failed')
        _require(program["sof"]["sha256"] == sof_sha, 'evidence integrity check failed')
        g4doc = read_json(run / "hardware-uart-g4/g4-audit.json")
        _require(g4doc["status"] == "PASSED" and g4doc["hardware_verified"] is True, 'evidence integrity check failed')
        if case.get("require_live_capture"):
            validate_live_capture(run, count, program, g4doc)
        if is_qkeras:
            _require(g4doc["provenance"]["g1_reference"]["sha256"] == g1_digest, "G4 QKeras G1 source changed")
        geometry = host_geometry.Geometry(**{f.name: g4doc["host_geometry"][f.name]
                                             for f in fields(host_geometry.Geometry)})
        sample_shape = tuple(recomputed["model"]["input_shape"])
        declared_shape = cfg["model"].get("input_shape")
        _require(declared_shape is None or tuple(declared_shape) == (count, *sample_shape),
                 'deployment input shape differs from the recomputed model')
        inputs = fixed._as_rows(inputs, sample_shape=sample_shape)
        _require(len(inputs[0]) == geometry.in_elements, 'transport input width differs from model')
        if len(sample_shape) > 1:
            from run_altera_candidate import flat_input_bytes

            archive = read_json(run / "candidate-plan.json")["transport_inputs"]
            flat = run / "inputs.flat.json"
            _require(archive["path"] == flat.name and archive["sample_shape"] == list(sample_shape)
                     and archive["sha256"] == file_digest(flat) and flat.read_bytes() == flat_input_bytes(inputs),
                     'archived transport inputs differ from model sample order or hash')
        events = [json.loads(line) for line in (run / "hardware-uart-g4/events.jsonl").read_text().splitlines()]
        _require(len(events) == count == len(inputs), 'evidence integrity check failed')
        g4, cycles = [], []
        for index, event in enumerate(events):
            _require(event["sample"] == index, 'evidence integrity check failed')
            _require(bytes.fromhex(event["request_hex"]) == protocol.encode_request(inputs[index], event["sequence"], geometry), 'evidence integrity check failed')
            ticks, values = protocol.decode_response(bytes.fromhex(event["response_hex"]), event["sequence"], geometry)
            _require(ticks == event["cycles"] and values == event["values"], 'evidence integrity check failed')
            _require([round(v * fmt["scale"]) for v in values] == codes[index] == event["codes"], 'evidence integrity check failed')
            g4.append(values)
            cycles.append(ticks)
        gates = g4doc.get("gates", {})
        if "G4_vs_G1" in gates:
            actual = fixed.compare_with_g1(g4, g1, atol=atol, rtol=rtol)
            _require(gates["G4_vs_G1"]["values"] == actual["values"], 'evidence integrity check failed')
            _require(gates["G4_vs_G1"]["violations"] == actual["violations"], 'evidence integrity check failed')
            _require(abs(gates["G4_vs_G1"]["max_abs_error"] - actual["max_abs_error"]) <= 1e-9, 'evidence integrity check failed')
        if saved:
            _require(saved["G4"] == g4, 'evidence integrity check failed')
    except (AssertionError, ValueError, KeyError, OSError, fixed.FixedReferenceError) as exc:
        raise ValueError(f"G4_SHORTENED_SUMMARY: {exc}") from exc
    levels = {"G1": g1, "G2": g2, "G3": g2, "G4": g4}
    if max_cycles is not None:
        require_cycle_limit(max_cycles, core_cycles=measured_core_max(run, doc), adapter_cycles=max(cycles))
    comparison = compare_levels(levels, atol=atol, rtol=rtol)
    if not comparison["pass"]:
        raise ValueError("four-level tolerance failed")
    if audit and (saved != levels or read_json(folder / "comparison.json") != comparison):
        raise ValueError("four-level values differ from raw evidence")
    if not audit:
        folder.mkdir()
        write_json(folder / "four-levels.json", levels)
        write_json(folder / "comparison.json", comparison)
        with (folder / "four-values.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sample", "output", *levels])
            for i, row in enumerate(g1):
                for j in range(len(row)):
                    writer.writerow([i, j, *(levels[k][i][j] for k in levels)])
    slacks = timing["worst_slack_ns"]
    used = {k: v["used"] for k, v in resources["metrics"].items()}
    core_cyc = (doc.get("cycles") or {}).get("median", doc.get("core_cycles"))
    if isinstance(core_cyc, float) and core_cyc.is_integer():
        core_cyc = int(core_cyc)
    return dict(id=case["id"], effective_sha256=effective, configuration_sha256=file_digest(deployment),
                hardware_verified=True, sof_sha256=sof_sha, resources={**used, "reg": used.get("registers"), "lut": used["alm"]}, clock_mhz=100, physical_pass=True,
                wns_ns=slacks["setup"], whs_ns=slacks["hold"], slacks=slacks,
                adapter_cycles=max(cycles), core_cycles=core_cyc,
                comparison=comparison, max_abs_error=recomputed["g1_comparison"]["max_abs_error"])


def finalize_altera_workflow(output):
    output = Path(output)
    state = read_json(output / "workflow.json")
    deployment = Path(state["deployment"])
    proof = read_json(output / "g1/reference.json")
    for path, digest in proof["sources"].items():
        if file_digest(Path(path)) != digest:
            raise ValueError("G1 source changed")
    if file_digest(output / "g1/reference.npy") != proof["reference"]:
        raise ValueError("G1 reference changed")
    g1 = np.load(output / "g1/reference.npy", allow_pickle=False).tolist()
    accepted = state.get("accepted_candidates")
    cases = [c for c in state["cases"] if accepted is None or c["id"] in accepted]
    rows = [verify_candidate(c, deployment, output, g1, audit=True) for c in cases]
    if len({r["effective_sha256"] for r in rows}) < 2:
        raise ValueError("two distinct effective arithmetic candidates required")
    ranked = read_json(output / "ranking-input.json")
    # Old rankings predate the explicit hardware and bitstream fields.
    legacy_rows = [{k: v for k, v in row.items() if k not in {"hardware_verified", "sof_sha256"}}
                   for row in rows]
    if ranked != rows and (accepted is not None or ranked != legacy_rows):
        raise ValueError("ODATIX_FRONTIER_TAMPERED: ranking input changed")
    number = len(list(output.glob("ranking-check-*.json"))) + 1
    fresh = native_ranking(state["runtime"], output / "ranking-input.json", output / f"ranking-check-{number:02}.json")
    original = read_json(output / "odatix-ranking.json")
    if any(fresh[k] != original[k] for k in ("fronts", "costs", "input_sha256", "method", "odatix_version")):
        raise ValueError("ODATIX_FRONTIER_TAMPERED: native frontier changed")
    state.update(status="PASS", finalized=True, hardware_verified=True,
                 measured=rows, selection=choose(rows, fresh["fronts"]))
    write_json(output / "workflow.json", state)
    lines = ["# DE25-Nano Rev. B @ 100 MHz", "",
             "|候选|DSP /188|DSP /376|ALM /46800|Reg|M20K /358|Core cycles|Adapter cycles|Setup/Hold/Removal/Recovery ns|Max error|",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        u = r["resources"]
        lines.append(f"|{r['id']}|{u['dsp']}/188|{u['dsp']}/376|{u['alm']}/46800|{u.get('reg')}|{u['m20k']}/358|{r['core_cycles']}|{r['adapter_cycles']}|{r['slacks']}|{r['max_abs_error']}|")
    lines += ["", "历史同频参考（非本轮测量）：", "",
              "|平台 @100 MHz|cycles|us|max error|DSP|", "|---|---|---|---|---|",
              "|AX7A200B|12|0.12|0.0002982|unknown|",
              "|Tang Mega 138K|1092|10.92|0.0004754|2/298|"]
    (output / "REPORT.zh-CN.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return state


def freeze_workflow_reference(deployment, cfg, output):
    reference = resolve_contract_path(
        deployment.parent, cfg["verification"].get("references", "verification/original-python-output.json")
    )
    g1 = np.asarray(fixed.reference_rows(read_json(reference), fixed.output_sample_shape(cfg)), dtype=float)
    (output / "g1").mkdir()
    np.save(output / "g1/reference.npy", g1, allow_pickle=False)
    sources = [*reference_paths(deployment, cfg), reference,
               resolve_contract_path(deployment.parent, cfg["verification"]["inputs"])]
    write_json(output / "g1/reference.json", dict(
        sources={str(p.resolve()): file_digest(p) for p in sources},
        reference=file_digest(output / "g1/reference.npy")))
    return g1.tolist()


def run_altera_workflow(deployment, cases, runtime, output, *, execute=False, candidate_runner=None):
    deployment, output = Path(deployment).resolve(), Path(output).resolve()
    cfg = yaml.safe_load(deployment.read_text(encoding="utf-8-sig"))
    candidates = read_json(cases)
    output.mkdir(parents=True, exist_ok=False)
    state = dict(backend="altera", status="RUNNING", deployment=str(deployment),
                 measured=[], failures=[], screening=[], runtime=read_json(runtime), cases=candidates,
                 finalized=False, hardware_verified=False)
    state_path = output / "workflow.json"
    write_json(state_path, state)
    board_lock = Path(state["runtime"].get(
        "bench_lock_file", str(state["runtime"].get("single_eda_lock_file", output / ".eda.lock")) + ".bench"
    ))

    def fail(case, phase, exc):
        state["failures"].append(dict(candidate=case["id"], phase=phase, error=str(exc)))
        write_json(state_path, state)

    def invoke(case, stages):
        run = Path(case["run_dir"])
        arguments = ["--deployment", str(deployment), "--runtime", str(Path(runtime).resolve()),
                     "--run-dir", str(run), "--precision", case["precision"],
                     "--reuse-factor", str(case["reuse_factor"]), "--stages", ",".join(stages)]
        for name, value in sorted(case.get("layer_reuse_factors", {}).items()):
            arguments += ["--layer-rf", f"{name}={value}"]
        if run.exists():
            arguments += ["--resume"]
        code = candidate_runner(arguments)
        if code:
            progress = run / "candidate-result.json"
            result = read_json(progress) if progress.is_file() else {}
            stage = result.get("failed_stage") or "planning"
            details = f": {result['error']}" if result.get("error") else ""
            raise ValueError(f"candidate {case['id']} failed with exit {code} at {stage}{details}")
        case["contract_path"] = str(run / "deployment.yaml")

    try:
        if len(candidates) < 2 or len({c["id"] for c in candidates}) != len(candidates):
            raise ValueError("two distinct candidates required")
        if any(not re.fullmatch(r"[A-Za-z0-9_-]+", c["id"]) for c in candidates):
            raise ValueError("unsafe candidate id")
        g1 = freeze_workflow_reference(deployment, cfg, output)
        ready = []
        if execute:
            if candidate_runner is None:
                from run_altera_candidate import main as candidate_runner
            for case in candidates:
                archived = bool(case.get("run_dir"))
                run = localize_path(case.get("run_dir", output / "candidates" / case["id"]))
                run = (ROOT / run).resolve()
                case["run_dir"] = str(run)
                if not archived:
                    case["require_live_capture"] = True
                try:
                    progress = run / "candidate-result.json"
                    done = read_json(progress).get("stages", []) if progress.is_file() else []
                    if done != STAGES[:len(done)]:
                        raise ValueError("cannot resume non-prefix candidate stages")
                    audit = run / "hardware-uart-g4/g4-audit.json"
                    if archived and not progress.is_file() and (run / "p2-convert").is_dir():
                        # Historical evidence predates candidate-result.json.
                        done = STAGES if audit.exists() else STAGES[:4]
                    if len(done) < 4:
                        invoke(case, STAGES[len(done):4])
                        done = STAGES[:4]
                    if (run / "deployment.yaml").is_file():
                        case.setdefault("contract_path", str(run / "deployment.yaml"))
                    effective, _ = effective_firmware(run)
                    ready.append((case, done, effective, archived))
                    state["screening"].append(dict(candidate=case["id"], status="PASS",
                                                   effective_sha256=effective))
                except (ValueError, OSError, KeyError, RuntimeError) as exc:
                    state["screening"].append(dict(candidate=case["id"], status="FAILED"))
                    fail(case, "screening", exc)
            write_json(state_path, state)
        else:
            ready = [(case, STAGES, None, True) for case in candidates]

        effective_seen = set()
        for case, done, effective, archived in ready:
            if execute and effective in effective_seen:
                state["screening"].append(dict(candidate=case["id"], status="DUPLICATE",
                                               effective_sha256=effective))
                continue
            if execute:
                effective_seen.add(effective)
            try:
                if done != STAGES:
                    from run_altera_candidate import eda_lock

                    split = STAGES.index("program")
                    run = Path(case["run_dir"])
                    progress = run / "candidate-result.json"
                    if archived and not progress.is_file():
                        with eda_lock(board_lock):
                            invoke(case, STAGES)
                    else:
                        if len(done) < split:
                            invoke(case, STAGES[len(done):split])
                        with eda_lock(board_lock):
                            invoke(case, STAGES[split:])
                    if not archived or progress.is_file():
                        result = read_json(progress)
                        _require(result["status"] == "COMPLETED" and result["hardware_verified"] is True,
                                 "candidate did not complete a live G4 run")
                row = verify_candidate(case, deployment, output, g1)
                _require(row.get("hardware_verified") is True, "candidate has no independently verified live G4")
                _require(effective is None or row["effective_sha256"] == effective,
                         "effective firmware changed after screening")
                state["measured"].append(row)
                write_json(state_path, state)
                if execute and len({entry["effective_sha256"] for entry in state["measured"]}) >= 2:
                    break
            except (ValueError, OSError, KeyError, RuntimeError, StopIteration) as exc:
                fail(case, "implementation/audit", exc)

        rows = state["measured"]
        if len({r["effective_sha256"] for r in rows}) < 2:
            details = state["failures"]
            message = "two distinct effective arithmetic candidates required with independently verified live G4"
            if details:
                message += f": {details[0]['error']}"
            raise ValueError(message)
        state.update(status="AUDITING", accepted_candidates=[r["id"] for r in rows])
        write_json(state_path, state)
        write_json(output / "ranking-input.json", rows)
        native_ranking(state["runtime"], output / "ranking-input.json", output / "odatix-ranking.json")
        return finalize_altera_workflow(output)
    except (ValueError, OSError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
        state.update(status="FAILED", error=str(exc))
        write_json(state_path, state)
        raise
