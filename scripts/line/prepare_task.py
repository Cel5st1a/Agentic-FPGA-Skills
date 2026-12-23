"""Prepare normalized samples, original-model G1, and bounded FPGA candidate cases."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from math import isfinite, prod
from pathlib import Path

import numpy as np
import yaml
from run_altera_candidate import (
    ROOT,
    SKILLS,
    build_plan,
    deployment_limits,
    digest,
    fixed,
    original_model_output,
    read_json,
    write_json,
    wsl_path,
)
from run_altera_candidate import parser as candidate_parser
from workflow_verify import tolerances

MEMORY = SKILLS / "workflow-memory"
sys.path.insert(0, str(MEMORY / "scripts"))
from query_workflows import load_entries  # noqa: E402

REFERENCE_ATOL = 1e-4
QKERAS_LAYERS = {
    "QActivation", "QAdaptiveActivation", "QDense", "QConv1D", "QConv2D", "QConv2DTranspose",
    "QDepthwiseConv2D", "QSeparableConv1D", "QSeparableConv2D", "QBatchNormalization",
    "QConv2DBatchnorm", "QDepthwiseConv2DBatchnorm", "QAveragePooling2D", "QGlobalAveragePooling2D",
    "QSimpleRNN", "QLSTM", "QGRU",
}


def model_metadata(model, weights=None):
    suffix = model.suffix.lower()
    associated, output_shape = [], None
    if weights is not None and suffix != ".json":
        raise ValueError("--weights is only valid for a Keras JSON model")
    if suffix == ".onnx":
        layers, shape, output_shape, _ = fixed.parse_onnx_model(model)
        classes = [layer.class_name for layer in layers]
        classes.extend(sorted({layer.activation for layer in layers if layer.activation != "linear"}))
        return "onnx", "python_onnx", associated, shape, output_shape, classes, {layer.name for layer in layers}, {}
    if suffix == ".json":
        doc = read_json(model)
        if weights is None:
            companions = sorted(p for p in model.parent.iterdir() if p.is_file() and p.suffix.lower() == ".h5")
            named = {f"{model.stem}_weights.h5".lower(), f"{model.stem}.h5".lower()}
            companions = [p for p in companions if p.name.lower() in named] or companions
            if len(companions) != 1:
                reason = "ambiguous" if companions else "missing"
                raise ValueError(f"{reason} Keras H5 companion; provide --weights")
            weights = companions[0]
        if weights.suffix.lower() != ".h5" or not weights.is_file():
            raise ValueError("--weights must identify an existing .h5 file")
        associated = [weights.resolve()]
        frontend, interpreter = "keras_json_weights", "python_k1"
    elif suffix == ".h5":
        import h5py

        with h5py.File(model, "r") as file:
            version, doc = fixed.keras_h5_metadata(file)
        frontend, interpreter = "keras_h5", "python_k1" if version.startswith("2.") else "python_mlp"
    elif suffix == ".keras":
        with zipfile.ZipFile(model) as archive:
            doc = json.loads(archive.read("config.json"))
        frontend, interpreter = "keras_archive", "python_mlp"
    else:
        raise ValueError(f"unsupported model extension {suffix!r}")
    _, layers = fixed.model_layer_configs(doc)
    classes = [layer["class_name"] for layer in layers]
    if suffix == ".json" and QKERAS_LAYERS.intersection(classes):
        frontend, interpreter = "qkeras_json_weights", "python_qkeras"
    names = {layer["config"]["name"] for layer in layers}
    shape = fixed.model_input_shape(doc, layers)
    activations = sorted({act.lower() for layer in layers
                          if isinstance(act := layer["config"].get("activation"), str) and act != "linear"})
    layer_config = {}
    for layer in layers:
        config = layer["config"]
        if config.get("activation") != "sigmoid":
            continue
        name = config["name"]
        if layer["class_name"] != "Activation":
            name += "_sigmoid"
        layer_config[name] = {"TableSize": 16384}
    return frontend, interpreter, associated, shape, output_shape, classes + activations, names, layer_config


def load_tensor(path, key, *, dtype=np.float32):
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = read_json(path)
        if isinstance(data, dict):
            if key not in data:
                raise ValueError(f"missing key {key!r} in {path.name}")
            data = data[key]
    elif suffix == ".npy":
        data = np.load(path, allow_pickle=False)
    elif suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if key not in archive.files:
                raise ValueError(f"missing key {key!r} in {path.name}")
            data = archive[key]
    else:
        raise ValueError("sample data must be JSON, NPY, or NPZ")
    data = np.asarray(data)
    if data.ndim < 2 or not data.size or data.dtype.kind not in "fiu":
        raise ValueError(f"{path.name} must contain nonempty numeric sample rows")
    with np.errstate(over="ignore", invalid="ignore"):
        data = data.astype(dtype)
    if not np.isfinite(data).all():
        raise ValueError(f"{path.name} contains non-finite values")
    return data


def matching_starter(source_hashes, frontend):
    """Reuse conversion settings only when the complete source model matches."""
    for path in sorted((ROOT / "starter-models").glob("*/deployment.de25nano.yaml")):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        model = cfg["model"]
        if model.get("frontend") != frontend:
            continue
        sources = [model["path"], *model.get("associated_files", [])]
        if len(sources) == len(source_hashes) and all(
            (path.parent / source).is_file() and digest(path.parent / source) == hash_value
            for source, hash_value in zip(sources, source_hashes, strict=True)
        ):
            return cfg
    return {}


def shape_family(classes, sample_shape):
    joined = " ".join(classes).lower()
    if "conv" in joined:
        return "conv1d" if len(sample_shape) == 2 else "conv2d"
    return "dense"


def prior_cases(memory, cfg, classes, names, integer):
    frontend = cfg["model"]["frontend"]
    shape = cfg["model"]["input_shape"][1:]
    family = shape_family(classes, shape)
    known_frontends = {
        "qkeras": {"qkeras_json_weights"},
        "qonnx": {"onnx"},
        "onnx": {"onnx"},
        "keras": {"keras_json_weights", "keras_h5", "keras_archive"},
    }
    fraction, dsp_cap, max_cycles = deployment_limits(cfg["constraints"])
    for entry in load_entries(memory):
        model, measured = entry.get("model") or {}, entry.get("measured") or {}
        if (entry.get("board") != cfg["board"] or entry.get("status") != "success"
                or (entry.get("results") or {}).get("hardware_verified") is not True):
            continue
        framework = str(model.get("framework", "")).lower()
        compatible = next((v for k, v in known_frontends.items() if k in framework), set())
        if model.get("frontend"):
            compatible = {model["frontend"]}
        if frontend not in compatible or model.get("input_shape") != shape:
            continue
        label = str(model.get("type", "")).lower()
        historical_family = model.get("topology") or (
            ("conv1d" if len(shape) == 2 else "conv2d") if ("conv" in label or "cnn" in label) else "dense"
        )
        if family != historical_family:
            continue
        activity = str(model.get("activation", "")).lower()
        signature = model.get("activation_signature")
        if signature is not None and signature != classes:
            continue
        if activity and activity.replace("_", "") not in " ".join(classes).lower().replace("_", ""):
            continue
        rows = measured.get("candidates") or [measured]
        selected = measured.get("selected")
        for row in sorted(rows, key=lambda row: row.get("id") != selected):
            resources = row.get("resources") or {}
            dsp = row.get("dsp", resources.get("dsp"))
            cycles = row.get("adapter_cycles")
            if (dsp_cap is not None and (dsp is None or dsp > dsp_cap)
                    or max_cycles is not None and (cycles is None or cycles > max_cycles)):
                continue
            if fraction < 1 and any(
                row.get(used) is None or not row.get(total) or row[used] / row[total] > fraction
                for used, total in (("dsp", "dsp_fitter_total"), ("alm", "alm_total"), ("m20k", "m20k_total"))
            ):
                continue
            precision = row.get("precision") or model.get("precision") or ""
            fmt = re.fullmatch(r"ap_fixed<(\d+),\s*(\d+)>", precision)
            rf = row.get("reuse_factor", model.get("reuse_factor"))
            if not fmt or type(rf) is not int or rf < 1:
                continue
            bits, prior_int = map(int, fmt.groups())
            if not 0 < prior_int <= bits <= 63:
                continue
            required = max(integer, prior_int)
            if bits - prior_int + required > 63:
                continue
            overrides = row.get("layer_reuse_factors", model.get("layer_reuse_factors")) or {}
            if names is not None and any(k not in names for k in overrides):
                continue
            if any(type(v) is not int or v < 1 for v in overrides.values()):
                continue
            yield dict(precision=f"ap_fixed<{bits - prior_int + required},{required}>", reuse_factor=rf,
                       layer_reuse_factors=overrides,
                       rationale=f"Measured {entry.get('project', 'workflow')} prior for {family}; reverify on this input.")


def candidate_cases(memory, cfg, classes, names, inputs, limit, starter=None):
    peak = float(np.max(np.abs(inputs)))
    integer = max(2, int(np.frexp(peak)[1]) + 2)
    if integer > 61:
        raise ValueError("input range with headroom exceeds supported fixed-point width")
    fraction, dsp_cap, max_cycles = deployment_limits(cfg["constraints"])
    priors = list(prior_cases(memory, cfg, classes, names, integer))
    # Safe global RF=1 fallback. Retain verified layer reuse for compatible spatial/Dense priors.
    seed = priors[0] if priors else dict(reuse_factor=1, layer_reuse_factors={})
    verified_defaults = []
    if starter:
        overrides = {name: setting["ReuseFactor"]
                     for name, setting in (starter.get("hls_config", {}).get("LayerName") or {}).items()
                     if "ReuseFactor" in setting and name in names}
        seed = dict(reuse_factor=starter["reuse_factor"], layer_reuse_factors=overrides)
        prior_bits, prior_int = map(int, re.findall(r"\d+", starter["precision"]))
        width = max(integer, prior_int)
        bits = min(63, prior_bits - prior_int + width)
        verified_defaults.append(dict(precision=f"ap_fixed<{bits},{width}>", **seed,
                                      rationale="Verified conversion settings for the matching source model."))
        # Measurement priors apply to this graph with the established layer reuse.
        for prior in priors:
            prior["layer_reuse_factors"] = {**overrides, **prior["layer_reuse_factors"]}
    budget = " Measured resource and latency gates apply." if (fraction < 1 or dsp_cap or max_cycles) else ""
    cold = []
    for guard, fractional, reason in (
        (4, 16, "Wider fractional grid and integer guard bits for G2 accuracy."),
        (2, 14, "Narrower arithmetic for resource and latency exploration."),
        (6, 20, "Wider accumulator range for a bounded accuracy retry."),
    ):
        int_bits = min(61, integer + guard)
        bits = min(63, int_bits + fractional)
        if any(case["precision"] == f"ap_fixed<{bits},{int_bits}>" for case in cold):
            bits -= len(cold)
        cold.append(dict(precision=f"ap_fixed<{bits},{int_bits}>",
                         reuse_factor=seed["reuse_factor"], layer_reuse_factors=seed["layer_reuse_factors"],
                         rationale=reason + budget))
    proposals = []
    seen = set()
    for case in [*priors, *verified_defaults, *cold]:
        identity = case["precision"], case["reuse_factor"], tuple(sorted(case["layer_reuse_factors"].items()))
        if identity not in seen:
            seen.add(identity)
            proposals.append(dict(id=f"candidate-{len(proposals) + 1:02d}", **case))
            if len(proposals) == limit:
                break
    return proposals


def evaluate(args):
    request_path = Path(args)
    request = read_json(request_path)
    base = request_path.parent
    values, versions = original_model_output(
        request["frontend"], base / request["model"], [base / p for p in request["weights"]],
        np.asarray(read_json(base / "inputs.json"), dtype=np.float32),
    )
    tensor = np.asarray(values, dtype=np.float64)
    np.save(base / "fresh-g1.npy", tensor, allow_pickle=False)
    write_json(base / "fresh-g1-runtime.json", versions)


def run_fresh(request_path, runtime, key, board, cfg):
    executable = runtime.get(key)
    if not executable and board == "AX7A200B":
        from run_line import resolve_interpreter

        executable = str(resolve_interpreter(cfg, request_path.parent / cfg["model"]["path"]))
    if not executable:
        raise ValueError(f"missing runtime.{key}")
    args = [Path(__file__).resolve(), "--internal-evaluate", request_path]
    if os.name == "nt" and executable.startswith("/"):
        command = ["wsl", "-d", runtime["eda_host_wsl"]["distro"], "--", executable,
                   *(wsl_path(arg) for arg in args)]
    else:
        command = [executable, *map(str, args)]
    subprocess.run(command, check=True)
    return np.load(request_path.parent / "fresh-g1.npy", allow_pickle=False)


def prepare(args, *, memory_dir=None, fresh_runner=run_fresh):
    altera = args.board == "DE25Nano"
    if altera and args.clock_mhz != 100:
        raise ValueError("DE25Nano Rev. B IOPLL: only 100 MHz supported")
    if not isfinite(args.clock_mhz) or args.clock_mhz <= 0:
        raise ValueError("clock-mhz must be positive and finite")
    verification = dict(atol=args.atol, rtol=args.rtol, inputs="inputs.json",
                        references="original-python-output.json", rule="original_model_abs_rel",
                        quantity="original_complete_model_output")
    tolerances(verification)
    constraints = dict(resource_fraction_max=args.max_resource_fraction)
    constraints.update({key: value for key in ("dsp_cap", "max_cycles")
                        if (value := getattr(args, key)) is not None})
    deployment_limits(constraints)
    if args.max_candidates < 2:
        raise ValueError("max-candidates must allow at least two distinct candidates")
    if args.no_fresh_g1 and not args.reference:
        raise ValueError("--no-fresh-g1 requires --reference")
    model_source, input_source = args.model.resolve(), args.inputs.resolve()
    frontend, key, weights, shape, output_shape, classes, names, layer_config = model_metadata(model_source, args.weights)
    source_paths = [model_source, *weights, input_source]
    if args.reference:
        source_paths.append(args.reference.resolve())
    source_sha256 = {str(path): digest(path) for path in source_paths}
    inputs = load_tensor(input_source, args.inputs_key)
    if inputs.shape[1:] != shape:
        raise ValueError(f"input shape {inputs.shape[1:]} differs from model input shape {shape}")
    count = args.samples if args.samples is not None else len(inputs)
    if not 1 <= count <= len(inputs):
        raise ValueError("--samples must select a nonempty prefix of the supplied inputs")
    supplied = None
    if args.reference:
        supplied = load_tensor(args.reference, args.reference_key, dtype=np.float64)
        if len(supplied) not in {count, len(inputs)}:
            raise ValueError("supplied reference sample count differs from inputs")
        supplied = supplied[:count]
    inputs = inputs[:count]
    verification["samples"] = count
    output = args.output.resolve()
    runtime_path = args.runtime or (SKILLS / "board-profiles/DE25Nano/runtime-altera-local.json" if altera else None)
    runtime = read_json(runtime_path) if runtime_path else {}
    output.mkdir(parents=True, exist_ok=False)
    model_dir = output / "model"
    model_dir.mkdir()
    model = Path("model") / model_source.name
    shutil.copyfile(model_source, output / model)
    associated = []
    for path in weights:
        name = path.name
        if altera and frontend == "qkeras_json_weights" and not name.endswith("_weights.h5"):
            name = f"{model_source.stem}_weights.h5"
        dest = Path("model") / name
        shutil.copyfile(path, output / dest)
        associated.append(dest.as_posix())
    profile = SKILLS / "board-profiles" / args.board / "board_profile.yaml"
    shutil.copyfile(profile, output / "board_profile.yaml")
    cfg = dict(schema_version=1, model=dict(name=model_source.stem, path=model.as_posix(), frontend=frontend,
               format=frontend, associated_files=associated, input_shape=list(inputs.shape), input_dtype="float32",
               layout={1: "NC", 2: "NWC", 3: "NHWC"}.get(len(shape), "C-order"), preprocessing_id="identity-v1"),
               backend="oneAPI" if altera else "Vivado", strategy="Resource", io_type="io_parallel",
               clock_period_ns=1000 / args.clock_mhz, board=args.board, board_profile="board_profile.yaml",
               constraints=constraints, verification=verification)
    cfg["model"].update(topology=shape_family(classes, shape), activation_signature=classes)
    starter = matching_starter([source_sha256[str(path)] for path in [model_source, *weights]], frontend) if altera else {}
    if starter:
        for name, settings in starter.get("hls_config", {}).get("LayerName", {}).items():
            layer_config.setdefault(name, {}).update({k: v for k, v in settings.items() if k != "ReuseFactor"})
        if batch := starter.get("verification", {}).get("questa_batch_size"):
            verification["questa_batch_size"] = batch
    request_path = output / "g1-request.json"
    write_json(request_path, dict(frontend=frontend, model=model.as_posix(), weights=associated))
    write_json(output / "inputs.json", inputs.tolist())
    result = supplied if args.no_fresh_g1 else fresh_runner(request_path, runtime, key, args.board, cfg)
    result = np.asarray(result, dtype=np.float64)
    if result.ndim < 2 or len(result) != count or not result.size or not np.isfinite(result).all():
        raise ValueError("original-model output has invalid shape, count or values")
    output_shape = output_shape or result.shape[1:]
    if result.shape[1:] != output_shape and (not args.no_fresh_g1 or result.shape[1:] != (prod(output_shape),)):
        raise ValueError("original-model output shape differs from model metadata")
    result = result.reshape(count, *output_shape)
    cross_check = None
    if supplied is not None and not args.no_fresh_g1:
        matches_shape = supplied.shape[1:] in {tuple(output_shape), (prod(output_shape),)}
        error = float(np.max(np.abs(result.reshape(count, -1) - supplied.reshape(count, -1)))) if matches_shape else None
        cross_check = dict(status="PASS" if error is not None and error <= REFERENCE_ATOL else "FAIL",
                           max_abs_diff=error, atol=REFERENCE_ATOL)
    metadata = dict(schema_version=1, frontend=frontend, interpreter_key=key,
                    runtime=str(runtime_path.resolve()) if runtime_path else None,
                    fresh_g1=not args.no_fresh_g1, reference_cross_check=cross_check,
                    source_sha256=source_sha256, inputs_sha256=digest(output / "inputs.json"))
    if cross_check and cross_check["status"] != "PASS":
        write_json(output / "prepared-meta.json", metadata)
        raise ValueError("supplied reference differs from fresh G1")
    if any(digest(path) != expected for path, expected in source_sha256.items()):
        raise ValueError("source changed during preparation")
    for src, dest in zip([model_source, *weights], [model, *associated], strict=True):
        if digest(output / dest) != source_sha256[str(src)]:
            raise ValueError("frozen model does not match its source hash")
    target = output / "original-python-output.json"
    # QKeras candidate G1 checks the frozen file in transport order.
    frozen = result.reshape(count, -1) if frontend == "qkeras_json_weights" else result
    write_json(target, frozen.tolist())
    cfg["model"]["output_shape"] = list(result.shape)
    cases = candidate_cases(memory_dir or MEMORY / "examples", cfg, classes, names, inputs,
                            args.max_candidates, starter)
    cfg.update(precision=cases[0]["precision"], reuse_factor=cases[0]["reuse_factor"])
    # The base contract is the first case, with the same layer reuse overrides.
    for name, reuse in cases[0]["layer_reuse_factors"].items():
        layer_config.setdefault(name, {})["ReuseFactor"] = reuse
    if layer_config:
        cfg["hls_config"] = {"LayerName": layer_config}
    contract = output / "deployment.yaml"
    contract.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    for case in cases:
        for name in cases[0]["layer_reuse_factors"]:
            case["layer_reuse_factors"].setdefault(name, case["reuse_factor"])
    write_json(output / "cases.json", cases)
    if altera:
        for case in cases:
            options = ["--deployment", str(contract), "--runtime", str(runtime_path), "--plan-only",
                       "--run-dir", str(output / case["id"]), "--precision", case["precision"],
                       "--reuse-factor", str(case["reuse_factor"])]
            for name in sorted(cases[0]["layer_reuse_factors"].keys() | case["layer_reuse_factors"].keys()):
                value = case["layer_reuse_factors"].get(name, case["reuse_factor"])
                options += ["--layer-rf", f"{name}={value}"]
            build_plan(candidate_parser().parse_args(options))
    metadata.update(reference_sha256=digest(target), deployment_sha256=digest(contract),
                    cases_sha256=digest(output / "cases.json"), profile_sha256=digest(output / "board_profile.yaml"),
                    topology=shape_family(classes, shape), activation_signature=classes)
    write_json(output / "prepared-meta.json", metadata)
    return metadata


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "inputs", "weights", "reference", "runtime", "output"):
        cli.add_argument("--" + name, type=Path, required=name in {"model", "inputs", "output"})
    cli.add_argument("--board", choices=("DE25Nano", "AX7A200B"), required=True)
    cli.add_argument("--inputs-key", default="inputs")
    cli.add_argument("--reference-key", default="reference")
    cli.add_argument("--clock-mhz", type=float, default=100)
    cli.add_argument("--atol", type=float, required=True)
    cli.add_argument("--rtol", type=float, required=True)
    cli.add_argument("--max-resource-fraction", type=float, default=1.0)
    cli.add_argument("--dsp-cap", type=int)
    cli.add_argument("--max-cycles", type=int)
    cli.add_argument("--max-candidates", type=int, default=3)
    cli.add_argument("--samples", type=int)
    cli.add_argument("--no-fresh-g1", action="store_true")
    return cli


def main(argv=None):
    values = sys.argv[1:] if argv is None else argv
    try:
        if len(values) == 2 and values[0] == "--internal-evaluate":
            evaluate(values[1])
        else:
            prepare(parser().parse_args(values))
    except (ValueError, OSError, KeyError, TypeError, zipfile.BadZipFile,
            subprocess.CalledProcessError, fixed.FixedReferenceError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
