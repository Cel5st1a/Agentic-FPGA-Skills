#!/usr/bin/env python
"""altera-hls-convert: Keras model -> hls4ml Altera/SYCL fixed-point C++.

This is the executable form of the conversion stage in
``altera-hls-convert/SKILL.md``. It converts an already trained Keras model into
hls4ml's fixed-point C++ with the requested Altera/SYCL backend and records the
*requested versus effective* configuration, including the Sigmoid lookup-table
depth and table precision.

Fail-closed rules implemented here (see SKILL.md for the full contract):

* A missing deployment field is ``CONFIG_INVALID`` (exit 2), not a default.
* An hls4ml import failure or an unavailable requested backend is ``UNSUPPORTED``
  (exit 3) with the list of backends that *are* installed. The script never
  substitutes another vendor's backend.
* A missing target part (or one still containing ``TBD``) is ``BLOCKED`` (exit 3).
  The DE25-Nano part may only come from the official board profile / golden_top.qsf.
* A conversion error is ``FAILED`` (exit 4). A successful conversion is not a
  numerical verdict: ``numerical_verdict`` stays ``NOT_EVALUATED_BY_THIS_SCRIPT``.

The public-report shape is JSON so the calling agent can branch on
``status``/``error_code`` without parsing free-form text. This script does not
invent tool versions, backend names, effective precisions or table sizes: fields
that cannot be observed are reported as ``null`` / ``NOT_OBSERVED``.

Usage:
  python convert_altera.py --deployment deployment.yaml --output <project-dir>
      [--backend altera_sycl] [--probe-only] [--evidence <json>]
      [--effective-config <json>] [--template <yaml>]
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import io
import json
import re
import sys
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SKILL = Path(__file__).resolve().parents[1]
SKILL_NAME = "altera-hls-convert"
SCHEMA_VERSION = 1
DEFAULT_BACKEND = "altera_sycl"
DEFAULT_TEMPLATE = SKILL / "templates" / "altera_hls_config.yaml"

#: Backend names that are probed when the installed hls4ml cannot enumerate its own
#: registry. The requested backend is always probed even when it is not in this list.
KNOWN_BACKENDS = (
    "altera_sycl",
    "altera",
    "Altera",
    "Quartus",
    "Vivado",
    "Vitis",
    "Catapult",
    "oneAPI",
)
SUPPORTED_FRONTENDS = {"keras_json_weights", "qkeras_json_weights", "keras_h5", "keras_archive", "onnx"}
IO_TYPES = {"io_parallel", "io_stream", "io_serial"}
PRECISION_RE = re.compile(r"ap_fixed<(\d+),(\d+)>")
TBD_RE = re.compile(r"TBD", re.IGNORECASE)

EXIT_CONVERTED = 0
EXIT_CONFIG_INVALID = 2
EXIT_BLOCKED = 3
EXIT_FAILED = 4

STATUS_CONVERTED = "CONVERTED"
STATUS_SUPPORTED = "SUPPORTED"
STATUS_UNSUPPORTED = "UNSUPPORTED"
STATUS_BLOCKED = "BLOCKED"
STATUS_FAILED = "FAILED"
STATUS_CONFIG_INVALID = "CONFIG_INVALID"

EXIT_FOR_STATUS = {
    STATUS_CONVERTED: EXIT_CONVERTED,
    STATUS_SUPPORTED: EXIT_CONVERTED,
    STATUS_UNSUPPORTED: EXIT_BLOCKED,
    STATUS_BLOCKED: EXIT_BLOCKED,
    STATUS_FAILED: EXIT_FAILED,
    STATUS_CONFIG_INVALID: EXIT_CONFIG_INVALID,
}


class StructuredError(Exception):
    """A fail-closed condition with a machine-readable error code."""

    def __init__(
        self,
        code: str,
        status: str,
        message: str,
        *,
        field: str | None = None,
        missing_evidence: Mapping[str, Any] | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status = status
        self.message = message
        self.field = field
        self.missing_evidence = dict(missing_evidence or {})
        self.details = dict(details or {})


@dataclass
class Probe:
    """What can be observed about the conversion environment (never guessed)."""

    imported: bool
    version: str | None
    import_error: str | None
    backend_names: list[str] = field(default_factory=list)
    backends: dict[str, dict[str, Any]] = field(default_factory=dict)
    discovery_error: str | None = None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Mapping[str, Any]) -> str:
    text = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_yaml(path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - PyYAML is a declared dependency
        raise StructuredError(
            "DEPENDENCY_MISSING",
            STATUS_CONFIG_INVALID,
            f"PyYAML is required to read {path.name}: {exc}",
            missing_evidence={"python_module": "yaml"},
        ) from exc
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise StructuredError(
            "DEPLOYMENT_UNREADABLE",
            STATUS_CONFIG_INVALID,
            f"cannot read deployment {path}: {exc}",
        ) from exc
    if not isinstance(payload, dict):
        raise StructuredError(
            "DEPLOYMENT_UNREADABLE",
            STATUS_CONFIG_INVALID,
            f"deployment {path} is not a mapping",
        )
    return payload


def _fail(field_path: str, expected: str, actual: Any) -> StructuredError:
    return StructuredError(
        "CONFIG_INVALID",
        STATUS_CONFIG_INVALID,
        f"{field_path}: expected {expected}; actual {actual!r}",
        field=field_path,
        missing_evidence={field_path: {"expected": expected, "actual": actual}},
    )


def _mapping(value: Any, field_path: str) -> dict:
    if not isinstance(value, dict):
        raise _fail(field_path, "mapping", value)
    return value


def _required(mapping: Mapping[str, Any], key: str, field_path: str) -> Any:
    if not isinstance(mapping, Mapping) or key not in mapping or mapping[key] in (None, ""):
        raise _fail(f"{field_path}.{key}" if field_path else key, "present", None)
    return mapping[key]


def _positive_number(value: Any, field_path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _fail(field_path, "positive number", value)
    number = float(value)
    if not number > 0 or number != number or number == float("inf"):
        raise _fail(field_path, "finite positive number", value)
    return number


def parse_precision(text: Any, field_path: str = "precision") -> tuple[int, int]:
    if not isinstance(text, str):
        raise _fail(field_path, "ap_fixed<W,I> string", text)
    match = PRECISION_RE.fullmatch(text.strip())
    if match is None:
        raise _fail(field_path, "ap_fixed<W,I>", text)
    total, integer = (int(part) for part in match.groups())
    if not 1 <= integer <= total <= 64:
        raise _fail(field_path, "1 <= I <= W <= 64", text)
    return total, integer


def validate_contract(contract: Mapping[str, Any]) -> dict:
    """Normalise and validate the deployment fields this skill consumes.

    Every value is read from the contract; nothing is defaulted except the backend
    name, which is recorded as a default in the evidence.
    """
    _mapping(contract, "deployment")
    model = _mapping(_required(contract, "model", ""), "model")

    frontend = _required(model, "frontend", "model")
    if frontend not in SUPPORTED_FRONTENDS:
        raise StructuredError(
            "UNSUPPORTED_FRONTEND",
            STATUS_UNSUPPORTED,
            f"model.frontend {frontend!r} is not in {sorted(SUPPORTED_FRONTENDS)}",
            field="model.frontend",
            missing_evidence={"supported_frontends": sorted(SUPPORTED_FRONTENDS)},
        )
    model_path = _required(model, "path", "model")
    if not isinstance(model_path, str):
        raise _fail("model.path", "string", model_path)
    associated = model.get("associated_files") or []
    if not isinstance(associated, list):
        raise _fail("model.associated_files", "list", associated)
    if frontend == "keras_json_weights" and len(associated) != 1:
        raise _fail("model.associated_files", "exactly one H5 for keras_json_weights", associated)
    if frontend == "qkeras_json_weights" and (
        Path(model_path).suffix.lower() != ".json" or len(associated) != 1
        or not isinstance(associated[0], str) or not associated[0].endswith("_weights.h5")
        or contract.get("io_type") != "io_parallel" or str(contract.get("backend")).lower() != "oneapi"
    ):
        raise _fail("model", "QKeras JSON and one _weights.h5 with oneAPI io_parallel", model)
    if frontend == "keras_h5" and (model.get("associated_files", []) != [] or Path(model_path).suffix.lower() != ".h5"):
        raise _fail("model", "one .h5 file with an empty associated_files list", model)
    if frontend == "onnx" and (associated or contract.get("io_type") != "io_parallel"):
        raise _fail("model", "self-contained ONNX with io_parallel", model)

    precision = _required(contract, "precision", "")
    parse_precision(precision)

    reuse_factor = _required(contract, "reuse_factor", "")
    if isinstance(reuse_factor, bool) or not isinstance(reuse_factor, int) or reuse_factor <= 0:
        raise _fail("reuse_factor", "positive integer", reuse_factor)

    strategy = _required(contract, "strategy", "")
    if not isinstance(strategy, str):
        raise _fail("strategy", "non-empty string", strategy)

    io_type = _required(contract, "io_type", "")
    if io_type not in IO_TYPES:
        raise _fail("io_type", f"one of {sorted(IO_TYPES)}", io_type)

    clock_period = _positive_number(_required(contract, "clock_period_ns", ""),
                                   "clock_period_ns")

    backend = contract.get("backend") or DEFAULT_BACKEND
    if not isinstance(backend, str) or not backend.strip():
        raise _fail("backend", "non-empty string", backend)

    verification = contract.get("verification") or {}
    if not isinstance(verification, dict):
        raise _fail("verification", "mapping", verification)
    if "samples" in verification:
        samples = verification["samples"]
        if isinstance(samples, bool) or not isinstance(samples, int) or samples <= 0:
            raise _fail("verification.samples", "positive integer", samples)

    return {
        "frontend": frontend,
        "model_path": model_path,
        "associated_files": list(associated),
        "precision": str(precision).strip(),
        "reuse_factor": int(reuse_factor),
        "strategy": strategy,
        "io_type": io_type,
        "clock_period_ns": clock_period,
        "backend": backend,
        "input_shape": list(model.get("input_shape") or []),
    }


def probe_hls4ml(importer: Callable[[str], Any] | None = None) -> Probe:
    """Import hls4ml and ask its own registry which backends are installed.

    A version query is only recorded; availability is decided by the backend
    registry, so an import that succeeds without the requested backend still
    produces ``UNSUPPORTED`` rather than a silent substitution.
    """
    importer = importer or importlib.import_module
    try:
        module = importer("hls4ml")
    except Exception as exc:  # noqa: BLE001 - the exception text is the evidence
        return Probe(
            imported=False,
            version=None,
            import_error=f"{type(exc).__name__}: {exc}",
        )

    version = getattr(module, "version", None) or getattr(module, "__version__", None)
    version_text = str(version) if version else None
    try:
        backends_module = getattr(module, "backends", None)
        if backends_module is None:
            backends_module = importer("hls4ml.backends")
    except Exception as exc:  # noqa: BLE001
        return Probe(
            imported=True,
            version=version_text,
            import_error=None,
            discovery_error=f"backend registry import failed: {type(exc).__name__}: {exc}",
        )

    names: list[str] = []
    names_function = getattr(backends_module, "get_backend_names", None)
    discovery_error = None
    if callable(names_function):
        try:
            names = [str(name) for name in names_function()]
        except Exception as exc:  # noqa: BLE001
            discovery_error = f"get_backend_names failed: {type(exc).__name__}: {exc}"
    get_backend = getattr(backends_module, "get_backend", None)

    candidates: list[str] = []
    for name in [*names, *KNOWN_BACKENDS]:
        if name not in candidates:
            candidates.append(name)
    backends: dict[str, dict[str, Any]] = {}
    for name in candidates:
        if callable(get_backend):
            try:
                get_backend(name)
                backends[name] = {"available": True, "error": None}
            except Exception as exc:  # noqa: BLE001
                backends[name] = {
                    "available": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        else:
            backends[name] = {
                "available": name in names,
                "error": None if name in names else "no backend registry accessor",
            }
    return Probe(
        imported=True,
        version=version_text,
        import_error=None,
        backend_names=names,
        backends=backends,
        discovery_error=discovery_error,
    )


def backend_record(probe: Probe, requested: str) -> dict:
    available = sorted(name for name, row in probe.backends.items() if row.get("available"))
    row = probe.backends.get(requested)
    return {
        "requested": requested,
        "requested_available": bool(row and row.get("available")),
        "available_backends": available,
        "requested_probe": row,
        "hls4ml_version": probe.version,
        "hls4ml_import_error": probe.import_error,
        "registry_discovery_error": probe.discovery_error,
        "registry_names": list(probe.backend_names),
    }


def resolve_target_part(contract: Mapping[str, Any], contract_path: Path) -> dict:
    """Read the exact target part from the contract or its board profile.

    A missing part, or a part value that still contains ``TBD``, is BLOCKED: the
    DE25-Nano device OPN must come from the official golden_top.qsf / board
    profile and may never be guessed or copied from another board.
    """
    candidates: list[tuple[str, Any]] = [
        ("deployment.part", contract.get("part")),
        ("deployment.target_part", contract.get("target_part")),
        ("deployment.fpga.part", (contract.get("fpga") or {}).get("part")
         if isinstance(contract.get("fpga"), dict) else None),
    ]
    profile_path = contract.get("board_profile")
    profile: dict = {}
    if profile_path:
        resolved_profile = (contract_path.parent / str(profile_path)).resolve()
        if not resolved_profile.is_file():
            raise StructuredError(
                "BOARD_PROFILE_MISSING",
                STATUS_BLOCKED,
                f"board profile not found: {resolved_profile}",
                field="board_profile",
                missing_evidence={"board_profile": str(resolved_profile)},
            )
        profile = read_yaml(resolved_profile)
        fpga = profile.get("fpga") if isinstance(profile.get("fpga"), dict) else {}
        candidates.extend(
            [
                ("board_profile.fpga.part", fpga.get("part")),
                ("board_profile.part", profile.get("part")),
                ("board_profile.target_part", profile.get("target_part")),
            ]
        )
    for field_path, value in candidates:
        if value is None or value == "":
            continue
        text = str(value).strip()
        if TBD_RE.search(text):
            raise StructuredError(
                "TARGET_PART_UNRESOLVED",
                STATUS_BLOCKED,
                f"{field_path} still contains TBD ({text!r}); fill the official "
                "DE25-Nano board profile before conversion",
                field=field_path,
                missing_evidence={
                    field_path: {
                        "expected": "exact Agilex 5 part from golden_top.qsf",
                        "actual": text,
                    }
                },
            )
        return {"part": text, "source": field_path, "board_profile": profile}
    raise StructuredError(
        "TARGET_PART_MISSING",
        STATUS_BLOCKED,
        "no non-TBD target part in the deployment or its board profile",
        field="deployment.part",
        missing_evidence={"target_part": "deployment.part or board_profile.fpga.part"},
    )


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def build_hls_config(
    contract: Mapping[str, Any], normalized: Mapping[str, Any], template: dict
) -> dict:
    """Render the hls4ml config: template defaults + contract values."""
    template_model = dict(template.get("Model") or {})
    for key in ("ChannelsLastConversion", "TransposeOutputs"):
        template_model.pop(key, None)
    template_precision = template_model.get("Precision")
    template_model["Precision"] = dict(template_precision) if isinstance(template_precision, dict) else {}
    template_model["Precision"]["default"] = normalized["precision"]
    template_model["ReuseFactor"] = normalized["reuse_factor"]
    template_model["Strategy"] = normalized["strategy"]

    config: dict = {
        "Model": template_model,
        "Backend": normalized["backend"],
        "ClockPeriod": normalized["clock_period_ns"],
        "ClockUncertainty": template.get("ClockUncertainty", 12.5),
        "IOType": normalized["io_type"],
    }
    declared = contract.get("hls_config") or {}
    if not isinstance(declared, dict):
        raise _fail("hls_config", "mapping", declared)
    model_override = declared.get("Model") or {}
    if isinstance(model_override, dict):
        for key in ("Precision", "ReuseFactor", "Strategy"):
            if key not in model_override:
                continue
            actual = model_override[key]
            expected = {
                "Precision": template_model["Precision"],
                "ReuseFactor": normalized["reuse_factor"],
                "Strategy": normalized["strategy"],
            }[key]
            if key == "Precision":
                text = actual.get("default") if isinstance(actual, dict) else actual
                if text not in (None, expected["default"]):
                    raise StructuredError(
                        "CONFIG_CONFLICT",
                        STATUS_CONFIG_INVALID,
                        f"hls_config.Model.Precision={text!r} contradicts "
                        f"deployment.precision={expected['default']!r}",
                        field="hls_config.Model.Precision",
                    )
            elif actual != expected:
                raise StructuredError(
                    "CONFIG_CONFLICT",
                    STATUS_CONFIG_INVALID,
                    f"hls_config.Model.{key}={actual!r} contradicts the deployment "
                    f"value {expected!r}",
                    field=f"hls_config.Model.{key}",
                )
    config = deep_merge(config, declared)
    # The contract's own top-level values are authoritative after the merge.
    config.setdefault("Model", {})
    precision = config["Model"].get("Precision")
    precision = dict(precision) if isinstance(precision, dict) else {}
    precision["default"] = normalized["precision"]
    config["Model"]["Precision"] = precision
    config["Model"]["ReuseFactor"] = normalized["reuse_factor"]
    config["Model"]["Strategy"] = normalized["strategy"]
    config["Backend"] = normalized["backend"]
    config["IOType"] = normalized["io_type"]
    config["ClockPeriod"] = normalized["clock_period_ns"]
    return config


def _precision_text(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, dict):
        default = value.get("default")
        if isinstance(default, str) and default.strip():
            return default.strip()
        if len(value) == 1:
            only = next(iter(value.values()))
            if isinstance(only, str) and only.strip():
                return only.strip()
    return None


TYPEDEF_RE = re.compile(
    r"typedef\s+(?:ap_fixed|ac_fixed)<\s*(\d+)\s*,\s*(\d+)\s*(?:,\s*(?:true|false)[^>]*)?>\s+(\w+)\s*;"
)
TABLE_DEFINE_RE = re.compile(r"^\s*#define\s+(\w+)\s+(\d+)\s*$", re.MULTILINE)


def parse_typedefs(defines_text: str | None) -> list[dict]:
    if not defines_text:
        return []
    return [
        {
            "name": name,
            "text": f"ap_fixed<{total},{integer}>",
            "total_bits": int(total),
            "integer_bits": int(integer),
        }
        for total, integer, name in TYPEDEF_RE.findall(defines_text)
    ]


def parse_table_macros(parameters_text: str | None) -> list[dict]:
    if not parameters_text:
        return []
    rows = []
    for name, value in TABLE_DEFINE_RE.findall(parameters_text):
        if "TABLE" not in name.upper():
            continue
        rows.append({"name": name, "value": int(value)})
    return rows


def audit_config(
    requested: Mapping[str, Any],
    effective_config: Mapping[str, Any] | None,
    defines_text: str | None,
    parameters_text: str | None,
) -> dict:
    """Compare requested configuration with observable generated configuration.

    The audit never fills a missing effective value from the request: an
    unobservable field is ``NOT_OBSERVED``. A real difference is ``DIFFERS`` and is
    kept in the evidence instead of being silently repaired.
    """
    requested_precision = requested.get("precision")
    try:
        requested_grid = parse_precision(requested_precision)
    except StructuredError:
        requested_grid = None
    effective_model = ((effective_config or {}).get("Model") or {})
    effective_default = _precision_text(effective_model.get("Precision"))
    typedefs = parse_typedefs(defines_text)
    by_name = {row["name"]: row for row in typedefs}
    model_default = by_name.get("model_default_t")

    precision_record: dict[str, Any] = {
        "requested": requested_precision,
        "effective_config_default": effective_default,
        "generated_model_default_t": model_default,
        "status": "NOT_OBSERVED",
        "observed_typedefs": typedefs,
    }
    if model_default is not None:
        observed_grid = (model_default["total_bits"], model_default["integer_bits"])
        precision_record["status"] = (
            "MATCH" if requested_grid == observed_grid else "DIFFERS"
        )
    elif effective_default is not None:
        precision_record["status"] = (
            "MATCH" if effective_default == requested_precision else "DIFFERS"
        )

    layers_requested = requested.get("layer_config") or {}
    layers_effective = (effective_config or {}).get("LayerName") or {}
    layer_records: list[dict] = []
    for layer, wanted in layers_requested.items():
        observed = (layers_effective or {}).get(layer) or {}
        record: dict[str, Any] = {"layer": layer, "requested": wanted, "effective": observed}
        if "Precision" in (wanted or {}):
            wanted_precision = wanted["Precision"]
            observed_precision = observed.get("Precision")
            if isinstance(wanted_precision, Mapping) and isinstance(observed_precision, Mapping):
                record["precision_status"] = (
                    "MATCH" if all(observed_precision.get(role) == value for role, value in wanted_precision.items())
                    else "DIFFERS"
                )
            elif _precision_text(observed_precision) is None:
                record["precision_status"] = "NOT_OBSERVED"
            else:
                record["precision_status"] = (
                    "MATCH" if _precision_text(observed_precision) == _precision_text(wanted_precision) else "DIFFERS"
                )
        layer_records.append(record)

    requested_tables = {
        layer: int(value)
        for layer, value in (
            (name, (config or {}).get("TableSize"))
            for name, config in layers_requested.items()
            if isinstance(config, dict)
        )
        if value is not None
    }
    effective_tables = {
        layer: int(value)
        for layer, value in (
            (name, (config or {}).get("TableSize"))
            for name, config in (layers_effective or {}).items()
            if isinstance(config, dict)
        )
        if value is not None
    }
    table_macros = parse_table_macros(parameters_text)
    table_precisions = {
        layer: (config or {}).get("Precision")
        for layer, config in (layers_effective or {}).items()
        if isinstance(config, dict) and "Precision" in (config or {})
    }
    lut_record: dict[str, Any] = {
        "requested_table_sizes": requested_tables,
        "effective_table_sizes": effective_tables,
        "generated_table_macros": table_macros,
        "effective_table_precisions": table_precisions,
        "status": "NOT_OBSERVED",
    }
    if requested_tables:
        if not effective_tables:
            lut_record["status"] = "NOT_OBSERVED"
        elif any(effective_tables.get(layer) != size
                 for layer, size in requested_tables.items()):
            lut_record["status"] = "DIFFERS"
        else:
            requested_table_precisions = {
                layer: (config or {}).get("Precision")
                for layer, config in layers_requested.items()
                if layer in requested_tables and isinstance(config, dict) and "Precision" in config
            }
            precision_ok = all(
                (isinstance(table_precisions.get(layer), Mapping)
                 and table_precisions[layer].get("table") == precision["table"])
                if isinstance(precision, Mapping) and "table" in precision else table_precisions.get(layer) == precision
                for layer, precision in requested_table_precisions.items()
            )
            lut_record["status"] = "MATCH" if precision_ok else "DIFFERS"
    elif effective_tables:
        lut_record["status"] = "OBSERVED_ONLY"

    statuses = [precision_record["status"], lut_record["status"]]
    statuses.extend(record.get("precision_status") for record in layer_records)
    if "DIFFERS" in statuses:
        overall = "DIFFERS"
    elif "NOT_OBSERVED" in statuses:
        overall = "INCOMPLETE"
    else:
        overall = "MATCH"
    return {
        "requested": {
            "precision": requested_precision,
            "reuse_factor": requested.get("reuse_factor"),
            "strategy": requested.get("strategy"),
            "io_type": requested.get("io_type"),
            "backend": requested.get("backend"),
            "layer_config": layers_requested,
        },
        "effective_config": {
            "model_precision": effective_default,
            "reuse_factor": effective_model.get("ReuseFactor"),
            "strategy": effective_model.get("Strategy"),
        },
        "precision": precision_record,
        "layers": layer_records,
        "sigmoid_lut": lut_record,
        "status": overall,
        "interpretation": (
            "requested values come from the deployment contract; effective values are "
            "read from the generated project/config and never substituted"
        ),
    }


def install_hls4ml_template_check(template: dict) -> dict:
    return {
        "Model": template.get("Model"),
        "Backend": template.get("Backend"),
        "ClockUncertainty": template.get("ClockUncertainty"),
        "IOType": template.get("IOType"),
    }


def load_keras_model(normalized: Mapping[str, Any], contract_path: Path) -> tuple[Any, dict]:
    """Load the Keras model from the contract's model files."""
    model_path = (contract_path.parent / normalized["model_path"]).resolve()
    if not model_path.is_file():
        raise StructuredError(
            "MODEL_FILE_MISSING",
            STATUS_CONFIG_INVALID,
            f"model file not found: {model_path}",
            field="model.path",
            missing_evidence={"model.path": str(model_path)},
        )
    associated = [
        (contract_path.parent / name).resolve() for name in normalized["associated_files"]
    ]
    for path in associated:
        if not path.is_file():
            raise StructuredError(
                "MODEL_FILE_MISSING",
                STATUS_CONFIG_INVALID,
                f"associated weight file not found: {path}",
                field="model.associated_files",
                missing_evidence={"model.associated_files": str(path)},
            )
    try:
        import tensorflow as tf
    except Exception as exc:  # noqa: BLE001
        raise StructuredError(
            "TENSORFLOW_MISSING",
            STATUS_BLOCKED,
            f"TensorFlow/Keras is required to load the model: {type(exc).__name__}: {exc}",
            missing_evidence={"python_module": "tensorflow"},
        ) from exc
    try:
        if normalized["frontend"] in {"keras_json_weights", "qkeras_json_weights"}:
            load_json = tf.keras.models.model_from_json
            if normalized["frontend"] == "qkeras_json_weights":
                from qkeras.utils import quantized_model_from_json

                load_json = quantized_model_from_json
            model = load_json(model_path.read_text(encoding="utf-8"))
            model.load_weights(str(associated[0]))
            loader = {"loader": f"{load_json.__name__}+load_weights", "weights": associated[0].name}
        else:
            loader = {"loader": "load_model", "container": model_path.suffix}
            if normalized["frontend"] == "keras_h5":
                import h5py

                with h5py.File(model_path, "r") as h5file:
                    version = h5file.attrs.get("keras_version")
                if isinstance(version, bytes):
                    version = version.decode("utf-8")
                version_pattern = r"[23]\.\d+\.\d+(?:(?:a|b|rc)\d+)?(?:\.post\d+)?(?:\.dev\d+)?(?:\+[\w.-]+)?"
                if not isinstance(version, str) or not re.fullmatch(version_pattern, version, flags=re.ASCII):
                    raise ValueError("missing, malformed, or unsupported HDF5 keras_version")
                loader.update(keras_version=version, interpreter=sys.executable)
            model = tf.keras.models.load_model(str(model_path), compile=False)
        shape = normalized.get("input_shape") or []
        if len(shape) >= 2:
            if normalized["backend"].lower() == "oneapi" and tuple(shape[1:]) != tuple(model.input_shape[1:]):
                raise _fail("model.input_shape", "sample dimensions matching Keras", shape)
            model.build((None, *[int(value) for value in shape[1:]]))
    except StructuredError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise StructuredError(
            "MODEL_LOAD_FAILED",
            STATUS_FAILED,
            f"Keras model could not be loaded: {type(exc).__name__}: {exc}",
            details={"traceback_tail": traceback.format_exc().splitlines()[-5:]},
        ) from exc
    return model, loader


def map_layer_options(override):
    config = dict(override)
    for alias, key in (("TableSize", "table_size"), ("Implementation", "implementation")):
        if alias in override:
            config.setdefault(key, override[alias])
    precision = override.get("Precision")
    if isinstance(precision, dict):
        for role in ("table", "exp_table", "inv_table", "inv_inp"):
            if role in precision:
                config.setdefault(f"{role}_t", precision[role])
    return config


def convert_oneapi_onnx(hls4ml, normalized, contract_path, hls_config, conversion_args):
    import numpy as np
    import onnx
    from hls4ml.converters.onnx_to_hls import layer_handlers, register_onnx_layer_handler
    from onnx import TensorProto, helper

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from altera_onnx import Dense, dense_chain, graph_from_onnx, hls_name, read_graph, spatial_graph
    finally:
        sys.path.pop(0)

    path = (contract_path.parent / normalized["model_path"]).resolve()
    model = onnx.load(path, load_external_data=False)
    portable_graph = read_graph(path)
    onnx.checker.check_model(model)
    graph = graph_from_onnx(model)
    if graph != portable_graph:
        raise ValueError("onnx.load and the control-host protobuf reader disagree")
    if graph.spatial:
        input_name, _, _ = spatial_graph(graph)
        if normalized["io_type"] != "io_parallel" or normalized["strategy"].lower() != "resource":
            raise ValueError("spatial ONNX requires oneAPI Resource io_parallel")
        config = hls4ml.utils.config_from_onnx_model(
            model, granularity="name", backend="oneAPI", default_precision=normalized["precision"],
            default_reuse_factor=normalized["reuse_factor"],
        )
        config["Model"].update(hls_config["Model"])
        names = {hls_name(input_name, "Input"), *(hls_name(n.name, n.op) for n in graph.nodes)}
        overrides = hls_config.get("LayerName") or {}
        if set(overrides) - names or set(config["LayerName"]) - graph.initializers.keys() != names:
            raise ValueError(f"unexpected spatial ONNX layer configuration: {list(config['LayerName'])}")
        for name in names:
            layer = config["LayerName"][name]
            precision = normalized["precision"]
            layer["Precision"]["result"] = precision
            if "weight" in layer["Precision"]:
                layer["Precision"].update(weight=precision, bias=precision, accum="auto")
            config["LayerName"][name] = deep_merge(layer, map_layer_options(overrides.get(name, {})))
        hls_model = hls4ml.converters.convert_from_onnx_model(model, hls_config=config, **conversion_args)
        # hls4ml replaces its generic ONNX Conv nodes during model optimization.
        emitted = {name: name for name in names}
        for node in graph.nodes:
            if node.op == "Conv":
                name = hls_name(node.name, node.op)
                emitted[name] = f"Conv2D_{name}"
        observed = {layer.name: layer for layer in hls_model.get_layers()}
        if set(observed) != set(emitted.values()):
            raise ValueError(f"unexpected optimized spatial ONNX layers: {list(observed)}")
        for name, layer in overrides.items():
            if "ReuseFactor" in layer and observed[emitted[name]].get_attr("reuse_factor") != layer["ReuseFactor"]:
                raise ValueError(f"oneAPI changed the requested ReuseFactor for {name}")
        return hls_model, {"frontend": "onnx", "onnx": onnx.__version__,
                           "model_files": [{"path": str(path), "sha256": sha256_file(path)}]}
    _, input_shape, output_shape, layers = dense_chain(graph)
    nodes, values = [], []
    input_name = current = "input_1"
    dense_op = "AlteraFoldedDense"
    domain = "local.altera"
    shape = input_shape
    # Use the MatMul optimizer's Dense_<name> convention. Fold the bias before
    # hls4ml sees the graph because its Add/BN fusion requires an auto result.
    coefficients = {}
    for i, layer in enumerate(layers):
        output = f"altera_value_{i}"
        if isinstance(layer, Dense):
            kernel = np.asarray(layer.kernel.values, dtype=np.float32).reshape(layer.kernel.shape)
            bias = np.asarray(layer.bias.values, dtype=np.float32)
            nodes.append(helper.make_node(dense_op, [current], [output], name=layer.name, domain=domain))
            coefficients[layer.name] = kernel, bias
            shape = (1, len(bias))
        else:
            attrs = {"axis": -1} if layer.op == "Softmax" else {}
            nodes.append(helper.make_node(layer.op, [current], [output], name=layer.name, **attrs))
        values.append(helper.make_tensor_value_info(output, TensorProto.FLOAT, shape))
        current = output
    model.graph.CopyFrom(helper.make_graph(
        nodes, model.graph.name, [helper.make_tensor_value_info(input_name, TensorProto.FLOAT, input_shape)],
        [helper.make_tensor_value_info(current, TensorProto.FLOAT, output_shape)],
        value_info=values[:-1],
    ))
    model.opset_import.append(helper.make_opsetid(domain, 1))

    def parse_dense(node, input_names, _shapes, _graph):
        kernel, bias = coefficients[node.name]
        return {"class_name": "Dense", "name": node.name, "inputs": input_names,
                "outputs": list(node.output), "weight_data": kernel, "bias_data": bias,
                "n_in": kernel.shape[0], "n_out": kernel.shape[1]}

    if dense_op in layer_handlers:
        raise ValueError(f"hls4ml ONNX handler already exists for {dense_op}")
    register_onnx_layer_handler(dense_op, parse_dense)
    try:
        precision = normalized["precision"]
        config = hls4ml.utils.config_from_onnx_model(
            model, granularity="name", backend="oneAPI", default_precision=precision,
            default_reuse_factor=normalized["reuse_factor"],
        )
        config["Model"].update(hls_config["Model"])
        names = {input_name}
        for i, layer in enumerate(layers):
            dense = isinstance(layer, Dense)
            name = layer.name
            names.add(name)
            lcfg = config["LayerName"][name]
            lcfg.update(Strategy=normalized["strategy"], ReuseFactor=normalized["reuse_factor"])
            p = lcfg["Precision"]
            p["result"] = precision
            if dense:
                follower = layers[i + 1] if i + 1 < len(layers) else None
                softmax_follows = follower is not None and not isinstance(follower, Dense) and follower.op == "Softmax"
                p.update(weight=precision, bias=precision, accum="auto",
                         result=precision if follower is None or softmax_follows else "auto")
            elif layer.op == "Softmax":
                p["accum"] = "auto"
        config["LayerName"][input_name]["Precision"]["result"] = precision
        for name, override in (hls_config.get("LayerName") or {}).items():
            if name not in names:
                raise ValueError(f"unknown emitted ONNX layer {name!r}")
            config["LayerName"][name] = deep_merge(config["LayerName"][name], map_layer_options(override))
        hls_model = hls4ml.converters.convert_from_onnx_model(model, hls_config=config, **conversion_args)
        observed = {node.name: node for node in hls_model.get_layers()}
        if set(observed) != set(names):
            raise ValueError(f"unexpected optimized ONNX layers: {list(observed)}")
        for name, override in (hls_config.get("LayerName") or {}).items():
            if "ReuseFactor" in override and observed[name].get_attr("reuse_factor") != override["ReuseFactor"]:
                raise ValueError(f"oneAPI changed the requested ReuseFactor for {name}")
        return hls_model, {"frontend": "onnx", "onnx": onnx.__version__,
                           "model_files": [{"path": str(path), "sha256": sha256_file(path)}]}
    finally:
        del layer_handlers[dense_op]


def perform_conversion(
    *,
    normalized: Mapping[str, Any],
    contract_path: Path,
    part_record: Mapping[str, Any],
    hls_config: dict,
    project_dir: Path,
    importer: Callable[[str], Any],
) -> dict:
    """Run the actual hls4ml conversion and return the artifact record."""
    try:
        hls4ml = importer("hls4ml")
    except Exception as exc:  # noqa: BLE001
        raise StructuredError(
            "HLS4ML_IMPORT_FAILED",
            STATUS_UNSUPPORTED,
            f"hls4ml import failed: {type(exc).__name__}: {exc}",
            missing_evidence={"python_module": "hls4ml"},
        ) from exc
    is_onnx = normalized.get("frontend") == "onnx"
    is_qkeras = normalized.get("frontend") == "qkeras_json_weights"
    if is_onnx and normalized["backend"].lower() != "oneapi":
        raise _fail("backend", "oneAPI for ONNX", normalized["backend"])
    model, loader = (None, {}) if is_onnx else load_keras_model(normalized, contract_path)
    spatial = (
        normalized["backend"].lower() == "oneapi"
        and any(type(layer).__name__ in {
            "Conv1D", "Conv2D", "QConv2D", "MaxPooling1D", "MaxPooling2D", "AveragePooling2D", "Reshape",
        }
                for layer in getattr(model, "layers", ()))
    )
    effective_hls_config = hls_config
    config_fn = getattr(getattr(hls4ml, "utils", None), "config_from_keras_model", None)
    if not is_onnx and normalized["backend"].lower() == "oneapi" and callable(config_fn):
        base_cfg = config_fn(
            model,
            granularity="name",
            default_precision=normalized["precision"],
            default_reuse_factor=normalized["reuse_factor"],
        )
        base_cfg.setdefault("Model", {})
        base_cfg["Model"]["Strategy"] = normalized["strategy"]
        base_cfg["Model"]["ReuseFactor"] = normalized["reuse_factor"]
        base_cfg["Model"]["Precision"] = normalized["precision"]
        keras_layers = getattr(model, "layers", ())
        conv_results = {
            layer.name for layer in keras_layers
            if type(layer).__name__ in {"Conv1D", "Conv2D"}
        }
        for layer in keras_layers:
            if type(layer).__name__ == "BatchNormalization":
                history = getattr(layer.input, "_keras_history", None)
                while history is not None and type(history[0]).__name__ == "Dropout":
                    history = getattr(history[0].input, "_keras_history", None)
                if history is not None:
                    conv_results.discard(history[0].name)
        softmax_producers = set()
        for layer in keras_layers:
            activation = getattr(getattr(layer, "activation", None), "__name__", None)
            if activation != "softmax" and type(layer).__name__ != "Softmax":
                continue
            while True:
                if "weight" in base_cfg["LayerName"].get(layer.name, {}).get("Precision", {}):
                    softmax_producers.add(layer.name)
                    break
                history = getattr(getattr(layer, "input", None), "_keras_history", None)
                if history is None:
                    break
                layer = history[0]
                kind = type(layer).__name__
                if kind not in {"BatchNormalization", "Activation", "Dropout"}:
                    if "weight" in base_cfg["LayerName"].get(layer.name, {}).get("Precision", {}):
                        softmax_producers.add(layer.name)
                    break
                if kind == "Activation" and layer.activation.__name__ != "linear":
                    break
        layer_names = list((base_cfg.get("LayerName") or {}).keys())
        last_layer = layer_names[-1] if layer_names else None
        for lname, lcfg in (base_cfg.get("LayerName") or {}).items():
            if not isinstance(lcfg, dict):
                continue
            lcfg["Strategy"] = normalized["strategy"]
            lcfg["ReuseFactor"] = normalized["reuse_factor"]
            p = lcfg.get("Precision")
            if isinstance(p, dict):
                if is_qkeras:
                    if lname in {model.input_names[0], last_layer}:
                        p["result"] = normalized["precision"]
                    continue
                # Dense and convolution share the same automatic dot-product accumulator.
                # Shape-only nodes keep their input array alias in io_parallel.
                if "weight" in p:
                    p["weight"] = normalized["precision"]
                    p["accum"] = "auto"
                if "bias" in p:
                    p["bias"] = normalized["precision"]
                if "scale" in p:
                    p["scale"] = normalized["precision"]
                if "accum" in p:
                    p["accum"] = "auto"
                if "result" in p:
                    # For parallel convolution this avoids storing a full accumulator per output
                    # lane. Keep auto on Conv -> BN edges so hls4ml can still fold BN.
                    if ("weight" in p and lname != last_layer and lname not in softmax_producers
                            and lname not in conv_results):
                        p["result"] = "auto"
                    else:
                        p["result"] = normalized["precision"]
        user_layers = hls_config.get("LayerName") or {}
        if isinstance(user_layers, dict):
            mapped_layers = {}
            kinds = {layer.name: type(layer).__name__ for layer in keras_layers} if is_qkeras else {}
            for name, override in user_layers.items():
                if not isinstance(override, dict):
                    continue
                if is_qkeras:
                    p = override.get("Precision", {})
                    protected = {"weight", "bias"} if kinds.get(name) in {"QDense", "QConv2D"} else (
                        {"result"} if kinds.get(name) == "QActivation" else set()
                    )
                    if protected and (not isinstance(p, dict) or protected.intersection(p)):
                        raise _fail(f"hls_config.LayerName.{name}.Precision", "quantizer-owned types", p)
                    if name in {model.input_names[0], last_layer} and (
                        not isinstance(p, dict) or p.get("result", normalized["precision"]) != normalized["precision"]
                    ):
                        raise _fail(f"hls_config.LayerName.{name}.Precision", "contract interface grid", p)
                mapped_layers[name] = map_layer_options(override)
            base_cfg["LayerName"] = deep_merge(base_cfg.get("LayerName") or {}, mapped_layers)
        if is_qkeras:
            # Keras v2 emits a separate linear activation after each QDense.
            # Keep that identity on the producer grid through to the next consumer.
            for layer in keras_layers:
                if type(layer).__name__ == "QDense" and layer.activation.__name__ == "linear":
                    layers = base_cfg["LayerName"]
                    layers[f"{layer.name}_linear"]["Precision"]["result"] = layers[layer.name]["Precision"]["result"]
        effective_hls_config = base_cfg
    project_dir.mkdir(parents=True, exist_ok=True)
    capture = io.StringIO()
    try:
        with contextlib.redirect_stdout(capture):
            conversion_args = dict(
                output_dir=str(project_dir),
                part=part_record["part"],
                clock_period=float(normalized["clock_period_ns"]),
                io_type=normalized["io_type"],
                backend=normalized["backend"],
            )
            if is_onnx:
                hls_model, loader = convert_oneapi_onnx(hls4ml, normalized, contract_path, hls_config, conversion_args)
            else:
                hls_model = hls4ml.converters.convert_from_keras_model(
                    model, hls_config=effective_hls_config, **conversion_args,
                )
            hls_model.write()
    except Exception as exc:  # noqa: BLE001
        raise StructuredError(
            "CONVERSION_FAILED",
            STATUS_FAILED,
            f"hls4ml conversion failed: {type(exc).__name__}: {exc}",
            details={"traceback_tail": traceback.format_exc().splitlines()[-5:]},
        ) from exc
    conversion_log = capture.getvalue()
    log_path = project_dir.parent / "convert.log"
    log_path.write_text(conversion_log, encoding="utf-8")

    firmware = project_dir / "firmware"
    if not firmware.is_dir():
        firmware = project_dir / "src" / "firmware"
    cpp_files = sorted(p.name for p in firmware.glob("*.cpp")) if firmware.is_dir() else []
    if not cpp_files:
        raise StructuredError(
            "NO_FIRMWARE_OUTPUT",
            STATUS_FAILED,
            f"hls4ml reported success but no generated C++ is present in {firmware}",
        )
    defines_path = firmware / "defines.h"
    parameters_path = firmware / "parameters.h"
    defines_text = defines_path.read_text(encoding="utf-8") if defines_path.is_file() else None
    parameters_text = (
        parameters_path.read_text(encoding="utf-8") if parameters_path.is_file() else None
    )
    try:
        effective_config = hls_model.config.config.get("HLSConfig", {})
    except (AttributeError, TypeError):
        effective_config = {}
    requested = {
        "precision": normalized["precision"],
        "reuse_factor": normalized["reuse_factor"],
        "strategy": normalized["strategy"],
        "io_type": normalized["io_type"],
        "backend": normalized["backend"],
        "layer_config": (hls_config.get("LayerName") or {}),
    }
    audit = audit_config(requested, effective_config, defines_text, parameters_text)
    if spatial or is_qkeras:
        observed_layers = []
        for node in hls_model.get_layers():
            name = node.name
            config = (effective_hls_config.get("LayerName") or {}).get(name, {})
            overrides = requested["layer_config"].get(name, {})
            values = {}
            for option in ("ReuseFactor", "ParallelizationFactor", "Implementation", "TableSize"):
                value = node.get_attr(re.sub(r"(?<!^)(?=[A-Z])", "_", option).lower())
                if value is not None:
                    values[option] = value
                wanted = overrides.get(option)
                if wanted is not None and str(value).lower() != str(wanted).lower():
                    raise _fail(f"hls_config.LayerName.{name}.{option}", f"emitted value {wanted}", value)
            observed_layers.append({
                "layer": name, "class_name": node.class_name,
                "output_shape": [int(dim) for dim in node.get_output_variable().shape],
                "precision": {key: str(value.precision) for key, value in node.types.items()},
                "effective": values, "configured": config,
            })
        audit["qkeras_layers" if is_qkeras else "spatial_layers"] = observed_layers
    return {
        "loader": loader,
        "conversion_log": {"path": str(log_path), "sha256": sha256_file(log_path),
                           "bytes": log_path.stat().st_size},
        "firmware_files": sorted(
            str(path.relative_to(project_dir)).replace("\\", "/")
            for path in firmware.rglob("*")
            if path.is_file()
        ),
        "defines": {
            "path": str(defines_path),
            "sha256": sha256_file(defines_path) if defines_path.is_file() else None,
        },
        "parameters": {
            "path": str(parameters_path),
            "sha256": sha256_file(parameters_path) if parameters_path.is_file() else None,
        },
        "effective_config_audit": audit,
        "environment": {
            "python": sys.version.split()[0],
            "hls4ml": getattr(hls4ml, "version", None) or getattr(hls4ml, "__version__", None),
        },
        "hls4ml_config_path": str(project_dir / "hls4ml_config.yml"),
        "hls4ml_config_sha256": (
            sha256_file(project_dir / "hls4ml_config.yml")
            if (project_dir / "hls4ml_config.yml").is_file()
            else None
        ),
    }


def _base_report() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "stage": "altera_hls_convert",
        "skill": SKILL_NAME,
        "skill_path": str(SKILL / "SKILL.md"),
        "status": STATUS_FAILED,
        "error_code": None,
        "reasons": [],
        "missing_evidence": {},
        "contract": None,
        "template": None,
        "backend": None,
        "target_part": None,
        "config_applied": None,
        "effective_config": None,
        "artifacts": {},
        "environment": {"python": sys.version.split()[0]},
        "numerical_verdict": "NOT_EVALUATED_BY_THIS_SCRIPT",
    }


def _apply_error(report: dict, error: StructuredError) -> dict:
    report["status"] = error.status
    report["error_code"] = error.code
    report["reasons"].append(error.message)
    report["missing_evidence"].update(error.missing_evidence)
    if error.field:
        report["failed_field"] = error.field
    if error.details:
        report["error_details"] = dict(error.details)
    return report


def run(args: argparse.Namespace, *, importer: Callable[[str], Any] | None = None) -> dict:
    """Execute one conversion attempt and return the evidence report."""
    importer = importer or importlib.import_module
    report = _base_report()
    output_dir = args.output.resolve()
    evidence_path = (
        args.evidence.resolve()
        if args.evidence
        else output_dir.parent / "convert-evidence.json"
    )
    effective_path = (
        args.effective_config.resolve()
        if args.effective_config
        else output_dir.parent / "effective-config.json"
    )

    try:
        contract_path = args.deployment.resolve()
        if not contract_path.is_file():
            raise StructuredError(
                "DEPLOYMENT_MISSING",
                STATUS_CONFIG_INVALID,
                f"deployment file not found: {contract_path}",
                field="--deployment",
                missing_evidence={"deployment": str(contract_path)},
            )
        report["contract"] = {
            "path": str(contract_path),
            "sha256": sha256_file(contract_path),
        }
        contract = read_yaml(contract_path)
        override = getattr(args, "backend", None)
        if override:
            # An explicit CLI backend is the request; the contract records the default.
            contract = dict(contract)
            contract["backend"] = override
        normalized = validate_contract(contract)
        report["config_applied"] = {
            key: normalized[key]
            for key in (
                "frontend",
                "precision",
                "reuse_factor",
                "strategy",
                "io_type",
                "clock_period_ns",
                "backend",
            )
        }

        probe = probe_hls4ml(importer)
        report["backend"] = backend_record(probe, normalized["backend"])
        report["environment"]["hls4ml"] = probe.version
        if not probe.imported:
            raise StructuredError(
                "HLS4ML_IMPORT_FAILED",
                STATUS_UNSUPPORTED,
                f"hls4ml is not installed or not importable: {probe.import_error}",
                missing_evidence={"python_module": "hls4ml"},
            )
        if not report["backend"]["requested_available"]:
            raise StructuredError(
                "HLS4ML_BACKEND_UNAVAILABLE",
                STATUS_UNSUPPORTED,
                f"requested backend {normalized['backend']!r} is not available in "
                f"hls4ml {probe.version}; available backends: "
                f"{report['backend']['available_backends']}",
                field="backend",
                missing_evidence={
                    "requested_backend": normalized["backend"],
                    "available_backends": report["backend"]["available_backends"],
                },
            )

        if args.probe_only:
            report["status"] = STATUS_SUPPORTED
            report["error_code"] = None
            report["reasons"].append(
                "probe only: hls4ml and the requested backend are available; "
                "no conversion was run and no target part was resolved"
            )
            return report

        part_record = resolve_target_part(contract, contract_path)
        report["target_part"] = {
            "part": part_record["part"],
            "source": part_record["source"],
        }

        template_path = (args.template or DEFAULT_TEMPLATE).resolve()
        template = read_yaml(template_path)
        report["template"] = {
            "path": str(template_path),
            "sha256": sha256_file(template_path),
            "recorded_defaults": install_hls4ml_template_check(template),
        }
        hls_config = build_hls_config(contract, normalized, template)

        if output_dir.exists() and any(output_dir.iterdir()):
            raise StructuredError(
                "OUTPUT_NOT_EMPTY",
                STATUS_CONFIG_INVALID,
                f"output directory is not empty, refusing to overwrite: {output_dir}",
                field="--output",
            )
        artifacts = perform_conversion(
            normalized=normalized,
            contract_path=contract_path,
            part_record=part_record,
            hls_config=hls_config,
            project_dir=output_dir,
            importer=importer,
        )
        audit = artifacts["effective_config_audit"]
        effective_payload = {
            "schema_version": SCHEMA_VERSION,
            "stage": "altera_effective_config",
            "skill": SKILL_NAME,
            "contract": report["contract"],
            "target_part": report["target_part"],
            "requested": audit["requested"],
            "effective": audit,
            "environment": artifacts["environment"],
            "project_dir": str(output_dir),
            "artifacts": {
                "defines": artifacts["defines"],
                "parameters": artifacts["parameters"],
                "hls4ml_config": {
                    "path": artifacts["hls4ml_config_path"],
                    "sha256": artifacts["hls4ml_config_sha256"],
                },
            },
            "numerical_verdict": "NOT_EVALUATED_BY_THIS_SCRIPT",
        }
        write_json(effective_path, effective_payload)
        report["effective_config"] = {
            "audit": audit,
            "artifact": {
                "path": str(effective_path),
                "sha256": sha256_file(effective_path),
            },
        }
        report["artifacts"] = {
            "project_dir": str(output_dir),
            "conversion_log": artifacts["conversion_log"],
            "firmware_files": artifacts["firmware_files"],
            "defines": artifacts["defines"],
            "parameters": artifacts["parameters"],
            "hls4ml_config": {
                "path": artifacts["hls4ml_config_path"],
                "sha256": artifacts["hls4ml_config_sha256"],
            },
        }
        report["model_loader"] = artifacts["loader"]
        report["environment"].update(artifacts["environment"])
        report["reasons"].append(
            "conversion completed; effective configuration audited; numerical "
            "validation belongs to the G2/G3 stages"
        )
        report["status"] = STATUS_CONVERTED
        report["error_code"] = None
        return report
    except StructuredError as error:
        return _apply_error(report, error)
    except Exception as error:  # noqa: BLE001 - never fake a successful run
        return _apply_error(
            report,
            StructuredError(
                "UNEXPECTED_ERROR",
                STATUS_FAILED,
                f"unexpected {type(error).__name__}: {error}",
                details={"traceback_tail": traceback.format_exc().splitlines()[-5:]},
            ),
        )
    finally:
        try:
            write_json(evidence_path, report)
        except OSError:
            pass


def main(argv: list[str] | None = None, *,
         importer: Callable[[str], Any] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="convert_altera.py",
        description="Convert a Keras model with hls4ml's Altera/SYCL backend "
                    "(fail-closed when the backend is absent).",
    )
    parser.add_argument("--deployment", type=Path, required=True,
                        help="deployment contract YAML")
    parser.add_argument("--output", type=Path, required=True,
                        help="new hls4ml project directory")
    parser.add_argument("--backend", default=None,
                        help="backend name; defaults to the contract's backend "
                             "or altera_sycl")
    parser.add_argument("--probe-only", action="store_true",
                        help="only probe hls4ml and the requested backend")
    parser.add_argument("--evidence", type=Path, default=None,
                        help="conversion evidence JSON (default: output parent)")
    parser.add_argument("--effective-config", type=Path, default=None,
                        help="effective configuration JSON (default: output parent)")
    parser.add_argument("--template", type=Path, default=None,
                        help="hls4ml config template YAML")
    args = parser.parse_args(argv)
    report = run(args, importer=importer)
    summary = {
        "status": report["status"],
        "error_code": report["error_code"],
        "reasons": report["reasons"],
        "missing_evidence": report["missing_evidence"] or None,
        "backend": report.get("backend"),
        "target_part": report.get("target_part"),
        "effective_config_status": (
            (report.get("effective_config") or {}).get("audit", {}).get("status")
        ),
        "artifacts": report.get("artifacts"),
        "numerical_verdict": report["numerical_verdict"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return EXIT_FOR_STATUS.get(report["status"], EXIT_FAILED)


if __name__ == "__main__":
    raise SystemExit(main())
