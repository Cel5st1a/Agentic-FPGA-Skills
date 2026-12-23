#!/usr/bin/env python
"""Materialise an HLS IP Gen port/handshake/geometry record as `wrapper.json`.

The input is a machine-readable **port record** of the actual exported core (the
HLS IP Gen Beta 2026.1 report captured by the conversion run). This script does not
invent ports, handshakes or geometry: every number comes from the record, and the
finished wrapper is validated through the single shared boundary
`board-host-io/scripts/host_geometry.py`.

Fail-closed rules:

* a missing required field is `MISSING_FIELD` (exit 3) naming the exact field path;
* a part that still contains ``TBD`` is `PART_UNRESOLVED` (exit 3);
* port-width / element-count / grid contradictions are `GEOMETRY_CONFLICT` (exit 3);
* the shared `host_geometry` validator's refusal is `GEOMETRY_VALIDATION_FAILED`;
* an unknown interface style is `UNSUPPORTED_INTERFACE_STYLE` -- a new style needs
  an explicit tested rule, never a fallback.

`geometry_binding.mode` makes the evidence honest:

* ``generated_sources`` -- ``--core-verilog`` and ``--geometry-source`` were given;
  hashes are recorded and `host_geometry` re-reads the generated header/defines/
  bridge and compares every grid and element count against this record.
* ``manifest_only`` -- no generated source is bound locally; the wrapper says so and
  the live-source confirmation (`geometry_binding.status = NOT_RUN`) remains an
  explicit later gate. It is never silently upgraded to a verified binding.

Usage:
  python make_wrapper_json.py --manifest hls-ip-ports.json \
      --deployment deployment.yaml --output <board-dir>/wrapper.json \
      [--core-verilog <top>.v] [--geometry-source defines.h=...] \
      [--evidence <json>]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import traceback
from collections.abc import Mapping
from pathlib import Path
from typing import Any

SKILL = Path(__file__).resolve().parents[1]
SKILL_ROOT = SKILL.parent
SKILL_NAME = "altera-hls-convert"
SCHEMA_VERSION = 1
MANIFEST_SCHEMA_VERSION = 1
EXIT_OK = 0
EXIT_CONFIG_INVALID = 2
EXIT_BLOCKED = 3
EXIT_FAILED = 4

#: The two styles `host_geometry.py` knows today; kept in sync by import below.
HOST_GEOMETRY_STYLE_AP_VLD = "ap_vld_array_with_ap_ctrl_hs"
HOST_GEOMETRY_STYLE_AXIS = "axis_stream_with_ap_ctrl_hs"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Mapping[str, Any]) -> str:
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class WrapperError(Exception):
    """A fail-closed wrapper-materialisation condition."""

    def __init__(
        self,
        code: str,
        status: str,
        message: str,
        *,
        field: str | None = None,
        missing_evidence: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status = status
        self.message = message
        self.field = field
        self.missing_evidence = dict(missing_evidence or {})


def _field(record: Any, path: str) -> Any:
    node = record
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            raise WrapperError(
                "MISSING_FIELD",
                "BLOCKED",
                f"manifest is missing required field {path!r}",
                field=path,
                missing_evidence={path: {"expected": "present", "actual": None}},
            )
        node = node[part]
    return node


def _string(record: Any, path: str) -> str:
    value = _field(record, path)
    if not isinstance(value, str) or not value.strip():
        raise WrapperError(
            "MISSING_FIELD",
            "BLOCKED",
            f"manifest field {path!r} must be a nonempty string; got {value!r}",
            field=path,
            missing_evidence={path: {"expected": "nonempty string", "actual": value}},
        )
    return value.strip()


def _positive_int(record: Any, path: str) -> int:
    value = _field(record, path)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise WrapperError(
            "GEOMETRY_CONFLICT",
            "CONFIG_INVALID",
            f"manifest field {path!r} must be a positive integer; got {value!r}",
            field=path,
        )
    return value


def _grid(value: Any, path: str) -> dict:
    if not isinstance(value, dict):
        raise WrapperError(
            "MISSING_FIELD",
            "BLOCKED",
            f"manifest field {path!r} must be a mapping",
            field=path,
            missing_evidence={path: {"expected": "grid mapping", "actual": value}},
        )
    total = value.get("total_bits")
    integer = value.get("integer_bits")
    signed = value.get("signed")
    source = value.get("source")
    if isinstance(total, bool) or not isinstance(total, int) or total <= 0:
        raise WrapperError(
            "MISSING_FIELD",
            "BLOCKED",
            f"{path}.total_bits must be a positive integer; got {total!r}",
            field=f"{path}.total_bits",
        )
    if isinstance(integer, bool) or not isinstance(integer, int) or integer <= 0:
        raise WrapperError(
            "MISSING_FIELD",
            "BLOCKED",
            f"{path}.integer_bits must be a positive integer; got {integer!r}",
            field=f"{path}.integer_bits",
        )
    if not 1 <= integer <= total <= 64:
        raise WrapperError(
            "GEOMETRY_CONFLICT",
            "CONFIG_INVALID",
            f"{path}: expected 1 <= integer_bits <= total_bits <= 64",
            field=path,
        )
    if signed is not True:
        raise WrapperError(
            "GEOMETRY_CONFLICT",
            "CONFIG_INVALID",
            f"{path}.signed must be true (the host packer is signed two's complement)",
            field=f"{path}.signed",
        )
    if not isinstance(source, str) or not source.strip():
        raise WrapperError(
            "MISSING_FIELD",
            "BLOCKED",
            f"{path}.source must name where the grid was observed",
            field=f"{path}.source",
        )
    return {
        "total_bits": total,
        "integer_bits": integer,
        "signed": True,
        "source": source.strip(),
    }


def _layout(value: Any, path: str) -> dict:
    if not isinstance(value, dict):
        raise WrapperError(
            "MISSING_FIELD",
            "BLOCKED",
            f"manifest field {path!r} must be a mapping",
            field=path,
        )
    elements = value.get("elements")
    if isinstance(elements, bool) or not isinstance(elements, int) or elements <= 0:
        raise WrapperError(
            "MISSING_FIELD",
            "BLOCKED",
            f"{path}.elements must be a positive integer; got {elements!r}",
            field=f"{path}.elements",
        )
    flatten = value.get("flatten")
    if flatten != "c_order":
        raise WrapperError(
            "GEOMETRY_CONFLICT",
            "CONFIG_INVALID",
            f"{path}.flatten must be 'c_order'; got {flatten!r}",
            field=f"{path}.flatten",
        )
    return {"elements": elements, "flatten": "c_order"}


def normalize_manifest(manifest: Mapping[str, Any]) -> dict:
    """Validate the port record and return the wrapper core fields."""
    if not isinstance(manifest, dict):
        raise WrapperError(
            "MANIFEST_INVALID", "CONFIG_INVALID", "port record is not a mapping"
        )
    schema = manifest.get("schema_version")
    if schema != MANIFEST_SCHEMA_VERSION:
        raise WrapperError(
            "MANIFEST_INVALID",
            "CONFIG_INVALID",
            f"unsupported port-record schema {schema!r}; expected "
            f"{MANIFEST_SCHEMA_VERSION}",
            field="schema_version",
        )
    source = _field(manifest, "source")
    if not isinstance(source, dict):
        raise WrapperError(
            "MISSING_FIELD", "BLOCKED", "source must be a mapping", field="source"
        )
    for key in ("tool", "tool_version", "export_path", "extracted_at"):
        value = source.get(key)
        if not isinstance(value, str) or not value.strip():
            raise WrapperError(
                "MISSING_FIELD",
                "BLOCKED",
                f"manifest field 'source.{key}' must be a nonempty string; "
                f"got {value!r}",
                field=f"source.{key}",
                missing_evidence={
                    f"source.{key}": {"expected": "nonempty string", "actual": value}
                },
            )
    top = _string(manifest, "top")
    part = _string(manifest, "part")
    if "tbd" in part.lower():
        raise WrapperError(
            "PART_UNRESOLVED",
            "BLOCKED",
            f"part still contains TBD ({part!r}); the device OPN must come from the "
            "official golden_top.qsf / board profile",
            field="part",
            missing_evidence={"part": {"expected": "exact Agilex 5 OPN", "actual": part}},
        )
    clock = _field(manifest, "clock")
    if not isinstance(clock, dict):
        raise WrapperError(
            "MISSING_FIELD", "BLOCKED", "clock must be a mapping", field="clock"
        )
    _string(clock, "name")
    period = clock.get("period_ns")
    if isinstance(period, bool) or not isinstance(period, (int, float)) or period <= 0:
        raise WrapperError(
            "MISSING_FIELD",
            "BLOCKED",
            f"clock.period_ns must be a positive number; got {period!r}",
            field="clock.period_ns",
        )
    reset = _field(manifest, "reset")
    if not isinstance(reset, dict):
        raise WrapperError(
            "MISSING_FIELD", "BLOCKED", "reset must be a mapping", field="reset"
        )
    _string(reset, "name")
    polarity = reset.get("polarity")
    if polarity not in {"active_high", "active_low"}:
        raise WrapperError(
            "MISSING_FIELD",
            "BLOCKED",
            "reset.polarity must be active_high or active_low",
            field="reset.polarity",
        )
    handshake = _field(manifest, "handshake")
    if not isinstance(handshake, dict):
        raise WrapperError(
            "MISSING_FIELD", "BLOCKED", "handshake must be a mapping", field="handshake"
        )
    protocol = handshake.get("protocol")
    if protocol != "ap_ctrl_hs":
        raise WrapperError(
            "UNSUPPORTED_HANDSHAKE",
            "CONFIG_INVALID",
            f"handshake.protocol {protocol!r} is not supported; the host adapters "
            "drive ap_ctrl_hs cores with ap_start/ap_done",
            field="handshake.protocol",
            missing_evidence={"supported_handshakes": ["ap_ctrl_hs"]},
        )
    _string(handshake, "start")
    _string(handshake, "done")

    interface = _field(manifest, "interface")
    if not isinstance(interface, dict):
        raise WrapperError(
            "MISSING_FIELD", "BLOCKED", "interface must be a mapping", field="interface"
        )
    style = interface.get("style")
    if style not in {HOST_GEOMETRY_STYLE_AP_VLD, HOST_GEOMETRY_STYLE_AXIS}:
        raise WrapperError(
            "UNSUPPORTED_INTERFACE_STYLE",
            "CONFIG_INVALID",
            f"interface.style {style!r} is not known; supported: "
            f"{[HOST_GEOMETRY_STYLE_AP_VLD, HOST_GEOMETRY_STYLE_AXIS]}",
            field="interface.style",
            missing_evidence={
                "supported_styles": [HOST_GEOMETRY_STYLE_AP_VLD, HOST_GEOMETRY_STYLE_AXIS]
            },
        )
    input_layout = _layout(_field(manifest, "input_layout"), "input_layout")
    output_layout = _layout(_field(manifest, "output_layout"), "output_layout")
    input_grid = _grid(_field(manifest, "grids.input"), "grids.input")
    output_grid = _grid(_field(manifest, "grids.output"), "grids.output")

    interface_record: dict[str, Any] = {"style": style}
    if style == HOST_GEOMETRY_STYLE_AP_VLD:
        idle = handshake.get("idle")
        if not isinstance(idle, str) or not idle.strip():
            raise WrapperError(
                "MISSING_FIELD",
                "BLOCKED",
                "handshake.idle is required for an ap_vld core: the host adapter "
                "waits for ap_idle before starting a transaction",
                field="handshake.idle",
                missing_evidence={
                    "handshake.idle": {"expected": "ap_idle port name", "actual": idle}
                },
            )
        input_port = _string(interface, "input_port")
        input_vld = _string(interface, "input_vld")
        input_bits = _positive_int(interface, "input_bits")
        expected_input_bits = input_layout["elements"] * input_grid["total_bits"]
        if input_bits != expected_input_bits:
            raise WrapperError(
                "GEOMETRY_CONFLICT",
                "CONFIG_INVALID",
                f"interface.input_bits={input_bits} contradicts "
                f"input_layout.elements * grids.input.total_bits="
                f"{input_layout['elements']} * {input_grid['total_bits']} = "
                f"{expected_input_bits}",
                field="interface.input_bits",
            )
        result_outputs = interface.get("result_outputs")
        if (
            not isinstance(result_outputs, list)
            or not result_outputs
            or any(not isinstance(name, str) or not name for name in result_outputs)
            or len(set(result_outputs)) != len(result_outputs)
        ):
            raise WrapperError(
                "MISSING_FIELD",
                "BLOCKED",
                "interface.result_outputs must be a nonempty unique ordered list of "
                "scalar result port names",
                field="interface.result_outputs",
            )
        if output_layout["elements"] != len(result_outputs):
            raise WrapperError(
                "GEOMETRY_CONFLICT",
                "CONFIG_INVALID",
                f"output_layout.elements={output_layout['elements']} contradicts the "
                f"{len(result_outputs)} ap_vld result ports",
                field="output_layout.elements",
            )
        output_bits = interface.get("output_bits")
        if not isinstance(output_bits, dict) or set(output_bits) != set(result_outputs):
            raise WrapperError(
                "MISSING_FIELD",
                "BLOCKED",
                "interface.output_bits must map every result output to its port width",
                field="interface.output_bits",
            )
        for name in result_outputs:
            width = output_bits[name]
            if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
                raise WrapperError(
                    "MISSING_FIELD",
                    "BLOCKED",
                    f"interface.output_bits.{name} must be a positive integer",
                    field=f"interface.output_bits.{name}",
                )
            if width != output_grid["total_bits"]:
                raise WrapperError(
                    "GEOMETRY_CONFLICT",
                    "CONFIG_INVALID",
                    f"interface.output_bits.{name}={width} contradicts "
                    f"grids.output.total_bits={output_grid['total_bits']}",
                    field=f"interface.output_bits.{name}",
                )
        interface_record.update(
            {
                "input_port": input_port,
                "input_vld": input_vld,
                "input_bits": input_bits,
                "elements": input_layout["elements"],
                "result_outputs": list(result_outputs),
                "output_bits": {name: output_bits[name] for name in result_outputs},
            }
        )
        if "output_vld" in interface:
            interface_record["output_vld"] = _string(interface, "output_vld")
    else:
        input_port = _string(interface, "input_port")
        output_port = _string(interface, "output_port")
        input_lanes = _positive_int(interface, "input_lanes_per_beat")
        output_lanes = _positive_int(interface, "output_lanes_per_beat")
        lane_bits = _positive_int(interface, "lane_bits")
        output_lane_bits = interface.get("output_lane_bits", lane_bits)
        if (
            isinstance(output_lane_bits, bool)
            or not isinstance(output_lane_bits, int)
            or output_lane_bits <= 0
        ):
            raise WrapperError(
                "MISSING_FIELD",
                "BLOCKED",
                "interface.output_lane_bits must be a positive integer",
                field="interface.output_lane_bits",
            )
        if input_layout["elements"] % input_lanes:
            raise WrapperError(
                "GEOMETRY_CONFLICT",
                "CONFIG_INVALID",
                f"input_layout.elements={input_layout['elements']} is not divisible by "
                f"input_lanes_per_beat={input_lanes}",
                field="interface.input_lanes_per_beat",
            )
        if output_layout["elements"] % output_lanes:
            raise WrapperError(
                "GEOMETRY_CONFLICT",
                "CONFIG_INVALID",
                f"output_layout.elements={output_layout['elements']} is not divisible "
                f"by output_lanes_per_beat={output_lanes}",
                field="interface.output_lanes_per_beat",
            )
        if lane_bits < input_grid["total_bits"] or output_lane_bits < output_grid["total_bits"]:
            raise WrapperError(
                "GEOMETRY_CONFLICT",
                "CONFIG_INVALID",
                "lane slot is narrower than the recorded element width",
                field="interface.lane_bits",
            )
        tdata_bits = input_lanes * lane_bits
        output_tdata_bits = output_lanes * output_lane_bits
        for name, width in (("tdata_bits", tdata_bits),
                            ("output_tdata_bits", output_tdata_bits)):
            if width % 8:
                raise WrapperError(
                    "GEOMETRY_CONFLICT",
                    "CONFIG_INVALID",
                    f"interface.{name}={width} is not byte-aligned",
                    field=f"interface.{name}",
                )
        interface_record.update(
            {
                "input_port": input_port,
                "output_port": output_port,
                "element_types": {"input": input_grid, "output": output_grid},
                "stream": {
                    "input_elements": input_layout["elements"],
                    "output_elements": output_layout["elements"],
                    "input_lanes_per_beat": input_lanes,
                    "output_lanes_per_beat": output_lanes,
                    "input_beats_per_sample": input_layout["elements"] // input_lanes,
                    "output_beats_per_sample": output_layout["elements"] // output_lanes,
                    "lane_bits": lane_bits,
                    "output_lane_bits": output_lane_bits,
                    "element_bits": input_grid["total_bits"],
                    "output_element_bits": output_grid["total_bits"],
                    "tdata_bits": tdata_bits,
                    "output_tdata_bits": output_tdata_bits,
                },
            }
        )

    rom_image = {"grid": input_grid}
    declared_rom = manifest.get("rom_image")
    if isinstance(declared_rom, dict) and declared_rom.get("path"):
        rom_image["path"] = str(declared_rom["path"])
        if declared_rom.get("sha256"):
            rom_image["sha256"] = str(declared_rom["sha256"])
    return {
        "top": top,
        "part": part,
        "clock": {"name": clock["name"], "period_ns": period},
        "reset": {"name": reset["name"], "polarity": polarity},
        "handshake": {
            "protocol": protocol,
            "start": handshake["start"],
            "done": handshake["done"],
            **({"idle": handshake["idle"]} if "idle" in handshake else {}),
        },
        "interface": interface_record,
        "input_layout": input_layout,
        "output_layout": output_layout,
        "rom_image": rom_image,
        "output_grid": output_grid,
        "source": {key: source[key] for key in source},
    }


def import_host_geometry():
    """Import the single shared geometry boundary without duplicating its rules."""
    scripts = SKILL_ROOT / "board-host-io" / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    try:
        import host_geometry  # noqa: PLC0415 - imported after sys.path setup
    except Exception as exc:  # noqa: BLE001
        raise WrapperError(
            "HOST_GEOMETRY_UNAVAILABLE",
            "BLOCKED",
            f"cannot import the shared host_geometry.py contract: "
            f"{type(exc).__name__}: {exc}",
            missing_evidence={"module": str(scripts / "host_geometry.py")},
        ) from exc
    return host_geometry


def build_wrapper(
    manifest: Mapping[str, Any],
    deployment_path: Path,
    *,
    manifest_path: Path,
    core_verilog: Path | None = None,
    geometry_sources: Mapping[str, Path] | None = None,
) -> tuple[dict, dict]:
    """Validate the record through host_geometry and return (wrapper, validation)."""
    normalized = normalize_manifest(manifest)
    try:
        import yaml

        contract = yaml.safe_load(deployment_path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        raise WrapperError(
            "DEPLOYMENT_MISSING",
            "CONFIG_INVALID",
            f"deployment not found: {deployment_path}",
            field="--deployment",
        ) from exc
    except ImportError as exc:  # pragma: no cover - declared dependency
        raise WrapperError(
            "DEPENDENCY_MISSING", "BLOCKED", f"PyYAML is required: {exc}"
        ) from exc
    except (OSError, ValueError) as exc:
        raise WrapperError(
            "DEPLOYMENT_INVALID", "CONFIG_INVALID", f"cannot read deployment: {exc}"
        ) from exc
    if not isinstance(contract, dict) or not contract.get("precision"):
        raise WrapperError(
            "DEPLOYMENT_INVALID",
            "CONFIG_INVALID",
            "deployment has no precision; the wrapper grid cannot be checked",
            field="precision",
        )
    geometry_files: dict[str, str] = {}
    if geometry_sources:
        for key, path in geometry_sources.items():
            if not path.is_file():
                raise WrapperError(
                    "GEOMETRY_SOURCE_MISSING",
                    "BLOCKED",
                    f"geometry source {key!r} not found: {path}",
                    field=f"--geometry-source.{key}",
                    missing_evidence={f"--geometry-source.{key}": str(path)},
                )
            geometry_files[str(path)] = sha256_file(path)
    wrapper: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "skill": SKILL_NAME,
        "stage": "hls_ip_wrapper",
        "source": normalized["source"],
        "manifest": {
            "path": str(manifest_path),
            "sha256": sha256_file(manifest_path),
            "schema_version": MANIFEST_SCHEMA_VERSION,
        },
        "contract": str(deployment_path),
        "contract_sha256": sha256_file(deployment_path),
        "top": normalized["top"],
        "part": normalized["part"],
        "clock": normalized["clock"],
        "reset": normalized["reset"],
        "handshake": normalized["handshake"],
        "interface": normalized["interface"],
        "input_layout": normalized["input_layout"],
        "output_layout": normalized["output_layout"],
        "rom_image": normalized["rom_image"],
        "output_grid": normalized["output_grid"],
        "hardware_verified": False,
        "on_board_numerical": "NOT_RUN",
        "geometry_binding": {
            "mode": "generated_sources" if geometry_files else "manifest_only",
            "files": geometry_files,
            "status": "WRITTEN" if geometry_files else "NOT_RUN",
            "note": (
                "generated header/defines/bridge hashes are bound and re-read by "
                "host_geometry"
                if geometry_files
                else "no generated source is bound locally; the port record is the "
                "only evidence and live-source confirmation remains a later gate"
            ),
        },
    }
    if core_verilog is not None:
        if not core_verilog.is_file():
            raise WrapperError(
                "GEOMETRY_SOURCE_MISSING",
                "BLOCKED",
                f"core Verilog not found: {core_verilog}",
                field="--core-verilog",
            )
        wrapper["core_verilog"] = str(core_verilog)
        wrapper["core_verilog_sha256"] = sha256_file(core_verilog)
    if geometry_files and ("core_verilog" not in wrapper):
        raise WrapperError(
            "GEOMETRY_SOURCE_MISSING",
            "BLOCKED",
            "--geometry-source requires --core-verilog so host_geometry can locate "
            "the generated firmware directory",
            field="--core-verilog",
        )
    host_geometry = import_host_geometry()
    try:
        geometry = host_geometry.geometry_from_contract(
            contract, wrapper=wrapper, references=None
        )
    except ValueError as exc:
        raise WrapperError(
            "GEOMETRY_VALIDATION_FAILED",
            "CONFIG_INVALID",
            f"shared host_geometry.py rejected the wrapper: {exc}",
        ) from exc
    validation = {
        "schema_version": SCHEMA_VERSION,
        "status": "PASS",
        "producer": "board-host-io/scripts/host_geometry.py",
        "geometry": geometry.to_dict(),
        "geometry_files_checked": bool(geometry_files),
    }
    # The validated geometry is evidence, not a second source of truth: it is stored
    # under a distinct key so host_geometry does not treat this as a materialised
    # host record on the next read.
    wrapper["validated_geometry"] = validation["geometry"]
    return wrapper, validation


def run(args: argparse.Namespace) -> dict:
    report: dict = {
        "schema_version": SCHEMA_VERSION,
        "stage": "hls_ip_wrapper",
        "skill": SKILL_NAME,
        "status": "FAILED",
        "error_code": None,
        "reasons": [],
        "missing_evidence": {},
        "manifest": None,
        "contract": None,
        "wrapper": None,
        "validation": None,
        "numerical_verdict": "NOT_A_BOARD_OR_ACCEPTANCE_CLAIM",
    }
    output_path = args.output.resolve()
    evidence_path = (
        args.evidence.resolve()
        if args.evidence
        else output_path.parent / "wrapper-validation.json"
    )
    try:
        manifest_path = args.manifest.resolve()
        if not manifest_path.is_file():
            raise WrapperError(
                "MANIFEST_MISSING",
                "BLOCKED",
                f"port record not found: {manifest_path}",
                field="--manifest",
                missing_evidence={"manifest": str(manifest_path)},
            )
        deployment_path = args.deployment.resolve()
        report["manifest"] = {
            "path": str(manifest_path),
            "sha256": sha256_file(manifest_path),
        }
        report["contract"] = {
            "path": str(deployment_path),
            "sha256": (
                sha256_file(deployment_path) if deployment_path.is_file() else None
            ),
        }
        if output_path.exists():
            raise WrapperError(
                "OUTPUT_EXISTS",
                "CONFIG_INVALID",
                f"wrapper output already exists, refusing to overwrite: {output_path}",
                field="--output",
            )
        geometry_sources: dict[str, Path] = {}
        for entry in args.geometry_source or []:
            if "=" not in entry:
                raise WrapperError(
                    "MISSING_FIELD",
                    "CONFIG_INVALID",
                    f"--geometry-source expects NAME=PATH; got {entry!r}",
                    field="--geometry-source",
                )
            name, path = entry.split("=", 1)
            geometry_sources[name] = Path(path).resolve()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        wrapper, validation = build_wrapper(
            manifest,
            deployment_path,
            manifest_path=manifest_path,
            core_verilog=args.core_verilog.resolve() if args.core_verilog else None,
            geometry_sources=geometry_sources,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        digest = write_json(output_path, wrapper)
        report.update(
            {
                "status": "WRITTEN",
                "reasons": [
                    "wrapper.json written and accepted by the shared "
                    "host_geometry.py contract"
                ],
                "wrapper": {
                    "path": str(output_path),
                    "sha256": digest,
                    "geometry_binding": wrapper["geometry_binding"],
                },
                "validation": validation,
            }
        )
        return report
    except WrapperError as error:
        report["status"] = error.status
        report["error_code"] = error.code
        report["reasons"].append(error.message)
        report["missing_evidence"].update(error.missing_evidence)
        if error.field:
            report["failed_field"] = error.field
        return report
    except json.JSONDecodeError as error:
        report["status"] = "CONFIG_INVALID"
        report["error_code"] = "MANIFEST_INVALID"
        report["reasons"].append(f"port record is not valid JSON: {error}")
        return report
    except Exception as error:  # noqa: BLE001 - never write a wrapper on failure
        report["status"] = "FAILED"
        report["error_code"] = "UNEXPECTED_ERROR"
        report["reasons"].append(f"unexpected {type(error).__name__}: {error}")
        report["traceback_tail"] = traceback.format_exc().splitlines()[-5:]
        return report
    finally:
        try:
            write_json(evidence_path, report)
        except OSError:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="make_wrapper_json.py",
        description="Turn an HLS IP Gen port/handshake/geometry record into a "
                    "wrapper.json validated by host_geometry.py.",
    )
    parser.add_argument("--manifest", type=Path, required=True,
                        help="HLS IP Gen port record JSON")
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="wrapper.json output path")
    parser.add_argument("--core-verilog", type=Path, default=None,
                        help="exported top Verilog (optional source binding)")
    parser.add_argument("--geometry-source", action="append", default=None,
                        help="NAME=PATH of a generated defines/header/bridge file")
    parser.add_argument("--evidence", type=Path, default=None)
    args = parser.parse_args(argv)
    report = run(args)
    summary = {
        "status": report["status"],
        "error_code": report["error_code"],
        "reasons": report["reasons"],
        "missing_evidence": report["missing_evidence"] or None,
        "wrapper": report.get("wrapper"),
        "validated_geometry": (report.get("validation") or {}).get("geometry"),
        "numerical_verdict": report["numerical_verdict"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return {
        "WRITTEN": EXIT_OK,
        "CONFIG_INVALID": EXIT_CONFIG_INVALID,
        "BLOCKED": EXIT_BLOCKED,
        "FAILED": EXIT_FAILED,
    }.get(report["status"], EXIT_FAILED)


if __name__ == "__main__":
    raise SystemExit(main())
