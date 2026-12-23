#!/usr/bin/env python
"""Independent multi-candidate G1-G4 and Odatix Pareto frontier auditor for Altera.

Recomputes every numerical gate and Pareto rank strictly from raw files (never trusts
pre-computed summaries). Explicitly rejects the four controlled negative cases:
  1. Forged G2 summary (summary claims PASS while raw g2-codes.json mismatches / violates).
  2. Replaced G3 source (g3-evidence.json binds a different g2-codes or RTL digest).
  3. Shortened G4 summary (raw events.jsonl has fewer samples than required or differs from summary).
  4. Tampered Odatix Pareto front (claimed frontier differs from recomputed non_dominated_sort).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def non_dominated_sort_objectives(points: list[list[float]]) -> list[list[int]]:
    """Compute Pareto fronts using native `odatix.dse.objectives.non_dominated_sort` when installed,
    falling back to an identical exact minimization non-dominated sort otherwise.
    """
    try:
        from odatix.dse.objectives import non_dominated_sort  # type: ignore[import-not-found]

        return [list(front) for front in non_dominated_sort(points)]
    except ImportError:
        pass

    n = len(points)
    dominates: list[list[int]] = [[] for _ in range(n)]
    dom_count = [0] * n
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if all(points[i][k] <= points[j][k] for k in range(len(points[i]))) and any(
                points[i][k] < points[j][k] for k in range(len(points[i]))
            ):
                dominates[i].append(j)
            elif all(points[j][k] <= points[i][k] for k in range(len(points[i]))) and any(
                points[j][k] < points[i][k] for k in range(len(points[i]))
            ):
                dom_count[i] += 1
    fronts: list[list[int]] = []
    current = [i for i in range(n) if dom_count[i] == 0]
    while current:
        fronts.append(sorted(current))
        nxt: list[int] = []
        for i in current:
            for j in dominates[i]:
                dom_count[j] -= 1
                if dom_count[j] == 0:
                    nxt.append(j)
        current = nxt
    return fronts


def _load_g1_rows(path: Path) -> list[list[float]]:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(raw, dict):
        raw = next(raw[k] for k in ("outputs", "samples", "data") if k in raw)
    return [[float(v) for v in (r if isinstance(r, list) else [r])] for r in raw]


def audit_candidate(
    candidate: dict[str, Any],
    *,
    g1_path: Path,
    expected_samples: int = 256,
    atol: float = 0.001,
    rtol: float = 0.001,
) -> dict[str, Any]:
    """Independently re-verify one candidate's raw G2, G3, and G4 files."""
    cid = str(candidate["id"])
    g1_rows = _load_g1_rows(g1_path)
    if len(g1_rows) != expected_samples:
        raise ValueError(f"{cid}: G1 has {len(g1_rows)} samples, expected {expected_samples}")

    # 1) Raw G2 verification (catches Forged G2 Summary)
    g2_codes_path = Path(candidate["g2_codes"])
    g2_summary_path = Path(candidate["g2_summary"])
    g2_codes_doc = json.loads(g2_codes_path.read_text(encoding="utf-8"))
    g2_summary_doc = json.loads(g2_summary_path.read_text(encoding="utf-8"))
    g2_codes = g2_codes_doc["codes"]
    fmt = g2_codes_doc["format"]
    scale = float(1 << (int(fmt["total_bits"]) - int(fmt["integer_bits"])))
    if len(g2_codes) != expected_samples:
        raise ValueError(f"{cid}: G2_FORGED_OR_SHORT: raw g2_codes has {len(g2_codes)} != {expected_samples}")
    g2_viols = 0
    g2_max_err = 0.0
    for r_code, r_g1 in zip(g2_codes, g1_rows, strict=True):
        for c, ref in zip(r_code, r_g1, strict=True):
            err = abs((c / scale) - ref)
            if err > g2_max_err:
                g2_max_err = err
            if err > atol + rtol * abs(ref):
                g2_viols += 1
    claimed_g2_status = (g2_summary_doc.get("g1_comparison") or {}).get("status")
    if g2_viols > 0 or claimed_g2_status != "PASS":
        raise ValueError(
            f"{cid}: G2_FORGED_SUMMARY: raw recomputation violations={g2_viols}, claimed={claimed_g2_status!r}"
        )
    claimed_max = (g2_summary_doc.get("g1_comparison") or {}).get("max_abs_error")
    if claimed_max is not None and abs(float(claimed_max) - g2_max_err) > 1e-9:
        raise ValueError(
            f"{cid}: G2_FORGED_SUMMARY: claimed max_abs_error={claimed_max} != recomputed {g2_max_err}"
        )

    # 2) Raw G3 provenance verification (catches Replaced G3 Source)
    g3_path = Path(candidate["g3_evidence"])
    g3_doc = json.loads(g3_path.read_text(encoding="utf-8"))
    if g3_doc.get("status") != "PASSED" or g3_doc.get("numerical_verdict") != "G3_PASSED":
        raise ValueError(f"{cid}: G3_NOT_PASSED: status={g3_doc.get('status')!r}")
    actual_g2_sha = sha256_file(g2_codes_path)
    recorded_g2_sha = ((g3_doc.get("inputs") or {}).get("g2_codes") or {}).get("sha256")
    if recorded_g2_sha != actual_g2_sha:
        raise ValueError(
            f"{cid}: G3_SOURCE_REPLACED: g3 recorded g2_codes sha256={recorded_g2_sha} != actual {actual_g2_sha}"
        )
    expected_rtl_sha = candidate.get("expected_rtl_file_sha256")
    if expected_rtl_sha:
        rtl_files = (g3_doc.get("rtl") or {}).get("files") or {}
        for fname, exp_hash in expected_rtl_sha.items():
            if rtl_files.get(fname) != exp_hash:
                raise ValueError(
                    f"{cid}: G3_SOURCE_REPLACED: RTL file {fname!r} sha256={rtl_files.get(fname)} != {exp_hash}"
                )

    # 3) Raw G4 events.jsonl verification (catches Shortened G4 Summary)
    g4_audit_path = Path(candidate["g4_audit"])
    g4_doc = json.loads(g4_audit_path.read_text(encoding="utf-8"))
    events_path = Path(candidate["g4_events_jsonl"])
    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(events) != expected_samples:
        raise ValueError(
            f"{cid}: G4_SHORTENED_SUMMARY: raw events.jsonl has {len(events)} != {expected_samples} samples"
        )
    if g4_doc.get("status") != "PASSED":
        raise ValueError(f"{cid}: G4_NOT_PASSED: status={g4_doc.get('status')!r}")
    g4_viols = 0
    g4_max_err = 0.0
    cycles = []
    for idx, ev in enumerate(events):
        if int(ev["sample"]) != idx:
            raise ValueError(f"{cid}: G4_SHORTENED_SUMMARY: non-contiguous sample index {ev['sample']} at row {idx}")
        cycles.append(int(ev["cycles"]))
        for c, ref in zip(ev["codes"], g1_rows[idx], strict=True):
            err = abs((int(c) / scale) - ref)
            if err > g4_max_err:
                g4_max_err = err
            if err > atol + rtol * abs(ref):
                g4_viols += 1
        if ev["codes"] != g2_codes[idx]:
            raise ValueError(f"{cid}: G4_VS_G2_MISMATCH at sample {idx}: {ev['codes']} != {g2_codes[idx]}")
    if g4_viols > 0:
        raise ValueError(f"{cid}: G4_NUMERICAL_FAILED: recomputed violations={g4_viols}")

    return {
        "id": cid,
        "dsp": int(candidate["dsp"]),
        "adapter_cycles": int(sorted(cycles)[len(cycles) // 2]),
        "g2_max_abs_error": g2_max_err,
        "g4_max_abs_error": g4_max_err,
        "samples": expected_samples,
    }


def finalize_pareto_audit(
    manifest: dict[str, Any],
    *,
    g1_path: Path,
    expected_samples: int = 256,
) -> dict[str, Any]:
    """Recompute all candidate gates and Odatix non-dominated frontier from raw files."""
    candidates = manifest.get("candidates") or []
    if len(candidates) < 2:
        raise ValueError("PARETO_REQUIRES_AT_LEAST_TWO_CANDIDATES")

    verified = [
        audit_candidate(c, g1_path=g1_path, expected_samples=expected_samples)
        for c in candidates
    ]
    points = [[float(v["adapter_cycles"]), float(v["dsp"])] for v in verified]
    recomputed_fronts = non_dominated_sort_objectives(points)
    recomputed_front0_ids = sorted(verified[i]["id"] for i in recomputed_fronts[0])

    claimed_front0 = manifest.get("claimed_pareto_front_ids")
    if claimed_front0 is not None:
        if sorted(claimed_front0) != recomputed_front0_ids:
            raise ValueError(
                f"ODATIX_FRONTIER_TAMPERED: claimed front0={sorted(claimed_front0)} "
                f"!= recomputed {recomputed_front0_ids}"
            )

    return {
        "status": "PASSED",
        "candidates": verified,
        "recomputed_fronts_indices": recomputed_fronts,
        "recomputed_front0_ids": recomputed_front0_ids,
    }
