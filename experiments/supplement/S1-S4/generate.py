"""Build Tables S1-S4 from the locked local evidence, or check a portable export.

Python 3.10+. Default: check the supplied files without the source archive.
Use --compare against the archive, or --write for a deliberate rebuild.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median, quantiles

HERE = Path(__file__).resolve().parent
OUT = HERE / "data"
PAPER = HERE.parent.parent.parent
ROOT = PAPER.parent
BUNDLE = ROOT / "rdtm-three-vendor-bundle"
VENDOR = BUNDLE / "vendor-sources"
LEDGER = PAPER / "notes/analysis/facts_ledger_v2.json"
V = {"amd": "AMD", "intel": "Intel", "gowin": "Gowin"}
MODEL = {
    "k1": "single-hidden-layer MLP",
    "keras_3layer": "three-hidden-layer MLP",
    "mlp": "waveform MLP encoder",
    "keras_conv1d_small": "four-channel 1D CNN",
    "asymmetric_cnn_fc": "64-sample CNN encoder",
    "keras_3layer_bn": "batch-normalized MLP",
    "keras_conv2d_model": "8 × 8 CNN",
    "qkeras_mnist_dense": "MNIST quantized MLP",
    "jettagger_conv2d": "jet-tagging CNN",
    "keras_dense100": "5 × 100 MLP",
    "branched_qonnx": "two-branch QONNX CNN",
    "qcnn_mnist": "MNIST quantized CNN",
    "autoencoder_conv2d": "32 × 32 image autoencoder",
    "fullkit_ours_encoder": "4-output residual encoder",
    "fullkit_pure_ae_encoder": "8-output residual encoder",
    "three_layer_keras_onnx": "three-hidden-layer MLP (ONNX)"
}
FILES = ["tableS1_AMD.csv", "tableS2_Intel.csv", "tableS3_Gowin.csv",
         "tableS4a_historical_runs.csv", "tableS4b_one_hour_runs.csv",
         "tableS4c_paired_statistics.csv"]
SOURCES = {}
CLAIMS = {}
EXP2 = "exp2_cross_vendor_3vendors"
EXP1 = "exp1_skills_vs_noskills_3vendors"
EQUAL = "exp1_equal_budget_anchor_2vendors"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    data = path.read_bytes()
    SOURCES[path.relative_to(ROOT).as_posix()] = hashlib.sha256(data).hexdigest()
    return data.decode("utf-8-sig")


def load(path):
    return json.loads(read(path))


def table(key):
    return load(BUNDLE / "tables" / (key + ".json"))["rows"]


def index(rows, key):
    d = {r[key]: r for r in rows}
    check(len(d) == len(rows), key + " not unique")
    return d


def link(name, text, row=None):
    if name is None:
        return dict(claim_id=None, ledger_source=None, evidence_qualifier=text)
    position, entry = CLAIMS[name]
    if row is not None:
        check(entry["observed"] == row, "Changed evidence: " + name)
    return dict(claim_id=name,
                ledger_source=f"paper/notes/analysis/facts_ledger_v2.json#/claims/{position}",
                evidence_qualifier=text)


def cols(row, fields):
    return {k: row[k] for k in fields.split()}


def label(r):
    return dict(model=MODEL[r["model"]], model_id=r["model"], vendor=V[r["vendor"]],
                board=r["board"], tier="T" + str(r["tier"]), equivalent_onnx=r["is_onnx_equiv"])


def deployment_tables():
    a1 = index(table("supp_amd_a1_same_bitstream_rtl"), "model")
    a2 = index([r for r in table("supp_amd_a2_csynth_kernel_ii")
                if r["table_group"] == "exp2_amd_15"], "model")
    i2 = index(table("supp_intel_i2_exp2_sof_sha256"), "model")
    g2 = index(table("supp_gowin_g2_counter_audit"), "model")
    amd = index(load(VENDOR / "amd/exp2_15models_amd.json")["rows"], "bitstream_sha256")
    interfaces = {x["bitstream_sha256"]: x for x in load(
        VENDOR / "amd/exp1_skills_vs_noskills_amd.json")["rows"] if x["skills_enabled"]}
    gowin = index(load(VENDOR / "gowin/exp2_gowin_15models.json")["rows"], "bitstream_sha256")
    result = {a: [] for a in V}
    for r in table(EXP2):
        a, m, sha = r["vendor"], r["model"], r["bitstream_sha256"]
        check(r["clock_mhz"] == 100 and r["latency_cycles"] / 100 == r["latency_us"], m)
        d = dict(**label(r), family=r["family"], clock_mhz=r["clock_mhz"], image_sha256=sha,
                 **cols(r, "logic_unit logic_used logic_pct mem_unit mem_used mem_pct "
                        "dsp_unit dsp_used dsp_pct setup_slack_ns"),
                 frames=r["g4_samples"], board_cycles=r["latency_cycles"], board_us=r["latency_us"],
                 timing_endpoint="engine median" if a == "gowin" else "adapter maximum",
                 uart_included=False, max_abs_error_vs_float=r["g4_vs_g1_max_abs_error"],
                 violations_vs_float=r["g4_vs_g1_violations"],
                 rtl_payload_mismatches=r["g4_vs_g3_mismatches"])
        if a == "amd":
            x, y, z = amd[sha], a2[m], a1.get(m, {})
            check(y["bitstream_sha256"] == sha and y["same_build_provenance_verified"]
                  and x["latency_cycles_max"] == d["board_cycles"]
                  and y["host_adapter_latency_us_max"] == d["board_us"], m)
            if z:
                check(z["bitstream_sha256"] == sha and z["same_bitstream_verified"]
                      and z["codeword_mismatches"] == d["rtl_payload_mismatches"], m)
            else:
                check(d["rtl_payload_mismatches"] is None, m)
            d.update(simulation="HLS C simulation and XSim RTL replay" if z else "HLS C simulation",
                     adapter_median_cycles=x["latency_cycles_median"],
                     c_simulation_tolerance_violations=x["g4_vs_csim_tolerance_violations"],
                     replay_frames=z.get("samples_compared"), replay_bits=z.get("bits_compared"),
                     replay_bit_mismatches=z.get("bit_mismatches"),
                     replay_cycle_field_mismatches=z.get("rtl_vs_g4_cycle_mismatches"),
                     **cols(y, "csynth_latency_min_cycles csynth_latency_max_cycles "
                            "csynth_ii_min_cycles csynth_ii_max_cycles kernel_theoretical_max_rate_khz "
                            "csynth_xml_sha256"), registers=x["resources"].get("registers_used"),
                     interface_style=interfaces.get(sha, {}).get("interface_style"))
            if sha in interfaces:
                check(interfaces[sha]["model"] == m, "AMD interface provenance")
            text = "Same-image RTL replay" if z else "C simulation only"
        elif a == "intel":
            x = i2[m]
            check(x["sof_sha256"] == sha and all(x[k] for k in x if k.endswith("_match")), m)
            d.update(simulation="Questa RTL", dsp_unit="Intel DSP blocks", run_directory=x["run_directory"],
                     sof_size_bytes=x["sof_size_bytes"],
                     quartus_digest_match=x["quartus_sha256sums_match"],
                     program_summary_match=x["program_summary_match"],
                     capture_program_summary_match=x["g4_audit_program_summary_match"],
                     direct_sof_digest_in_capture=False)
            text = "SOF digest linked through programming record"
        else:
            x, y = gowin[sha], g2[m]
            check(x["selected_candidate"] == y["candidate"] and y["uart_excluded"]
                  and x["samples"] == y["samples"] == d["frames"]
                  and y["min_cycles"] == y["max_cycles"] == y["median_cycles"] == d["board_cycles"]
                  and d["board_cycles"] - r["rtl_g3_median_cycles"] == y["g4_minus_g3_cycles"] == 3, m)
            d.update(simulation="XSim RTL", logic_unit="Total logic including arithmetic units",
                     dsp_unit="18 × 18 DSP equivalents", native_alias=x["model"], run_id=x["run_id"],
                     candidate=y["candidate"], board_min_cycles=y["min_cycles"],
                     board_max_cycles=y["max_cycles"], rtl_core_median_cycles=r["rtl_g3_median_cycles"],
                     board_minus_rtl_cycles=y["g4_minus_g3_cycles"])
            text = "Engine counter includes adapter overhead"
        d.update(link(f"ROW.{EXP2}.{a}/{m}", text, r))
        result[a].append(d)
    return result

ENDPOINT = {
    "csynth_kernel_max": "HLS kernel estimate (maximum)",
    "handwritten_sv_core": "handwritten RTL core",
    "core": "core",
    "archived board latency": "archived board latency",
    "adhoc_report": "historical report (boundary unknown)",
    "g4_live_board_median": "board engine median",
    "g4_live_board_median_g2_audited": "board engine median",
    "missing_in_adhoc": "missing from historical report",
}
GAPS = {"k1": "sigmoid not covered by fixed-point reference",
        "qkeras_mnist_dense": "exponent weight import unsupported by reference",
        "autoencoder_conv2d": "fallback after fixed-point reference rejection"}


def historical(deployments):
    archives = {a: load(VENDOR / a / f"exp1_skills_vs_noskills_{a}.json") for a in V}
    arm_rows = {"amd": archives["amd"]["rows"],
                "intel": [r for pair in archives["intel"]["pairs"] for r in pair["records"]]}
    native = {(a, r["model"], r["skills_enabled"]): r for a in arm_rows for r in arm_rows[a]}
    gowin = index(archives["gowin"]["rows"], "model")
    audit = load(VENDOR / "supplemental/gowin/g2_bare_counterexamples_forensics.json")
    audited = index(audit["comparison_table"], "model")
    extra = "fullkit_pure_ae_encoder"
    notes = index(audit["models"], "model")[extra]["findings"]
    check(any("lane1/sram-program.json" in e["snippet"] and "lane4p/sram-program.json" in e["snippet"]
              for note in notes for e in note["evidence"]), "Gowin candidate records")
    response = read(PAPER / "notes/review-sec4-3-20261213/author-response.md")
    check("至少 16 个" in response, "Gowin count adjudication")
    images = {(a, r["model_id"]): r for a in V for r in deployments[a]}
    out = []
    for r in table(EXP1):
        a, m = r["vendor"], r["model"]
        if a == "gowin" and m in audited:
            check(audited[m]["bare_median_us"] == r["without_latency_us"]
                  and audited[m]["with_median_us"] == r["with_latency_us"], m)
        for enabled in (True, False):
            prefix = "with_" if enabled else "without_"
            x = native.get((a, m, enabled), {})
            image = x.get("bitstream_sha256")
            run = x.get("run_id", x.get("run_dir"))
            time = r[prefix + "latency_us"]
            scope = ENDPOINT[r[prefix + "latency_scope"]]
            board_med = board_max = None
            primary = images.get((a, m))
            verified = r[prefix + "g4_verified"]
            source = "historical summary" if verified is not None else None
            gap = None
            if a == "gowin":
                run = gowin[m][prefix + "run_id"]
                if enabled:
                    check(run == primary["run_id"] and time == primary["board_us"], m)
                    image = primary["image_sha256"]
                    board_med, board_max = time, primary["board_max_cycles"] / 100
                elif m in audited:
                    board_med = audited[m]["bare_median_us"]
                    board_max = audited[m]["bare_g4_min_median_max"][2] / 100
                    if m == extra:
                        check(verified is None, m)
                        verified, source = 2, "two candidate records (lane1 and lane4p)"
            elif a == "amd":
                if enabled:
                    board_med, board_max = x["latency_us_median"], x["latency_us_max"]
                    check(board_max == r["with_board_adapter_us"], m)
                    if x["verdict"] == "PARTIAL":
                        gap = GAPS[m]
                else:
                    check(x["latency_us_max"] == time, m)
            else:
                board_max = x.get("g4_adapter_latency_us_max")
                board_med = x.get("g4_adapter_latency_us_median")
                if not enabled and x["verdict"] == "PARTIAL":
                    gap = "one of two candidates verified"
            d = dict(**label(r), arm="enabled" if enabled else "disabled", run_id=run,
                     image_sha256=image, same_image_as_experiment_2=(
                         image == primary["image_sha256"] if image and primary else None),
                     agent_harness=r["agent_harness"], language_model=r["llm_model"],
                     memory_mode=x.get("memory_mode"),
                     time_limit_s="unlimited" if x.get("timeout_sec") == 0 else x.get("timeout_sec"),
                     latency_us=time, endpoint=scope, board_median_us=board_med, board_max_us=board_max,
                     paired_ratio=None if enabled else r["speedup_without_over_with"],
                     board_pair_ratio=r["speedup_without_over_with"] if not enabled and scope in
                     ("archived board latency", "board engine median") else None,
                     signed_rank_delta_us=None, signed_rank_log_ratio=None,
                     eligible_candidates=r[prefix + "eligible"],
                     summary_verified_candidates=r[prefix + "g4_verified"],
                     documented_verified_candidates=verified, candidate_count_source=source,
                     archived_verdict=r[prefix + "verdict"], completion_gap=gap,
                     formatted_report=enabled if a == "gowin" else None,
                     prior_access_flag=(x.get("cross_run_artifact_reuse") if a == "amd"
                                        else x.get("prior_run_access_observed")),
                     artifact_reuse=x.get("cross_run_artifact_reuse") if a == "intel" else None,
                     raw_matcher_hits=None if enabled else r["without_prohibition_matcher_hits_raw"],
                     adjudicated_violations=None if enabled else r["without_prohibition_violations"],
                     **{k: r[prefix + k] for k in ("commands", "output_tokens", "reasoning_tokens",
                                                  "wall_clock_sec")})
            d.update(link(f"ROW.{EXP1}.{a}/{m}", "Equivalent input sensitivity" if
                          r["is_onnx_equiv"] else "Retained historical run", r))
            out.append(d)
    return out


def one_hour():
    runs = table(EQUAL)
    raw = {r["run_id"]: r for a, prefix in (("amd", "a3"), ("intel", "i4"))
           for r in load(VENDOR / f"supplemental/{a}/{prefix}_equal_budget_anchor_summary.json")["runs"]}
    on = {(r["vendor"], r["model"]): r for r in runs if r["skills_enabled"]}
    out = []
    for r in runs:
        a, m, run = r["vendor"], r["model"], r["run_id"]
        ena = r["skills_enabled"]
        x, y = raw[run], on[a, m]
        amd = a == "amd"
        digest = x["bitstream_sha256" if amd else "sof_sha256"]
        check(digest == r["bitstream_sha256"] and r["timeout_sec"] == 3600, run)
        rtl = None if amd else x["core_cycles"] / 100
        if not amd and not ena:
            check(rtl == r["rtl_latency_us"] and r["latency_us_max"] is None, run)
        remaining = r["wall_clock_sec"] - r["eda_and_verify_sec"]
        d = dict(vendor=V[a], board=r["board"], model=MODEL[m], model_id=m,
                 arm="enabled" if ena else "disabled", run_id=run, image_sha256=digest,
                 memory_mode=x["memory_mode"], **cols(r, "agent_harness llm_model reasoning_effort "
                 "timeout_sec timed_out wall_clock_sec agent_thinking_sec agent_thinking_and_other_sec "
                 "eda_and_verify_sec commands output_tokens cross_run_artifact_reuse prohibition_violations"),
                 unallocated_s=round(remaining - r["agent_thinking_sec"], 6) if amd else None,
                 board_median_us=r["latency_us_median"], board_max_us=r["latency_us_max"],
                 simulated_core_cycles=None if amd else x["core_cycles"], simulated_core_us=rtl,
                 host_uart_rtt_ms_mean=r["host_uart_rtt_ms_mean"],
                 board_median_ratio=r["latency_us_median"] / y["latency_us_median"] if amd and not ena else None,
                 board_max_ratio=r["latency_us_max"] / y["latency_us_max"] if amd and not ena else None,
                 rtl_over_board_max_ratio=rtl / y["latency_us_max"] if not amd and not ena else None,
                 rtl_over_rtl_ratio=rtl * 100 / raw[y["run_id"]]["core_cycles"] if not amd and not ena else None,
                 completion_gap=("design ranking unavailable" if amd and ena else
                                 "time limit reached" if r["timed_out"] else
                                 "one of two candidates verified" if x["run_id"].startswith("i4-")
                                 and "1_OF_2" in r["verdict"] else None),
                 frames=x["g4_samples"], max_abs_error_vs_float=r["g4_vs_g1_max_abs_error"],
                 violations_vs_float=r["g4_vs_g1_violations"], board_pass=r["hardware_g4_passed"],
                 verified_candidates=r["candidates_g4_verified"],
                 **cols(r, "setup_slack_ns selected_candidate verdict"))
        text = ("Board counter" if amd else "Board counter and RTL simulation" if ena else
                "RTL core and host round trip only")
        d.update(link(f"ROW.{EQUAL}.{a}/{run}", text, r))
        out.append(d)
    return out

def ranks(values):
    """Twice the midrank is an integer even for tied absolute differences."""
    ordered = sorted(abs(x) for x in values if x)
    rank = {x: 2 * (ordered.index(x) + 1) + ordered.count(x) - 1 for x in set(ordered)}
    signed = [(1 if x > 0 else -1) * rank[abs(x)] if x else 0 for x in values]
    pos, neg = sum(x for x in signed if x > 0), -sum(x for x in signed if x < 0)
    ways = Counter({0: 1})
    for x in signed:
        if x:
            ways.update({total + abs(x): n for total, n in ways.items()})
    p = min(1, 2 * sum(n for z, n in ways.items() if z <= min(pos, neg)) / (2 ** len(ordered)))
    return [x / 2 for x in signed], pos / 2, neg / 2, p


def paired_statistics(rows, portable=False):
    primary = "latency_us"
    # The last two 15-model rows reproduce the descriptive summaries in Fig. 2.
    groups = [
        ("AMD", "RTL core / HLS kernel maximum", primary, None, "amd15", 15, 8.26),
        ("AMD", "RTL core / board adapter maximum", "board_max_us", None, "amd15board", 15, 3.18),
        ("AMD", "RTL core / board adapter median", "board_median_us", None, None, 15, 3.44),
        ("Intel", "archived board latencies", primary, "archived board latency", None, 11, 4.37),
        ("Intel", "core latencies", primary, "core", None, 4, 1.49),
        ("Gowin", "historical report / board median", primary, ENDPOINT["adhoc_report"], None, 7, 2.04),
        ("Gowin", "audited board medians", primary, "board engine median", None, 3, 0.66),
        ("Intel", "descriptive only across both sources", primary, None, "intel15", 15, 3.28),
        ("Gowin", "descriptive only across both sources", primary, None, "gowin10", 10, 1.45),
        ("AMD", "RTL core / HLS kernel maximum", primary, None, "amd16", 16, None),
        ("AMD", "RTL core / board adapter maximum", "board_max_us", None, "amd16board", 16, None)]
    result = []
    for vendor, endpoint, field, within, claim, n, gm in groups:
        combined = endpoint.startswith("descriptive")
        extra = n == 16
        eligible = [r for r in rows if r["vendor"] == vendor and (extra or not r["equivalent_onnx"])]
        enabled = index([r for r in eligible if r["arm"] == "enabled"], "model_id")
        disabled = index([r for r in eligible if r["arm"] == "disabled"], "model_id")
        check(set(enabled) == set(disabled) and len(enabled) == (16 if extra else 15), endpoint)
        mapped = [r for r in disabled.values() if within is None or r["endpoint"] == within]
        taken = [r for r in mapped if r["latency_us"] is not None]
        check(len(taken) == n, endpoint)
        t0 = [r["latency_us"] for r in taken]
        t1 = [enabled[r["model_id"]][field] for r in taken]
        ratio = [a / b for a, b in zip(t0, t1)]
        delta = [round(a - b, 9) for a, b in zip(t0, t1)]
        log = [math.log(x) for x in ratio]
        dr, dp, dn, p = ranks(delta)
        lr, lp, ln, q = ranks(log)
        if field == primary and not extra and not combined:
            for r, x, y, z in zip(taken, dr, lr, ratio):
                check(math.isclose(r["paired_ratio"], z), r["model"])
                if portable:
                    check((r["signed_rank_delta_us"], r["signed_rank_log_ratio"]) == (x, y), r["model"])
                else:
                    r.update(signed_rank_delta_us=x, signed_rank_log_ratio=y)
        gmean = math.exp(math.fsum(log) / n)
        check(gm is None or round(gmean, 2) == gm, endpoint)
        q1, med, q3 = quantiles(ratio, n=4, method="inclusive")
        d = dict(vendor=vendor, cohort="with equivalent ONNX" if extra else "canonical models",
                 comparison=endpoint, retained_pairs=len(enabled), eligible_pairs=len(mapped),
                 analyzable_pairs=n, enabled_faster=sum(t > 1 for t in ratio),
                 tied=sum(t == 1 for t in ratio), disabled_faster=sum(t < 1 for t in ratio),
                 geometric_mean=gmean, median=med, q1=q1, q3=q3, minimum=min(ratio),
                 maximum=max(ratio), w_plus_delta_us=None if combined else dp,
                 w_minus_delta_us=None if combined else dn, p_delta_us=None if combined else p,
                 w_plus_log_ratio=None if combined else lp, w_minus_log_ratio=None if combined else ln,
                 p_log_ratio=None if combined else q)
        if not portable:
            text = ("Descriptive ratios only" if combined else
                    "ONNX sensitivity only" if extra else "Recomputed from Table S4a")
            d.update(link("STAT.E1.summary." + claim if claim else None, text))
        result.append(d)
    return result


def scalar(x):
    if x is None:
        return "NA"
    if isinstance(x, bool):
        return str(x).lower()
    if isinstance(x, float):
        check(math.isfinite(x), "Nonfinite value")
        return str(int(x)) if x.is_integer() else str(x)
    check(isinstance(x, (str, int)) and str(x).strip(), repr(x))
    return str(x)


def serialize(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        check(r.keys() == rows[0].keys(), "Inconsistent fields")
        writer.writerow({k: scalar(x) for k, x in r.items()})
    return buf.getvalue().encode("utf-8")


def validate(tables):
    amd, intel, gowin, hist, hour, stats = tables
    check([len(r) for r in tables] == [15, 16, 15, 92, 8, 11], "Table lengths")
    expected = [(0.12, 47.48, 848.65), (0.51, 72.04, 2265.32), (1.41, 64.53, 2219.33)]
    for rows, times in zip((amd, intel, gowin), expected):
        latency = [r["board_us"] for r in rows if not r["equivalent_onnx"]]
        check(len(latency) == 15 and (min(latency), median(latency), max(latency)) == times,
              "Experiment 2 latency summary")
        for r in rows:
            check(r["setup_slack_ns"] > 0 and r["violations_vs_float"] == 0 and
                  r["board_cycles"] / r["clock_mhz"] == r["board_us"] and not r["uart_included"]
                  and re.fullmatch("[a-f0-9]{64}", r["image_sha256"]), r["model"])
    check(sum(r["replay_frames"] or 0 for r in amd) == 768 and
          sum(r["replay_bits"] or 0 for r in amd) == 65536 and
          sum(r["replay_cycle_field_mismatches"] or 0 for r in amd) == 512 and
          sum(r["rtl_payload_mismatches"] is None for r in amd) == 12, "AMD replay coverage")
    check(all(r["capture_program_summary_match"] and not r["direct_sof_digest_in_capture"]
              for r in intel), "Intel digest provenance")
    check(sum(r["frames"] for r in gowin) == 3528 and all(r["board_minus_rtl_cycles"] == 3
          for r in gowin), "Gowin counter comparison")
    primary = [r for r in hist if not r["equivalent_onnx"]]
    check(sum(r["paired_ratio"] is not None for r in primary) == 40, "Historical pairs")
    workload = {
        "AMD": [(1953, 656916, 16.08, 30, 1), (667, 340634, 2.53, 16, None)],
        "Intel": [(1893, 410487, 44.83, 30, 0), (946, 412273, 4.07, 29, None)],
        "Gowin": [(618, 160114, 3.18, 31, 15), (905, 408987, 3.33, 16, None)]}
    for vendor in workload:
        for i, arm in enumerate(("enabled", "disabled")):
            rows = [r for r in primary if r["arm"] == arm and r["vendor"] == vendor]
            cmd, tokens, hours, n, images = workload[vendor][i]
            check(len(rows) == 15 and sum(r["commands"] for r in rows) == cmd and
                  sum(r["output_tokens"] for r in rows) == tokens and
                  round(sum(r["wall_clock_sec"] for r in rows) / 3600, 2) == hours and
                  sum(r["documented_verified_candidates"] for r in rows
                      if r["documented_verified_candidates"] is not None) == n, vendor + " " + arm)
            if i == 0:
                check(sum(r["same_image_as_experiment_2"] for r in rows) == images, vendor)
            elif vendor == "Gowin":
                check(sum(r["documented_verified_candidates"] is None for r in rows) == 7 and
                      sum(r["latency_us"] is None for r in rows) == 5 and
                      sum(r["adjudicated_violations"] is None for r in rows) == 2, "Gowin unknowns")
            elif vendor == "Intel":
                check(sum(r["artifact_reuse"] is True for r in rows) == 14 and
                      sum(r["artifact_reuse"] is None for r in rows) == 1, "Intel reuse")
    check(all(r["timeout_sec"] == 3600 and r["board_pass"] and r["violations_vs_float"] == 0
              for r in hour), "One-hour board results")
    check(sum(r["board_median_us"] is None for r in hour) == 2, "Intel counter availability")
    for metric, target in (("board_median_ratio", [0.48, 1.15]), ("board_max_ratio", [0.41, 1.06]),
                           ("rtl_over_board_max_ratio", [4.03, 6.09]), ("rtl_over_rtl_ratio", [4.05, 6.10])):
        check(sorted(round(r[metric], 2) for r in hour if r[metric] is not None) == target, metric)
    expected_stats = paired_statistics(hist, portable=True)
    for r, expected_row in zip(stats, expected_stats):
        for key, value in expected_row.items():
            check(math.isclose(r[key], value, rel_tol=1e-13) if isinstance(value, float)
                  else r[key] == value, (r["comparison"], key))


def parse(value):
    if value in ("NA", "true", "false"):
        return {"NA": None, "true": True, "false": False}[value]
    if re.fullmatch(r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?", value):
        return float(value)
    return value


def portable_check():
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    tables = []
    for name in FILES:
        raw = (OUT / name).read_bytes()
        check(hashlib.sha256(raw).hexdigest() == manifest["csv_sha256"][name], name + " checksum")
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
        tables.append([{k: parse(v) for k, v in row.items()} for row in reader])
    validate(tables)
    print("Verified six CSV digests and all summary checks, including eleven S4c rows.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true", help="rebuild from the local archive")
    group.add_argument("--compare", action="store_true", help="compare to the local archive")
    args = ap.parse_args()
    if args.write or args.compare:
        claims = load(LEDGER)["claims"]
        CLAIMS.update({r["claim_id"]: (i, r) for i, r in enumerate(claims)})
        deployments = deployment_tables()
        hist = historical(deployments)
        hour = one_hour()
        stats = paired_statistics(hist)
        tables = [*deployments.values(), hist, hour, stats]
        validate(tables)
        data = {name: serialize(rows) for name, rows in zip(FILES, tables)}
        manifest = {
            "edition": "2026-12-13.1",
            "generator": "generate.py",
            "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "format": "UTF-8 CSV, LF, NA for unavailable or inapplicable fields",
            "rows": dict(zip(FILES, map(len, tables))),
            "csv_sha256": {name: hashlib.sha256(raw).hexdigest() for name, raw in data.items()},
            "source_sha256": SOURCES
        }
        data["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
        if args.write:
            OUT.mkdir(exist_ok=True)
        for name, raw in data.items():
            if args.write:
                (OUT / name).write_bytes(raw)
            else:
                check(raw == (OUT / name).read_bytes(), "Archive comparison differs: " + name)
        print("Built from local sources." if args.write else "Exact archive comparison passed.")
    portable_check()


if __name__ == "__main__":
    main()
