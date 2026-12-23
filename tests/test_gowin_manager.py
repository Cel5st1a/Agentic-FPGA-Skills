import json
import sys
from contextlib import nullcontext
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gowin-manager/scripts"))
import run_gowin  # noqa: E402
from signoff_gowin import (  # noqa: E402
    PROFILE,
    clock_network,
    coverage,
    load_profile,
    pins,
    resources,
    timing,
)

DATA = HERE / "data/gowin-manager"
FACTS = load_profile(PROFILE)[1]


@pytest.mark.parametrize("override,expected", [(None, 2), (0, 0), (1, 1)])
def test_stable_input_route_option(tmp_path, monkeypatch, override, expected):
    wrapper = dict(build_inputs={}, rtl=[], rom=[], interface={"stable_until_done": True})
    (tmp_path / "wrapper.json").write_text(json.dumps(wrapper))
    runtime = tmp_path / "runtime.json"
    runtime.write_text(json.dumps({"gw_sh": "test"}))
    monkeypatch.setattr(run_gowin, "exclusive", nullcontext)

    def fail_routing(argv, cwd, console, timeout):
        assert argv == ["test", "build.tcl"]
        assert timeout == 900
        script = (cwd / "build.tcl").read_text()
        assert script.count("set_option -route_option") == 1
        assert f"set_option -route_option {expected}\n" in script
        assert "run syn\nrun pnr\n" in script
        return 1

    monkeypatch.setattr(run_gowin, "run_owned", fail_routing)
    with pytest.raises(ValueError, match="Gowin build failed"):
        run_gowin.build(tmp_path, runtime_path=runtime, route_option=override)


def test_routed_report_excerpts():
    assert timing((DATA / "paths.tr").read_text()) == {
        "Setup": 18.421,
        "Hold": 0.304,
        "Recovery": 9.231,
        "Removal": 10.667,
    }
    usage = resources((DATA / "resources.txt").read_text(), FACTS.gowin.caps)
    assert [usage[k]["used"] for k in ("lut", "ff", "bram", "dsp")] == [559, 747, 10, 2]
    assert usage["dsp"]["primitives"] == {"MULT27X36": 1}
    assert pins((DATA / "pin.html").read_text(), FACTS)["uart_rx"]["pin"] == "V14"


@pytest.mark.parametrize(
    "kind,slack", [("Setup", "18.421"), ("Hold", "0.304"), ("Removal", "10.667")]
)
def test_reject_negative_slack(kind, slack):
    text = (DATA / "paths.tr").read_text().replace(slack, "-1.977", 1)
    with pytest.raises(ValueError, match=kind):
        timing(text)


def test_missing_recovery():
    text = (DATA / "paths.tr").read_text().replace("Recovery Paths Table", "Unreported")
    with pytest.raises(ValueError, match="Recovery"):
        timing(text)


def test_pin_mismatch():
    with pytest.raises(ValueError, match="uart_rx Y14"):
        pins((DATA / "pin.html").read_text().replace("V14/5", "Y14/5"), FACTS)


def test_resource_over_capacity():
    with pytest.raises(ValueError, match="DSP capacity"):
        resources(
            (DATA / "resources.txt").read_text().replace("2/298", "300/298"),
            FACTS.gowin.caps,
        )


def test_fractional_routed_dsp_usage():
    report = (DATA / "resources.txt").read_text().replace("2/298", "1.5/298")
    usage = resources(report, FACTS.gowin.caps)
    assert usage["dsp"]["used"] == 1.5
    assert usage["dsp"]["percent"] == 150 / 298


def test_missing_generated_clock():
    with pytest.raises(ValueError):
        coverage((DATA / "paths.tr").read_text())


def test_core_uses_primary_global_clock():
    report = "6. Global Clock Signals\n  sys_clk_d | PRIMARY | PBR3\n  clk | PRIMARY | PTR1 PTR2\n"
    assert clock_network(report) == "PTR1 PTR2"
    with pytest.raises(ValueError, match="primary global clock"):
        clock_network(report.replace("clk | PRIMARY", "clk | LW"))
