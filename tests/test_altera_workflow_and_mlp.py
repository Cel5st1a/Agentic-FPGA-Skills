"""Offline MLP adapter geometry checks; no hardware or EDA subprocesses."""

import importlib.util
import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

SKILLS = Path(__file__).resolve().parents[1]
ROOT = SKILLS.parents[1]
LINE = SKILLS / "scripts/line"


def workflow_module():
    sys.path.insert(0, str(LINE))
    import altera_workflow
    return altera_workflow


def test_mlp_archive_reference(tmp_path):
    module = workflow_module()
    output = tmp_path / "fixed"
    assert module.fixed.main([
        "--keras-archive", str(ROOT / "starter-models/mlp/original/encoder.keras"),
        "--inputs", str(ROOT / "starter-models/mlp/verification/inputs.json"),
        "--g1-reference", str(ROOT / "starter-models/mlp/verification/original-python-output.json"),
        "--output", str(output), "--precision", "ap_fixed<32,12>",
        "--dense-rescale", "trunc_zero",
    ]) == 0
    report = module.read_json(output / "fixed-reference.json")
    assert report["g1_comparison"]["values"] == 1024
    assert report["g1_comparison"]["violations"] == 0
    assert report["sigmoid_lut"] is None


@pytest.fixture
def bundle(tmp_path):
    import h5py
    import yaml

    module = workflow_module()
    write = module.write_json
    model = {"config": {"layers": [
        {"name": "input", "class_name": "InputLayer", "config": {"batch_input_shape": [None, 1]}},
        {"name": "dense", "class_name": "Dense", "config": {"units": 1, "activation": "linear"},
         "inbound_nodes": [[["input", 0, 0, {}]]]},
    ], "output_layers": [["dense", 0, 0]]}}
    write(tmp_path / "model.json", model)
    with h5py.File(tmp_path / "weights.h5", "w") as h:
        group = h.create_group("dense")
        group.create_dataset("kernel:0", data=[[0.5]])
        group.create_dataset("bias:0", data=[0.0])
    write(tmp_path / "inputs.json", [[0.5], [0.5]])
    write(tmp_path / "reference.json", [[0.25], [0.25]])
    profile = SKILLS / "board-profiles/DE25Nano/board_profile.yaml"
    contract = dict(model=dict(frontend="keras_json_weights", path="model.json",
                               associated_files=["weights.h5"]), precision="ap_fixed<24,8>",
                    board_profile=str(profile), clock_period_ns=10.0, verification=dict(inputs="inputs.json",
                    references="reference.json", samples=2))
    deployment = tmp_path / "deployment.yaml"
    deployment.write_text(yaml.safe_dump(contract), encoding="utf-8")
    _, facts = module.board_facts.load_profile(profile)
    geometry = module.host_geometry.Geometry(
        precision="ap_fixed<24,8>", total_bits=24, integer_bits=8,
        in_elements=1, out_elements=1, in_element_bits=24, in_integer_bits=8,
        out_element_bits=24, out_integer_bits=8, payload_bytes=3, response_bytes=3,
        in_words_bits=24, out_words_bits=24, baudrate=115200,
        baudrate_source="fixture", geometry_source="fixture")
    from dataclasses import asdict
    cases = []
    for index in range(2):
        run = tmp_path / f"candidate-{index}"
        firmware = run / "p2-convert/project/firmware"
        firmware.mkdir(parents=True)
        (firmware / "defines.h").write_text(f"#define REUSE_FACTOR {index+1}\n")
        g2dir = run / "evidence/g2-official"
        assert module.fixed.main([
            "--model-json", str(tmp_path / "model.json"), "--weights-h5", str(tmp_path / "weights.h5"),
            "--inputs", str(tmp_path / "inputs.json"), "--g1-reference", str(tmp_path / "reference.json"),
            "--output", str(g2dir), "--dense-rescale", "trunc_zero",
        ]) == 0
        rtl = run / "p3-ip-export"
        rtl.mkdir()
        (rtl / "core.sv").write_text(f"module core; localparam RF={index+1}; endmodule")
        write(run / "evidence/g3-evidence.json", dict(status="PASSED", numerical_verdict="G3_PASSED",
              license={"gate": dict(method="real_rtl_simulation", accepted=True, version_query_used=False)},
              inputs={"g2_codes": {"sha256": module.file_digest(g2dir / "g2-codes.json")}},
              rtl=dict(dir=str(rtl), files={"core.sv": module.file_digest(rtl / "core.sv")})))
        write(run / "evidence/g3-codes.json", {"codes": [[16384], [16384]]})
        qdir = run / "p4-quartus-board"
        out = qdir / "output_files"
        out.mkdir(parents=True)
        (out / "top.sta.summary").write_text("\n".join(
            f"Type : Slow Model {kind} 'clk'\nSlack : 1.0" for kind in ("Setup", "Hold", "Removal", "Recovery")))
        (out / "top.fit.summary").write_text(
            f"Logic utilization (in ALMs) : 10 / 46800\nTotal registers : 10 / 187200\n"
            f"Total RAM Blocks : 1 / 358\nTotal DSP Blocks : {2-index} / 376\n")
        (out / "top.pin").write_text("\n".join(
            f"{name} : PIN_{pin} : {direction} : {standard} : : bank" for name, pin, direction, standard in [
                ("sys_clk", facts.clock_pins[0], "input", facts.clock_iostandard),
                ("rst_n", facts.reset_pin, "input", facts.reset_iostandard),
                ("uart_rx", facts.uart_rx_pin, "input", facts.uart_iostandard),
                ("uart_tx", facts.uart_tx_pin, "output", facts.uart_iostandard)]))
        (out / "top.sof").write_bytes(b"OFFLINE FIXTURE ONLY" + bytes([index]))
        digest = module.file_digest(out / "top.sof")
        (qdir / "SHA256SUMS.txt").write_text(f"{digest}  output_files/top.sof\n")
        write(qdir / "io-scope.json", dict(status="PASS", part=facts.part))
        (run / "hardware-program").mkdir(parents=True, exist_ok=True)
        (run / "hardware-uart-g4").mkdir(parents=True, exist_ok=True)
        write(run / "hardware-program/summary.json", dict(status="PASSED", flash_write_allowed=False,
                                                          sof={"sha256": digest}))
        write(run / "hardware-uart-g4/g4-audit.json", dict(status="PASSED", hardware_verified=True,
                                                          host_geometry=asdict(geometry)))
        events = []
        for sample in range(2):
            body = b"\x5a\xa5" + struct.pack("<HHI", sample, 7, 10+index) + (16384).to_bytes(3, "little")
            response = body + struct.pack("<H", module.protocol.crc16(body))
            events.append(dict(sample=sample, sequence=sample, cycles=10+index, values=[0.25], codes=[16384],
                               request_hex=module.protocol.encode_request([0.5], sample, geometry).hex(),
                               response_hex=response.hex()))
        (run / "hardware-uart-g4/events.jsonl").write_text("\n".join(map(json.dumps, events)) + "\n")
        cases.append(dict(id=f"c{index}", precision="ap_fixed<24,8>", reuse_factor=index+1, run_dir=str(run)))
    write(tmp_path / "cases.json", cases)
    shim = tmp_path / "shim"
    (shim / "odatix/dse").mkdir(parents=True)
    for name in ("odatix/__init__.py", "odatix/dse/__init__.py"):
        (shim / name).write_text("")
    (shim / "odatix/dse/objectives.py").write_text(
        "class Objective:\n def __init__(self,name): self.name=name\n"
        "class Objectives:\n def __init__(self,items): self.items=items\n"
        " def costs(self,row): return [row[x.name] for x in self.items]\n"
        "def non_dominated_sort(costs):\n return [list(range(len(costs)))]\n")
    metadata = shim / "odatix-4.0.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Metadata-Version: 2.1\nName: odatix\nVersion: 4.0.0\n")
    runtime = tmp_path / "runtime.json"
    write(runtime, dict(eda_vendor="altera", odatix_python=sys.executable,
                        env={"PYTHONPATH": str(shim)}, single_eda_lock_file=str(tmp_path / "eda.lock")))
    output = tmp_path / "workflow"
    command = [sys.executable, str(LINE / "run_workflow.py")]
    result = subprocess.run([*command, "--backend", "altera", "--deployment", str(deployment),
                             "--cases", str(tmp_path / "cases.json"), "--runtime", str(runtime),
                             "--output", str(output)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return module, output, cases, command


def test_offline_workflow_finalize(bundle):
    module, output, _, command = bundle
    result = subprocess.run([*command, "--finalize", str(output)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert module.read_json(output / "workflow.json")["status"] == "PASS"


def test_finalize_audits_each_primary_g3_batch(bundle):
    module, output, cases, _ = bundle
    run = Path(cases[0]["run_dir"])
    evidence = run / "evidence/g3-evidence.json"
    doc = module.read_json(evidence)
    doc["batches"] = [
        {"label": f"batch-{index:02d}", "index": index, "samples": 1}
        for index in (1, 2)
    ]
    module.write_json(evidence, doc)
    work = run / "p3-sim-questa"
    for label, row in (("batch-02", "16384"), ("batch-01", "16384"),
                       ("stability-2-batch-01", "unused")):
        folder = work / label
        folder.mkdir(parents=True)
        (folder / "outputs.codes").write_text(row + "\n", encoding="utf-8")
    assert module.finalize_altera_workflow(output)["status"] == "PASS"

    second = work / "batch-02/outputs.codes"
    second.write_text("16385\n", encoding="utf-8")
    with pytest.raises(ValueError, match="G3_SOURCE_REPLACED"):
        module.finalize_altera_workflow(output)
    second.unlink()
    with pytest.raises(ValueError, match="G3_SOURCE_REPLACED"):
        module.finalize_altera_workflow(output)


@pytest.mark.parametrize("attack,marker", [
    ("g2", "G2_FORGED_SUMMARY"), ("g3", "G3_SOURCE_REPLACED"),
    ("g4", "G4_SHORTENED_SUMMARY"), ("frontier", "ODATIX_FRONTIER_TAMPERED"),
])
def test_negative_finalize(bundle, attack, marker):
    module, output, cases, command = bundle
    run = Path(cases[0]["run_dir"])
    if attack == "g2":
        path = run / "evidence/g2-official/fixed-reference.json"
        doc = module.read_json(path)
        doc["g1_comparison"]["max_abs_error"] = 10
        module.write_json(path, doc)
    elif attack == "g3":
        (run / "p3-ip-export/core.sv").write_text("replaced")
    elif attack == "g4":
        path = run / "hardware-uart-g4/events.jsonl"
        path.write_text(path.read_text().splitlines()[0] + "\n")
    else:
        path = output / "odatix-ranking.json"
        doc = module.read_json(path)
        doc["fronts"] = [["c1"], ["c0"]]
        module.write_json(path, doc)
    result = subprocess.run([*command, "--finalize", str(output)], capture_output=True, text=True)
    assert result.returncode != 0
    assert marker in result.stdout + result.stderr


def board_module():
    path = Path(__file__).resolve().parents[1] / "quartus-manager/scripts/make_quartus_board.py"
    spec = importlib.util.spec_from_file_location("mlp_make_board", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_mlp_adapter_lanes():
    text = board_module().render_core_adapter_sv(
        module_name="adapter", ip_top="encoder", input_elements=64,
        element_bits=32, output_bits=128, output_elements=4,
        out_element_bits=32,
    )
    assert "{0{" not in text
    assert "wire [127:0] pipe_out_data" in text
    assert "assign pipe_in_data[gi*32 +: 32] = latched_in[gi*32 +: 32];" in text
    for offset in (0, 32, 64, 96):
        assert f"pipe_out_data[{offset} +: 32]" in text
    top = board_module().render_board_top_sv(
        top_name="de25_uart_host_top", core_adapter_name="adapter", clk_mhz=100,
        baudrate=115200, payload_bytes=256, response_bytes=16,
        input_bits=2048, output_bits=128,
    )
    assert "module de25_uart_host_top" in top
    assert "{0{" not in top


def test_invalid_adapter_geometry():
    with pytest.raises(ValueError, match="invalid pipe geometry"):
        board_module().render_core_adapter_sv(
            module_name="adapter", ip_top="encoder", input_elements=64,
            element_bits=32, output_bits=128, output_elements=4,
            in_slot_bits=24,
        )


def test_pipe_port_detection_ignores_internal_declarations(tmp_path):
    mod = board_module()
    qip = tmp_path / "kernel_system.qip"
    qip.write_text("# qip\n", encoding="utf-8")
    ip_sv = tmp_path / "myproject_ip_di.sv"
    ip_sv.write_text(
        "module myproject_ip_di (\n"
        "  input logic [2047:0] avm_channel_id_acl_c_AeInputPipeID_pipe_channel_read_data,\n"
        "  output logic [127:0] avm_channel_id_acl_c_Layer6OutPipeID_pipe_channel_write_data\n"
        ");\n"
        "  logic [127:0] avm_channel_id_acl_c_Layer6OutPipeID_pipe_channel_write_data;\n"
        "endmodule\n",
        encoding="utf-8",
    )
    wrapper = tmp_path / "wrapper.json"
    wrapper.write_text(
        json.dumps(
            {
                "interface": {
                    "style": "ap_vld_array_with_ap_ctrl_hs",
                    "input_bits": 1536,
                    "elements": 64,
                    "result_outputs": ["latent_0", "latent_1", "latent_2", "latent_3"],
                    "output_bits": {f"latent_{i}": 24 for i in range(4)},
                },
                "input_layout": {"elements": 64, "flatten": "c_order"},
                "output_layout": {"elements": 4, "flatten": "c_order"},
                "rom_image": {"grid": {"total_bits": 24, "integer_bits": 8, "signed": True}},
                "output_grid": {"total_bits": 24, "integer_bits": 8, "signed": True},
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "board"
    rc = mod.main([
        "--wrapper", str(wrapper),
        "--deployment", str(ROOT / "starter-models/mlp/deployment.de25nano.yaml"),
        "--board-profile", str(SKILLS / "board-profiles/DE25Nano/board_profile.yaml"),
        "--qip", str(qip),
        "--output", str(out),
    ])
    assert rc == 0
    adapter = (out / "rtl/altera_hls_core_adapter.sv").read_text(encoding="utf-8")
    assert "avm_channel_id_acl_c_AeInputPipeID_pipe_channel_read_data" in adapter
    assert "avm_channel_id_acl_c_Layer6OutPipeID_pipe_channel_write_data" in adapter
    assert "wire [2047:0] pipe_in_data;" in adapter
    assert "wire [127:0] pipe_out_data;" in adapter
