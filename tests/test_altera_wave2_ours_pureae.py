"""Control-plane and fixed-point regressions for the two Wave 2 encoders."""

import json
import math
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import yaml

SKILLS = Path(__file__).resolve().parents[1]
ROOT = SKILLS.parents[1]
MODEL_ROOT = ROOT / "starter-models"
RUNTIME = SKILLS / "board-profiles/DE25Nano/runtime-altera-local.json"
sys.path.insert(0, str(SKILLS / "scripts/line"))
import altera_workflow as workflow  # noqa: E402
import run_altera_candidate as candidate  # noqa: E402
from test_altera_p0_productization import patch  # noqa: E402

fixed = workflow.fixed


def plan_arguments(deployment, run):
    return [
        "--deployment", str(deployment), "--runtime", str(RUNTIME),
        "--run-dir", str(run), "--plan-only", "--stages", "g1,convert,patch,g2",
    ]


@pytest.fixture
def tiny_h5():
    with tempfile.TemporaryDirectory(prefix="wave2-h5-", dir=ROOT) as directory:
        folder = Path(directory)
        source = folder / "encoder.h5"
        layers = [{"class_name": "InputLayer", "config": {"name": "input", "batch_shape": [None, 1]}}]
        with h5py.File(source, "w") as h5:
            h5.attrs["model_config"] = json.dumps({"class_name": "Sequential", "config": {"layers": layers}})
            h5.create_group("model_weights")
        deployment = folder / "deployment.yaml"
        cfg = yaml.safe_load((MODEL_ROOT / "fullkit_ours_encoder/deployment.de25nano.yaml").read_text())
        cfg["model"].update(path=source.name, input_shape=[1, 1])
        cfg["board_profile"] = str(SKILLS / "board-profiles/DE25Nano/board_profile.yaml")
        cfg["verification"].update(inputs="inputs.json", references="g1.json", samples=1)
        for filename in ("inputs.json", "g1.json"):
            (folder / filename).write_text("[[0.0]]")
        deployment.write_text(yaml.safe_dump(cfg))
        yield source, deployment


@pytest.mark.parametrize(("version", "interpreter"), [(b"2.6.0", "python_k1"), ("3.14.0", "python_mlp")])
def test_h5_routes_from_embedded_version(tiny_h5, version, interpreter):
    source, deployment = tiny_h5
    with h5py.File(source, "a") as h5:
        h5.attrs["keras_version"] = version
    args = candidate.parser().parse_args(plan_arguments(deployment, deployment.parent / "candidate"))
    plan = candidate.build_plan(args)
    assert plan["interpreter_key"] == interpreter
    assert plan["keras_version"] == (version.decode() if isinstance(version, bytes) else version)
    assert plan["commands"]["g2"][-2:] == ["--keras-h5", candidate.wsl_path(source)]
    g3 = plan["commands"]["g3"]
    assert g3[g3.index("--batch-size") + 1] == "1"


@pytest.mark.parametrize("version", [None, "3", "3.x.1", "4.0.0", 3, b"\xff", "2.0.0garbage"])
def test_h5_version_fails_closed(tiny_h5, version):
    source, deployment = tiny_h5
    if version is not None:
        with h5py.File(source, "a") as h5:
            h5.attrs["keras_version"] = version
    args = candidate.parser().parse_args(plan_arguments(deployment, deployment.parent / "candidate"))
    with pytest.raises(ValueError, match="keras_version"):
        candidate.build_plan(args)


@pytest.mark.parametrize("associated", [["extra.h5"], "", None])
def test_h5_associated_files_fail_closed(tiny_h5, associated):
    _, deployment = tiny_h5
    cfg = yaml.safe_load(deployment.read_text())
    cfg["model"]["associated_files"] = associated
    deployment.write_text(yaml.safe_dump(cfg))
    args = candidate.parser().parse_args(plan_arguments(deployment, deployment.parent / "candidate"))
    with pytest.raises(ValueError, match="empty associated_files"):
        candidate.build_plan(args)


def test_conv1d_fold_quantizes_affine_weights(tmp_path):
    model = tmp_path / "folded.h5"
    conv = fixed.LayerSpec("conv", "Conv1D", "linear", 1, config={"kernel_size": [1]})
    bn = fixed.LayerSpec("bn", "BatchNormalization", "linear", config={"epsilon": 0.0})
    drop = fixed.LayerSpec("drop", "Dropout", "linear")
    fmt = fixed.FixedFormat(20, 6, "trunc")
    with h5py.File(model, "w") as h5:
        weights = h5.create_group("model_weights")
        weights["conv/kernel"] = np.array([[[0.5]]], dtype=np.float32)
        weights["conv/bias"] = np.array([0.25], dtype=np.float32)
        for key, value in {"gamma": 3, "beta": 0.5, "moving_mean": 0.25, "moving_variance": 4}.items():
            weights[f"bn/{key}"] = np.array([value], dtype=np.float32)
        chain, _, _ = fixed.oneapi_batch_layers(
            [conv, bn, drop], h5, h5py, np, SimpleNamespace(), fmt, {}, {}, (2, 1),
        )
    assert [(name, operation) for name, operation, *_ in chain] == [("conv", "dot")]
    codes = fixed.eval_oneapi_batch([1, -1], chain, fmt, None, "floor", None, spatial=True)
    assert codes == [fmt.to_code(1.25), fmt.to_code(-0.25)]


def test_keras3_dropout_only_accepts_literal_false():
    with h5py.File(MODEL_ROOT / "fullkit_pure_ae_encoder/original/encoder.h5", "r") as h5:
        _, model = fixed.keras_h5_metadata(h5)
    specs, shape = fixed.parse_model_graph(model)
    assert shape == (256,)
    assert sum(layer.class_name == "Dropout" for layer in specs) == 4
    drop = next(layer for layer in model["config"]["layers"] if layer["class_name"] == "Dropout")
    drop["inbound_nodes"][0]["kwargs"]["training"] = True
    with pytest.raises(ValueError, match="unsupported Keras 3 graph input"):
        fixed.parse_model_graph(model)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_conv1d_window_patch_preserves_original_gather_for_other_shapes(newline):
    stock = ("template <class data_T, class res_T, typename CONFIG_T>\n"
             "void conv_1d_im2col_cl(...) {\n" + patch.CONV1D_GATHER + "\n}\n")
    stock = stock.replace("\n", newline)
    patched = patch.patch_conv1d_memory_reads(stock)
    assert patch.patch_conv1d_memory_reads(patched) == patched
    assert "reuse_factor == CONFIG_T::impl_filt_width * CONFIG_T::n_chan" in patched
    assert "dense_resource<window_t" in patched
    assert "im2col_1d_cl<data_T, data_col_T, CONFIG_T>(data, data_col, i);" in patched
    assert "index >= 0 && index < int(CONFIG_T::in_width * CONFIG_T::n_chan)" in patched


def test_activation_patch_is_idempotent_and_tables_match_reference(tmp_path):
    firmware = tmp_path / "firmware"
    tables = firmware / "nnet_utils/activation_tables"
    tables.mkdir(parents=True)
    for kind in ("elu", "softsign"):
        (tables / f"{kind}_table.tb").write_text("// stock LUT")
    (firmware / "defines.h").write_text("typedef nnet::array<ac_fixed<24,8,true>, 128> layer2_t;\n")
    (firmware / "myproject.cpp").write_text(
        "nnet::elu<input_t, layer2_t, elu_config2>(x, 1.0, y);\n"
        "nnet::softsign<layer2_t, result_t, softsign_config3>(y, z);\n"
    )
    (firmware / "parameters.h").write_text(
        "struct elu_config2 : nnet::activ_config { static constexpr unsigned table_size = 4096; };\n"
        "struct softsign_config3 : nnet::activ_config { static constexpr unsigned table_size = 4096; };\n"
    )
    header = firmware / "nnet_utils/nnet_activation.h"
    header.write_text(f"""template <class data_T, class res_T, typename CONFIG_T>
void elu(const data_T &data, const typename CONFIG_T::param_t alpha, res_T &res) {{
    #pragma unroll
    for (int ii = 0; ii < CONFIG_T::n_in; ii++) {{
        if (datareg < 0) {{
{patch.ELU_INDEX}
        }}
    }}
}}
template <class data_T, class res_T, typename CONFIG_T> void softsign(const data_T &data, res_T &res) {{
    static constexpr int MAX_VALUE = 8;
// Initialize the lookup table
#include "activation_tables/softsign_table.tb"

    // Index into the lookup table based on data
    #pragma unroll
    for (int ii = 0; ii < CONFIG_T::n_in; ii++) {{
{patch.SOFTSIGN_INDEX}
    }}
}}
""")
    assert patch.patch_project(tmp_path)["status"] == "PATCHED"
    assert patch.patch_project(tmp_path)["status"] == "UNCHANGED"
    text = header.read_text()
    elu, softsign = text.split("void softsign")
    assert "#pragma unroll 1\n    [[intel::ivdep]]" in elu
    assert "if (datareg > -8)" in elu and elu.index("if (datareg > -8)") < elu.index("-datareg")
    assert "MAX_VALUE = 32" in softsign
    assert softsign.index("x > -MAX_VALUE && x < MAX_VALUE") < softsign.index("magnitude_t(-x)")
    with pytest.raises(ValueError, match="expected hls4ml 1.3.1"):
        patch.patch_bounded_activation("changed upstream kernel", "elu")

    fmt = fixed.FixedFormat(26, 8, "trunc")
    for kind in ("elu", "softsign"):
        lut = fixed.BoundedActivationLut.from_config(
            kind, {"TableSize": 4096, "Precision": {"table": "ap_fixed<20,2>"}}, fmt,
        )
        literal = (tables / f"{kind}_table.tb").read_text().split("{", 1)[1].split("}", 1)[0]
        assert tuple(math.floor(float(value) * 2**18) for value in literal.split(",")) == lut.values
        probes = [-128, -80, -64, -32, -16, -8, 0, 8, 16, 32]
        code = lut.apply([fmt.to_code(x) for x in probes], fmt)
        if kind == "elu":
            assert code[:6] == [lut.values[-1]] * 6
            assert code[6:] == [fmt.to_code(x) for x in probes[6:]]
        else:
            mid_8, mid_16 = lut.values[7 * 4096 // 8], lut.values[15 * 4096 // 16]
            assert code == [-lut.values[-1]] * 4 + [-mid_16, -mid_8, lut.values[0],
                                                    mid_8, mid_16, lut.values[-1]]
    assert re.search(r"elu_table\[4096\]", (tables / "elu_table.tb").read_text())


@pytest.mark.parametrize(("name", "outputs"), [("ours", 4), ("pure_ae", 8)])
def test_wave2_plan_and_replay(name, outputs, tmp_path, capsys):
    starter = MODEL_ROOT / f"fullkit_{name}_encoder"
    deployment = starter / "deployment.de25nano.yaml"
    with tempfile.TemporaryDirectory(prefix="wave2-plan-", dir=ROOT) as directory:
        plan_run = Path(directory) / "candidate"
        assert candidate.main(plan_arguments(deployment, plan_run)) == 0
        assert not plan_run.exists()
    plan = json.loads(capsys.readouterr().out)
    assert plan["interpreter_key"] == "python_mlp"
    assert plan["geometry"][:2] == [256, outputs]
    assert plan["keras_version"] == "3.14.0"
    run = tmp_path / "candidate"
    cfg = yaml.safe_load(deployment.read_text())
    model = starter / cfg["model"]["path"]
    rows = candidate.read_json(starter / cfg["verification"]["inputs"])[:1]
    refs = candidate.read_json(starter / cfg["verification"]["references"])[:1]
    inputs, g1 = tmp_path / "inputs.json", tmp_path / "g1.json"
    for filename, value in ((inputs, rows), (g1, refs)):
        filename.write_text(json.dumps(value))
    cfg["model"]["path"] = str(model)
    cfg["verification"].update(inputs=str(inputs), references=str(g1), samples=1)
    contract = tmp_path / "deployment.yaml"
    contract.write_text(yaml.safe_dump(cfg))
    firmware = run / "p2-convert/project/firmware"
    firmware.mkdir(parents=True)
    (firmware / "defines.h").write_text("// replay fixture")
    assert fixed.main(["--deployment", str(contract), "--keras-h5", str(model), "--inputs", str(inputs),
                       "--g1-reference", str(g1), "--output", str(run / "g2"),
                       "--precision", cfg["precision"]]) == 0
    case = {"id": name, "run_dir": str(run), "precision": cfg["precision"]}
    # A valid replay advances to the G3 evidence read. No hardware fixture is needed.
    with pytest.raises(ValueError, match="G3_SOURCE_REPLACED"):
        workflow.verify_candidate(case, contract, tmp_path, refs)
    path = run / "g2/g2-codes.json"
    document = candidate.read_json(path)
    document["codes"][0][0] += 1
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="G2_FORGED_SUMMARY.*saved G2 differs"):
        workflow.verify_candidate(case, contract, tmp_path, refs)
    document["softsign_lut"]["latent_softsign"]["domain"] = [-8, 8]
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="G2_FORGED_SUMMARY.*softsign_lut metadata"):
        workflow.verify_candidate(case, contract, tmp_path, refs)
