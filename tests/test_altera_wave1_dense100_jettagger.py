"""Regression tests for the two Wave 1 Keras 2 Altera candidates."""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

SKILLS = Path(__file__).resolve().parents[1]
ROOT = SKILLS.parents[1]
sys.path.insert(0, str(SKILLS / "scripts/line"))
import run_altera_candidate as candidate  # noqa: E402
from test_altera_p0_productization import patch  # noqa: E402

RUNTIME = SKILLS / "board-profiles/DE25Nano/runtime-altera-local.json"


def test_padded_dense_weight_capacity_is_idempotent(tmp_path):
    firmware = tmp_path / "src/firmware"
    (firmware / "weights").mkdir(parents=True)
    (firmware / "parameters.h").write_text(
        """struct config4 : nnet::dense_config {
    static constexpr unsigned n_in = 100;
    static constexpr unsigned n_out = 100;
    static constexpr unsigned reuse_factor = 500;
    static constexpr unsigned rf_pad = 12;
    static constexpr unsigned bf_pad = 12;
    typedef w4_t weight_t;
};
""",
        encoding="utf-8",
    )
    defines = firmware / "defines.h"
    unchanged = "typedef nnet::array<ac_fixed<18,6,true>, 100*1> b4_t;\n"
    defines.write_text("typedef nnet::array<ac_fixed<18,6,true>, 10000*1> w4_t;\n" + unchanged)
    weights = firmware / "weights/w4.h"
    weights.write_text(
        '[[intel::bankwidth(4), intel::numbanks(8192), intel::max_replicates(1), '
        'intel::fpga_memory("BLOCK_RAM")]] static constexpr w4_t w4 = {{0}};\n'
    )
    report = patch.patch_project(tmp_path)
    assert report["status"] == "PATCHED"
    assert report["dense_routing_preserved_for_padding"]
    assert defines.read_text() == "typedef nnet::array<ac_fixed<18,6,true>, 16384> w4_t;\n" + unchanged
    assert 'intel::fpga_memory("BLOCK_RAM")' in weights.read_text()
    assert "numbanks" not in weights.read_text()
    assert patch.patch_project(tmp_path)["status"] == "UNCHANGED"


def test_padded_dense_rejects_unexpected_weight_capacity():
    configs = """struct config4 : nnet::dense_config {
        static constexpr unsigned n_in = 100;
        static constexpr unsigned n_out = 100;
        static constexpr unsigned reuse_factor = 500;
        static constexpr unsigned rf_pad = 12;
        static constexpr unsigned bf_pad = 12;
        typedef w4_t weight_t;
    };"""
    with pytest.raises(ValueError, match="unsupported padded Dense weight type w4_t"):
        patch.patch_padded_dense_weight_types("typedef nnet::array<ac_fixed<18,6,true>, 42> w4_t;", configs)


def test_dense_rom_packing_preserves_quantized_codes_and_stride():
    config = """static constexpr unsigned n_in = 4;
    static constexpr unsigned n_out = 100;
    static constexpr unsigned reuse_factor = 100;
    static constexpr unsigned rf_pad = 28;
    static constexpr unsigned bf_pad = 0;
    """
    defines = "typedef nnet::array<ac_fixed<18,6,true>, 400*1> w4_t;"
    weights = ["0"] * 512
    for offset in (0, 129, 256, 385):
        weights[offset] = "-0.00001"
    weights[2] = "0.00001"

    def header():
        return ('[[intel::fpga_memory("BLOCK_RAM")]] static constexpr w4_t w4 = {{'
                + ", ".join(weights) + "}};")

    packed = patch.pack_dense_rom(header(), defines, config)
    assert "nnet::array<ac_int<4, false>, 100> w4 = {{5, 10, 0," in packed
    assert patch.pack_dense_rom(packed, defines, config) == packed
    weights[3] = "0.000244140625"
    assert patch.pack_dense_rom(header(), defines, config) == header()


def test_dense_relu_fusion_requires_a_single_reader():
    source = """    [[intel::fpga_register]] dense_t dense_out;
    nnet::dense_resource<input_t, dense_t, config4>(input, dense_out, w4, b4);
    [[intel::fpga_memory]] relu_t relu_out;
    nnet::relu<dense_t, relu_t, relu_config5>(dense_out, relu_out);
"""
    fused = patch.patch_dense_relus(source, {"config4"})
    assert fused == (
        "    [[intel::fpga_memory]] relu_t relu_out;\n"
        "    nnet::dense_output_blocks<input_t, relu_t, config4, dense_t, true>(input, relu_out, w4, b4);\n"
    )
    assert patch.patch_dense_relus(fused, {"config4"}) == fused
    shared = source + "    auto& another_reader = dense_out;\n"
    assert patch.patch_dense_relus(shared, {"config4"}) == shared
    assert patch.patch_dense_relus(source, {"config6"}) == source


def test_oneapi_literal_formatting_precedes_fixed_cast():
    fmt = candidate.fixed.FixedFormat(22, 12)
    bias = np.array([-1e-12, -1e-9, -0.006192164961], dtype=np.float32)
    assert candidate.fixed._weight_codes(bias, fmt) == ([0, -1, -7], 10)


def test_large_conv2d_input_uses_rolled_memory_copy():
    source = """    auto input_2 = Input2Pipe::read();
    nnet::conv_2d_cl<input_t, layer2_t, config2>(input_2, layer2_out, w2, b2);
"""
    large = "typedef nnet::array<ac_fixed<16,2,true>, 625*1> input_t;"
    staged = patch.patch_large_conv2d_input(source, large)
    assert "auto input_2_pipe_data = Input2Pipe::read();" in staged
    assert "[[intel::fpga_memory]] input_t input_2;" in staged
    assert "input_2[i] = input_2_pipe_data[i];" in staged
    assert source.splitlines()[1] in staged
    assert patch.patch_large_conv2d_input(staged, large) == staged
    assert patch.patch_large_conv2d_input(source, large.replace("625", "64")) == source


def test_large_conv2d_project_serializes_im2col(tmp_path):
    firmware = tmp_path / "src/firmware"
    convolution = firmware / "nnet_utils/nnet_conv2d_resource.h"
    convolution.parent.mkdir(parents=True)
    (firmware / "defines.h").write_text(
        "typedef nnet::array<ac_fixed<16,2,true>, 625*1> input_t;\n"
        "typedef nnet::array<ac_fixed<18,9,true>, 50*1> layer2_t;\n"
        "typedef nnet::array<ac_fixed<16,2,true>, 49*1> layer3_t;\n"
    )
    (firmware / "myproject.cpp").write_text(
        "    auto input_2 = Input2Pipe::read();\n"
        "    [[intel::fpga_register]] layer2_t layer2_out;\n"
        "    [[intel::fpga_register]] layer3_t layer3_out;\n"
        "    nnet::conv_2d_cl<input_t, layer2_t, config2>(input_2, layer2_out, w2, b2);\n"
    )
    convolution.write_text(
        """void im2col_2d_cl(const data_T &data, data_col_T &data_col, const int row, const int col) {
    ChannelLoop:
        for (int channel = 0; channel < CONFIG_T::n_chan; ++channel) {
            data_col[channel] = data[channel];
        }
}
void conv_2d_im2col_cl(const data_T &data, res_T &res) {
    [[intel::initiation_interval(CONFIG_T::reuse_factor)]] for (int j = 0; j < CONFIG_T::out_width; ++j) {}
    [[intel::fpga_register]] data_col_T data_col;
}
void pointwise_conv_2d_resource_cl(const data_T &data, res_T &res) {
    [[intel::fpga_register]] data_col_T data_col;
}
"""
    )
    first = patch.patch_project(tmp_path)
    by_file = {Path(entry["file"]).name: entry["patches_applied"] for entry in first["files"]}
    assert by_file["myproject.cpp"] == ["large_tensor_fpga_memory", "large_conv2d_input_memory"]
    source = (firmware / "myproject.cpp").read_text()
    assert "[[intel::fpga_memory]] layer2_t layer2_out;" in source
    assert "[[intel::fpga_register]] layer3_t layer3_out;" in source
    assert by_file[convolution.name] == ["serialize_conv2d_im2col_gather", "conv2d_gather_fpga_memory"]
    output = convolution.read_text()
    assert "GatherTaps:" in output
    assert "[[intel::disable_loop_pipelining]] for (int j = 0;" in output
    assert "ChannelLoop:" not in output
    im2col, pointwise = output.split("void pointwise_conv_2d_resource_cl")
    assert "[[intel::fpga_memory]] data_col_T data_col;" in im2col
    assert "[[intel::fpga_register]] data_col_T data_col;" in pointwise
    assert patch.patch_project(tmp_path)["status"] == "UNCHANGED"


@pytest.mark.parametrize(("model", "geometry", "reuse", "table_size"), [
    ("keras_dense100", [16, 5, 18, 6], (400, 2000, 2000, 2000, 2000, 100), 16384),
    ("jettagger_conv2d", [625, 5, 16, 2], (9, 25, 50, 10), 4096),
])
def test_wave1_contract_plan_only_and_full_g2(tmp_path, model, geometry, reuse, table_size):
    deployment = ROOT / "starter-models" / model / "deployment.de25nano.yaml"
    plan_path = tmp_path / "plan.json"
    with tempfile.TemporaryDirectory(prefix="wave1-", dir=ROOT) as directory:
        run = Path(directory) / "run"
        assert candidate.main([
            "--deployment", str(deployment), "--runtime", str(RUNTIME), "--run-dir", str(run),
            "--plan-only", "--plan-out", str(plan_path),
        ], runner=lambda _: pytest.fail("plan launched a subprocess")) == 0
        assert not run.exists()
    plan = candidate.read_json(plan_path)
    cfg = plan["contract"]
    assert cfg["constraints"]["resource_fraction_max"] == 1.0
    assert cfg["verification"]["samples"] == 256
    assert plan["geometry"] == geometry
    assert plan["interpreter_key"] == "python_k1"
    assert "-fconstexpr-steps=10000000" in plan["commands"]["ahls"]
    layers = cfg["hls_config"]["LayerName"]
    assert tuple(layer["ReuseFactor"] for layer in layers.values() if "ReuseFactor" in layer) == reuse
    softmax = layers["output_softmax_softmax"]
    assert softmax["Implementation"] == "stable"
    assert softmax["TableSize"] == table_size
    if model == "jettagger_conv2d":
        assert layers["output_softmax"]["Precision"]["result"] == "ap_fixed<24,13>"
        assert layers["dense_1_relu_relu"]["Precision"]["result"] == "ap_fixed<22,12>"
        assert layers["dense_1_relu"]["Precision"]["accum"] == "ap_fixed<41,20>"

    config = candidate.yaml.safe_load(deployment.read_text(encoding="utf-8"))
    folder = deployment.parent
    spec, verification = config["model"], config["verification"]
    out = tmp_path / "g2"
    assert candidate.fixed.main([
        "--deployment", str(deployment), "--model-json", str(folder / spec["path"]),
        "--weights-h5", str(folder / spec["associated_files"][0]),
        "--inputs", str(folder / verification["inputs"]),
        "--g1-reference", str(folder / verification["references"]),
        "--output", str(out), "--precision", config["precision"], "--expected-samples", "256",
    ]) == 0
    comparison = candidate.read_json(out / "fixed-reference.json")["g1_comparison"]
    assert comparison["status"] == "PASS"
    assert comparison["values"] == 1280
    assert comparison["violations"] == 0
