"""Wave 3 spatial reference and oneAPI workflow regressions."""

import json
import shutil

import numpy as np
import pytest
import yaml

from test_altera_wave2_ours_pureae import MODEL_ROOT, RUNTIME, SKILLS, candidate, fixed, patch


@pytest.mark.parametrize(
    ("name", "interpreter", "shape", "geometry"),
    [
        ("autoencoder_conv2d", "python_k1", (32, 32, 1), (1024, 1024)),
        ("branched_qonnx", "python_onnx", (2, 16, 16), (768, 512)),
    ],
)
def test_spatial_plan_and_windows_fixed_reference(tmp_path, name, interpreter, shape, geometry):
    # Keep the model and run on the same drive, including pytest's default C: temp.
    base = tmp_path / name
    shutil.copytree(MODEL_ROOT / name, base)
    deployment = base / "deployment.de25nano.yaml"
    cfg = yaml.safe_load(deployment.read_text())
    profile = base / "board_profile.yaml"
    shutil.copyfile(SKILLS / "board-profiles/DE25Nano/board_profile.yaml", profile)
    cfg["board_profile"] = profile.name
    deployment.write_text(yaml.safe_dump(cfg))
    options = candidate.parser().parse_args([
        "--deployment", str(deployment), "--runtime", str(RUNTIME),
        "--run-dir", str(tmp_path / "candidate"), "--stages", "g1,convert,patch,g2", "--plan-only",
    ])
    plan = candidate.build_plan(options)
    assert plan["interpreter_key"] == interpreter
    assert tuple(plan["output_sample_shape"]) == shape
    assert plan["geometry"][:2] == list(geometry)
    if interpreter == "python_k1":
        assert plan["keras_version"] == "2.6.0"
    verification = cfg["verification"]
    for key in ("inputs", "references"):
        path = base / verification[key]
        path.write_text(json.dumps(json.loads(path.read_text())[:2]))
    cfg["verification"]["samples"] = 2
    cfg["model"]["output_shape"][0] = 2
    deployment.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "g2"
    assert fixed.main([
        "--deployment", str(deployment), "--inputs", str(base / verification["inputs"]),
        "--g1-reference", str(base / verification["references"]),
        "--output", str(out), "--precision", cfg["precision"], "--dense-rescale", "floor",
    ]) == 0
    report = json.loads((out / "fixed-reference.json").read_text())
    assert report["g1_comparison"]["violations"] == 0
    assert report["g1_comparison"]["values"] == 2 * geometry[1]


def test_onnx_tensor_bindings_and_pointwise_kernel():
    model = MODEL_ROOT / "branched_qonnx/original/branched_small_ch_last.onnx"
    specs, _, output, weights = fixed.parse_onnx_model(model)
    by_name = {layer.name: layer for layer in specs}
    branch, pointwise = by_name["Conv_1"], by_name["Conv_2"]
    assert branch.config["tensor_inputs"] == pointwise.config["tensor_inputs"]
    assert weights[pointwise.name][0].shape == (1, 1, 2, 2)
    assert by_name["Concat_0"].config["axis"] == 1
    assert by_name["Concat_0"].config["tensor_inputs"] == ("branch_a_out", "branch_b_out")
    assert by_name["Transpose_3"].config["perm"] == (0, 3, 1, 2)
    assert output == (2, 16, 16)


def test_reference_flatten_c_order_and_invalid_shape():
    values = np.arange(24).reshape(2, 3, 2, 2)
    expected = values.reshape(2, -1).tolist()
    assert fixed.reference_rows(values.tolist(), (3, 2, 2)) == expected
    assert fixed.reference_rows(expected, (3, 2, 2)) == expected
    assert fixed.reference_rows([[1, 2], [3, 4]]) == [[1, 2], [3, 4]]
    with pytest.raises(ValueError, match="expected dimension"):
        fixed.reference_rows(values.transpose(0, 2, 1, 3).tolist(), (3, 2, 2))
    with pytest.raises(ValueError, match="finite numeric"):
        fixed.reference_rows([[[1, float("nan")]]], (1, 2))


@pytest.mark.parametrize("pipe", ["Conv2D147InputPipe", "GlobalInPipe", "Input1Pipe"])
def test_stage_only_pipe_bound_to_large_conv(pipe):
    defines = "typedef nnet::array<ac_fixed<18,4,true>, 16 * 16 * 3> input_t;"
    source = (f"    auto aux = AuxPipe::read();\n    auto input = {pipe}::read();\n"
              "    nnet::conv_2d_cl<input_t, layer_t, config>(input, output, w, b);\n")
    patched = patch.patch_large_conv2d_input(source, defines)
    assert f"input_pipe_data = {pipe}::read()" in patched
    assert "aux = AuxPipe::read()" in patched
    assert "fpga_memory]] input_t input" in patched
    assert patch.patch_large_conv2d_input(patched, defines) == patched
    assert patch.patch_large_conv2d_input(source, defines.replace("16 * 16 * 3", "127")) == source


def test_spatial_loop_schedules_only_selected_function():
    body = ("  #pragma unroll pfc\n  [[intel::initiation_interval(CONFIG_T::reuse_factor)]] "
            "for (int i = 0; i < CONFIG_T::N; i++) { out[i] = in[i]; }\n")
    source = "void transpose(...) {\n" + body + "}\nvoid other(...) {\n" + body + "}\n"
    patched = patch.patch_memory_loops(source, r"\bvoid\s+transpose", spatial=True)
    assert patched.count("#pragma unroll 1") == 1
    assert "[[intel::ivdep]] for" in patched
    assert patched.endswith("void other(...) {\n" + body + "}\n")
    assert patch.patch_memory_loops(patched, r"\bvoid\s+transpose", spatial=True) == patched



def test_wide_spatial_pipe_moves_fixed_point_codes():
    source = ("    auto input = GlobalInPipe::read();\n"
              "    nnet::conv_2d_cl<input_t,layer_t,config>(input, out, w, b);\n"
              "    Layer3OutPipe::write(out);\n")
    header = (
        "class GlobalInPipeID;\n"
        "using GlobalInPipe = sycl::ext::intel::experimental::pipe<GlobalInPipeID, input_t, 0, PipeProps>;\n"
        "class Layer3OutPipeID;\n"
        "using Layer3OutPipe = sycl::ext::intel::experimental::pipe<Layer3OutPipeID, result_t, 0, PipeProps>;\n"
    )
    defines = "typedef nnet::array<ac_fixed<18,4,true>, 768> input_t;"
    staged = patch.patch_large_conv2d_input(source, defines)
    kernel, aliases = patch.patch_spatial_pipe_lanes(staged, header)
    assert "input[i].set_slc(0, SpatialInputLanePipe::read().slc<input_t::value_type::width>(0))" in kernel
    assert "SpatialOutputLanePipe::write(out[i].slc<result_t::value_type::width>(0))" in kernel
    assert aliases.count("ac_int<32, false>") == 2
    assert patch.patch_spatial_pipe_lanes(kernel, aliases) == (kernel, aliases)


def test_serial_adapter_completes_only_on_last_lane():
    from altera_workflow import load_script

    board = load_script("wave3_board", SKILLS / "quartus-manager/scripts/make_quartus_board.py")
    text = board.render_core_adapter_sv(
        module_name="adapter", ip_top="myproject_ip_di", input_elements=768,
        element_bits=18, output_elements=512, output_bits=9216, serial_pipes=True,
    )
    assert "wire [31:0] pipe_in_data" in text
    assert "wire [31:0] pipe_out_data" in text
    assert "latched_in[in_index*18 +: 18]" in text
    assert "layer5_out[out_index*18 +: 18] <= pipe_out_data[17:0]" in text
    assert "in_index == 10'd767" in text
    assert "out_index == 9'd511" in text



def test_shared_spatial_convolution_requires_one_reuse_step_per_tap():
    parameters = "struct config1_mult : nnet::dense_config { n_in = 9; reuse_factor = 9; };"
    source = (
        "    [[intel::fpga_register]] layer_t intermediate;\n"
        "    nnet::conv_2d_cl<input_t, layer_t, config1>(input, intermediate, w, b);\n"
        "    [[intel::fpga_register]] result_t output;\n"
        "    nnet::relu<layer_t, result_t, relu_config>(intermediate, output);\n"
    )
    assert patch.patch_spatial_calls(source, parameters.replace("reuse_factor = 9", "reuse_factor = 3")) == source
    direct = patch.patch_spatial_calls(source, parameters)
    assert "nnet::conv_2d_spatial_cl<input_t, result_t, config1, layer_t::value_type, true>" in direct
    assert "intermediate" not in direct
    reused = patch.patch_spatial_calls(source + "    consume(intermediate);\n", parameters)
    assert "nnet::relu<" in reused


def test_emitted_host_launch_precedes_spatial_lane_transfer():
    source = (
        "    nnet::convert_data<float, GlobalInPipe, 16*16*3>(q, data);\n"
        "    q.single_task<MyprojectID>(Myproject{});\n"
        "    nnet::convert_data_back<Layer19OutPipe, float, 2*16*16>(q, result);\n"
    )
    patched = patch.patch_spatial_host_calls(source)
    assert patched.index("q.single_task") < patched.index("SpatialInputLanePipe::write")
    assert "SpatialOutputLanePipe::read(q)" in patched
    assert patch.patch_spatial_host_calls(patched) == patched



def test_nearest_view_requires_a_single_consumer_and_exact_scale():
    source = (
        "    [[intel::fpga_register]] resized_t resized;\n"
        "    nnet::resize_nearest<input_t, resized_t, resize_config>(pixels, resized);\n"
        "    [[intel::fpga_register]] result_t result;\n"
        "    nnet::conv_2d_spatial_cl<resized_t, result_t, config>(resized, result, w, b);\n"
    )
    parameters = (
        "struct resize_config : nnet::resize_config { height = 8; width = 8; "
        "new_height = 16; new_width = 16; };"
    )
    defines = "typedef nnet::array<ac_fixed<19,3,true>, 256> resized_t;"
    fused = patch.fuse_large_nearest_resize(source, parameters, defines)
    assert "nearest_2x_view<input_t, resized_t::value_type, resize_config> resized{pixels};" in fused
    assert "conv_2d_spatial_cl<decltype(resized), result_t, config>" in fused
    assert patch.fuse_large_nearest_resize(source, parameters.replace("new_width = 16", "new_width = 24"),
                                           defines) == source
    shared = source + "    consume(resized);\n"
    assert patch.fuse_large_nearest_resize(shared, parameters, defines) == shared
