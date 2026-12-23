"""Offline regression coverage for permanent oneAPI compatibility patches."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'altera-hls-convert/scripts'


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


patch = load('p0_patch', 'patch_oneapi_project.py')
convert = load('p0_convert', 'convert_altera.py')

DENSE = '''void dense_rf_gt(const data_T &data, res_T &res) {
    [[intel::fpga_register]] typename CONFIG_T::accum_t acc[CONFIG_T::n_out];
    [[intel::fpga_register]] int out_index[CONFIG_T::reuse_factor][CONFIG_T::block_factor];
Product1:
    #pragma unroll 1
    for (int ir = 0; ir < CONFIG_T::reuse_factor; ir++) {
        [[intel::fpga_register]] typename CONFIG_T::accum_t tmp_acc[CONFIG_T::block_factor];
    Product2:
        for (int im = 0; im < CONFIG_T::block_factor; im++) {
            uint32_t w_index = ir + (CONFIG_T::reuse_factor_rounded)*im;
            int data_index = d_index[ir][im];
            tmp_acc[im] = product(data[data_index], weights[w_index]);
        }
        [[intel::fpga_register]] typename CONFIG_T::accum_t mult[CONFIG_T::multiplier_limit];
    ResetMult:
    AccumLoop1:
    AccumLoop2:
    }
Store:
    res[0] = acc[0];
}
ReuseLoop:
    #pragma unroll
    for (;;) {}
'''


@pytest.mark.parametrize('layout', ['firmware', 'src/firmware'])
def test_patch_idempotency_and_report(tmp_path, layout):
    firmware = tmp_path / layout
    (firmware / 'nnet_utils').mkdir(parents=True)
    (firmware / 'weights').mkdir()
    dense = firmware / 'nnet_utils/nnet_dense.h'
    dense.write_text(DENSE)
    weight = firmware / 'weights/w2.h'
    weight.write_text('[[intel::numbanks(4096), intel::bankwidth(4)]] int w2[4];')
    (firmware / 'defines.h').write_text('typedef ac_fixed<24,8,true> layer2_accum_t;')
    report = tmp_path / 'report.json'
    assert patch.main(['--project-dir', str(tmp_path), '--report', str(report)]) == 0
    first = json.loads(report.read_text())
    assert first['status'] == 'PATCHED'
    assert first['defines_audit']['dense_rescale'] == 'floor'
    assert first['defines_audit']['accum_types']
    text = dense.read_text()
    assert 'ReuseLoop:\n    #pragma unroll 1\n' in text
    assert 'w_index % CONFIG_T::n_in' in text
    assert 'w_index / CONFIG_T::multiplier_factor' in text
    assert 'if (k == o_index) { acc[k] += tmp_acc[im]; }' in text
    assert 'out_index[' not in text and 'mult[' not in text
    assert 'numbanks' not in weight.read_text()
    second = patch.patch_project(tmp_path)
    assert second['status'] == 'UNCHANGED'
    assert all(f['before_sha256'] == f['after_sha256'] for f in second['files'])
    (firmware / 'sigmoid_table.h').write_text('// table')
    assert patch.patch_project(tmp_path)['defines_audit']['dense_rescale'] == 'trunc_zero_or_floor'


def test_missing_firmware(tmp_path):
    assert patch.main(['--project-dir', str(tmp_path)]) == 2
    assert not list(tmp_path.iterdir())


def test_unknown_dense_layout_fails_before_writing(tmp_path):
    dense = tmp_path / 'firmware/nnet_utils/nnet_dense.h'
    dense.parent.mkdir(parents=True)
    text = 'void dense_rf_gt() { [[intel::fpga_register]] int mult[4]; }'
    dense.write_text(text)
    with pytest.raises(ValueError, match='unsupported'):
        patch.patch_project(tmp_path)
    assert dense.read_text() == text


def test_convert_src_firmware(tmp_path, monkeypatch):
    def write():
        firmware = tmp_path / 'project/src/firmware'
        firmware.mkdir(parents=True)
        (firmware / 'myproject.cpp').write_text('// mock generated firmware')

    backend = SimpleNamespace(converters=SimpleNamespace(
        convert_from_keras_model=lambda *args, **kwargs: SimpleNamespace(write=write)))
    monkeypatch.setattr(convert, 'load_keras_model', lambda *args: (object(), 'mock'))
    result = convert.perform_conversion(
        normalized=dict(clock_period_ns=10, io_type='io_parallel', backend='oneAPI',
                        precision='ap_fixed<24,8>', reuse_factor=2, strategy='Resource'),
        contract_path=tmp_path / 'deployment.yaml', part_record={'part': 'MOCK'},
        hls_config={}, project_dir=tmp_path / 'project', importer=lambda name: backend)
    assert 'src/firmware/myproject.cpp' in result['firmware_files']

# Candidate orchestration uses only injected processes in this module.
LINE = SCRIPTS.parents[1] / 'scripts/line'
ROOT = SCRIPTS.parents[3]
sys.path.insert(0, str(LINE))
import run_altera_candidate as candidate  # noqa: E402
from test_altera_workflow_and_mlp import bundle  # noqa: E402, F401


@pytest.fixture
def tmp_path():
    import tempfile

    base = ROOT / '.pytest_cache' / 'p0-tmp'
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as path:
        yield Path(path)


@pytest.mark.parametrize('nin,nout', [(10, 1), (64, 4)])
def test_generic_core_tb(nin, nout):
    text = candidate.render_generic_core_tb_sv(nin, nout, 24, 8)
    assert f'[{nin * 24 - 1}:0] input_1' in text
    assert f'[{nout * 24 - 1}:0] layer5_out' in text
    for arg in ('INPUTS', 'OUTPUTS', 'CYCLES', 'COUNT'):
        assert arg + '=%' in text
    assert 'altera_hls_core_adapter' in text and '$floor' in text
    assert 'done timeout' in text and 'idle timeout' in text


def candidate_args(tmp_path, model='k1', extra=()):
    return candidate.parser().parse_args([
        '--deployment', str(ROOT / f'starter-models/{model}/deployment.de25nano.yaml'),
        '--runtime', str(SCRIPTS.parents[1] / 'board-profiles/DE25Nano/runtime-altera-local.json'),
        '--run-dir', str(tmp_path / 'run'), *extra])


@pytest.mark.parametrize('model,key,mode', [('k1', 'python_k1', 'trunc_zero'), ('mlp', 'python_mlp', 'floor')])
def test_real_plan_only(tmp_path, model, key, mode):
    args = candidate_args(tmp_path, model, ['--plan-only'])
    plan = candidate.execute_candidate(args, runner=lambda argv: pytest.fail('plan executed process'))
    assert not args.run_dir.exists()
    assert plan == candidate.build_plan(args)
    assert plan['interpreter_key'] == key
    assert plan['interpreter'] == plan['runtime'][key]
    assert plan['dense_rescale'] == mode
    assert plan['native_stage_dir'].startswith('/home/')
    assert plan['single_eda_lock_file'] == plan['runtime']['single_eda_lock_file']
    assert '--stage-data-dir' in plan['commands']['g3']
    quartus = plan['commands']['quartus']
    assert quartus[quartus.index('--max-resource-fraction') + 1] == '1.0'
    assert '--dsp-cap' not in quartus
    assert 'COM7' in plan['commands']['g4']
    assert '115200' in plan['commands']['g4']
    command_text = json.dumps(plan['commands']).lower()
    assert 'tbd' not in json.dumps(plan).lower()
    for forbidden in ('.jic', '.pof', '.rpd', '--flash', '--write-flash'):
        assert forbidden not in command_text
    for option in ('--sha256sums', '--io-scope', '--expected-part', '--cable-filter'):
        assert option in plan['commands']['program']
    assert plan['source_sha256'] and all(len(v) == 64 for v in plan['source_sha256'].values())
    assert candidate.main([
        '--deployment', str(args.deployment), '--runtime', str(args.runtime),
        '--run-dir', str(args.run_dir), '--plan-only', '--plan-out', str(tmp_path / 'plan.json')]) == 0
    assert not args.run_dir.exists()
    assert json.loads((tmp_path / 'plan.json').read_text()) == plan


def test_plan_only_forwards_explicit_dsp_cap(tmp_path):
    args = candidate_args(tmp_path, extra=['--plan-only', '--dsp-cap', '200'])
    quartus = candidate.build_plan(args)['commands']['quartus']
    assert quartus[quartus.index('--dsp-cap') + 1] == '200'


@pytest.mark.parametrize('failure', [None, 'ahls', 'g3', 'quartus'])
def test_full_mock_flow_and_lock(tmp_path, failure):
    args = candidate_args(tmp_path)
    runtime = candidate.read_json(args.runtime)
    lock = tmp_path / 'eda.lock'
    runtime['single_eda_lock_file'] = str(lock)
    args.runtime = tmp_path / 'runtime.json'
    candidate.write_json(args.runtime, runtime)
    seen = []

    def runner(argv):
        if '--internal-stage' in argv:
            stage = argv[argv.index('--internal-stage') + 1]
        else:
            stage = 'program' if '--sof' in argv else 'g4'
        assert lock.exists() == (stage in ('ahls', 'g3', 'quartus'))
        seen.append(stage)
        return 9 if stage == failure else 0

    if failure:
        with pytest.raises(RuntimeError, match=failure + ' failed with exit 9'):
            candidate.execute_candidate(args, runner=runner)
        assert seen == candidate.STAGES[:candidate.STAGES.index(failure) + 1]
        assert candidate.read_json(args.run_dir / 'candidate-result.json')['status'] == 'FAILED'
    else:
        result = candidate.execute_candidate(args, runner=runner)
        assert seen == candidate.STAGES
        # Mock subprocess success supplies no real board evidence.
        assert result['hardware_verified'] is False
    assert not lock.exists()


def test_skip_hardware_and_existing_lock(tmp_path):
    args = candidate_args(tmp_path, extra=['--skip-hardware'])
    runtime = candidate.read_json(args.runtime)
    lock = tmp_path / 'eda.lock'
    runtime['single_eda_lock_file'] = str(lock)
    args.runtime = tmp_path / 'runtime.json'
    candidate.write_json(args.runtime, runtime)
    result = candidate.execute_candidate(args, runner=lambda argv: 0)
    assert result['stages'] == candidate.STAGES[:-2]
    assert result['hardware_verified'] is False
    with pytest.raises(ValueError, match='already exists'):
        candidate.execute_candidate(args, runner=lambda argv: pytest.fail('unexpected process'))
    lock.write_text('another owner')
    with pytest.raises(FileExistsError), candidate.eda_lock(lock):
        pytest.fail('acquired occupied lock')
    assert lock.read_text() == 'another owner'


def test_plan_missing_port_fails_closed(tmp_path):
    args = candidate_args(tmp_path, extra=['--plan-only'])
    runtime = candidate.read_json(args.runtime)
    del runtime['windows_bench']['port']
    args.runtime = tmp_path / 'runtime.json'
    candidate.write_json(args.runtime, runtime)
    with pytest.raises(ValueError, match='port'):
        candidate.execute_candidate(args)
    assert not args.run_dir.exists()


def test_execute_builder_and_independent_finalize(bundle, monkeypatch):  # noqa: F811
    import run_workflow

    module, previous_output, cases, command = bundle
    previous = module.read_json(previous_output / 'workflow.json')
    deployment = Path(previous['deployment'])
    runtime_path = previous_output.parent / 'runtime.json'
    # One incomplete candidate must be built, the other retains completed evidence.
    run = Path(cases[0]['run_dir'])
    audit_path = run / 'hardware-uart-g4/g4-audit.json'
    audit = module.read_json(audit_path)
    audit_path.unlink()
    calls = []

    def builder(argv):
        calls.append(argv)
        assert '--precision' in argv and '--reuse-factor' in argv
        assert argv[argv.index('--run-dir') + 1] == str(run)
        import yaml
        cfg = yaml.safe_load(deployment.read_text())
        cfg['model']['path'] = str(deployment.parent / cfg['model']['path'])
        cfg['model']['associated_files'] = [str(deployment.parent / p)
                                             for p in cfg['model'].get('associated_files', [])]
        for key in ('inputs', 'references'):
            cfg['verification'][key] = str(deployment.parent / cfg['verification'][key])
        (run / 'deployment.yaml').write_text(yaml.safe_dump(cfg))
        module.write_json(audit_path, audit)
        return 0

    monkeypatch.setattr(candidate, 'main', builder)
    output = previous_output.parent / 'executed-workflow'
    state = run_workflow.workflow(deployment, previous_output.parent / 'cases.json',
                                  runtime_path, output, backend='altera', execute=True)
    assert len(calls) == 1
    assert state['status'] == 'PASS'
    assert (output / 'odatix-ranking.json').is_file()
    assert (output / 'ranking-check-01.json').is_file()
    import subprocess
    result = subprocess.run([*command, '--finalize', str(output)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr

@pytest.mark.parametrize('model', ['k1', 'mlp'])
def test_ahls_container_paths_and_g3_batch(tmp_path, model):
    plan = candidate.build_plan(candidate_args(tmp_path, model))
    argv = plan['commands']['ahls']
    assert not any('/mnt/' in arg for arg in argv)
    assert argv[-2:] == ['-o', plan['native_stage_dir'] + '/export/myproject_ip']
    assert '-I' + plan['native_stage_dir'] + '/compat_inc' in argv
    for flag, value in (('--batch-size', '32'), ('--jobs', '4'), ('--expected-samples', '256'), ('--stability-repeats', '2')):
        g3 = plan['commands']['g3']
        assert g3[g3.index(flag) + 1] == value


def test_collect_recursive_qip_sources(tmp_path):
    (tmp_path / 'ip').mkdir()
    for name in ('ip/acl_reset_handler.sv', 'myproject_ip_di.sv', 'myproject_ip_sys.sv', 'ip/child.v'):
        (tmp_path / name).write_text('// fixture')
    (tmp_path / 'ip/child.qip').write_text(
        'set_global_assignment -name VERILOG_FILE [file join $::quartus(qip_path) "child.v"]\n')
    qip = tmp_path / 'kernel_system.qip'
    qip.write_text('set_global_assignment -name QIP_FILE [file join $::quartus(qip_path) "ip/child.qip"]\n' * 2)
    assert candidate.collect_qip_sources(qip) == [
        (tmp_path / p).resolve() for p in ('ip/acl_reset_handler.sv', 'myproject_ip_di.sv', 'myproject_ip_sys.sv', 'ip/child.v')]
    qip.write_text('set_global_assignment -name VERILOG_FILE "$unknown/missing.v"\n')
    with pytest.raises(ValueError, match='unresolved'):
        candidate.collect_qip_sources(qip)
    qip.write_text('set_global_assignment -name VERILOG_FILE "missing.v"\n')
    with pytest.raises(FileNotFoundError):
        candidate.collect_qip_sources(qip)


@pytest.mark.parametrize('nin,nout', [(10, 1), (64, 4)])
def test_internal_wrapper_validates_scalar_outputs(tmp_path, monkeypatch, nin, nout):
    import yaml

    wrapper_module = load('p0_wrapper_validation', 'make_wrapper_json.py')
    firmware = tmp_path / 'p2-convert/project/src/firmware'
    firmware.mkdir(parents=True)
    (firmware / 'defines.h').write_text(
        f'typedef nnet::array<ac_fixed<24,8,true>, {nin}*1> input_t;\n'
        f'typedef nnet::array<ac_fixed<24,8,true>, {nout}*1> result_t;\n')
    deployment = yaml.safe_load((ROOT / 'starter-models/k1/deployment.de25nano.yaml').read_text())
    deployment['model']['input_shape'] = [256, nin]
    deployment['board_profile'] = str(SCRIPTS.parents[1] / 'board-profiles/DE25Nano/board_profile.yaml')
    (tmp_path / 'deployment.yaml').write_text(yaml.safe_dump(deployment))

    def validate(argv, **kwargs):
        assert wrapper_module.main(argv[2:]) == 0
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(candidate.subprocess, 'run', validate)
    candidate.internal_wrapper(dict(shared_run_dir=str(tmp_path), native_stage_dir=str(tmp_path / 'native'),
        geometry=[nin, nout, 24, 8], runtime={'part': 'A5EB013BB23BE4SCS'}, interpreter=sys.executable))
    manifest = candidate.read_json(tmp_path / 'evidence/hls-ip-ports.json')
    expected = ['layer5_out'] if nout == 1 else [f'out_{i}' for i in range(nout)]
    assert manifest['interface']['result_outputs'] == expected
    assert manifest['interface']['output_bits'] == dict.fromkeys(expected, 24)
    assert (tmp_path / 'wrapper.json').is_file()

@pytest.mark.parametrize('attack', ['g3', 'g4', 'flash'])
def test_optimized_finalize_rejects_tampering(bundle, attack):  # noqa: F811
    import subprocess

    module, output, cases, command = bundle
    run = Path(cases[0]['run_dir'])
    if attack == 'g3':
        path = run / 'evidence/g3-evidence.json'
        doc = module.read_json(path)
        doc['license']['gate']['method'] = 'version_query'
    elif attack == 'g4':
        path = run / 'hardware-uart-g4/g4-audit.json'
        doc = module.read_json(path)
        doc['hardware_verified'] = False
    else:
        path = run / 'hardware-program/summary.json'
        doc = module.read_json(path)
        doc['flash_write_allowed'] = True
    module.write_json(path, doc)
    cli_result = subprocess.run([command[0], '-O', *command[1:], '--finalize', str(output)],
                                capture_output=True, text=True)
    assert cli_result.returncode != 0
    direct = subprocess.run(
        [command[0], '-O', '-c',
         f'import sys; sys.path.insert(0, {str(LINE)!r}); '
         f'import altera_workflow; altera_workflow.finalize_altera_workflow({str(output)!r})'],
        capture_output=True, text=True)
    assert direct.returncode != 0
    assert ('G3_SOURCE_REPLACED' if attack == 'g3' else 'G4_SHORTENED_SUMMARY') in direct.stderr


def test_nested_questa_manifest_and_independent_audit(tmp_path, bundle):  # noqa: F811
    from test_questa_sim import make_case, run_case

    simulation = tmp_path / 'questa-case'
    simulation.mkdir()
    argv, _, _ = make_case(simulation)
    rtl = Path(argv[argv.index('--rtl-dir') + 1])
    (rtl / 'ip').mkdir()
    (rtl / 'ip/sub.sv').write_text('// nested')
    (rtl / 'sub.sv').write_text('// distinct basename')
    code, evidence = run_case(argv)
    assert code == 0
    assert evidence['rtl']['files']['ip/sub.sv'] != evidence['rtl']['files']['sub.sv']
    module, output, cases, _ = bundle
    run = Path(cases[0]['run_dir'])
    doc = module.read_json(run / 'evidence/g3-evidence.json')
    owned = Path(doc['rtl']['dir'])
    (owned / 'ip').mkdir()
    nested = owned / 'ip/sub.sv'
    nested.write_text('// nested audited source')
    doc['rtl']['files']['ip/sub.sv'] = module.file_digest(nested)
    module.write_json(run / 'evidence/g3-evidence.json', doc)
    assert module.finalize_altera_workflow(output)['status'] == 'PASS'
    nested.write_text('// tamper')
    with pytest.raises(ValueError, match='G3_SOURCE_REPLACED'):
        module.finalize_altera_workflow(output)


def test_precision_mapping_preserved():
    normalized = dict(precision='ap_fixed<24,8>', reuse_factor=2, strategy='Resource',
                      backend='oneAPI', io_type='io_parallel', clock_period_ns=10)
    declared = {'hls_config': {'Model': {'Precision': {'default': 'ap_fixed<24,8>', 'accum': 'auto',
                                                      'weight': 'ap_fixed<16,6>'}}}}
    result = convert.build_hls_config(declared, normalized, {'Model': {'Precision': {'bias': 'auto'}}})
    assert result['Model']['Precision'] == dict(default='ap_fixed<24,8>', accum='auto',
                                                weight='ap_fixed<16,6>', bias='auto')


def test_one_portable_contract_and_resume_identity(tmp_path):
    import yaml

    args = candidate_args(tmp_path, extra=['--stages', 'g1'])
    candidate.execute_candidate(args, runner=lambda argv: 0)
    plan = candidate.read_json(args.run_dir / 'candidate-plan.json')
    contract = yaml.safe_load((args.run_dir / 'deployment.yaml').read_text())
    paths = [contract['model']['path'], *contract['model']['associated_files'],
             contract['verification']['inputs'], contract['verification']['references'], contract['board_profile']]
    assert all(not Path(p).is_absolute() and '\\' not in p and (args.run_dir / p).is_file() for p in paths)
    g4 = plan['commands']['g4']
    assert g4[g4.index('--deployment') + 1] == str(args.run_dir / 'deployment.yaml')
    assert not (args.run_dir / 'deployment.windows.yaml').exists()
    args.resume = True
    args.dense_rescale = 'floor'
    with pytest.raises(ValueError, match='toolchain_identity'):
        candidate.execute_candidate(args, runner=lambda argv: pytest.fail('changed identity executed'))


def test_execute_failure_preserves_state(tmp_path):
    import altera_workflow

    args = candidate_args(tmp_path)
    cases = tmp_path / 'cases.json'
    candidate.write_json(cases, [dict(id=f'c{i}', precision='ap_fixed<24,8>', reuse_factor=2) for i in range(2)])
    output = tmp_path / 'workflow'
    with pytest.raises(ValueError, match='exit 7'):
        altera_workflow.run_altera_workflow(args.deployment, cases, args.runtime, output,
                                            execute=True, candidate_runner=lambda argv: 7)
    state = candidate.read_json(output / 'workflow.json')
    assert state['status'] == 'FAILED' and state['failures'][0]['candidate'] == 'c0'
    assert state['measured'] == []


def test_retry_cleanup_preserves_completed_outputs(tmp_path):
    run, native = tmp_path / 'run', tmp_path / 'native'
    project = run / 'p2-convert/project'
    project.mkdir(parents=True)
    (project / 'partial.cpp').write_text('partial')
    reference = run / 'g1/reference.npy'
    reference.parent.mkdir()
    reference.write_bytes(b'completed reference')
    candidate.cleanup_failed_stage('convert', run, native)
    assert not project.exists() and reference.read_bytes() == b'completed reference'


def test_sigmoid_any_layer_uses_contract_lut(tmp_path):
    import yaml

    original = ROOT / 'starter-models/k1/deployment.de25nano.yaml'
    cfg = yaml.safe_load(original.read_text())
    model = candidate.read_json(original.parent / cfg['model']['path'])
    # Move sigmoid to an intermediate standalone Activation with a final linear layer.
    model['config']['layers'].append({'class_name': 'Activation', 'config': {'name': 'linear_tail', 'activation': 'linear'}})
    model_path = tmp_path / 'model.json'
    candidate.write_json(model_path, model)
    cfg['model']['path'] = str(model_path)
    cfg['model']['associated_files'] = [str(original.parent / p) for p in cfg['model']['associated_files']]
    for key in ('inputs', 'references'):
        cfg['verification'][key] = str(original.parent / cfg['verification'][key])
    cfg['board_profile'] = str((original.parent / cfg['board_profile']).resolve())
    cfg['hls_config']['LayerName']['output_sigmoid_sigmoid']['TableSize'] = 4096
    contract = tmp_path / 'deployment.yaml'
    contract.write_text(yaml.safe_dump(cfg))
    args = candidate_args(tmp_path)
    args.deployment = contract
    plan = candidate.build_plan(args)
    assert plan['dense_rescale'] == 'trunc_zero'
    assert '--sigmoid-mode' in plan['commands']['g2']
    assert '--sigmoid-lut-depth' not in plan['commands']['g2']
    assert '--sigmoid-table-precision' not in plan['commands']['g2']
    assert plan['contract']['hls_config']['LayerName']['output_sigmoid_sigmoid']['TableSize'] == 4096
    assert plan['toolchain_identity']['files']['scripts/patch_oneapi_project.py']


def test_contract_path_localization(tmp_path):
    import os

    import altera_workflow

    assert altera_workflow.resolve_contract_path(tmp_path, 'ip/header.h') == (tmp_path / 'ip/header.h').resolve()
    if os.name == 'nt':
        assert altera_workflow.resolve_contract_path(tmp_path, '/mnt/d/models/model.json') == Path('D:/models/model.json')


def test_reuse_sets_candidate_contract(bundle):  # noqa: F811
    import yaml

    module, output, cases, _ = bundle
    state = module.read_json(output / 'workflow.json')
    original = Path(state['deployment'])
    cfg = yaml.safe_load(original.read_text())
    cfg['model']['path'] = str(module.resolve_contract_path(original.parent, cfg['model']['path']))
    cfg['model']['associated_files'] = [str(module.resolve_contract_path(original.parent, p))
                                        for p in cfg['model']['associated_files']]
    for key in ('inputs', 'references'):
        cfg['verification'][key] = str(module.resolve_contract_path(original.parent, cfg['verification'][key]))
    for case in cases:
        (Path(case['run_dir']) / 'deployment.yaml').write_text(yaml.safe_dump(cfg))
    new_output = output.parent / 'reuse-workflow'
    result = module.run_altera_workflow(original, output.parent / 'cases.json', output.parent / 'runtime.json',
        new_output, execute=True, candidate_runner=lambda argv: pytest.fail('completed candidate rebuilt'))
    assert result['status'] == 'PASS'
    assert all(Path(case['contract_path']).name == 'deployment.yaml' for case in result['cases'])


def test_generic_core_tb_32bit_safe_global_timeout():
    text = candidate.render_generic_core_tb_sv(10, 1, 18, 5)
    assert '#1000000000;' in text
    assert '#100000000000' not in text


@pytest.mark.parametrize('model', ['k1', 'mlp'])
def test_g3_plan_absolute_questa_library(tmp_path, model):
    plan = candidate.build_plan(candidate_args(tmp_path, model))
    argv = plan['commands']['g3']
    assert argv[argv.index('--library') + 1] == plan['native_stage_dir'] + '/qsim_work'


@pytest.mark.parametrize('suffix', ['.mif', '.hex'])
@pytest.mark.parametrize('duplicate', ['absent', 'identical', 'conflicting'])
def test_quartus_recursive_rom_staging(tmp_path, monkeypatch, suffix, duplicate):
    import shutil

    shared, native = tmp_path / 'shared', tmp_path / 'native'
    exported = shared / 'p3-ip-export/myproject_ip.prj'
    rom = exported / f'kernel_hdl/MyprojectID/rom{suffix}'
    rom.parent.mkdir(parents=True)
    rom.write_bytes(b'01234567\n')
    if duplicate != 'absent':
        other = exported / 'ip' / rom.name
        other.parent.mkdir()
        other.write_bytes(rom.read_bytes() if duplicate == 'identical' else b'89abcdef\n')
    # ahls retains its native export as well as the shared archive; Quartus reads native.
    shutil.copytree(exported, native / 'export/myproject_ip.prj')
    board = native / 'board'
    board.mkdir()
    for name in ('io-scope.json', 'SHA256SUMS.txt'):
        (board / name).write_text('offline fixture')
    plan = dict(shared_run_dir=str(shared), native_stage_dir=str(native),
                commands={'quartus': ['offline-quartus']},
                runtime={'eda_host_wsl': {'questa_license_file': 'offline-fixture'}})

    def run(argv, **kwargs):
        assert argv == ['offline-quartus']
        assert kwargs['check'] is True
        assert (board / rom.name).read_bytes() == rom.read_bytes()
        return SimpleNamespace(returncode=0)

    process = Mock(side_effect=run)
    monkeypatch.setattr(candidate.subprocess, 'run', process)
    if duplicate == 'conflicting':
        with pytest.raises(ValueError, match='^conflicting ROM init basename$'):
            candidate.internal_stage('quartus', plan)
        process.assert_not_called()
    else:
        candidate.internal_stage('quartus', plan)
        process.assert_called_once()
        assert (board / rom.name).read_bytes() == rom.read_bytes()
        assert (shared / 'p4-quartus-board/SHA256SUMS.txt').is_file()


def test_questa_recursive_rom_staging(tmp_path):
    from test_questa_sim import make_case, run_case

    argv, work, _ = make_case(tmp_path)
    data = tmp_path / 'rom-data'
    files = {'kernel_hdl/MyprojectID/sigmoid_lut.hex': b'01234567\n',
             'ip/weights.mif': b'CONTENT BEGIN\n0 : 1234;\nEND;\n'}
    for relative, content in files.items():
        path = data / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    argv += ['--stage-data-dir', str(data)]
    code, evidence = run_case(argv)
    assert code == 0
    assert evidence['status'] == 'PASSED'
    for directory in ('preflight', 'batch-01', 'stability-2-batch-01'):
        for relative, content in files.items():
            assert (work / directory / Path(relative).name).read_bytes() == content


def test_oneapi_name_precision_and_sigmoid_overrides(tmp_path, monkeypatch):
    precision = 'ap_fixed<18,5>'
    generated = {'LayerName': {
        'hidden': {'Precision': {'weight': 'auto', 'bias': 'auto', 'result': 'auto'}},
        'sigmoid': {'Precision': {'result': 'auto'}, 'TableSize': 1024},
        'output': {'Precision': {'weight': 'auto', 'accum': precision, 'result': 'auto'}},
    }}
    model = object()
    config_from_model = Mock(return_value=generated)
    project = tmp_path / 'project'

    def write():
        firmware = project / 'firmware'
        firmware.mkdir()
        (firmware / 'myproject.cpp').write_text('// offline generated firmware')

    write_project = Mock(side_effect=write)
    converter = Mock(return_value=SimpleNamespace(write=write_project))
    hls4ml = SimpleNamespace(utils=SimpleNamespace(config_from_keras_model=config_from_model),
                            converters=SimpleNamespace(convert_from_keras_model=converter))
    importer = Mock(return_value=hls4ml)
    monkeypatch.setattr(convert, 'load_keras_model', lambda *args: (model, 'mock'))
    overrides = {'LayerName': {'hidden': {'ReuseFactor': 7},
                              'sigmoid': {'ReuseFactor': 3, 'TableSize': 16384,
                                          'Precision': {'table': precision}}}}
    convert.perform_conversion(
        normalized=dict(clock_period_ns=10, io_type='io_parallel', backend='oneAPI',
                        precision=precision, reuse_factor=10, strategy='Resource'),
        contract_path=tmp_path / 'deployment.yaml', part_record={'part': 'MOCK'},
        hls_config=overrides, project_dir=project, importer=importer)
    importer.assert_called_once_with('hls4ml')
    config_from_model.assert_called_once_with(
        model, granularity='name', default_precision=precision, default_reuse_factor=10)
    converter.assert_called_once()
    assert converter.call_args.args == (model,)
    layers = converter.call_args.kwargs['hls_config']['LayerName']
    assert layers['hidden']['Precision'] == dict(weight=precision, bias=precision,
                                                 accum='auto', result='auto')
    assert layers['hidden']['ReuseFactor'] == 7
    assert layers['output']['Precision'] == dict(weight=precision, accum='auto', result=precision)
    assert layers['output']['ReuseFactor'] == 10
    assert layers['sigmoid']['Precision'] == dict(result=precision, table=precision)
    assert layers['sigmoid']['ReuseFactor'] == 3
    assert layers['sigmoid']['TableSize'] == layers['sigmoid']['table_size'] == 16384
    assert layers['sigmoid']['table_t'] == precision
    write_project.assert_called_once_with()


def test_patch_injects_unroll_one_on_product1():
    bare = DENSE.replace('    #pragma unroll 1\n', '')
    patched = patch.patch_dense(bare)
    assert 'Product1:\n    #pragma unroll 1\n    for (int ir = 0;' in patched
    assert 'ReuseLoop:\n    #pragma unroll 1\n' in patched
    assert patch.patch_dense(patched) == patched
