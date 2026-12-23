"""Local single-candidate Altera workflow; plan mode never launches subprocesses."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from math import isfinite, prod
from pathlib import Path, PurePosixPath
from typing import Callable

import yaml
from workflow_verify import tolerances

SKILLS = Path(__file__).resolve().parents[2]
ROOT = SKILLS.parents[1]
sys.path.insert(0, str(SKILLS / 'board-host-io/scripts'))
import board_facts  # noqa: E402

fixed_spec = importlib.util.spec_from_file_location(
    'altera_candidate_fixed_reference', SKILLS / 'altera-hls-convert/scripts/fixed_reference.py',
)
fixed = importlib.util.module_from_spec(fixed_spec)
sys.modules[fixed_spec.name] = fixed
fixed_spec.loader.exec_module(fixed)

STAGES = 'g1,convert,patch,g2,ahls,wrapper,board,g3,quartus,program,g4'.split(',')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_g3_batch_codes(run, batches):
    """Read primary RTL output in the order recorded by G3 evidence."""
    if not isinstance(batches, list) or not batches:
        raise ValueError('missing primary G3 batch evidence')
    codes = []
    for index, batch in enumerate(batches, 1):
        label = f'batch-{index:02d}'
        if not isinstance(batch, dict) or batch.get('label') != label or batch.get('index') != index:
            raise ValueError(f'expected primary G3 batch {label} at index {index}')
        raw = run / 'p3-sim-questa' / label / 'outputs.codes'
        rows = [[int(value) for value in line.split()]
                for line in raw.read_text(encoding='utf-8').splitlines() if line.strip()]
        if not rows or len(rows) != batch.get('samples'):
            raise ValueError(f'G3 output row count differs from evidence for {label}')
        codes.extend(rows)
    return codes


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def flat_input_bytes(rows):
    return (json.dumps(rows, separators=(',', ':'), allow_nan=False) + '\n').encode('utf-8')


def wsl_path(path):
    value = str(path).replace('\\', '/')
    return f'/mnt/{value[0].lower()}/{value[3:]}' if re.match(r'^[A-Za-z]:/', value) else value


@contextlib.contextmanager
def eda_lock(path):
    """Never remove another process's lock, including when exclusive creation fails."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open('x', encoding='utf-8')
    try:
        with stream:
            stream.write(str(os.getpid()))
        yield
    finally:
        path.unlink()


def render_generic_core_tb_sv(in_elements, out_elements, total_bits, integer_bits):
    if any(type(v) is not int or v <= 0 for v in (in_elements, out_elements, total_bits, integer_bits)):
        raise ValueError('positive integer geometry required')
    if integer_bits > total_bits or total_bits > 63:
        raise ValueError('unsupported fixed point geometry')
    return f'''`timescale 1ns/1ps
module generic_core_tb;
  reg clk=0, rst=1, ap_start=0, input_1_ap_vld=0;
  wire ap_done, ap_idle, ap_ready, layer5_out_ap_vld;
  reg [{in_elements * total_bits - 1}:0] input_1=0;
  wire [{out_elements * total_bits - 1}:0] layer5_out;
  always #5 clk=~clk;
  altera_hls_core_adapter dut(.ap_clk(clk), .ap_rst(rst), .ap_start(ap_start),
    .ap_done(ap_done), .ap_idle(ap_idle), .ap_ready(ap_ready),
    .input_1(input_1), .input_1_ap_vld(input_1_ap_vld),
    .layer5_out(layer5_out), .layer5_out_ap_vld(layer5_out_ap_vld));
  string ipath, opath, cpath;
  integer fin, fout, fcyc, count, s, i, cycles, rc;
  real value;
  longint q;
  logic signed [{total_bits - 1}:0] code;
  initial begin
    if (!$value$plusargs("INPUTS=%s",ipath) || !$value$plusargs("OUTPUTS=%s",opath)
      || !$value$plusargs("CYCLES=%s",cpath) || !$value$plusargs("COUNT=%d",count)
      || count<=0) $fatal(1,"missing batch arguments");
    fin=$fopen(ipath,"r"); fout=$fopen(opath,"w"); fcyc=$fopen(cpath,"w");
    if (!fin || !fout || !fcyc) $fatal(1,"file open failed");
    repeat(20) @(negedge clk); rst=0;
    repeat(5) @(negedge clk);
    for(s=0;s<count;s=s+1) begin
      for(i=0;i<{in_elements};i=i+1) begin
        rc=$fscanf(fin,"%f",value);
        if(rc!=1) $fatal(1,"short input");
        q=longint'($floor(value*{2 ** (total_bits - integer_bits)}.0));
        input_1[i*{total_bits} +: {total_bits}]=q[{total_bits - 1}:0];
      end
      cycles=0;
      while(!ap_idle) begin
        @(negedge clk); cycles=cycles+1;
        if(cycles>1000000) $fatal(1,"idle timeout");
      end
      ap_start=1; input_1_ap_vld=1;
      @(negedge clk); ap_start=0; input_1_ap_vld=0; cycles=1;
      while(!ap_done) begin
        @(negedge clk); cycles=cycles+1;
        if(cycles>1000000) $fatal(1,"done timeout");
      end
      if(!layer5_out_ap_vld) $fatal(1,"output invalid");
      for(i=0;i<{out_elements};i=i+1) begin
        code=$signed(layer5_out[i*{total_bits} +: {total_bits}]);
        $fwrite(fout,"%0d",code);
        if(i+1<{out_elements}) $fwrite(fout," ");
      end
      $fwrite(fout,"\\n"); $fwrite(fcyc,"%0d\\n",cycles);
      @(negedge clk);
    end
    $fclose(fin); $fclose(fout); $fclose(fcyc); $finish;
  end
  initial begin #1000000000; $fatal(1,"global timeout"); end
endmodule
'''


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('deployment', 'runtime', 'run-dir'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--precision')
    p.add_argument('--reuse-factor', type=int)
    p.add_argument('--layer-rf', action='append', default=[])
    p.add_argument('--dense-rescale', choices=('auto', 'floor', 'trunc_zero'), default='auto')
    p.add_argument('--stages', default=','.join(STAGES))
    p.add_argument('--plan-only', action='store_true')
    p.add_argument('--plan-out', type=Path)
    p.add_argument('--skip-hardware', action='store_true')
    p.add_argument('--dsp-cap', type=int, help='Optional maximum DSP count in Fitter report units')
    p.add_argument('--dsp-total', type=int)
    p.add_argument('--resume', action='store_true')
    return p


def build_plan(args):
    deployment, run = args.deployment.resolve(), args.run_dir.resolve()
    if run.exists() and not args.resume:
        raise ValueError('run-dir already exists; explicit --resume required')
    cfg = yaml.safe_load(deployment.read_text(encoding='utf-8-sig'))
    runtime = read_json(args.runtime)
    if 'TBD' in json.dumps([cfg, runtime]).upper():
        raise ValueError('unresolved configuration')
    if runtime['execution_mode'] != 'local_only' or runtime['eda_vendor'] != 'altera':
        raise ValueError('local Altera runtime required')
    profile = (deployment.parent / cfg['board_profile']).resolve()
    _, facts = board_facts.load_profile(profile)
    if facts.part != runtime['part'] or facts.eda_vendor != 'altera':
        raise ValueError('board/runtime identity mismatch')
    bench, eda = runtime['windows_bench'], runtime['eda_host_wsl']
    if bench['jtag_mode'] != 'volatile_sof_only':
        raise ValueError('volatile programming required')
    for key in ('port', 'jtag_cable', 'quartus_pgm', 'jtagconfig', 'baudrate'):
        if not bench.get(key):
            raise ValueError('missing windows_bench.' + key)
    for key in ('distro', 'ahls_launcher', 'quartus_sh', 'questa_vsim', 'questa_vlog',
                'questa_license_file', 'pll_50_to_100_qip', 'pll_50_to_100_ip'):
        if not eda.get(key):
            raise ValueError('missing eda_host_wsl.' + key)
    if not runtime.get('single_eda_lock_file'):
        raise ValueError('single EDA lock required')
    model = cfg['model']
    frontend = model['frontend']
    keras_version = None
    if frontend == 'keras_h5' and (model.get('associated_files', []) != []
                                   or Path(model['path']).suffix.lower() != '.h5'):
        raise ValueError('keras_h5 requires a single .h5 file and an empty associated_files list')
    paths = [deployment.parent / model['path'], *[deployment.parent / v for v in model.get('associated_files', [])],
             deployment.parent / cfg['verification']['inputs'], deployment.parent / cfg['verification']['references']]
    hashes = {str(path.resolve()): digest(path) for path in paths}
    manifest = ROOT / 'SHA256SUMS.txt'
    if manifest.is_file():
        frozen = {}
        for line in manifest.read_text(encoding='utf-8-sig').splitlines():
            fields = line.split(maxsplit=1)
            if len(fields) == 2:
                frozen[str((ROOT / fields[1].lstrip('*')).resolve())] = fields[0]
        for name, actual in hashes.items():
            if name in frozen and frozen[name].lower() != actual:
                raise ValueError('frozen source SHA-256 mismatch: ' + name)
    if frontend == 'keras_archive':
        with zipfile.ZipFile(paths[0]) as archive:
            model_doc = json.loads(archive.read('config.json'))
        python_key = 'python_mlp'
    elif frontend in {'keras_json_weights', 'qkeras_json_weights'}:
        model_doc = read_json(paths[0])
        python_key = 'python_qkeras' if frontend == 'qkeras_json_weights' else 'python_k1'
        if frontend == 'qkeras_json_weights' and (
            paths[0].suffix.lower() != '.json' or len(paths) != 4 or not paths[1].name.endswith('_weights.h5')
            or cfg['backend'].lower() != 'oneapi' or cfg['io_type'] != 'io_parallel'
        ):
            raise ValueError('QKeras requires JSON and one _weights.h5 with oneAPI io_parallel')
    elif frontend == 'keras_h5':
        import h5py

        with h5py.File(paths[0], 'r') as h5file:
            keras_version, model_doc = fixed.keras_h5_metadata(h5file)
        python_key = 'python_k1' if keras_version.startswith('2.') else 'python_mlp'
    elif frontend == 'onnx':
        python_key = 'python_onnx'
        if paths[1:-2] or cfg['io_type'] != 'io_parallel':
            raise ValueError('self-contained ONNX with io_parallel required')
    else:
        raise ValueError('unsupported Altera frontend')
    if not runtime.get(python_key):
        raise ValueError('missing runtime.' + python_key)
    try:
        if frontend == 'onnx':
            specs, sample_shape, output_shape, _ = fixed.parse_onnx_model(paths[0])
            layer_names = {spec.name for spec in specs}
            sigmoid = False
        else:
            _, layers = fixed.model_layer_configs(model_doc)
            sample_shape = fixed.model_input_shape(model_doc, layers)
            layer_names = {layer['config']['name'] for layer in layers}
            sigmoid = any(layer['config'].get('activation') == 'sigmoid' for layer in layers)
    except fixed.FixedReferenceError as exc:
        raise ValueError(exc.message) from exc
    mode = args.dense_rescale if args.dense_rescale != 'auto' else ('trunc_zero' if sigmoid else 'floor')
    cfg['precision'] = args.precision or cfg['precision']
    fmt = re.fullmatch(r'ap_fixed<(\d+),\s*(\d+)>', cfg['precision'])
    if not fmt:
        raise ValueError('signed ap_fixed precision required')
    bits, integer = map(int, fmt.groups())
    if not 0 < integer <= bits <= 63:
        raise ValueError('unsupported precision')
    cfg['reuse_factor'] = args.reuse_factor if args.reuse_factor is not None else cfg['reuse_factor']
    if cfg['reuse_factor'] <= 0:
        raise ValueError('positive reuse factor required')
    constraints = cfg['constraints'] = cfg.get('constraints') or {}
    if args.dsp_cap is not None:
        declared_cap = constraints.get('dsp_cap')
        if declared_cap is not None and declared_cap != args.dsp_cap:
            raise ValueError('CLI DSP cap differs from contract constraints.dsp_cap')
        constraints['dsp_cap'] = args.dsp_cap
    max_fraction, dsp_cap, _ = deployment_limits(constraints)
    if args.dsp_total is not None and args.dsp_total <= 0:
        raise ValueError('positive DSP total required')
    for value in args.layer_rf:
        name, rf = value.rsplit('=', 1)
        if name not in layer_names or int(rf) <= 0:
            raise ValueError('invalid layer reuse override')
        cfg.setdefault('hls_config', {}).setdefault('LayerName', {}).setdefault(name, {})['ReuseFactor'] = int(rf)
    snapshots = {}

    def relative(target):
        target = target.resolve()
        if target.anchor.lower() != run.anchor.lower():
            key = hashlib.sha256(str(target.parent).encode()).hexdigest()[:16]
            name = f"sources/{key}/{target.name}"
            snapshots[name] = str(target)
            return name
        return os.path.relpath(target, start=run).replace('\\', '/')
    cfg['model']['path'] = relative(paths[0])
    cfg['model']['associated_files'] = [relative(p) for p in paths[1:-2]]
    cfg['verification']['inputs'] = relative(paths[-2])
    cfg['verification']['references'] = relative(paths[-1])
    cfg['board_profile'] = relative(profile)
    inputs, refs = read_json(paths[-2]), read_json(paths[-1])
    if len(inputs) != cfg['verification']['samples'] or len(refs) != len(inputs):
        raise ValueError('frozen sample count mismatch')
    if tuple(model['input_shape']) != (len(inputs), *sample_shape):
        raise ValueError('deployment input shape differs from model input shape or verification sample count')
    declared_output = fixed.output_sample_shape(cfg)
    if frontend == 'onnx' and declared_output is not None and declared_output != output_shape:
        raise ValueError('deployment output shape differs from ONNX output shape')
    reference_shape = output_shape if frontend == 'onnx' else declared_output
    try:
        flat_rows = fixed._as_rows(inputs, sample_shape=sample_shape)
        output_rows = fixed.reference_rows(refs, reference_shape)
    except fixed.FixedReferenceError as exc:
        raise ValueError(exc.message) from exc
    nin, nout = prod(sample_shape), len(output_rows[0])
    flat_path = run / 'inputs.flat.json'
    flat_sha = hashlib.sha256(flat_input_bytes(flat_rows)).hexdigest() if len(sample_shape) > 1 else None
    transport_inputs = flat_path if flat_sha else paths[-2].resolve()
    if cfg['clock_period_ns'] != 10.0 or cfg['board'] != 'DE25Nano':
        raise ValueError('DE25Nano 100 MHz contract required')
    stage_names = args.stages.split(',')
    if len(set(stage_names)) != len(stage_names) or any(s not in STAGES for s in stage_names):
        raise ValueError('unknown or duplicate stages')
    if stage_names != sorted(stage_names, key=STAGES.index):
        raise ValueError('stages must follow dependency order')
    if args.skip_hardware:
        stage_names = [s for s in stage_names if s not in ('program', 'g4')]
    native = str(PurePosixPath(eda['ahls_launcher']).parents[3] / '.cache/altera-candidates' /
                 hashlib.sha256(str(run).encode()).hexdigest()[:20])
    if not native.startswith('/home/') or native.startswith('/mnt/'):
        raise ValueError('native ext4 staging under /home required')
    shared = wsl_path(run)
    py = runtime[python_key]
    scripts = wsl_path(SKILLS)
    contract = shared + '/deployment.yaml'
    project = shared + '/p2-convert/project'
    ip = native + '/export/myproject_ip.prj'
    board = native + '/board'
    qdir = shared + '/p4-quartus-board'
    wrapper = shared + '/wrapper.json'
    def command(script, *values):
        return [py, scripts + '/' + script, *map(str, values)]
    verification = cfg['verification']
    atol, rtol = tolerances(verification)
    batch_size = verification.get('questa_batch_size', 32)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('verification.questa_batch_size must be a positive integer')
    commands = {
        'g1': command('scripts/line/run_altera_candidate.py', '--internal-reference', shared + '/candidate-plan.json'),
        'convert': command('altera-hls-convert/scripts/convert_altera.py', '--deployment', contract,
                           '--output', project, '--backend', 'oneAPI', '--evidence', shared + '/evidence/convert-evidence.json'),
        'patch': command('altera-hls-convert/scripts/patch_oneapi_project.py', '--project-dir', project,
                         '--report', shared + '/evidence/patch.json'),
        'g2': command('altera-hls-convert/scripts/fixed_reference.py', '--deployment', contract,
                      '--inputs', wsl_path(paths[-2].resolve()), '--g1-reference', wsl_path(paths[-1].resolve()),
                      '--output', shared + '/g2', '--precision', cfg['precision'], '--dense-rescale', mode,
                      '--expected-samples', cfg['verification']['samples']),
        'ahls': [eda['ahls_launcher'], eda.get('ahls_bin_in_container', 'ahls'), '-fsycl', '-fintelfpga',
                 '-fsycl-link=early', '-Xshardware', '-Xstarget=' + facts.part, '-Xsclock=10.0ns',
                 # Padded oneAPI Dense ROMs can exceed Clang's default constexpr step limit.
                 '-fconstexpr-steps=10000000',
                 '-I' + native + '/compat_inc', '-I' + native + '/project/src',
                 native + '/project/src/firmware/myproject.cpp', native + '/ip_export_stub.cpp',
                 '-o', native + '/export/myproject_ip'],
        'wrapper': command('scripts/line/run_altera_candidate.py', '--internal-wrapper', shared + '/candidate-plan.json'),
        'board': command('quartus-manager/scripts/make_quartus_board.py', '--wrapper', wrapper,
                         '--deployment', contract, '--board-profile', wsl_path(profile), '--output', board,
                         '--qip', ip + '/kernel_system.qip', '--ip-sv', ip + '/myproject_ip_di.sv',
                         '--pll-qip', eda['pll_50_to_100_qip'], '--pll-ip', eda['pll_50_to_100_ip']),
        'g3': command('questa-sim/scripts/run_questa.py', '--deployment', contract, '--rtl-dir', shared + '/p3-ip-export/myproject_ip.prj',
                      '--inputs', wsl_path(transport_inputs), '--g1-reference', wsl_path(paths[-1].resolve()),
                      '--g2-codes', shared + '/g2/g2-codes.json', '--tb', 'generic_core_tb',
                      '--library', native + '/qsim_work',
                      '--batch-size', min(batch_size, verification['samples']), '--jobs', 4, '--stability-repeats', 2,
                      '--expected-samples', cfg['verification']['samples'],
                      '--work', shared + '/p3-sim-questa', '--evidence', shared + '/evidence/g3-evidence.json',
                      '--vsim', eda['questa_vsim'], '--vlog', eda['questa_vlog'], '--stage-data-dir', shared + '/p3-ip-export/myproject_ip.prj',
                      *[f'--extra-arg={v}' for lib in ('altera_mf_ver', 'lpm_ver', 'altera_lnsim_ver', 'tennm_ver') for v in ('-L', lib)],
                      '--sources', board + '/rtl/altera_hls_core_adapter.sv', shared + '/generic_core_tb.sv'),
        'quartus': command('quartus-manager/scripts/run_quartus.py', '--project-dir', board,
                           '--revision', 'de25_uart_host_top', '--board-profile', wsl_path(profile),
                           '--quartus-sh', eda['quartus_sh'], '--evidence', shared + '/evidence/quartus.json',
                           '--max-resource-fraction', max_fraction,
                           '--dsp-total', args.dsp_total or runtime.get('caps', {}).get('dsp_spec_baseline_total', 188)),
        'program': [runtime['python_control'], str(SKILLS / 'board-host-io/scripts/program_quartus.py'),
                    '--sof', str(run / 'p4-quartus-board/output_files/de25_uart_host_top.sof'),
                    '--sha256sums', str(run / 'p4-quartus-board/SHA256SUMS.txt'),
                    '--io-scope', str(run / 'p4-quartus-board/io-scope.json'), '--expected-part', facts.part,
                    '--cable-filter', bench['jtag_cable'], '--quartus-pgm', bench['quartus_pgm'],
                    '--jtagconfig', bench['jtagconfig'], '--summary', str(run / 'hardware-program/summary.json')],
        'g4': [runtime['python_control'], str(Path(__file__).with_name('run_altera_uart.py')),
               '--wrapper', str(run / 'wrapper.json'), '--deployment', str(run / 'deployment.yaml'),
               '--inputs', str(transport_inputs), '--g1-reference', str(paths[-1].resolve()),
               '--output', str(run / 'hardware-uart-g4'), '--port', bench['port'], '--baudrate', str(bench['baudrate']),
               '--g3-codes', str(run / 'evidence/g3-codes.json'), '--program-summary', str(run / 'hardware-program/summary.json')],
    }
    for stage in ('g2', 'g4'):
        commands[stage] += ['--atol', str(atol), '--rtol', str(rtol)]
    if dsp_cap is not None:
        commands['quartus'] += ['--dsp-cap', str(dsp_cap)]
    if frontend == 'onnx':
        commands['g2'] += ['--onnx-model', wsl_path(paths[0].resolve())]
    elif frontend == 'keras_archive':
        commands['g2'] += ['--keras-archive', wsl_path(paths[0].resolve())]
    elif frontend == 'keras_h5':
        commands['g2'] += ['--keras-h5', wsl_path(paths[0].resolve())]
    else:
        commands['g2'] += ['--model-json', wsl_path(paths[0].resolve()), '--weights-h5', wsl_path(paths[1].resolve())]
    if sigmoid:
        commands['g2'] += ['--sigmoid-mode', 'oneapi_symmetric', '--sigmoid-range=0,8']
    if frontend == 'qkeras_json_weights':
        g1_output = run / 'g1/reference-output.json'
        for stage in ('g2', 'g3', 'g4'):
            argv = commands[stage]
            argv[argv.index('--g1-reference') + 1] = str(g1_output) if stage == 'g4' else wsl_path(g1_output)
        if os.name == 'nt':
            commands['g2'][0] = runtime['python_control']
            for i, value in enumerate(commands['g2'][1:], 1):
                if re.match(r'^/mnt/[a-z]/', value):
                    commands['g2'][i] = value[5].upper() + ':' + value[6:]
    assets = SKILLS / 'altera-hls-convert'
    identity_files = [assets / 'scripts/patch_oneapi_project.py', assets / 'assets/ip_export_stub.cpp',
                      *sorted((assets / 'assets/compat_inc').rglob('*'))]
    identity = dict(interpreter=py, dense_rescale=mode, tools=eda,
                    board_profile_sha256=digest(profile),
                    files={p.relative_to(assets).as_posix(): digest(p) for p in identity_files if p.is_file()})
    plan = dict(schema_version=1, run_dir=str(run), runtime=runtime, deployment=str(deployment),
                toolchain_identity=identity,
                source_sha256=hashes, interpreter_key=python_key, interpreter=py,
                single_eda_lock_file=runtime['single_eda_lock_file'], native_stage_dir=native,
                shared_run_dir=shared, contract=cfg, geometry=[nin, nout, bits, integer],
                dense_rescale=mode, dense_rescale_reason=('explicit override' if args.dense_rescale != 'auto'
                                                        else 'sigmoid output' if sigmoid else 'no sigmoid output; AC_TRN floor'),
                stages=stage_names, commands=commands, hardware_verified=False, quartus_archive=qdir)
    if snapshots:
        plan['source_snapshots'] = snapshots
    if reference_shape is not None:
        plan['output_sample_shape'] = list(reference_shape)
    if keras_version is not None:
        plan['keras_version'] = keras_version
    if flat_sha:
        plan['transport_inputs'] = dict(path=flat_path.name, sha256=flat_sha, sample_shape=list(sample_shape))
    return plan


def deployment_limits(constraints):
    fraction = float(constraints.get('resource_fraction_max', 1.0))
    if not isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError('resource_fraction_max must be in (0, 1]')
    limits = [constraints.get(name) for name in ('dsp_cap', 'max_cycles')]
    for name, value in zip(('dsp_cap', 'max_cycles'), limits):
        if value is not None and (type(value) is not int or value <= 0):
            raise ValueError(f'constraints.{name} must be a positive integer')
    return fraction, *limits


def require_cycle_limit(limit, **measurements):
    if limit is None:
        return
    for name, value in measurements.items():
        if (type(value) not in (int, float) or not isfinite(value)
                or value < 0 or value > limit):
            raise ValueError(f'{name}={value} does not satisfy max_cycles={limit}')


def measured_core_max(run, evidence):
    stats = evidence.get('cycles') or {}
    batches = evidence.get('batches') or []
    if not batches or not stats.get('per_sample'):
        raise ValueError('max_cycles requires primary RTL cycle evidence')
    values = []
    for index, batch in enumerate(batches, 1):
        label = f'batch-{index:02d}'
        if batch.get('label') != label or batch.get('index') != index:
            raise ValueError(f'invalid core cycle batch {label}')
        trace = run / 'p3-sim-questa' / label / 'cycles.txt'
        batch_values = [int(row) for row in trace.read_text(encoding='utf-8').splitlines() if row.strip()]
        if len(batch_values) != batch['samples'] or any(value < 0 for value in batch_values):
            raise ValueError(f'invalid core cycle trace {label}')
        values.extend(batch_values)
    if values != stats['per_sample'] or len(values) != stats['samples'] or max(values) != stats['max']:
        raise ValueError('raw core cycle trace differs from Questa evidence')
    return max(values)


def default_runner(argv):
    return subprocess.run(argv, check=False).returncode


def collect_qip_sources(qip_path: Path) -> list[Path]:
    """Expand generated QIP assignments without evaluating Tcl or unresolved variables."""
    sources, visited, active = [], set(), set()

    def visit(path):
        path = path.resolve(strict=True)
        if path in active:
            raise ValueError('cyclic QIP include: ' + str(path))
        if path in visited:
            return
        active.add(path)
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.lstrip().startswith('#'):
                continue
            kind = re.search(r'-name\s+(QIP_FILE|SYSTEMVERILOG_FILE|VERILOG_FILE)\s+', line)
            if not kind:
                continue
            value = line[kind.end():].strip()
            join = re.fullmatch(r'\[file join \$::quartus\(qip_path\)\s+"([^"]+)"\]', value)
            if join:
                value = join[1]
            else:
                value = value.strip('"{}')
            if any(c in value for c in '$[]'):
                raise ValueError('unresolved QIP source: ' + value)
            target = (path.parent / value).resolve(strict=True)
            if not target.is_file():
                raise ValueError('QIP source is not a file: ' + str(target))
            if kind[1] == 'QIP_FILE':
                visit(target)
            elif target not in sources:
                sources.append(target)
        active.remove(path)
        visited.add(path)

    visit(qip_path)
    prefix = [(qip_path.parent / name).resolve() for name in
              ('ip/acl_reset_handler.sv', 'myproject_ip_di.sv', 'myproject_ip_sys.sv')
              if (qip_path.parent / name).is_file()]
    return prefix + [path for path in sources if path not in prefix]


def execute_candidate(args, runner: Callable = default_runner):
    plan = build_plan(args)
    if args.plan_out:
        write_json(args.plan_out, plan)
    if args.plan_only:
        return plan
    run = Path(plan['run_dir'])
    run.mkdir(parents=True, exist_ok=args.resume)
    saved = run / 'candidate-plan.json'
    if args.resume and saved.exists():
        previous = read_json(saved)
        for key in ('source_sha256', 'contract', 'native_stage_dir', 'toolchain_identity'):
            if previous[key] != plan[key]:
                raise ValueError('resume identity changed: ' + key)
        if previous.get('transport_inputs') != plan.get('transport_inputs'):
            raise ValueError('resume identity changed: transport_inputs')
    for name, source in plan.get('source_snapshots', {}).items():
        target = run / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with Path(source).open('rb') as input_stream, target.open('xb') as output_stream:
                shutil.copyfileobj(input_stream, output_stream)
        expected = plan['source_sha256'].get(source)
        if expected is None:
            expected = plan['toolchain_identity']['board_profile_sha256']
        if digest(target) != expected:
            raise ValueError(f'frozen source snapshot changed: {name}')
    transport = plan.get('transport_inputs')
    if transport:
        flat_path = run / transport['path']
        if flat_path.exists():
            if digest(flat_path) != transport['sha256']:
                raise ValueError('archived transport inputs changed')
        else:
            source = run / plan['contract']['verification']['inputs']
            data = flat_input_bytes(fixed._as_rows(read_json(source), sample_shape=tuple(transport['sample_shape'])))
            if hashlib.sha256(data).hexdigest() != transport['sha256']:
                raise ValueError('source inputs changed during flattening')
            with flat_path.open('xb') as stream:
                stream.write(data)
    progress = run / 'candidate-result.json'
    if args.resume and progress.exists():
        previous_result = read_json(progress)
        if previous_result.get('status') == 'FAILED':
            done = previous_result.get('stages', [])
            plan['retry_stage'] = previous_result.get('failed_stage') or next((s for s in STAGES if s not in done), None)
    write_json(saved, plan)
    (run / 'evidence').mkdir(exist_ok=True)
    (run / 'deployment.yaml').write_text(yaml.safe_dump(plan['contract']), encoding='utf-8')
    completed = []
    result_path = run / 'candidate-result.json'
    if args.resume and result_path.exists():
        prior = read_json(result_path).get('stages', [])
        if prior == STAGES[:len(prior)]:
            first = STAGES.index(plan['stages'][0]) if plan['stages'] else len(STAGES)
            completed = prior[:first]
    stage = None
    try:
        for stage in plan['stages']:
            if any(digest(path) != expected for path, expected in plan['source_sha256'].items()):
                raise ValueError('frozen source changed during execution')
            if plan['interpreter_key'] == 'python_qkeras' and stage in ('g2', 'g3', 'g4'):
                proof = read_json(run / 'g1/reference.json')
                if digest(run / 'g1/reference-output.json') != proof['reference_json_sha256']:
                    raise ValueError('fresh QKeras G1 output changed during execution')
            if transport and stage in ('g3', 'g4') and digest(flat_path) != transport['sha256']:
                raise ValueError('archived transport inputs changed')
            control_g2 = stage == 'g2' and plan['interpreter_key'] == 'python_qkeras' and os.name == 'nt'
            if stage in ('program', 'g4') or control_g2:
                if plan.get('retry_stage') == stage:
                    cleanup_failed_stage(stage, run, Path(plan['native_stage_dir']))
                argv = plan['commands'][stage]
            else:
                argv = ['wsl', '-d', plan['runtime']['eda_host_wsl']['distro'], '--', plan['interpreter'],
                        wsl_path(Path(__file__)), '--internal-stage', stage, wsl_path(saved)]
            cycle_limit = plan['contract']['constraints'].get('max_cycles')
            if cycle_limit is not None and stage in ('quartus', 'program'):
                g3_evidence = read_json(run / 'evidence/g3-evidence.json')
                require_cycle_limit(cycle_limit, core_cycles=measured_core_max(run, g3_evidence))
            lock = eda_lock(plan['single_eda_lock_file']) if stage in ('ahls', 'g3', 'quartus') else contextlib.nullcontext()
            with lock:
                code = runner(argv)
            if code:
                raise RuntimeError(f'{stage} failed with exit {code}')
            if control_g2 and read_json(run / 'g2/fixed-reference.json')['g1_comparison']['status'] != 'PASS':
                raise ValueError('G2 output differs from the G1 verification tolerance')
            if cycle_limit is not None and stage == 'g3':
                evidence = read_json(run / 'evidence/g3-evidence.json')
                require_cycle_limit(cycle_limit, core_cycles=measured_core_max(run, evidence))
            if cycle_limit is not None and stage == 'g4':
                evidence = read_json(run / 'hardware-uart-g4/g4-audit.json')
                cycles = (evidence.get('full_sweep') or {}).get('cycles') or {}
                require_cycle_limit(cycle_limit, adapter_cycles=cycles.get('max'))
            completed.append(stage)
        audit = run / 'hardware-uart-g4/g4-audit.json'
        verified = (not args.skip_hardware and 'g4' in completed and audit.exists() and read_json(audit).get('status') == 'PASSED'
                    and read_json(audit).get('hardware_verified') is True)
        result = dict(status='COMPLETED', stages=completed, hardware_verified=verified)
    except Exception as exc:
        write_json(run / 'candidate-result.json', dict(status='FAILED', stages=completed,
                   failed_stage=stage, error=str(exc), hardware_verified=False))
        raise
    write_json(run / 'candidate-result.json', result)
    return result


def internal_wrapper(plan):
    """Bind adapter geometry to emitted C++ types, never inferred board pins."""
    run = Path(plan['shared_run_dir'])
    firmware = run / 'p2-convert/project/src/firmware'
    text = (firmware / 'defines.h').read_text()
    nin, nout, bits, integer = plan['geometry']
    for name, count in (('input_t', nin), ('result_t', nout)):
        pattern = (rf'typedef\s+nnet::array<\s*ac_fixed<\s*{bits}\s*,\s*{integer}\s*,\s*true\s*>'
                   rf'\s*,\s*([1-9]\d*(?:\s*\*\s*[1-9]\d*)*)\s*>\s+{name}\s*;')
        match = re.search(pattern, text)
        if not match or prod(map(int, match[1].split('*'))) != count:
            raise ValueError('generated geometry differs: ' + name)
    grid = dict(total_bits=bits, integer_bits=integer, signed=True, source='src/firmware/defines.h')
    manifest = dict(schema_version=1, source=dict(tool='HLS IP Gen', tool_version='2026.1',
                    export_path=plan['native_stage_dir'] + '/export/myproject_ip.prj', extracted_at='current-run'),
                    top='altera_hls_core_adapter', part=plan['runtime']['part'],
                    clock=dict(name='ap_clk', period_ns=10.0), reset=dict(name='ap_rst', polarity='active_high'),
                    handshake=dict(protocol='ap_ctrl_hs', start='ap_start', done='ap_done', idle='ap_idle'),
                    interface=dict(style='ap_vld_array_with_ap_ctrl_hs', input_port='input_1',
                                   input_vld='input_1_ap_vld', input_bits=nin * bits,
                                   result_outputs=(['layer5_out'] if nout == 1 else [f'out_{i}' for i in range(nout)]),
                                   output_bits=({'layer5_out': bits} if nout == 1 else {f'out_{i}': bits for i in range(nout)})),
                    input_layout=dict(elements=nin, flatten='c_order'), output_layout=dict(elements=nout, flatten='c_order'),
                    grids=dict(input=grid, output=grid))
    write_json(run / 'evidence/hls-ip-ports.json', manifest)
    subprocess.run([plan['interpreter'], str(SKILLS / 'altera-hls-convert/scripts/make_wrapper_json.py'),
                    '--manifest', str(run / 'evidence/hls-ip-ports.json'), '--deployment', str(run / 'deployment.yaml'),
                    '--output', str(run / 'wrapper.json')], check=True)


def original_model_output(frontend, source, associated, inputs):
    if frontend == 'onnx':
        return fixed.onnx_runtime_reference(source, inputs)
    from independent_reference import keras_reference

    return keras_reference(frontend, source, associated, inputs)


def internal_reference(plan):
    import numpy as np

    cfg = plan['contract']
    model = cfg['model']
    base = Path(plan['shared_run_dir'])
    source = (base / model['path']).resolve()
    associated = [(base / p).resolve() for p in model.get('associated_files', [])]
    inputs = np.asarray(read_json(base / cfg['verification']['inputs']), dtype=np.float32)
    values, versions = original_model_output(model['frontend'], source, associated, inputs)
    tensor = np.asarray(values, dtype=np.float64)
    expected = plan.get('output_sample_shape')
    if (tensor.ndim < 2 or tensor.shape[0] != len(inputs)
            or (expected is not None and tensor.shape[1:] != tuple(expected))
            or prod(tensor.shape[1:]) != plan['geometry'][1] or not np.isfinite(tensor).all()):
        raise ValueError('original-model output shape or values differ from the plan')
    values = tensor.reshape(len(inputs), -1)
    extra = {}
    if model['frontend'] == 'qkeras_json_weights':
        from importlib.metadata import version

        frozen = np.asarray(read_json(base / cfg['verification']['references']), dtype=np.float64)
        if frozen.shape != values.shape or not np.isfinite(frozen).all():
            raise ValueError('invalid frozen QKeras output')
        error = float(np.max(np.abs(values - frozen)))
        if error >= 1e-6:
            raise ValueError(f'fresh QKeras output differs from frozen output by {error}')
        versions.update(qkeras=version('QKeras'), keras=version('keras'))
        extra['frozen_max_abs_error'] = error
    folder = Path(plan['shared_run_dir']) / 'g1'
    folder.mkdir(exist_ok=False)
    np.save(folder / 'reference.npy', values, allow_pickle=False)
    if model['frontend'] == 'qkeras_json_weights':
        write_json(folder / 'reference-output.json', values.tolist())
        extra['reference_json_sha256'] = digest(folder / 'reference-output.json')
    shared = plan['shared_run_dir']
    source_hashes = {str(Path(shared) / name): plan['source_sha256'][original]
                     for name, original in plan.get('source_snapshots', {}).items()
                     if original in plan['source_sha256']}
    source_hashes.update({path: value for path, value in plan['source_sha256'].items()
                          if path not in plan.get('source_snapshots', {}).values()})
    write_json(folder / 'reference.json', dict(source_sha256=source_hashes,
               reference=digest(folder / 'reference.npy'), versions=versions, **extra,
               **({'keras_version': plan['keras_version'], 'interpreter_key': plan['interpreter_key'],
                   'interpreter': plan['interpreter']} if model['frontend'] == 'keras_h5' else {})))


def internal_stage(stage, plan):
    run, native = Path(plan['shared_run_dir']), Path(plan['native_stage_dir'])
    ip, board = native / 'export/myproject_ip.prj', native / 'board'
    if plan.get('retry_stage') == stage:
        cleanup_failed_stage(stage, run, native)
    argv = plan['commands'][stage][:]
    env = os.environ.copy()
    env['SALT_LICENSE_SERVER'] = plan['runtime']['eda_host_wsl']['questa_license_file']
    if stage == 'ahls':
        native.mkdir(parents=True, exist_ok=False)
        shutil.copytree(run / 'p2-convert/project', native / 'project')
        shutil.copytree(SKILLS / 'altera-hls-convert/assets/compat_inc', native / 'compat_inc')
        shutil.copy2(SKILLS / 'altera-hls-convert/assets/ip_export_stub.cpp', native / 'ip_export_stub.cpp')
        (native / 'export').mkdir()
    if stage == 'g3':
        ip = run / 'p3-ip-export/myproject_ip.prj'
        (run / 'generic_core_tb.sv').write_text(render_generic_core_tb_sv(*plan['geometry']))
        # Compile the generated simulation inventory, excluding testbench and duplicate wrappers.
        inventory = ip / 'kernel_system.qip'
        resolved = list(map(str, collect_qip_sources(inventory)))
        if not resolved:
            raise ValueError('empty generated simulation inventory')
        index = argv.index('--sources')
        argv[index:index] = ['--compile-extra-arg=+incdir+' + str(ip / 'ip')]
        index = argv.index('--sources')
        argv[index + 1:index + 1] = resolved
    if stage == 'quartus':
        for pattern in ('*.mif', '*.hex'):
            for rom in ip.rglob(pattern):
                target = board / rom.name
                if target.exists() and digest(target) != digest(rom):
                    raise ValueError('conflicting ROM init basename')
                shutil.copy2(rom, target)
    subprocess.run(argv, check=True, env=env, cwd=native / 'export' if stage == 'ahls' else None)
    if stage == 'g1' and plan['interpreter_key'] != 'python_qkeras':
        import numpy as np
        fresh = np.load(run / 'g1/reference.npy', allow_pickle=False)
        frozen = np.asarray(fixed.reference_rows(
            read_json(run / plan['contract']['verification']['references']), plan.get('output_sample_shape')))
        if fresh.shape != frozen.shape or not np.allclose(fresh, frozen, atol=1e-7, rtol=1e-7):
            raise ValueError('fresh original-model output differs from frozen reference')
    if stage == 'g2':
        report = read_json(run / 'g2/fixed-reference.json')
        if report['g1_comparison']['status'] != 'PASS':
            raise ValueError('G2 output differs from the G1 verification tolerance')
    if stage == 'ahls':
        shutil.copytree(ip, run / 'p3-ip-export/myproject_ip.prj')
    if stage == 'g3':
        evidence = read_json(run / 'evidence/g3-evidence.json')
        rows = read_g3_batch_codes(run, evidence['batches'])
        if rows != read_json(run / 'g2/g2-codes.json')['codes']:
            raise ValueError('raw G3 output differs from fixed reference')
        if rows != read_json(run / 'evidence/g3-codes.json')['codes']:
            raise ValueError('stitched G3 output differs from raw batches')
    if stage == 'quartus':
        archive = run / 'p4-quartus-board'
        (archive / 'output_files').mkdir(parents=True, exist_ok=False)
        for pattern in ('*.sof', '*.sta.rpt', '*.sta.summary', '*.fit.summary', '*.fit.rpt', '*.pin', '*.syn.summary'):
            for path in (board / 'output_files').glob(pattern):
                shutil.copy2(path, archive / 'output_files' / path.name)
        for name in ('io-scope.json', 'SHA256SUMS.txt'):
            shutil.copy2(board / name, archive / name)


def cleanup_failed_stage(stage, run, native):
    """Delete only named incomplete outputs, within their verified ownership roots."""
    paths = {
        'g1': [run / 'g1'], 'convert': [run / 'p2-convert/project'],
        'g2': [run / 'g2'], 'ahls': [native, run / 'p3-ip-export'],
        'board': [native / 'board'], 'g3': [run / 'p3-sim-questa', run / 'evidence/g3-evidence.json',
                                           run / 'evidence/g3-codes.json'],
        'wrapper': [run / 'wrapper.json'],
        'program': [run / 'hardware-program'], 'g4': [run / 'hardware-uart-g4'],
        'quartus': [run / 'p4-quartus-board', native / 'board/output_files', native / 'board/db',
                    native / 'board/incremental_db'],
    }.get(stage, [])
    for path in paths:
        resolved = path.resolve()
        owned_run = resolved.is_relative_to(run.resolve()) and resolved != run.resolve()
        owned_native = (re.fullmatch(r'/home/[^/]+/\.cache/altera-candidates/[0-9a-f]{20}', str(native))
                        and resolved.is_relative_to(native))
        if not (owned_run or owned_native) or path.is_symlink():
            raise ValueError('unsafe retry cleanup target: ' + str(path))
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()


def main(argv=None, *, runner=default_runner):
    values = sys.argv[1:] if argv is None else argv
    if values and values[0] == '--internal-wrapper':
        internal_wrapper(read_json(values[1]))
        return 0
    if values and values[0] == '--internal-reference':
        internal_reference(read_json(values[1]))
        return 0
    if values and values[0] == '--internal-stage':
        internal_stage(values[1], read_json(values[2]))
        return 0
    args = parser().parse_args(values)
    try:
        result = execute_candidate(args, runner=runner)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        print(json.dumps(dict(status='FAILED', error=str(exc))))
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
