"""Idempotent hls4ml 1.3.1 oneAPI compatibility patches for HLS IP Gen 2026.1."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path


LARGE_TENSOR_MEMORY_THRESHOLD = 128
ROLLED_CONV2D_MEMORY_THRESHOLD = 50
WIDE_DENSE_OUTPUTS = 100
WIDE_INPUT = 256
ONEAPI_131_MULT_SHA256 = 'f78e218c6f28547086481618f51e8efab0e1a4683a6f01924a84eefcb218de8b'

PO2_PRODUCT_OLD = (
    'using r_T = ac_fixed<2 * (w_T::second_type::width + x_T::width), '
    '(w_T::second_type::width + x_T::width), true>;'
)
PO2_PRODUCT_EXACT = '''// Retain every bit across both signs of the signed exponent.
    static_assert(w_T::second_type::sign && w_T::second_type::width <= 5);
    static constexpr int exponent_extent = 1 << (w_T::second_type::width - 1);
    static constexpr int integer = x_T::i_width + exponent_extent - 1 + 1;
    static constexpr int fractional = x_T::width - x_T::i_width + exponent_extent;
    using r_T = ac_fixed<integer + fractional, integer, true>;'''


def patch_po2_product(text: str) -> str:
    if PO2_PRODUCT_EXACT in text:
        return text
    if (hashlib.sha256(text.encode('utf-8')).hexdigest() != ONEAPI_131_MULT_SHA256
            or text.count(PO2_PRODUCT_OLD) != 1):
        raise ValueError('unsupported oneAPI PO2 multiplier template, expected hls4ml 1.3.1')
    return text.replace(PO2_PRODUCT_OLD, PO2_PRODUCT_EXACT)


def large_tensor_types(defines: str, threshold: int = LARGE_TENSOR_MEMORY_THRESHOLD,
                       *, include_result: bool = False) -> set[str]:
    """Find large intermediate arrays in the generated oneAPI typedefs."""
    arrays = re.findall(
        r'\btypedef\s+nnet::array\s*<[^;]+?,\s*([1-9][0-9]*(?:\s*\*\s*[1-9][0-9]*)*)\s*>\s+(\w+)\s*;',
        defines,
    )
    # oneAPI also uses nnet::array for generated weights, biases, and BN scales.
    return {
        name for dims, name in arrays
        if name != 'input_t' and (include_result or name != 'result_t') and not re.fullmatch(r'[wbs]\d+_t', name)
        and math.prod(map(int, dims.split('*'))) >= threshold
    }


def patch_memory_loops(text: str, signature: str, *, pooling: bool = False, spatial: bool = False) -> str:
    """Limit unrolling and enable pipelining for the selected memory-backed loops."""
    prefix = r'[ \t]*(?:FiltLoop|InputWidthLoop|InputHeightLoop):[ \t]*\r?\n' if pooling else ''
    factor = r'\w+' if spatial else r'\d+'
    pragma = rf'(?P<pragma>{prefix}[ \t]*#[ \t]*pragma[ \t]+unroll)(?P<factor>[ \t]+{factor})?'
    attributes = r'(?P<attributes>(?:\[\[[^\]\r\n]+\]\]\s*)*)'
    loop = r'for[ \t]*\(' if pooling or spatial else r'for \(int ii = 0; ii < CONFIG_T::n_in; ii\+\+\)'
    pattern = re.compile(rf'^{pragma}(?P<gap>[ \t]*\r?\n[ \t]*){attributes}(?={loop})', re.M)
    ivdep = '[[intel::ivdep]]'

    def replace(match: re.Match[str]) -> str:
        attrs = match['attributes']
        if spatial:
            attrs = re.sub(r'\[\[intel::initiation_interval\([^\r\n]*?\)\]\]\s*', '', attrs)
        if pooling:
            attrs = attrs.replace('[[intel::disable_loop_pipelining]]', ivdep)
        elif not re.search(r'\[\[intel::ivdep(?:\(|\]\])', attrs):
            attrs += ivdep + ' '
        return match['pragma'] + (' 1' if spatial else match['factor'] or ' 1') + match['gap'] + attrs

    parts = []
    cursor = 0
    for function in re.finditer(rf'{signature}\s*\([^;{{}}]*\)\s*\{{', text):
        start = function.end()
        depth = 1
        for token in re.compile(r'//[^\n]*|/\*[\s\S]*?\*/|[{}]').finditer(text, start):
            depth += (token[0] == '{') - (token[0] == '}')
            if depth == 0:
                end = token.start()
                parts.extend((text[cursor:start], pattern.sub(replace, text[start:end])))
                cursor = end
                break
    return ''.join(parts) + text[cursor:]


def patch_dense(text: str, *, padded_layout: bool = False) -> str:
    """Replace register-index routing; retain product and cast arithmetic."""
    text = re.sub(r'((?:ReuseLoop|Product1):\s*\n)(?:\s*#pragma unroll(?:\s+\d+)?\s*\n)?',
                  r'\1    #pragma unroll 1\n', text)
    if padded_layout:
        # The routing rewrite uses logical weight indices. Preserve the
        # generator's rounded weight stride whenever padding is present.
        return text
    match = re.search(r'void dense_rf_gt\([^{}]*\)\s*\{', text)
    if not match:
        return text
    start = match.end()
    depth, end = 1, start
    while end < len(text) and depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    if depth:
        raise ValueError('unterminated dense_rf_gt')
    body = text[start:end - 1]
    if not re.search(r'\[\[intel::fpga_register\]\][^;]*(?:mult\[|out_index\[)', body):
        return text
    # Fail closed on unknown generator layouts rather than silently changing arithmetic.
    required = ('Product1:', 'Product2:', 'ResetMult:', 'AccumLoop1:', 'AccumLoop2:', 'Store:',
                '    [[intel::fpga_register]] int out_index',
                '        [[intel::fpga_register]] typename CONFIG_T::accum_t mult')
    if not all(label in body for label in required):
        raise ValueError('unsupported dense_rf_gt layout')
    prefix = body[:body.index('    [[intel::fpga_register]] int out_index')]
    product = body[body.index('Product1:'):body.index('        [[intel::fpga_register]] typename CONFIG_T::accum_t mult')]
    product = product.replace('ir + (CONFIG_T::reuse_factor_rounded)*im',
                              'ir + CONFIG_T::reuse_factor * im')
    product = product.replace('w_index >= CONFIG_T::reuse_factor_rounded * CONFIG_T::block_factor_rounded',
                              'w_index >= CONFIG_T::n_in * CONFIG_T::n_out')
    product = product.replace('d_index[ir][im]', 'w_index % CONFIG_T::n_in')
    mux = '''    AccumLoop1:
        #pragma unroll
        for (int im = 0; im < CONFIG_T::block_factor; im++) {
            uint32_t w_index = ir + CONFIG_T::reuse_factor * im;
            if (w_index >= CONFIG_T::n_in * CONFIG_T::n_out) continue;
            int o_index = w_index / CONFIG_T::multiplier_factor;
            #pragma unroll
            for (int k = 0; k < CONFIG_T::n_out; k++) {
                if (k == o_index) { acc[k] += tmp_acc[im]; }
            }
        }
    }
'''
    return text[:start] + prefix + product + mux + body[body.index('Store:'):] + text[end - 1:]


def patch_wide_dense(text: str) -> str:
    """Accumulate complete dot products in independent output lanes."""
    if 'void dense_output_blocks(' in text:
        return text
    signature = 'template <class data_T, class res_T, typename CONFIG_T>\nvoid dense_resource('
    dispatch = '    if (CONFIG_T::reuse_factor <= CONFIG_T::n_in) {'
    if text.count(signature) != 1 or text.count(dispatch) != 1:
        raise ValueError('unsupported oneAPI Dense resource dispatch')
    implementation = '''template <class data_T, class res_T, typename CONFIG_T, class dense_res_T = res_T,
          bool apply_relu = false, class weights_T>
void dense_output_blocks(const data_T &data, res_T &res, const weights_T &weights,
                         const typename CONFIG_T::bias_t &biases) {
    using accum_t = typename CONFIG_T::accum_t;
    using input_value_t = typename data_T::value_type;
    using weight_value_t = typename CONFIG_T::weight_t::value_type;
    constexpr unsigned lanes = CONFIG_T::block_factor;
    constexpr unsigned rows = CONFIG_T::reuse_factor / CONFIG_T::n_in;
    // The device compiler needs at least two bits for a signed value.
    using packed_value_t = ac_fixed<2, 2 - (weight_value_t::width - weight_value_t::i_width), true>;

OutputRows:
    #pragma unroll 1
    [[intel::disable_loop_pipelining]]
    for (unsigned row = 0; row < rows; ++row) {
        [[intel::fpga_register]] accum_t acc[lanes];
        #pragma unroll
        for (unsigned lane = 0; lane < lanes; ++lane) {
            acc[lane] = static_cast<accum_t>(biases[lane * rows + row]);
        }
    DotProduct:
        #pragma unroll 1
        for (unsigned i = 0; i < CONFIG_T::n_in; ++i) {
            const input_value_t input = data[i];
            const unsigned index = row * CONFIG_T::n_in + i;
            const auto packed = weights[index];
            #pragma unroll
            for (unsigned lane = 0; lane < lanes; ++lane) {
                auto weight = [&]() {
                    if constexpr (std::is_same<weights_T, typename CONFIG_T::weight_t>::value) {
                        return weights[lane * CONFIG_T::reuse_factor_rounded + index];
                    } else {
                        packed_value_t value;
                        value.set_slc(0, ac_int<2, false>(packed[lane] ? 3 : 0));
                        return value;
                    }
                }();
                const accum_t product =
                    CONFIG_T::template product<input_value_t, decltype(weight)>::product(input, weight);
                acc[lane] += product;
            }
        }
        // Share the result port between lanes.
        #pragma unroll 1
        [[intel::ivdep]]
        for (unsigned lane = 0; lane < lanes; ++lane) {
            const auto value = cast<input_value_t, typename dense_res_T::value_type, CONFIG_T>(acc[lane]);
            if constexpr (apply_relu) {
                using output_t = typename res_T::value_type;
                res[lane * rows + row] = value > 0 ? output_t(value) : output_t(0);
            } else {
                res[lane * rows + row] = value;
            }
        }
    }
}
'''
    # Keep the existing kernels for RFs that split a dot product between lanes.
    select = f'''    if constexpr (CONFIG_T::n_out >= {WIDE_DENSE_OUTPUTS}
                  && CONFIG_T::reuse_factor > CONFIG_T::n_in
                  && CONFIG_T::reuse_factor % CONFIG_T::n_in == 0
                  && CONFIG_T::n_out % (CONFIG_T::reuse_factor / CONFIG_T::n_in) == 0) {{
        dense_output_blocks<data_T, res_T, CONFIG_T>(data, res, weights, biases);
    }} else if (CONFIG_T::reuse_factor <= CONFIG_T::n_in) {{'''
    generic_signature = signature.replace('typename CONFIG_T>', 'typename CONFIG_T, class weights_T>')
    text = text.replace(signature, implementation + generic_signature).replace(dispatch, select)
    resource = text.index(generic_signature)
    return text[:resource] + text[resource:].replace('const typename CONFIG_T::weight_t &weights',
                                                      'const weights_T &weights', 1)


def dense_configs(parameters: str, *, convolution: bool = False) -> dict[str, str]:
    suffix = '_mult' if convolution else ''
    return dict(re.findall(rf'struct (config\d+{suffix})\s*:\s*nnet::dense_config\s*\{{([^}}]+)\}};', parameters))


def dense_sizes(config: str) -> dict[str, int]:
    return {key: int(value) for key, value in re.findall(
        r'\b(n_in|n_out|reuse_factor|rf_pad|bf_pad)\s*=\s*(\d+)[uUlL]*\s*;', config
    )}


def patch_po2_weights(text: str, config: str, exponent_width: int) -> str:
    """Replace the 1.3.1 log2(0) padding sentinel in slots the Dense kernel skips."""
    sizes = dense_sizes(config)
    n_in, n_out, reuse, rf_pad, bf_pad = (sizes[key] for key in ("n_in", "n_out", "reuse_factor", "rf_pad", "bf_pad"))
    raw_pair = re.compile(r'\{([01]\.0), (-?\d+)\}')
    matches = list(raw_pair.finditer(text))
    if not matches:
        return text
    if reuse != n_in or len(matches) != (reuse + rf_pad) * (n_out + bf_pad):
        raise ValueError('unsupported oneAPI PO2 Dense weight layout')
    extent = 1 << (exponent_width - 1)
    for index, pair in enumerate(matches):
        output, tap = divmod(index, reuse + rf_pad)
        exponent = int(pair[2])
        if output < n_out and tap < reuse:
            if not -extent <= exponent < extent:
                raise ValueError('invalid exponent in an active oneAPI PO2 Dense weight')
        elif exponent != -(1 << 63):
            raise ValueError('unexpected oneAPI PO2 Dense padding value')
    return raw_pair.sub(lambda pair: '{' + pair[1][0] + ', ' +
                        ('0' if pair[2] == '-9223372036854775808' else pair[2]) + '}', text)


def dense_output_block_lanes(sizes: dict[str, int]) -> int:
    n_in, n_out, reuse = (sizes.get(key, 0) for key in ('n_in', 'n_out', 'reuse_factor'))
    if not n_in or n_out < WIDE_DENSE_OUTPUTS or reuse <= n_in or reuse % n_in:
        return 0
    rows = reuse // n_in
    return n_out // rows if n_out % rows == 0 else 0


def patch_dense_relus(text: str, configs: set[str]) -> str:
    """Write ReLU results directly when the original Dense tensor has one reader."""
    pattern = re.compile(
        r'^[ \t]*\[\[intel::fpga_(?:register|memory)\]\] (?P<dtype>\w+) (?P<dense>\w+);\r?\n'
        r'[ \t]*nnet::dense_resource<(?P<itype>\w+), (?P=dtype), (?P<config>config\d+)>'
        r'\((?P<input>\w+), (?P=dense), (?P<weight>w\d+), (?P<bias>b\d+)\);\r?\n'
        r'(?P<decl>[ \t]*\[\[intel::fpga_(?:register|memory)\]\] (?P<rtype>\w+) (?P<relu>\w+);\r?\n)'
        r'(?P<indent>[ \t]*)nnet::relu<(?P=dtype), (?P=rtype), \w+>\((?P=dense), (?P=relu)\);',
        re.M,
    )

    def fuse(match: re.Match[str]) -> str:
        if match['config'] not in configs or len(re.findall(rf'\b{match["dense"]}\b', text)) != 3:
            return match[0]
        return (match['decl'] + match['indent']
                + f'nnet::dense_output_blocks<{match["itype"]}, {match["rtype"]}, {match["config"]}, {match["dtype"]}, true>'
                + f'({match["input"]}, {match["relu"]}, {match["weight"]}, {match["bias"]});')

    return pattern.sub(fuse, text)


def pack_dense_rom(text: str, defines: str, config: str) -> str:
    """Pack one bit per lane when all emitted weights quantize to 0 or -1."""
    sizes = dense_sizes(config)
    if not {'n_in', 'n_out', 'reuse_factor', 'rf_pad', 'bf_pad'} <= sizes.keys():
        return text
    lanes = dense_output_block_lanes(sizes)
    if not 1 <= lanes <= 32:
        return text
    reuse = sizes['reuse_factor']
    declaration = re.search(
        r'\[\[[^\]\n]+\]\]\s+static constexpr (w\d+_t) (w\d+) = \{\{([^{}]+)\}\};', text,
    )
    if declaration is None:
        return text
    grid = re.search(rf'typedef\s+nnet::array<ac_fixed<(\d+),\s*(\d+),\s*true>,[^;]+>\s+{declaration[1]};', defines)
    if grid is None:
        return text
    fractional = int(grid[1]) - int(grid[2])
    stride = reuse + sizes['rf_pad']
    try:
        weights = [float(literal) for literal in declaration[3].split(',') if literal.strip()]
    except ValueError:
        return text
    capacity = stride * (lanes + sizes['bf_pad'])
    if len(weights) != capacity or not all(math.isfinite(value) for value in weights):
        return text
    quantum = math.ldexp(1.0, -fractional)
    if any(not -quantum <= weight < quantum for weight in weights):
        return text
    words = [sum((weights[lane * stride + i] < 0) << lane for lane in range(lanes)) for i in range(reuse)]
    values = ', '.join(map(str, words))
    packed = (f'[[intel::max_replicates(1), intel::fpga_memory("BLOCK_RAM")]] '
              f'static constexpr nnet::array<ac_int<{lanes}, false>, {reuse}> {declaration[2]} = {{{{{values}}}}};')
    return text[:declaration.start()] + packed + text[declaration.end():]


def patch_stable_softmax_rom_reads(text: str) -> str:
    """Share the exponential lookup ROM across outputs."""
    pattern = (
        r'(#pragma unroll)(?: 1)?(\s+for \(unsigned i = 0; i < CONFIG_T::n_in; i\+\+\) \{'
        r'\s+exp_res\[i\] = exp_table\[softmax_stable_idx_from_real_val)'
    )
    after, count = re.subn(pattern, r'\1 1\2', text)
    if count != 1:
        raise ValueError('unsupported oneAPI stable Softmax exponential lookup')
    return after


def stable_softmax_tables(firmware: Path, defines: str) -> dict[Path, str]:
    """Bind the shared oneAPI ROM headers to the emitted stable Softmax types."""
    parameters = firmware / 'parameters.h'
    if not parameters.is_file():
        return {}
    configs = dict(re.findall(r'struct (softmax_config\d+)\s*:[^{]+\{([^}]+)\};',
                              parameters.read_text(encoding='utf-8')))
    stable = [name for name, body in configs.items() if 'softmax_implementation::stable' in body]
    if not stable:
        return {}
    if len(configs) != 1:
        raise ValueError('oneAPI emits one shared set of Softmax activation tables per project')
    name = stable[0]
    source = (firmware / 'myproject.cpp').read_text(encoding='utf-8')
    call = re.search(rf'nnet::softmax<(\w+),\s*\w+,\s*{name}>', source)
    size_arg = re.search(r'\btable_size\s*=\s*(\d+)', configs[name])
    exp_alias = re.search(r'\btypedef\s+(\w+)\s+exp_table_t;', configs[name])
    if not (call and size_arg and exp_alias):
        raise ValueError('unsupported oneAPI stable Softmax configuration')
    size = int(size_arg[1])
    input_grid = re.search(rf'ac_fixed<(\d+),\s*(\d+),\s*true[^>]*>\s*,[^>]*>\s+{call[1]};', defines)
    exp_grid = re.search(rf'ac_fixed<(\d+),\s*(\d+),\s*true[^>]*>\s+{exp_alias[1]};', defines)
    if not (input_grid and exp_grid and size >= 2 and not size & (size - 1)
            and size.bit_length() <= min(int(input_grid[1]), int(exp_grid[1]))):
        raise ValueError('stable Softmax requires signed grids with room for the LUT address and sign bit')
    directory = firmware / 'nnet_utils/activation_tables'
    tables = {}
    for name, dtype, grid in (('exp_table', 'exp_table_t', input_grid), ('invert_table', 'inv_table_t', exp_grid)):
        # The stable index excludes the sign bit. The writer restores it for each
        # nonzero exponential address and leaves it clear for reciprocal addresses.
        step = math.ldexp(1.0, int(grid[2]) - 1) / size
        if name == 'exp_table':
            values = [1.0, *(round(math.exp((i - size) * step), 12) for i in range(1, size))]
        else:
            values = [sys.float_info.max, *(round(1.0 / (i * step), 12) for i in range(1, size))]
        tables[directory / f'{name}.tb'] = (
            f'static const typename CONFIG_T::{dtype} {name}[{size}] = '
            '{' + ', '.join(map(str, values)) + '};\n'
        )
    return tables


ELU_INDEX = """            ac_int<16> index = (datareg * CONFIG_T::table_size / -8).to_int();
            if (index > CONFIG_T::table_size - 1)
                index = CONFIG_T::table_size - 1;
            res[ii] = alpha * elu_table[index];"""
ELU_BOUNDED_INDEX = """            constexpr unsigned N = CONFIG_T::table_size;
            static_assert(N >= 8 && N <= 32768 && (N & (N - 1)) == 0, "Invalid ELU table size");
            unsigned index = N - 1;
            if (datareg > -8) {
                // Fourteen fractional bits preserve every bin boundary at the largest N.
                constexpr unsigned unit = 1 << 14;
                const ac_fixed<17, 3, false> magnitude = -datareg;
                const unsigned raw = magnitude.template slc<17>(0).to_uint();
                if (raw < unit)
                    index = raw * (N / 2) / unit;
                else if (raw < 2 * unit)
                    index = N / 2 + (raw - unit) * (N / 4) / unit;
                else if (raw < 4 * unit)
                    index = 3 * N / 4 + (raw - 2 * unit) * (N / 8) / (2 * unit);
                else
                    index = 7 * N / 8 + (raw - 4 * unit) * (N / 8) / (4 * unit);
            }
            res[ii] = alpha * elu_table[index];"""
SOFTSIGN_INDEX = """        [[intel::fpga_register]] typename data_T::value_type temp;
        [[intel::fpga_register]] typename res_T::value_type temp2;
        if (data[ii] < 0) {
            temp = -data[ii];
        } else {
            temp = data[ii];
        }
        ac_int<16> index = (temp * CONFIG_T::table_size / MAX_VALUE).to_int();
        if (temp > MAX_VALUE)
            index = CONFIG_T::table_size - 1;
        temp2 = static_cast<typename res_T::value_type>(softsign_table[index]);"""
SOFTSIGN_BOUNDED_INDEX = """        constexpr unsigned N = CONFIG_T::table_size;
        static_assert(N >= 16 && N <= 32768 && (N & (N - 1)) == 0, "Invalid Softsign table size");
        const auto x = data[ii];
        unsigned index = N - 1;
        if (x > -MAX_VALUE && x < MAX_VALUE) {
            using magnitude_t = ac_fixed<19, 5, false>;
            const magnitude_t magnitude = x < 0 ? magnitude_t(-x) : magnitude_t(x);
            constexpr unsigned unit = 1 << 14;
            const unsigned raw = magnitude.template slc<19>(0).to_uint();
            if (raw < 2 * unit)
                index = raw * (N / 2) / (2 * unit);
            else if (raw < 4 * unit)
                index = N / 2 + (raw - 2 * unit) * (N / 4) / (2 * unit);
            else if (raw < 8 * unit)
                index = 3 * N / 4 + (raw - 4 * unit) * (N / 8) / (4 * unit);
            else if (raw < 16 * unit)
                index = 7 * N / 8 + (raw - 8 * unit) * (N / 16) / (8 * unit);
            else
                index = 15 * N / 16 + (raw - 16 * unit) * (N / 16) / (16 * unit);
        }
        const auto temp2 = static_cast<typename res_T::value_type>(softsign_table[index]);"""


def patch_bounded_activation(text: str, activation: str) -> str:
    """Replace the exact hls4ml 1.3.1 parallel kernel fragment once."""
    before, after = ((ELU_INDEX, ELU_BOUNDED_INDEX) if activation == 'elu' else
                     (SOFTSIGN_INDEX, SOFTSIGN_BOUNDED_INDEX))
    domain = 'static constexpr int MAX_VALUE = {limit};\n// Initialize the lookup table\n'
    domain += '#include "activation_tables/softsign_table.tb"'
    stock_domain, patched_domain = (domain.format(limit=limit) for limit in (8, 32))
    if '\r\n' in text:
        before, after, stock_domain, patched_domain = (
            part.replace('\n', '\r\n') for part in (before, after, stock_domain, patched_domain)
        )
    softsign = activation == 'softsign'
    if text.count(after) == 1 and before not in text and (not softsign or text.count(patched_domain) == 1):
        return text
    if text.count(before) != 1 or (softsign and text.count(stock_domain) != 1):
        raise ValueError(f'unsupported oneAPI {activation} kernel, expected hls4ml 1.3.1')
    if softsign:
        text = text.replace(stock_domain, patched_domain, 1)
    return text.replace(before, after, 1)


def bounded_activation_tables(firmware: Path, source: str, configs: str) -> dict[Path, str]:
    tables = {}
    for kind in ('elu', 'softsign'):
        names = set(re.findall(rf'nnet::{kind}<\w+,\s*\w+,\s*(\w+)>', source))
        if not names:
            continue
        sizes = set()
        for name in names:
            config = re.search(rf'\bstruct\s+{name}\s*:[^{{]+\{{([^}}]+)\}};', configs)
            size = re.search(r'\btable_size\s*=\s*(\d+)\s*;', config[1]) if config else None
            if not size:
                raise ValueError(f'unsupported oneAPI {kind} table configuration: {name}')
            sizes.add(int(size[1]))
        if len(sizes) != 1:
            raise ValueError(f'oneAPI emits one shared {kind} table per project')
        size = sizes.pop()
        if not (8 if kind == 'elu' else 16) <= size <= 32768 or size & (size - 1):
            raise ValueError(f'unsupported oneAPI {kind} table size: {size}')
        if kind == 'elu':
            geometry = ((0, 1, size // 2), (1, 2, size // 4), (2, 4, size // 8), (4, 8, size // 8))
        else:
            geometry = ((0, 2, size // 2), (2, 4, size // 4), (4, 8, size // 8),
                        (8, 16, size // 16), (16, 32, size // 16))
        points = (lo + (hi - lo) * (i + 0.5) / bins for lo, hi, bins in geometry for i in range(bins))
        values = (math.expm1(-x) if kind == 'elu' else x / (1 + x) for x in points)
        path = firmware / f'nnet_utils/activation_tables/{kind}_table.tb'
        if not path.is_file():
            raise ValueError(f'missing emitted oneAPI {kind} table')
        tables[path] = (f'static const typename CONFIG_T::table_t {kind}_table[{size}] = '
                        '{' + ', '.join(map(repr, values)) + '};\n')
    return tables


def patch_padded_dense_weight_types(defines: str, configs: str) -> str:
    """Make the declared capacity match hls4ml's padded Dense weight initializer."""
    for config in dense_configs(configs).values():
        sizes = dense_sizes(config)
        if not (sizes.get('rf_pad') or sizes.get('bf_pad')):
            continue
        weight = re.search(r'\btypedef\s+(w\d+_t)\s+weight_t\s*;', config)
        if weight is None or not {'n_in', 'n_out', 'reuse_factor', 'rf_pad', 'bf_pad'} <= sizes.keys():
            raise ValueError('unsupported padded Dense weight configuration')
        logical = sizes['n_in'] * sizes['n_out']
        reuse = sizes['reuse_factor']
        block = (logical + reuse - 1) // reuse
        padded = (reuse + sizes['rf_pad']) * (block + sizes['bf_pad'])
        pattern = rf'(typedef\s+nnet::array<[^;]+>,\s*)(\d+)(?:\s*\*\s*1)?(\s*>\s+{weight[1]};)'
        match = re.search(pattern, defines)
        if match is None or int(match[2]) not in {logical, padded}:
            raise ValueError(f'unsupported padded Dense weight type {weight[1]}')
        if int(match[2]) != padded:
            defines = defines[:match.start()] + f'{match[1]}{padded}{match[3]}' + defines[match.end():]
    return defines


def patch_large_conv2d_input(text: str, defines: str, *, wide_quantized: bool = False) -> str:
    """Stage large parallel inputs in memory before im2col's indexed reads."""
    shape = re.search(r'typedef\s+nnet::array<[^;]+?,\s*([\d* ]+)>\s+input_t;', defines)
    if shape is None or math.prod(map(int, shape[1].split('*'))) < LARGE_TENSOR_MEMORY_THRESHOLD:
        return text
    reads = re.finditer(r'^    auto (\w+) = (\w+Pipe)::read\(\);(\r?)$', text, re.M)
    first_ops = r'(?:pointwise_)?conv_2d_cl'
    if wide_quantized:
        first_ops += r'|relu|dense_resource'
    read = next((m for m in reads if re.search(
        rf'nnet::(?:{first_ops})<input_t,[^;]+>\(\s*{m[1]}\s*,', text)), None)
    if read is None:
        return text
    name, pipe, carriage_return = read.groups()
    staging = f'''    auto {name}_pipe_data = {pipe}::read();
    [[intel::fpga_memory]] input_t {name};
InputCopyLoop:
    #pragma unroll 1
    [[intel::ivdep]]
    for (unsigned i = 0; i < {name}.size(); ++i) {{
        {name}[i] = {name}_pipe_data[i];
    }}'''
    staging = staging.replace('\n', carriage_return + '\n')
    return text[:read.start()] + staging + carriage_return + text[read.end():]


def patch_spatial_pipe_lanes(source: str, header: str) -> tuple[str, str]:
    """Use one blocking pipe transaction per lane for wide spatial input and output tensors."""
    if 'SpatialInputLanePipe::read()' in source:
        return source, header
    read = re.search(
        r'^    auto (\w+)_pipe_data = (\w+Pipe)::read\(\);\r?\n'
        r'(?P<staging>    \[\[intel::fpga_memory\]\] input_t \1;\r?\nInputCopyLoop:\r?\n)'
        r'(?P<loop>[^{}]*\{[^{}]*)\b\1_pipe_data\[i\](?=[^{}]*\})',
        source, re.M,
    )
    write = re.search(r'^    (\w+Pipe)::write\((\w+)\);', source, re.M)
    if not read or not write:
        raise ValueError('unsupported spatial input staging or output pipe')
    nl = '\r\n' if '\r\n' in source else '\n'
    original = source
    output = write[2]
    emit = f"""OutputCopyLoop:
    #pragma unroll 1
    [[intel::ivdep]]
    for (unsigned i = 0; i < {output}.size(); ++i) {{
        SpatialOutputLanePipe::write({output}[i].slc<result_t::value_type::width>(0));
    }}"""
    source = original[:write.start()] + emit.replace('\n', nl) + original[write.end():]
    read_bits = f'{read[1]}[i].set_slc(0, SpatialInputLanePipe::read().slc<input_t::value_type::width>(0))'
    loop = read['loop'].replace(f'{read[1]}[i] = ', '')
    source = source[:read.start()] + read['staging'] + loop + read_bits + source[read.end():]
    for old, new, data_type in ((read[2], 'SpatialInputLanePipe', 'input_t'),
                                (write[1], 'SpatialOutputLanePipe', 'result_t')):
        pattern = (rf'\bclass {old}ID;(?P<gap>\s*)using {old} = '
                   rf'(?P<namespace>[\w:]+)::pipe<{old}ID, {data_type},')
        header, count = re.subn(
            pattern, rf'class {new}ID;\g<gap>using {new} = \g<namespace>::pipe<{new}ID, ac_int<32, false>,',
            header,
        )
        if count != 1:
            raise ValueError(f'unsupported emitted spatial pipe alias {old}')
    return source, header


def patch_spatial_host_calls(text: str) -> str:
    """Keep the emitted C++ test and Python bridge usable with the scalar pipes."""
    # Queue the kernel before writing lanes so the consumer can drain the pipe.
    source = re.compile(
        r'^(?P<indent>[ \t]*)nnet::convert_data<[^,]+,\s*\w+Pipe,\s*(?P<size>[\d* ]+)>'
        r'\(q, (?P<input>\w+)\);(?P<gap>(?:[ \t]*\r?\n)+)'
        r'[ \t]*(?P<launch>q\.single_task[^;]+;)', re.M,
    )
    result = re.compile(
        r'^(?P<indent>[ \t]*)nnet::convert_data_back<\w+Pipe,\s*[^,]+,\s*(?P<size>[\d* ]+)>'
        r'\(q, (?P<output>\w+)\);', re.M,
    )
    nl = '\r\n' if '\r\n' in text else '\n'

    def send(match):
        indent = match['indent']
        return nl.join((
            indent + match['launch'],
            f"{indent}for (size_t lane = 0; lane < {match['size']}; ++lane) {{",
            f"{indent}    const input_t::value_type value = {match['input']}[lane];",
            f"{indent}    SpatialInputLanePipe::write(q, value.slc<input_t::value_type::width>(0));",
            indent + "}",
        ))

    def receive(match):
        indent = match['indent']
        return nl.join((
            f"{indent}for (size_t lane = 0; lane < {match['size']}; ++lane) {{",
            f"{indent}    result_t::value_type value;",
            f"{indent}    value.set_slc(0, SpatialOutputLanePipe::read(q).slc<result_t::value_type::width>(0));",
            f"{indent}    {match['output']}[lane] = value.to_double();",
            indent + "}",
        ))

    text, sent = source.subn(send, text)
    text, received = result.subn(receive, text)
    if sent != received or 'nnet::convert_data<' in text or 'nnet::convert_data_back<' in text:
        raise ValueError('unsupported spatial pipe use in emitted host C++')
    return text


SPATIAL_CONVOLUTION = r"""
// One image read per tap, shared by all filters; no per-pixel im2col buffer.
template <class data_T, class res_T, typename CONFIG_T,
          class conv_value_T = typename res_T::value_type, bool relu = false>
void conv_2d_spatial_cl(const data_T &data, res_T &res, const typename CONFIG_T::weight_t &weights,
                        const typename CONFIG_T::bias_t &biases) {
    using mult_T = typename CONFIG_T::mult_config;
    using input_T = typename data_T::value_type;
    using weight_T = typename CONFIG_T::weight_t::value_type;
    using accum_T = typename mult_T::accum_t;
    constexpr int taps = CONFIG_T::impl_filt_height * CONFIG_T::impl_filt_width * CONFIG_T::n_chan;
    constexpr int row_taps = CONFIG_T::impl_filt_width * CONFIG_T::n_chan;
    static_assert(taps == mult_T::n_in && taps == mult_T::reuse_factor);
    static_assert(CONFIG_T::parallelization_factor == 1);

SpatialPixel:
    [[intel::disable_loop_pipelining]]
    for (int pixel = 0; pixel < CONFIG_T::out_height * CONFIG_T::out_width; ++pixel) {
        const int y = pixel / CONFIG_T::out_width * CONFIG_T::stride_height - int(CONFIG_T::pad_top);
        const int x = pixel % CONFIG_T::out_width * CONFIG_T::stride_width - int(CONFIG_T::pad_left);
        [[intel::fpga_register]] accum_T acc[CONFIG_T::n_filt];
        #pragma unroll
        for (int filter = 0; filter < CONFIG_T::n_filt; ++filter)
            acc[filter] = biases[filter];

    SpatialTap:
        #pragma unroll 1
        for (int tap = 0; tap < taps; ++tap) {
            const int row = y + tap / row_taps * CONFIG_T::dilation_height;
            const int col = x + (tap % row_taps) / CONFIG_T::n_chan * CONFIG_T::dilation_width;
            input_T lane = 0;
            if (row >= 0 && row < CONFIG_T::in_height && col >= 0 && col < CONFIG_T::in_width)
                lane = data[(row * CONFIG_T::in_width + col) * CONFIG_T::n_chan + tap % CONFIG_T::n_chan];

            #pragma unroll
            for (int filter = 0; filter < CONFIG_T::n_filt; ++filter) {
                const accum_T product = mult_T::template product<input_T, weight_T>::product(
                    lane, weights[filter * mult_T::reuse_factor_rounded + tap]);
                acc[filter] += product;
            }
        }
    SpatialStore:
        #pragma unroll 1
        [[intel::ivdep]]
        for (int filter = 0; filter < CONFIG_T::n_filt; ++filter) {
            const conv_value_T value = cast<input_T, conv_value_T, mult_T>(acc[filter]);
            res[pixel * CONFIG_T::n_filt + filter] = relu && value < 0 ? conv_value_T(0) : value;
        }
    }
}
"""

SPATIAL_POOLING = r"""
template <class data_T, class res_T, typename CONFIG_T>
void max_pool_2d_spatial_cl(const data_T &data, res_T &res) {
    using lane_T = typename data_T::value_type;
    constexpr int channels = CONFIG_T::n_filt;
PoolSpatialLane:
    [[intel::disable_loop_pipelining]]
    for (int i = 0; i < CONFIG_T::out_height * CONFIG_T::out_width * channels; ++i) {
        const int pixel = i / channels;
        const int src = ((pixel / CONFIG_T::out_width * CONFIG_T::in_width + pixel % CONFIG_T::out_width) * 2)
                        * channels + i % channels;
        lane_T winner = 0;
    PoolSpatialTap:
        #pragma unroll 1
        for (int tap = 0; tap < 4; ++tap) {
            const lane_T lane = data[src + (tap / 2 * CONFIG_T::in_width + tap % 2) * channels];
            if (tap == 0 || lane > winner)
                winner = lane;
        }
        res[i] = static_cast<typename CONFIG_T::accum_t>(winner);
    }
}
"""


SPATIAL_RESIZE_VIEW = r"""
// Keep the resize result cast while addressing repeated pixels in the source image.
template <class data_T, class value_T, typename CONFIG_T>
struct nearest_2x_view {
    using value_type = value_T;
    const data_T &data;

    value_type operator[](unsigned index) const {
        constexpr unsigned channels = CONFIG_T::n_chan;
        const unsigned pixel = index / channels;
        const unsigned row = pixel / CONFIG_T::new_width / 2;
        const unsigned col = (pixel % CONFIG_T::new_width) / 2;
        return data[(row * CONFIG_T::width + col) * channels + index % channels];
    }
};
"""


def fuse_large_nearest_resize(source: str, parameters: str, defines: str) -> str:
    large_types = large_tensor_types(defines)
    configs = {}
    for name, body in re.findall(r'struct (\w+) : nnet::resize_config \{([^}]+)\}', parameters):
        sizes = {key: int(value) for key, value in re.findall(
            r'\b(height|width|new_height|new_width) = (\d+);', body)}
        if (len(sizes) == 4 and sizes['height'] * 2 == sizes['new_height'] <= 32768
                and sizes['width'] * 2 == sizes['new_width'] <= 32768):
            configs[name] = sizes

    pattern = re.compile(
        r'^    \[\[intel::fpga_register\]\] (?P<type>\w+) (?P<tensor>\w+);\r?\n'
        r'    nnet::resize_nearest<(?P<src_type>\w+),\s*(?P=type),\s*(?P<cfg>\w+)>'
        r'\((?P<src>\w+),\s*(?P=tensor)\);(?P<nl>\r?\n)'
        r'(?P<decl>    \[\[intel::fpga_register\]\] \w+ \w+;\r?\n)'
        r'    nnet::conv_2d_spatial_cl<(?P=type)(?P<call>,[^;]+>\((?P=tensor),[^;]+;)',
        re.M,
    )

    def fuse(match):
        if (match['type'] not in large_types or match['cfg'] not in configs
                or len(re.findall(rf'\b{match["tensor"]}\b', source)) != 3):
            return match[0]
        view = f'nnet::nearest_2x_view<{match["src_type"]}, {match["type"]}::value_type, {match["cfg"]}>'
        return (f'    {view} {match["tensor"]}{{{match["src"]}}};' + match['nl'] + match['decl']
                + f'    nnet::conv_2d_spatial_cl<decltype({match["tensor"]}){match["call"]}')

    return pattern.sub(fuse, source)


def append_spatial_kernel(header: str, kernel: str, symbol: str) -> str:
    if re.search(rf'\b{symbol}\b', header):
        return header
    anchor = '} // namespace nnet'
    if header.count(anchor) != 1:
        raise ValueError('unsupported oneAPI spatial kernel header')
    return header.replace(anchor, kernel + '\n' + anchor)


def fuse_quantized_spatial_relu(source: str, defines: str) -> str:
    """Collapse consecutive ReLUs when the first preserves the convolution grid."""
    grids = {name: grid for grid, name in re.findall(
        r'typedef nnet::array<(ac_fixed<[^>]+>), [^;]+> (\w+);', defines)}
    pattern = re.compile(
        r'^    \[\[intel::fpga_register\]\] (?P<mid_type>\w+) (?P<mid>\w+);\r?\n'
        r'    nnet::relu<(?P<input_type>\w+), (?P=mid_type), \w+>\((?P<input>\w+), (?P=mid)\);\r?\n'
        r'(?P<decl>    \[\[intel::fpga_register\]\] (?P<result_type>\w+) (?P<result>\w+);\r?\n)'
        r'    nnet::relu<(?P=mid_type), (?P=result_type), (?P<cfg>\w+)>\((?P=mid), (?P=result)\);',
        re.M,
    )

    def fuse(match):
        if (match['input_type'] not in grids or grids[match['input_type']] != grids.get(match['mid_type'])
                or ',false,AC_RND_CONV,AC_SAT>' not in grids.get(match['result_type'], '')
                or len(re.findall(rf'\b{match["mid"]}\b', source)) != 3):
            return match[0]
        return (match['decl'] + f'    nnet::relu<{match["input_type"]}, {match["result_type"]}, {match["cfg"]}>'
                f'({match["input"]}, {match["result"]});')

    return pattern.sub(fuse, source)


def patch_spatial_calls(source: str, parameters: str) -> str:
    """Select the one-read schedule only for Conv2D configs with one reuse step per tap."""
    configs = dense_configs(parameters, convolution=True)
    compact = {name.removesuffix('_mult') for name, config in configs.items()
               if (sizes := dense_sizes(config))
               and sizes.get('reuse_factor') == sizes.get('n_in') and sizes.get('n_in', 0) > 0}
    conv = r'nnet::(?:pointwise_)?conv_2d_cl<(?P<input_type>\w+),\s*(?P<output_type>\w+),\s*(?P<cfg>\w+)>'
    fused = re.compile(
        rf'^    \[\[intel::fpga_register\]\] (?P<decl>\w+) (?P<temporary>\w+);\r?\n'
        rf'    {conv}\((?P<input>\w+),\s*(?P=temporary),\s*(?P<weights>\w+),\s*(?P<bias>\w+)\);\r?\n'
        r'(?P<result_decl>    \[\[intel::fpga_register\]\] (?P<result_type>\w+) (?P<result>\w+);\r?\n)'
        r'    nnet::relu<[^>]+>\((?P=temporary),\s*(?P=result)\);',
        re.M,
    )

    def fuse(match):
        if (match['cfg'] not in compact or match['decl'] != match['output_type']
                or len(re.findall(rf'\b{match["temporary"]}\b', source)) != 3):
            return match[0]
        return (match['result_decl'] + f'    nnet::conv_2d_spatial_cl<{match["input_type"]}, {match["result_type"]}, '
                f'{match["cfg"]}, {match["output_type"]}::value_type, true>'
                f'({match["input"]}, {match["result"]}, {match["weights"]}, {match["bias"]});')

    source = fused.sub(fuse, source)

    def replace(match):
        if match['cfg'] not in compact:
            return match[0]
        return f'nnet::conv_2d_spatial_cl<{match["input_type"]}, {match["output_type"]}, {match["cfg"]}>'

    source = re.sub(conv, replace, source)
    for name, body in re.findall(r'struct (\w+) : nnet::pooling2d_config \{([^}]+)\}', parameters):
        required = {**{f'pad_{k}': 0 for k in ('top', 'bottom', 'left', 'right')},
                    **{f'{k}_{axis}': 2 for k in ('pool', 'stride') for axis in ('height', 'width')}}
        if ('pool_op = nnet::Max;' in body and all(re.search(rf'\b{k} = {v};', body) for k, v in required.items())):
            source = re.sub(rf'nnet::pooling2d_cl(<\w+,\s*\w+,\s*{name}>)', r'nnet::max_pool_2d_spatial_cl\1',
                            source)
    return source


def patch_conv2d_gather(text: str) -> str:
    """Use one indexed read per iteration in the im2col gather."""
    if 'GatherTaps:' in text:
        return text
    match = re.search(
        r'(void im2col_2d_cl\([^{}]+\) \{)(\r?\n).*?(?=\r?\n\}\r?\n)', text, re.S,
    )
    if match is None or 'ChannelLoop:' not in match[0]:
        raise ValueError('unsupported Conv2D im2col gather layout')
    body = '''
    constexpr int channels = CONFIG_T::n_chan;
    constexpr int kernel_width = CONFIG_T::impl_filt_width;
    constexpr int taps = CONFIG_T::impl_filt_height * kernel_width * channels;

GatherTaps:
    #pragma unroll 1
    [[intel::ivdep]]
    for (int tap = 0; tap < taps; ++tap) {
        const int kernel_row = tap / (kernel_width * channels);
        const int kernel_col = (tap / channels) % kernel_width;
        const int input_row = row * CONFIG_T::stride_height + kernel_row * CONFIG_T::dilation_height
                              - static_cast<int>(CONFIG_T::pad_top);
        const int input_col = col * CONFIG_T::stride_width + kernel_col * CONFIG_T::dilation_width
                              - static_cast<int>(CONFIG_T::pad_left);
        if (input_row >= 0 && input_row < CONFIG_T::in_height && input_col >= 0 && input_col < CONFIG_T::in_width) {
            data_col[tap] = data[(input_row * CONFIG_T::in_width + input_col) * channels + tap % channels];
        } else {
            data_col[tap] = 0;
        }
    }'''
    text = text[:match.end(1)] + body.replace('\n', match[2]) + text[match.end():]
    width_loop = '[[intel::initiation_interval(CONFIG_T::reuse_factor)]] for (int j = 0;'
    if text.count(width_loop) != 1:
        raise ValueError('unsupported Conv2D im2col width loop layout')
    return text.replace(width_loop, '[[intel::disable_loop_pipelining]] for (int j = 0;')


def patch_conv2d_gather_buffer(text: str) -> str:
    """Avoid ahls lowering the runtime-indexed tap buffer into register muxes."""
    im2col = re.search(r'^void conv_2d_im2col_cl\([^{}]+\) \{.*?(?=^\})', text, re.M | re.S)
    if im2col is None:
        raise ValueError('unsupported Conv2D im2col function')
    register = '[[intel::fpga_register]] data_col_T data_col;'
    memory = '[[intel::fpga_memory]] data_col_T data_col;'
    body = im2col[0]
    if body.count(register) + body.count(memory) != 1:
        raise ValueError('unsupported Conv2D im2col tap buffer')
    return text[:im2col.start()] + body.replace(register, memory) + text[im2col.end():]


CONV1D_WINDOW = """// All filters can share one input read when Resource processes one tap per iteration.
template <class data_T, typename CONFIG_T> struct conv1d_memory_window {
    using value_type = typename data_T::value_type;
    const data_T &data;
    int base;

    value_type operator[](int tap) const {
        const int index = base + tap;
        return index >= 0 && index < int(CONFIG_T::in_width * CONFIG_T::n_chan)
                   ? data[index] : value_type(0);
    }
};

"""
CONV1D_GATHER = """        [[intel::fpga_register]] data_col_T data_col;
        im2col_1d_cl<data_T, data_col_T, CONFIG_T>(data, data_col, i);

        [[intel::fpga_register]] res_col_T res_col;
        dense_resource<data_col_T, res_col_T, typename CONFIG_T::mult_config>(data_col, res_col, weights, biases);"""
CONV1D_SHARED_READ = """        [[intel::fpga_register]] res_col_T res_col;
        if constexpr (CONFIG_T::parallelization_factor == 1 &&
                      CONFIG_T::reuse_factor == CONFIG_T::impl_filt_width * CONFIG_T::n_chan &&
                      (CONFIG_T::in_width * CONFIG_T::n_chan >= 512 ||
                       CONFIG_T::out_width * CONFIG_T::n_filt >= 1024)) {
            using window_t = conv1d_memory_window<data_T, CONFIG_T>;
            const int base = (i * int(CONFIG_T::stride_width) - int(CONFIG_T::pad_left)) * int(CONFIG_T::n_chan);
            const window_t window{data, base};
            dense_resource<window_t, res_col_T, typename CONFIG_T::mult_config>(window, res_col, weights, biases);
        } else {
            [[intel::fpga_register]] data_col_T data_col;
            im2col_1d_cl<data_T, data_col_T, CONFIG_T>(data, data_col, i);
            dense_resource<data_col_T, res_col_T, typename CONFIG_T::mult_config>(data_col, res_col, weights, biases);
        }"""


def patch_conv1d_memory_reads(text: str) -> str:
    signature = 'template <class data_T, class res_T, typename CONFIG_T>\nvoid conv_1d_im2col_cl('
    gather, shared, window = CONV1D_GATHER, CONV1D_SHARED_READ, CONV1D_WINDOW
    if '\r\n' in text:
        signature, gather, shared, window = (part.replace('\n', '\r\n')
                                             for part in (signature, gather, shared, window))
    if shared in text:
        return text
    if text.count(signature) != 1 or text.count(gather) != 1:
        raise ValueError('unsupported oneAPI Conv1D kernel, expected hls4ml 1.3.1')
    return text.replace(signature, window + signature, 1).replace(gather, shared, 1)


def patch_project(project_dir: Path) -> dict:
    firmware = next((p for p in (project_dir / 'src/firmware', project_dir / 'firmware')
                     if p.is_dir()), None)
    if firmware is None:
        raise ValueError('missing firmware directory')
    pending = []
    dense = firmware / 'nnet_utils/nnet_dense.h'
    paths = ([dense] if dense.is_file() else []) + sorted((firmware / 'weights').glob('w*.h'))
    defines = firmware / 'defines.h'
    content = defines.read_text(encoding='utf-8') if defines.is_file() else ''
    parameters = firmware / 'parameters.h'
    configs = parameters.read_text(encoding='utf-8') if parameters.is_file() else ''
    weight_configs = {}
    po2_configs = {}
    block_configs = set()
    for name, config in dense_configs(configs).items():
        weight = re.search(r'\btypedef\s+(w\d+)_t\s+weight_t\s*;', config)
        sizes = dense_sizes(config)
        if weight and 'nnet::product::weight_exponential<' in config:
            pair = re.search(rf'std::pair<ac_int<1, false>, ac_int<(\d+), true>>[^;]* {weight[1]}_t;', content)
            if pair is None:
                raise ValueError('missing signed exponent type for oneAPI PO2 Dense weights')
            po2_configs[weight[1]] = config, int(pair[1])
        if weight and sizes.get('n_out', 0) >= WIDE_DENSE_OUTPUTS:
            weight_configs[weight[1]] = config
        if dense_output_block_lanes(sizes):
            block_configs.add(name)
    wide_dense = bool(weight_configs)
    padding = re.findall(r'\b(?:rf_pad|bf_pad)\s*=\s*([^;]+);', configs)
    padded_layout = any(not re.fullmatch(r'0+[uUlL]*', value.strip()) for value in padding)
    if padded_layout and defines.is_file():
        paths.append(defines)
    tables = stable_softmax_tables(firmware, content)
    bounded_tables = {}
    source = firmware / 'myproject.cpp'
    pipe_header = firmware / 'myproject.h'
    host_drivers = [path for name in ('myproject_bridge.cpp', 'myproject_test.cpp')
                    if (path := firmware.parent / name).is_file()]
    activation = firmware / 'nnet_utils/nnet_activation.h'
    pooling = firmware / 'nnet_utils/nnet_pooling.h'
    convolution = firmware / 'nnet_utils/nnet_conv2d_resource.h'
    convolution1d = firmware / 'nnet_utils/nnet_conv1d_resource.h'
    multiplier = firmware / 'nnet_utils/nnet_mult.h'
    if 'nnet::product::weight_exponential<' in configs:
        pairs = re.findall(r'std::pair<ac_int<1, false>, ac_int<(\d+), true>>', content)
        if not pairs or any(not 2 <= int(width) <= 5 for width in pairs):
            raise ValueError('unsupported oneAPI PO2 signed exponent pair')
        paths.append(multiplier)
    staged_input = None
    lane_header = None
    spatial_headers = {
        firmware / 'nnet_utils/nnet_resize.h': ('resize_nearest', r'\bvoid\s+resize_nearest'),
        firmware / 'nnet_utils/nnet_transpose.h': ('transpose', r'\bvoid\s+transpose'),
        firmware / 'nnet_utils/nnet_merge.h': ('concatenate3d', r'\bvoid\s+concatenate3d_[012]'),
    }
    spatial_kernels = set()
    spatial_pipe = False
    large_types = large_tensor_types(content, WIDE_DENSE_OUTPUTS if wide_dense else LARGE_TENSOR_MEMORY_THRESHOLD)
    if source.is_file():
        source_text = source.read_bytes().decode('utf-8')
        bounded_tables = bounded_activation_tables(firmware, source_text, configs)
        input_size = re.search(r'typedef\s+nnet::array<[^;]+?,\s*([\d* ]+)>\s+input_t;', content)
        wide_input = bool(
            input_size and math.prod(map(int, input_size[1].split('*'))) >= WIDE_INPUT
            and ('AC_RND_CONV,AC_SAT>' in content or multiplier in paths
                 or 'nnet::dense_resource<input_t,' in source_text)
        )
        staged = patch_large_conv2d_input(source_text, content, wide_quantized=wide_input)
        if staged != source_text:
            staged_input = staged
        spatial_kernels = {fn for fn in ('resize_nearest', 'transpose', 'concatenate3d',
                                         'leaky_relu', 'pointwise_conv_2d_cl') if f'nnet::{fn}<' in source_text}
        if 'nnet::nearest_2x_view<' in source_text:
            spatial_kernels.add('resize_nearest')
        rolled_conv2d = staged_input is not None or 'InputCopyLoop:' in source_text
        if rolled_conv2d:
            # The rolled Conv2D gather and activation also index smaller feature maps.
            large_types = large_tensor_types(content, threshold=ROLLED_CONV2D_MEMORY_THRESHOLD,
                                             include_result=bool(spatial_kernels))
        if large_types:
            paths.extend(path for path, (fn, _) in spatial_headers.items() if fn in spatial_kernels)
        spatial_pipe = ('result_t' in large_types or wide_input) and (
            staged_input is not None or 'SpatialInputLanePipe::read()' in source_text)
        if spatial_pipe and staged_input is not None:
            widths = re.findall(r'typedef\s+nnet::array<ac_fixed<(\d+),[^;]+>\s+(?:input|result)_t;', content)
            if len(widths) != 2 or max(map(int, widths)) > 32:
                raise ValueError('spatial lane pipes require declared input and result widths at most 32 bits')
            staged_input, lane_header = patch_spatial_pipe_lanes(
                staged_input, pipe_header.read_bytes().decode('utf-8'))
            paths.append(pipe_header)
            if wide_input:
                staged_input = fuse_quantized_spatial_relu(staged_input, content)
            staged_input = patch_spatial_calls(staged_input, configs)
            staged_input = fuse_large_nearest_resize(staged_input, configs, content)
        if spatial_pipe:
            paths.extend(host_drivers)
        if large_types or staged_input is not None:
            paths.append(source)
        if rolled_conv2d and convolution.is_file():
            paths.append(convolution)
        if large_types and convolution1d.is_file() and 'nnet::conv_1d_cl<' in source_text:
            paths.append(convolution1d)
    if large_types:
        if pooling.is_file():
            paths.append(pooling)
    if bounded_tables and not activation.is_file():
        raise ValueError('missing emitted oneAPI activation header')
    if (large_types or bounded_tables) and activation.is_file():
        paths.append(activation)
    files = []
    for path in [*paths, *tables, *bounded_tables]:
        before = path.read_bytes()
        text = before.decode('utf-8')
        extra_patches = []
        if path in tables:
            after, patch = tables[path], 'stable_softmax_table_geometry_and_type'
        elif path in bounded_tables:
            after, patch = bounded_tables[path], 'bounded_activation_table'
        elif path == defines:
            after = patch_padded_dense_weight_types(text, configs)
            patch = 'padded_dense_weight_capacity'
        elif path == multiplier:
            after, patch = patch_po2_product(text), 'exact_signed_po2_product'
        elif path == dense:
            after = patch_dense(text, padded_layout=padded_layout)
            patch = 'dense_reuse_unroll' if padded_layout else 'dense_register_routing_and_reuse_unroll'
            if wide_dense:
                blocked = patch_wide_dense(after)
                if blocked != after:
                    extra_patches.append('dense_output_blocks')
                after = blocked
        elif path in host_drivers:
            after, patch = patch_spatial_host_calls(text), 'spatial_host_lane_transfers'
        elif path == pipe_header:
            after, patch = lane_header, 'spatial_scalar_pipe_types'
        elif path == source:
            after = staged_input if staged_input is not None else text
            if staged_input is not None:
                extra_patches.append('wide_parallel_input_memory' if wide_input else 'large_conv2d_input_memory')
            if lane_header is not None:
                extra_patches.append('spatial_scalar_pipe_transfers')
            if spatial_pipe and 'conv_2d_spatial_cl<' in after:
                extra_patches.append('shared_spatial_conv2d_tap_reads')
            staged = after
            if large_types:
                types = '|'.join(sorted(large_types))
                after = re.sub(rf'\[\[intel::fpga_register\]\](?=\s+(?:{types})\s+\w+\s*;)',
                               '[[intel::fpga_memory]]', after)
            if spatial_pipe:
                after = after.replace('[[intel::fpga_memory]]',
                                      '[[intel::fpga_memory, intel::numbanks(1), intel::max_replicates(1)]]')
            patch = 'large_tensor_fpga_memory' if after != staged else ''
            if dense.is_file() and block_configs:
                fused = patch_dense_relus(after, block_configs)
                if fused != after:
                    extra_patches.append('fuse_dense_relu')
                after = fused
        elif path == activation:
            after = patch_memory_loops(text, r'\btemplate\s*<[^;{}]*?>\s*void\s+relu') if large_types else text
            patch = 'relu_unroll_1_and_ivdep_for_memory_tensors' if after != text else ''
            if large_types and 'leaky_relu' in spatial_kernels:
                rolled = patch_memory_loops(after, r'\bvoid\s+leaky_relu', spatial=True)
                if rolled != after:
                    extra_patches.append('leaky_relu_unroll_1_and_ivdep')
                after = rolled
            for table_path in bounded_tables:
                kind = table_path.stem.removesuffix('_table')
                bounded = patch_bounded_activation(after, kind)
                if bounded != after:
                    extra_patches.append(f'{kind}_signed_index_bounds')
                after = bounded
                if kind == 'softsign' or large_types:
                    rolled = patch_memory_loops(after, rf'\bvoid\s+{kind}')
                    if rolled != after:
                        extra_patches.append(f'{kind}_unroll_1_and_ivdep')
                    after = rolled
            if (wide_dense or (spatial_pipe and wide_input)) and tables:
                shared = patch_stable_softmax_rom_reads(after)
                if shared != after:
                    extra_patches.append('stable_softmax_shared_exp_rom')
                after = shared
        elif path == pooling:
            after = patch_memory_loops(text, r'\bvoid\s+pooling[12]d_cl', pooling=True)
            patch = 'pooling_unroll_1_and_ivdep_for_memory_tensors'
            if spatial_pipe and 'nnet::max_pool_2d_spatial_cl<' in (staged_input or source_text):
                after = append_spatial_kernel(after, SPATIAL_POOLING, "max_pool_2d_spatial_cl")
                extra_patches.append('serial_spatial_max_pool')
        elif path in spatial_headers:
            fn, signature = spatial_headers[path]
            after = patch_memory_loops(text, signature, spatial=True)
            patch = f'{fn}_unroll_1_and_ivdep'
            if fn == 'resize_nearest' and 'nnet::nearest_2x_view<' in (staged_input or source_text):
                viewed = append_spatial_kernel(after, SPATIAL_RESIZE_VIEW, 'nearest_2x_view')
                if viewed != after:
                    extra_patches.append('nearest_2x_input_view')
                after = viewed
            if fn == 'transpose' and spatial_pipe:
                after = re.sub(r'(?m)(?<!#pragma unroll\n)^(    )(for \(int i = CONFIG_T::dims - 1;)', r'\1#pragma unroll\n\1\2', after)
        elif path == convolution:
            gathered = patch_conv2d_gather(text)
            after = patch_conv2d_gather_buffer(gathered)
            patch = 'serialize_conv2d_im2col_gather' if gathered != text else ''
            if after != gathered:
                extra_patches.append('conv2d_gather_fpga_memory')
            if spatial_pipe and 'nnet::conv_2d_spatial_cl<' in (staged_input or source_text):
                after = append_spatial_kernel(after, SPATIAL_CONVOLUTION, "conv_2d_spatial_cl")
            if 'pointwise_conv_2d_cl' in spatial_kernels:
                rolled = patch_memory_loops(
                    after, r'\bvoid\s+(?:im2col_2d_pointwise_cl|pointwise_conv_2d_resource_cl)', spatial=True)
                if rolled != after:
                    extra_patches.append('pointwise_conv2d_unroll_1_and_ivdep')
                after = rolled
        elif path == convolution1d:
            after = patch_conv1d_memory_reads(text)
            patch = 'share_conv1d_memory_reads'
        else:
            after = re.sub(r'intel::numbanks\(\d+\),?\s*', '', text)
            patch = 'remove_numbanks'
            if path.stem in po2_configs:
                repaired = patch_po2_weights(after, *po2_configs[path.stem])
                if repaired != after:
                    extra_patches.append('normalize_po2_padding_literals')
                if after == text:
                    patch = ''
                after = repaired
            if dense.is_file() and path.stem in weight_configs:
                packed = pack_dense_rom(after, content, weight_configs[path.stem])
                if packed != after:
                    extra_patches.append('pack_dense_rom')
                if after == text:
                    patch = ''
                after = packed
        data = after.encode('utf-8')
        patches = []
        if data != before:
            patches = ([patch] if patch else []) + extra_patches
            pending.append((path, data))
        files.append(dict(file=str(path.relative_to(project_dir)),
                          before_sha256=hashlib.sha256(before).hexdigest(),
                          after_sha256=hashlib.sha256(data).hexdigest(), patches_applied=patches))
    sigmoid = any('sigmoid' in p.name.lower() for p in firmware.rglob('*')) or 'sigmoid' in content.lower()
    default_trn = not re.search(r'AC_(?:RND\w*|TRN_ZERO)', content)
    audit = dict(present=defines.is_file(), accum_types=re.findall(r'typedef\s+([^;]+)\s+(\w*accum\w*)\s*;', content),
                 sigmoid_table_exists=sigmoid,
                 dense_rescale='floor' if defines.is_file() and default_trn and not sigmoid
                 else 'trunc_zero_or_floor')
    for path, data in pending:
        path.write_bytes(data)
    return dict(status='PATCHED' if pending else 'UNCHANGED', files=files, defines_audit=audit,
                dense_routing_preserved_for_padding=padded_layout)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir', required=True, type=Path)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args(argv)
    try:
        report = patch_project(args.project_dir)
    except (ValueError, OSError, UnicodeError) as exc:
        print(json.dumps(dict(status='FAILED', error=str(exc))))
        return 2
    output = json.dumps(report, indent=2) + '\n'
    if args.report:
        args.report.write_text(output, encoding='utf-8')
    print(output, end='')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
