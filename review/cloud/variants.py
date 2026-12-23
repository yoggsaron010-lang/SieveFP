"""Derive diagnostic builds from the bundled, hash-checked v3.1.1 source only."""
from pathlib import Path


def inject(header, trace, schedule):
    def change(src, dst, count=1):
        nonlocal header
        n = header.count(src)
        if n != count:
            raise ValueError(f'Expected {count} sites, found {n}: {src}')
        header = header.replace(src, dst)

    if schedule:
        # Only the codec tile loops: never touch final copy, BS or FPcompress.
        change('omp for schedule(dynamic, 4)', 'omp for schedule(runtime)', 2)
        change('omp for schedule(dynamic, 1)', 'omp for schedule(runtime)')
    if not trace:
        return header

    start = header.index('inline DecodeStatus compress_impl(')
    end = header.index('inline DecodeStatus decompress_impl(', start)
    prefix, header, suffix = header[:start], header[start:end], header[end:]

    def around(line, before, after='', count=1):
        change(line, before+'\n'+line+'\n'+after, count)

    around('build_tile_plan(ndims, dim_arr, n_elems, stream_col_demux, plan);',
           'auto cloud_plan = probe::now();', 'probe::enc_plan = probe::now()-cloud_plan;')
    around('build_tile_plan(idx.ndims, idx.dims, idx.n_elems, idx.stream_col_demux, plan);',
           'auto cloud_plan = probe::now();', 'probe::dec_plan = probe::now()-cloud_plan;')
    around('copy_tile_in<UT>(raw_src, ndims, dim_arr, stream_col_demux, plan[t], ws.tile);',
           'auto cloud_start = probe::now();', 'auto cloud_mid = probe::now();', 2)
    done = 'probe::add(probe::enc, plan[t].m*sizeof(PT), cloud_start, cloud_mid, false);'
    around('ndims, stream_bswap, stream_col_demux, cfg, ws, stats, dst + pos);', '', done)
    around('blobs[t].assign(tbuf.data(), tbuf.data() + tlen);', '', done)
    around('std::vector<std::vector<uint8_t>> blobs(n_tiles);', 'auto cloud_team = probe::now();')
    around('    std::vector<uint64_t> offsets(n_tiles + 1);\n    size_t pos = hdr_size;\n    for (size_t t = 0; t < n_tiles; ++t) {',
           'auto cloud_prefix = probe::now(); probe::enc_team=cloud_prefix-cloud_team;')
    around('size_t total_bytes = pos + footer_bytes;', '',
           'probe::prefix=probe::now()-cloud_prefix; auto cloud_pack=probe::now();')
    around('    out_bytes = pos;\n    return DecodeStatus::Ok;\n}', 'probe::pack=probe::now()-cloud_pack;')
    around('uint64_t tb = idx.tile_begin(t), te = idx.tile_end(t);',
           'auto cloud_start = probe::now();', count=3)
    for demux in ('idx.stream_col_demux', 'true', 'false'):
        around('copy_tile_out<UT>(ws.tile, idx.ndims, idx.dims, '+demux+', plan[t], raw_dst);',
               'auto cloud_mid = probe::now();',
               'probe::add(probe::dec, plan[t].m*sizeof(PT), cloud_start, cloud_mid, true);')
    around('    std::atomic<uint8_t> first_err{0};', 'auto cloud_team = probe::now();')
    around('    uint8_t err = first_err.load(std::memory_order_relaxed);',
           'probe::dec_team=probe::now()-cloud_team;')
    return prefix+header+suffix


def prepare(root):
    src = root/'src/sievefp_v311/sieve_codec.hpp'
    for name in ('profile', 'sched', 'loads'):
        (root/'bin'/f'{name}.hpp').write_text(
            inject(src.read_text(encoding='utf8'), name!='sched', name!='profile'), encoding='utf8')
