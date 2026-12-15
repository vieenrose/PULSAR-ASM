# bench_cli.py -- one-shot CLI benchmark wrapper for the Nano engines
# (gemma3q / fwd35q): wall time, engine-reported load/prefill/decode rates,
# peak child RSS (getrusage ru_maxrss) and a tegrastats RAM/GPU sample.
# Python 3.6 compatible; run it on the Jetson Nano.
#
#   python3 bench_cli.py --bin ./gemma3q --model models/gemma3_v2_q8_0.gguf \
#       --ids-file prompts_gemma_ood01.ids --n 48 --out bench_gemma_q8.json
from __future__ import print_function

import argparse
import json
import os
import re
import resource
import subprocess
import sys
import time


def parse_engine_log(stderr_text, kind):
    out = {}
    m = re.search(r'load ([0-9.]+) s', stderr_text)
    if m:
        out['load_s'] = float(m.group(1))
    m = re.search(r'prefill (\d+) tok ([0-9.]+) s = ([0-9.]+) tok/s \| '
                  r'decode (\d+) tok ([0-9.]+) s = ([0-9.]+) tok/s', stderr_text)
    if m:
        out['prefill_tokens'] = int(m.group(1))
        out['prefill_s'] = float(m.group(2))
        out['prefill_tok_s'] = float(m.group(3))
        out['decode_tokens'] = int(m.group(4))
        out['decode_s'] = float(m.group(5))
        out['decode_tok_s'] = float(m.group(6))
    m = re.search(r'state ([0-9.]+) MB', stderr_text)
    if m:
        out['state_mb'] = float(m.group(1))
    m = re.search(r'weights ([0-9.]+) MB padded', stderr_text)
    if m:
        out['weights_padded_mb'] = float(m.group(1))
    return out


def parse_tegrastats(text):
    ram_used = []
    ram_total = []
    gr3d = []
    for line in text.splitlines():
        m = re.search(r'RAM (\d+)/(\d+)MB', line)
        if m:
            ram_used.append(int(m.group(1)))
            ram_total.append(int(m.group(2)))
        m = re.search(r'GR3D_FREQ (\d+)%', line)
        if m:
            gr3d.append(int(m.group(1)))
    out = {'samples': len(ram_used)}
    if ram_used:
        out['ram_used_mb_max'] = max(ram_used)
        out['ram_used_mb_last'] = ram_used[-1]
        out['ram_total_mb'] = ram_total[-1]
    if gr3d:
        out['gr3d_freq_pct_max'] = max(gr3d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bin', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--ids-file', required=True)
    ap.add_argument('--n', type=int, default=48)
    ap.add_argument('--out', required=True)
    ap.add_argument('--label', default='')
    ap.add_argument('--no-tegrastats', action='store_true')
    args = ap.parse_args()

    with open(args.ids_file) as f:
        ids = f.read().split()

    env = dict(os.environ)
    env['E_STEPMS'] = '1'  # fwd35q prints its load time; harmless for gemma3q

    teg = None
    teg_log = args.out + '.tegrastats'
    if not args.no_tegrastats:
        tf = open(teg_log, 'w')
        teg = subprocess.Popen(['tegrastats', '--interval', '500'],
                               stdout=tf, stderr=subprocess.STDOUT)
        time.sleep(0.6)

    t0 = time.time()
    proc = subprocess.Popen([args.bin, args.model, str(args.n)] + ids,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            env=env, universal_newlines=True)
    out_text, err_text = proc.communicate()
    wall = time.time() - t0

    if teg is not None:
        teg.terminate()
        try:
            teg.wait(timeout=5)
        except Exception:
            teg.kill()
        teg.stdout.close() if teg.stdout else None

    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    result = {
        'label': args.label,
        'bin': args.bin,
        'model': args.model,
        'model_bytes': os.path.getsize(args.model),
        'prompt_tokens': len(ids),
        'generated_tokens_requested': args.n,
        'generated_ids': [int(x) for x in out_text.split()],
        'wall_s': round(wall, 3),
        'exit_code': proc.returncode,
        'child_peak_rss_mb': round(ru.ru_maxrss / 1024.0, 1),
        'engine': parse_engine_log(err_text, args.bin),
        'stderr': err_text,
    }
    if not args.no_tegrastats and os.path.exists(teg_log):
        with open(teg_log) as f:
            result['tegrastats'] = parse_tegrastats(f.read())
        result['tegrastats_file'] = teg_log

    with open(args.out, 'w') as f:
        json.dump(result, f, indent=1)
    print(json.dumps(dict((k, result[k]) for k in
                           ['label', 'wall_s', 'child_peak_rss_mb', 'engine', 'tegrastats']
                           if k in result), indent=1))
    print('wrote %s' % args.out)
    return 0 if proc.returncode == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
