# bench_baho_ood.py -- run the UNMODIFIED PESI/baho BahoNER client against a
# resident Nano OpenAI server and score the 30-row OOD stress set.
#
# BahoNER code is imported read-only from the baho checkout; only a *copy* of
# its config.yaml is pointed at the Nano server (api.base_url, model name,
# timeout, service_tier cleared).  Entities/prompt template are unchanged.
#
# Scoring (identical definitions to baho-ner-ft scripts/baho_v2_ft/score_v2.py
# + scripts/normalization.py):
#   joint3 (int gold)      = SUCCESS & norm_num_people_fixed(pred)==gold_int
#                            & date_exact & norm_phone
#   joint3_surface (HF)    = SUCCESS & pred.num_people verbatim == gold surface
#                            & date_exact & norm_phone
#   surface_exact_np       = SUCCESS & verbatim surface match
#   parse_fail             = ResultCode != SUCCESS (RETRY=JSON parse, FAILURE=API)
#
# Usage (laptop, venv that has langchain 0.3 / openai):
#   /var/tmp/ft_slm_270m/.pydeps_venv/bin/python bench_baho_ood.py \
#       --config config_gemma.yaml --out results_gemma
# The raw LLM string is captured by wrapping _get_llm_response (the real
# network call still runs inside BahoNER) purely for reporting.
from __future__ import print_function

import argparse
import asyncio
import contextlib
import io
import json
import os
import sys
import time

FIELDS = ["num_people", "reservation_date", "phone_num"]


def pct(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    # nearest-rank percentile (matches numpy linear interpolation closely
    # enough for reporting; both are printed from the raw latencies JSON)
    import math
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True, help='copied baho config.yaml pointing at the Nano server')
    ap.add_argument('--baho-app-dir', default='/home/luigi/orca/projects/baho-ner-ft/baho/app')
    ap.add_argument('--normalization-dir', default='/home/luigi/orca/projects/baho-ner-ft/scripts')
    ap.add_argument('--ood-int', default='/home/luigi/orca/projects/baho-ner-ft/data/ood_baho_stress.jsonl')
    ap.add_argument('--ood-surface', default='/var/tmp/ft_slm_v2/data/ood_surface.jsonl',
                    help='HF Luigi/dinercall-ner-surface OOD file (verbatim gold surface)')
    ap.add_argument('--out', required=True, help='output JSON path prefix (writes <out>.json)')
    args = ap.parse_args()

    os.environ.setdefault('NER_API_KEY', 'dummy')
    os.environ.setdefault('NER_LOG_DIR', os.path.join(os.path.dirname(os.path.abspath(args.out)), 'baho_logs'))
    sys.path.insert(0, args.normalization_dir)
    sys.path.insert(0, args.baho_app_dir)
    from normalization import norm_phone, norm_num_people_fixed, date_exact  # noqa: E402

    with contextlib.redirect_stdout(io.StringIO()):
        import ner as baho_ner
        system = baho_ner.BahoNER(config_path=args.config)

    raw_by_prompt = {}
    orig_get = system._get_llm_response

    async def capturing_get(prompt):
        ok, content = await orig_get(prompt)
        raw_by_prompt[prompt] = content if ok else ''
        return ok, content

    system._get_llm_response = capturing_get

    int_gold = {}
    for line in open(args.ood_int, encoding='utf-8'):
        r = json.loads(line)
        int_gold[r['id']] = r
    surf_rows = []
    for line in open(args.ood_surface, encoding='utf-8'):
        surf_rows.append(json.loads(line))

    async def run_all():
        rows = []
        for idx, grow in enumerate(surf_rows):
            sid = grow['id']
            gold = grow['gold']
            gold_int = str(grow.get('gold_num_people_int') or int_gold[sid]['gold']['num_people'])
            gold_surface = str(grow.get('gold_num_people_surface') or gold.get('num_people') or '')
            prompt_before = len(raw_by_prompt)
            t0 = time.monotonic()
            with contextlib.redirect_stdout(io.StringIO()):
                code, res = await system.extract_entities(grow['text'])
            latency = time.monotonic() - t0
            # the captor keyed by prompt; extract the newest entry
            raw = ''
            if len(raw_by_prompt) > prompt_before:
                raw = list(raw_by_prompt.values())[-1]
            if code == baho_ner.ResultCode.SUCCESS:
                pf = {f: str(res.get(f, '') or '') for f in FIELDS}
                parse_fail = False
                rcode = 'SUCCESS'
                err = None
            else:
                pf = {f: '' for f in FIELDS}
                parse_fail = True
                rcode = 'RETRY' if code == baho_ner.ResultCode.RETRY else 'FAILURE'
                err = str(res)
            np_int_ok = bool((not parse_fail) and
                             norm_num_people_fixed(pf['num_people']) == gold_int)
            date_ok = bool(date_exact(pf['reservation_date']) == date_exact(gold['reservation_date']))
            phone_ok = bool(norm_phone(pf['phone_num']) == norm_phone(gold['phone_num']))
            surf_ok = bool((not parse_fail) and
                           pf['num_people'].strip().lower() == gold_surface.strip().lower())
            row = {
                'idx': idx,
                'id': sid,
                'category': grow.get('category'),
                'lang': grow.get('lang'),
                'text': grow['text'],
                'gold_int': gold_int,
                'gold_surface': gold_surface,
                'gold_date': gold['reservation_date'],
                'gold_phone': gold['phone_num'],
                'pred': pf,
                'raw': raw,
                'result_code': rcode,
                'error': err,
                'latency_s': round(latency, 3),
                'parse_fail': parse_fail,
                'np_int_exact': np_int_ok,
                # field equality ungated (as in score_v2.py); joint* below
                # additionally require parse success
                'date_exact': date_ok,
                'phone_exact': phone_ok,
                'surface_exact_np': surf_ok,
                'joint3': bool((not parse_fail) and np_int_ok and date_ok and phone_ok),
                'joint3_surface': bool((not parse_fail) and surf_ok and date_ok and phone_ok),
            }
            rows.append(row)
            print('%s idx=%d %s code=%s lat=%.2fs joint3=%s surfJ=%s np=%r gold_int=%s gold_surf=%r' %
                  (os.path.basename(args.out), idx, sid, rcode, latency,
                   row['joint3'], row['joint3_surface'], pf['num_people'], gold_int, gold_surface),
                  flush=True)
        return rows

    rows = asyncio.run(run_all())

    def agg(sub):
        n = len(sub)
        if not n:
            return {'n': 0}
        out = {'n': n}
        for k in ['joint3', 'joint3_surface', 'surface_exact_np', 'np_int_exact']:
            out[k] = round(sum(1 for r in sub if r[k]) / float(n), 4)
        out['date_exact'] = round(sum(1 for r in sub if r['date_exact']) / float(n), 4)
        out['phone_exact'] = round(sum(1 for r in sub if r['phone_exact']) / float(n), 4)
        out['parse_fail_rate'] = round(sum(1 for r in sub if r['parse_fail']) / float(n), 4)
        return out

    lat_all = [r['latency_s'] for r in rows]
    lat_warm = [r['latency_s'] for r in rows[2:]]  # rows 3..30: prefix cache resident
    summary = {
        'config': args.config,
        'model_base_url': system.config.get('api', {}).get('base_url'),
        'model_name': system.config.get('model', {}).get('name'),
        'overall': agg(rows),
        'warm_rows_2_onwards': agg(rows[2:]),
        'latency_s': {
            'all_p50': pct(lat_all, 0.50), 'all_p95': pct(lat_all, 0.95),
            'all_min': min(lat_all), 'all_max': max(lat_all),
            'warm_p50': pct(lat_warm, 0.50), 'warm_p95': pct(lat_warm, 0.95),
            'warm_min': min(lat_warm) if lat_warm else None,
            'warm_max': max(lat_warm) if lat_warm else None,
            'cold_first_two': lat_all[:2],
        },
        'result_codes': {},
    }
    for r in rows:
        summary['result_codes'][r['result_code']] = summary['result_codes'].get(r['result_code'], 0) + 1

    out_doc = {'summary': summary, 'rows': rows}
    with open(args.out + '.json', 'w', encoding='utf-8') as f:
        json.dump(out_doc, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print('wrote %s.json' % args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
