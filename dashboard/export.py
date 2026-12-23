#!/usr/bin/env python3
"""Build the InfiniEvo management page for the Progress site.

Reads dashboard/content.json (hand-written) plus the run ledgers under runs*/
and writes ~/project/progress/lib/infini-evo.js, which api/manager.js serves at
/l/infini-evo/manager. Read-only on this repo. --push commits and pushes the
Progress repo (Vercel deploys from the push).
"""
import argparse
import datetime as dt
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
PROGRESS = Path.home() / 'project/progress'
OUT = PROGRESS / 'lib/infini-evo.js'
DIFF_LIMIT = 6000


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def jsonl(path):
    try:
        return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    except (OSError, ValueError):
        return []


def clip(text, n=DIFF_LIMIT):
    text = text or ''
    return text if len(text) <= n else text[:n] + '\n… (截断)'


def plan_hypothesis(round_dir):
    plan = load(round_dir / 'research_plan.json') or {}
    return plan.get('leading_hypothesis') or ''


def v2_rounds():
    rows = []
    for e in jsonl(ROOT / 'runs/ledger.jsonl'):
        sc = e.get('scorecard') or {}
        cons = sc.get('conservative_delta_pct') or {}
        b, a = sc.get('before') or {}, sc.get('after') or {}
        micro = e.get('perf_micro_before_after') or {}
        main_tpot = None
        if b.get('tpot_avg_ms') and a.get('tpot_avg_ms'):
            main_tpot = round((b['tpot_avg_ms'] - a['tpot_avg_ms']) / b['tpot_avg_ms'] * 100, 2)
        rows.append({
            'batch': 'v2', 'round': e.get('round'), 'verdict': e.get('verdict'),
            'env': 'Kaggle T4 · Qwen2.5-0.5B', 'mode': '外部指定文件（guided）',
            'target': e.get('target_hotspot', ''), 'files': sorted(set(e.get('touched_files') or [])),
            'hypothesis': e.get('hypothesis', ''), 'reasons': e.get('reasons') or [],
            'ttft': cons.get('ttft_improve_pct'), 'tpot': cons.get('tpot_improve_pct'),
            'tpot_main': main_tpot, 'vram': cons.get('vram_improve_pct'),
            'tpot_ms': [b.get('tpot_avg_ms'), a.get('tpot_avg_ms')],
            'launches': [micro.get('before_cuda_event_calls'), micro.get('after_cuda_event_calls')],
            'correct': (e.get('correctness') or {}).get('passed'),
            'queries': None, 'diff': clip((e.get('build') or {}).get('diff')),
        })
    return rows


def v3_rounds(run_dir, batch):
    rows = []
    for e in jsonl(run_dir / 'ledger.jsonl'):
        rd = run_dir / f"round_{int(e.get('round', 0)):02d}"
        ev = load(rd / 'eval_result.json') or {}
        sc = e.get('scorecard') or ev.get('scorecard') or {}
        pd = sc.get('paired_delta_pct') or {}
        bp, ap = sc.get('before_pairs') or [], sc.get('after_pairs') or []
        fb = (ev.get('before_fact_sheet') or {}).get('torch_profiler_16tok') or {}
        fa = (ev.get('after_fact_sheet') or {}).get('torch_profiler_16tok') or {}
        hyp = e.get('hypothesis', '')
        if not hyp or hyp == 'aborted_or_guard_rejected':
            hyp = plan_hypothesis(rd)
        budget = e.get('budget_used') or {}
        med = lambda pairs, k: sorted(p.get(k) for p in pairs if p.get(k) is not None)[len(pairs) // 2] if pairs else None
        rows.append({
            'batch': batch, 'round': e.get('round'), 'verdict': e.get('verdict'),
            'env': 'Modal L4 · Qwen3-1.7B', 'mode': '零人工提示',
            'target': e.get('target_hotspot', '') if e.get('target_hotspot') not in (None, 'none') else '',
            'files': sorted(set(e.get('touched_files') or [])),
            'hypothesis': hyp, 'reasons': e.get('reasons') or [],
            'ttft': pd.get('ttft_median_improve_pct'), 'tpot': pd.get('tpot_median_improve_pct'),
            'tpot_main': None, 'vram': pd.get('vram_median_improve_pct'),
            'tpot_ms': [med(bp, 'tpot_avg_ms'), med(ap, 'tpot_avg_ms')],
            'launches': [fb.get('total_cuda_event_calls'), fa.get('total_cuda_event_calls')],
            'correct': (e.get('correctness') or {}).get('passed'),
            'queries': budget.get('queries_used'), 'diff': clip((ev.get('build') or {}).get('diff')),
        })
    return rows


def aa(run_dir):
    d = load(run_dir / 'aa_calibration.json') or {}
    pd = (d.get('scorecard') or {}).get('paired_delta_pct') or {}
    if not pd:
        return None
    return {'verdict': d.get('verdict'), 'tpot': pd.get('tpot_pairs'), 'ttft': pd.get('ttft_pairs'),
            'vram': pd.get('vram_pairs')}


def v4_state():
    run = ROOT / 'runs_v4'
    if not run.exists():
        return None
    out = {}
    probe = load(run / 'step1_probe.json') or {}
    if probe:
        get = lambda k: probe.get(k) or {}
        out['probe'] = {
            'dtype': get('probe_graph_off_raw').get('engine_dtype'),
            'graph_off': get('probe_graph_off_raw').get('tpot_med_ms'),
            'graph_on': get('probe_graph_on_with_noop_bridge').get('tpot_med_ms'),
            'noop_bridge': get('probe_graph_off_with_noop_bridge').get('tpot_med_ms'),
            'build_s': probe.get('bridge_build_s'),
        }
    roof = load(run / 'roofline_diag.json') or {}
    if roof:
        out['roofline'] = {'peak': roof.get('peak_hbm_bw_gbs'), 'weighted': roof.get('weighted_effective_bw_gbs'),
                           'ms_per_tok': roof.get('total_gemv_est_ms_per_tok'),
                           'shapes': [{k: s.get(k) for k in ('name', 'N', 'K', 'calls_per_tok', 'effective_bw_gbs',
                                                              'pct_of_peak_bw', 'est_ms_per_tok', 'share_of_gemv_time_pct')}
                                      for s in roof.get('shapes') or []]}
    out['aa'] = aa(run)
    smoke = load(run / 'step2_isolation_smoke.json') or {}
    if smoke:
        out['smoke'] = {'verdict': smoke.get('verdict'), 'reasons': smoke.get('reasons'),
                        'compile_s': (smoke.get('build') or {}).get('compile_s'),
                        'hits': (smoke.get('verification') or {}).get('cand_hits'),
                        'tpot': ((smoke.get('scorecard') or {}).get('paired_delta_pct') or {}).get('tpot_median_improve_pct')}
    rounds = []
    for rd in sorted(run.glob('round_*')):
        status = load(rd / 'round_status.json') or {}
        iters = []
        for t in jsonl(rd / 'tool_trace.jsonl'):
            if t.get('action') != 'bench_kernel':
                continue
            sp = t.get('weighted_gemv_speedup')
            iters.append({'seq': t.get('seq'), 'time': t.get('timestamp'), 'ok': t.get('ok'),
                          'stage': t.get('stage'), 'speedup': float(sp) if sp not in (None, '', 'None') else None,
                          'hypothesis': t.get('hypothesis', ''), 'params': t.get('launch_params')})
        ev = load(rd / 'eval_result.json') or {}
        pd = (ev.get('scorecard') or {}).get('paired_delta_pct') or {}
        rounds.append({'round': rd.name, 'status': status.get('verdict') or status.get('status'),
                       'started': status.get('started_at'), 'iters': iters,
                       'e2e': {'verdict': ev.get('verdict'), 'tpot': pd.get('tpot_median_improve_pct'),
                               'ttft': pd.get('ttft_median_improve_pct'), 'reasons': ev.get('reasons')} if ev else None})
    out['rounds'] = rounds
    return out


def git_log():
    try:
        text = subprocess.run(['git', '-C', str(ROOT), 'log', '--format=%ad\t%h\t%s', '--date=short', '-40'],
                              capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    return [line.split('\t', 2) for line in text.splitlines() if line.count('\t') >= 2]


def build():
    content = json.loads((HERE / 'content.json').read_text())
    # Stamp with the newest input mtime, not now, so unchanged data gives identical output.
    inputs = [HERE / 'content.json', HERE / 'index.html']
    for pattern in ('runs/ledger.jsonl', 'runs_v3*/**/*', 'runs_v4/**/*'):
        inputs += [p for p in ROOT.glob(pattern) if p.is_file()]
    newest = max(p.stat().st_mtime for p in inputs)
    tz = dt.timezone(dt.timedelta(hours=8))
    data = {
        'generated_at': dt.datetime.fromtimestamp(newest, tz).strftime('%Y-%m-%d %H:%M'),
        'content': content,
        'rounds': v2_rounds() + v3_rounds(ROOT / 'runs_v3', 'v3.0') + v3_rounds(ROOT / 'runs_v3_1', 'v3.1'),
        'aa': {'v3.0': aa(ROOT / 'runs_v3'), 'v3.1': aa(ROOT / 'runs_v3_1')},
        'v4': v4_state(),
        'commits': git_log(),
    }
    page = (HERE / 'index.html').read_text()
    blob = json.dumps(data, ensure_ascii=False).replace('</', '<\\/')
    page = page.replace('/*__DATA__*/null', blob)
    module = ('// Generated by infini-edge-evo-agent/dashboard/export.py. Do not edit.\n'
              f'export const page = {json.dumps(page, ensure_ascii=False)};\n'
              f'export const data = {json.dumps(json.dumps(data, ensure_ascii=False), ensure_ascii=False)};\n')
    return module, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--push', action='store_true', help='commit and push the Progress repo')
    ap.add_argument('--out', default=str(OUT))
    args = ap.parse_args()
    module, data = build()
    out = Path(args.out)
    out.write_text(module)
    print(f'wrote {out} ({len(module) // 1024} KB, {len(data["rounds"])} rounds)')
    if args.push:
        repo = ['git', '-C', str(PROGRESS)]
        subprocess.run(repo + ['add', str(out.relative_to(PROGRESS))], check=True)
        if subprocess.run(repo + ['diff', '--cached', '--quiet']).returncode == 0:
            print('nothing to push')
            return
        subprocess.run(repo + ['commit', '-q', '-m', f'chore(infini-evo): refresh manager page {data["generated_at"]}'], check=True)
        subprocess.run(repo + ['pull', '-q', '--rebase', 'origin', 'main'], check=True)
        subprocess.run(repo + ['push', '-q', 'origin', 'main'], check=True)
        print('pushed')


if __name__ == '__main__':
    main()
