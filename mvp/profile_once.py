#!/usr/bin/env python3
"""
profile_once.py: Unified target-side profiling & oracle verification module.
Runs fixed contract workload on InfiniLM, outputting numerical TTFT/TPOT/throughput/VRAM/RSS,
cProfile hotspots, torch.profiler CPU/CUDA breakdown, greedy token sequence, and standing broken control.
"""

import argparse
import cProfile
import json
import os
import pstats
import statistics
import sys
import time
from pathlib import Path


def percentile(xs, q):
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return s[idx]


def build_fixed_ids(tokenizer, text: str, target_len: int):
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        raise RuntimeError("Empty tokenization")
    return (ids * ((target_len // len(ids)) + 2))[:target_len]


def run_single(engine, prompt_ids, output_len: int, req_id: str, SamplingParams, InferenceRequest, torch):
    sp = SamplingParams(max_tokens=output_len, temperature=1.0, top_p=1.0, top_k=1, ignore_eos=True, seed=42)
    req = InferenceRequest(
        request_id=req_id,
        prompt_token_ids=list(prompt_ids),
        sampling_params=sp,
        eos_token_ids=engine.eos_token_ids,
    )
    engine.add_request(req)
    step_ms = []
    while not req.is_finished():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        engine.step()
        torch.cuda.synchronize()
        step_ms.append((time.perf_counter() - t0) * 1000.0)
    out = req.to_request_output()
    toks = list(out.outputs[0].token_ids)
    text = out.outputs[0].text
    return step_ms, toks, text


def profile_once(
    model_path: str,
    contract: dict,
    enable_graph: bool = False,
    repeats: int = None,
    do_profiler: bool = True,
    oracle_tokens: dict = None,
):
    import psutil
    import torch
    from infinilm.llm.llm import LLM
    from infinilm.llm.request import InferenceRequest
    from infinilm.llm.sampling_params import SamplingParams

    wl = contract["workload"]
    n_rep_main = repeats if repeats is not None else wl["timed_repeats"]
    warmups = wl["warmup_runs"]
    cases = wl["cases"]
    boundary = wl["boundary_case"]

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    proc = psutil.Process(os.getpid())

    t_load0 = time.perf_counter()
    llm = LLM(
        model_path=model_path,
        device=contract["target"]["device"],
        dtype=contract["target"]["dtype"],
        tensor_parallel_size=1,
        cache_type="static",
        max_batch_size=contract["target"]["batch_size"],
        max_tokens=64,
        max_cache_len=1024,
        num_blocks=128,
        block_size=64,
        temperature=1.0,
        top_k=1,
        top_p=1.0,
        enable_graph=enable_graph,
        enable_prefix_caching=False,
        attn_backend="default",
    )
    load_s = round(time.perf_counter() - t_load0, 3)
    engine = llm.engine
    tok = engine.processor.get_tokenizer()

    w_ids = build_fixed_ids(tok, cases[0]["prompt"], cases[0]["input_len"])
    for wi in range(warmups):
        run_single(engine, w_ids, 16, f"warm-{wi}", SamplingParams, InferenceRequest, torch)

    case_results = {}
    captured_tokens = {}
    corr_errors = []
    token_match_ratios = {}

    for c in cases + [boundary]:
        pids = build_fixed_ids(tok, c["prompt"], c["input_len"])
        n_rep = 3 if c["name"] == boundary["name"] else n_rep_main
        ttfts, tpots, e2es = [], [], []
        first_toks, first_text = None, None
        for r in range(n_rep):
            s_ms, toks, txt = run_single(engine, pids, c["output_len"], f"{c['name']}-{r}", SamplingParams, InferenceRequest, torch)
            if first_toks is None:
                first_toks, first_text = toks, txt
            else:
                n_c = max(len(first_toks), len(toks), 1)
                rep_ratio = sum(1 for a, b in zip(first_toks, toks) if a == b) / n_c
                if rep_ratio < 0.90:
                    corr_errors.append(f"Non-deterministic greedy output on {c['name']} repeat {r} (ratio={rep_ratio:.3f})")
            ttfts.append(s_ms[0])
            dec = s_ms[1:] if len(s_ms) > 1 else [0.0]
            tpots.extend(dec)
            e2es.append(sum(s_ms))

        med_tpot = statistics.median(tpots) if tpots else 0.0
        case_results[c["name"]] = {
            "input_len": c["input_len"],
            "output_len": c["output_len"],
            "generated_len": len(first_toks),
            "ttft_median_ms": round(statistics.median(ttfts), 3),
            "ttft_p95_ms": round(percentile(ttfts, 0.95), 3),
            "tpot_median_ms": round(med_tpot, 3),
            "tpot_p95_ms": round(percentile(tpots, 0.95), 3),
            "decode_tok_per_s": round(1000.0 / med_tpot, 2) if med_tpot > 0 else 0.0,
            "e2e_median_ms": round(statistics.median(e2es), 3),
            "sample_text": first_text[:140],
        }
        captured_tokens[c["name"]] = {"prompt_ids": pids, "output_ids": first_toks}

        if oracle_tokens and c["name"] in oracle_tokens:
            ref = oracle_tokens[c["name"]]["output_ids"]
            n_cmp = max(len(ref), len(first_toks), 1)
            matches = sum(1 for a, b in zip(ref, first_toks) if a == b)
            ratio = round(matches / n_cmp, 4)
            token_match_ratios[c["name"]] = ratio
            if c["name"] == boundary["name"] and contract["correctness_gate"]["require_boundary_exact_match"]:
                if first_toks != ref:
                    corr_errors.append(f"Boundary case {c['name']} token mismatch (ratio={ratio})")
            elif ratio < contract["correctness_gate"]["require_exact_greedy_token_match_ratio"]:
                corr_errors.append(f"Case {c['name']} match ratio {ratio} < required")

    # Standing broken control
    bad_ids = [1] * cases[0]["input_len"]
    _, bad_toks, _ = run_single(engine, bad_ids, cases[0]["output_len"], "broken-ctrl", SamplingParams, InferenceRequest, torch)
    ref0 = (oracle_tokens or captured_tokens)[cases[0]["name"]]["output_ids"]
    bad_match = sum(1 for a, b in zip(ref0, bad_toks) if a == b) / max(len(ref0), 1)
    broken_caught = bad_match < 0.98
    if not broken_caught:
        corr_errors.append(f"Standing broken control NOT caught (match={bad_match})")

    perf_detail = {}
    if do_profiler:
        med_ids = captured_tokens["med_128_32"]["prompt_ids"]
        pr = cProfile.Profile()
        pr.enable()
        run_single(engine, med_ids, 32, "cprof", SamplingParams, InferenceRequest, torch)
        pr.disable()
        ps = pstats.Stats(pr)
        hotspots = []
        for (fn, ln, func), (cc, nc, tt, ct, _) in sorted(ps.stats.items(), key=lambda kv: kv[1][2], reverse=True)[:15]:
            hotspots.append({
                "file": fn[-70:],
                "line": ln,
                "func": func,
                "calls": nc,
                "self_ms": round(tt * 1000.0, 3),
                "cum_ms": round(ct * 1000.0, 3),
            })
        perf_detail["cprofile_top15_self"] = hotspots

        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False,
        ) as tp:
            run_single(engine, med_ids, 16, "tprof", SamplingParams, InferenceRequest, torch)
        ka = tp.key_averages()
        cuda_events = []
        total_cpu_ms = 0.0
        total_cuda_ms = 0.0
        total_cuda_launches = 0
        for ev in ka:
            c_ms = getattr(ev, "self_cpu_time_total", 0.0) / 1000.0
            d_ms = getattr(ev, "self_device_time_total", getattr(ev, "self_cuda_time_total", 0.0)) / 1000.0
            total_cpu_ms += c_ms
            total_cuda_ms += d_ms
            if d_ms > 0:
                total_cuda_launches += ev.count
                cuda_events.append({
                    "name": ev.key[:80],
                    "count": ev.count,
                    "self_cuda_ms": round(d_ms, 3),
                    "self_cpu_ms": round(c_ms, 3),
                })
        cuda_events.sort(key=lambda x: x["self_cuda_ms"], reverse=True)
        perf_detail["torch_profiler_16tok"] = {
            "total_self_cpu_ms": round(total_cpu_ms, 3),
            "total_self_cuda_ms": round(total_cuda_ms, 3),
            "total_cuda_event_calls": total_cuda_launches,
            "top10_cuda_events": cuda_events[:10],
        }

    free_b, total_b = torch.cuda.mem_get_info()
    gpu_used_mb = round((total_b - free_b) / (1024 * 1024), 2)
    mem = {
        "gpu_allocated_peak_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
        "gpu_reserved_peak_mb": gpu_used_mb,
        "gpu_device_used_mb": gpu_used_mb,
        "host_rss_peak_mb": round(proc.memory_info().rss / (1024 * 1024), 2),
    }
    try:
        llm.close()
    except Exception:
        pass

    return {
        "load_s": load_s,
        "memory": mem,
        "cases": case_results,
        "correctness": {
            "passed": len(corr_errors) == 0,
            "token_match_ratios": token_match_ratios,
            "standing_broken_control": {"match_ratio": round(bad_match, 4), "caught": broken_caught},
            "errors": corr_errors,
        },
        "perf_detail": perf_detail,
        "captured_tokens": captured_tokens,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--contract", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--oracle", default=None)
    ap.add_argument("--enable-graph", action="store_true")
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--no-profiler", action="store_true")
    args = ap.parse_args()

    contract = json.loads(Path(args.contract).read_text(encoding="utf-8"))
    oracle = json.loads(Path(args.oracle).read_text(encoding="utf-8")) if args.oracle else None
    res = profile_once(
        model_path=args.model_dir,
        contract=contract,
        enable_graph=args.enable_graph,
        repeats=args.repeats,
        do_profiler=not args.no_profiler,
        oracle_tokens=oracle,
    )
    if args.oracle:
        res.pop("captured_tokens", None)
    Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[profile_once] Done -> {args.out} (correctness={res['correctness']['passed']})")


if __name__ == "__main__":
    main()
