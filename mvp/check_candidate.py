#!/usr/bin/env python3
"""
check_candidate.py: Protected deterministic evaluation plane.
Runs candidate in isolated subprocesses (primary timed + profiler + independent cold rerun),
compares against frozen baseline oracle & perf, and emits WIN / STOP / REJECT verdict.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import compute_before_after_and_verdict, load_contract


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--contract", required=True)
    ap.add_argument("--baseline-perf", required=True, help="JSON for the baseline config being compared")
    ap.add_argument("--oracle", required=True, help="reference_oracle.json")
    ap.add_argument("--build-result", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--enable-graph", action="store_true")
    args = ap.parse_args()

    contract = load_contract(Path(args.contract))
    build_res = json.loads(Path(args.build_result).read_text(encoding="utf-8"))
    if not build_res.get("ok"):
        out = {
            "build": build_res,
            "correctness": {"passed": False, "errors": build_res.get("errors", ["Build failed"])},
            "verdict": "REJECT",
            "reasons": ["Build failed at " + str(build_res.get("stage"))],
            "scorecard": {},
        }
        Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False))
        return

    base_perf = json.loads(Path(args.baseline_perf).read_text(encoding="utf-8"))
    profile_script = Path(__file__).resolve().parent / "profile_once.py"
    primary_out = Path(args.out).with_name("cand_primary.json")
    rerun_out = Path(args.out).with_name("cand_rerun.json")

    def invoke_profile(out_path: Path, repeats: int, do_prof: bool):
        cmd = [
            sys.executable, str(profile_script),
            "--model-dir", args.model_dir,
            "--contract", args.contract,
            "--oracle", args.oracle,
            "--out", str(out_path),
            "--repeats", str(repeats),
        ]
        if args.enable_graph:
            cmd.append("--enable-graph")
        if not do_prof:
            cmd.append("--no-profiler")
        return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    # 1. Primary isolated subprocess run (correctness + timed repeats + profiler)
    p1 = invoke_profile(primary_out, contract["workload"]["timed_repeats"], do_prof=True)
    if p1.returncode != 0 or not primary_out.exists():
        out = {
            "build": build_res,
            "correctness": {"passed": False, "errors": [f"Primary subprocess crashed rc={p1.returncode}: {(p1.stdout or '')[-1500:]}"]},
            "verdict": "REJECT",
            "reasons": ["Candidate crashed during execution"],
            "scorecard": {},
        }
        Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False))
        return

    cand_primary = json.loads(primary_out.read_text(encoding="utf-8"))
    corr = cand_primary["correctness"]

    # 2. Independent cold subprocess rerun if correctness passed
    cand_rerun = None
    if corr.get("passed"):
        p2 = invoke_profile(rerun_out, contract["workload"]["independent_rerun_repeats"], do_prof=False)
        if p2.returncode != 0 or not rerun_out.exists():
            corr = {"passed": False, "errors": [f"Independent rerun crashed rc={p2.returncode}"]}
        else:
            cand_rerun = json.loads(rerun_out.read_text(encoding="utf-8"))
            if not cand_rerun["correctness"].get("passed"):
                corr = cand_rerun["correctness"]

    verdict_obj = compute_before_after_and_verdict(base_perf, cand_primary, corr, contract, rerun_cand=cand_rerun)

    # Extract concise Before vs After micro-perf numbers
    b_tp = base_perf.get("perf_detail", {}).get("torch_profiler_16tok", {})
    c_tp = cand_primary.get("perf_detail", {}).get("torch_profiler_16tok", {})
    micro_ba = {
        "before_self_cpu_ms": b_tp.get("total_self_cpu_ms"),
        "after_self_cpu_ms": c_tp.get("total_self_cpu_ms"),
        "before_self_cuda_ms": b_tp.get("total_self_cuda_ms"),
        "after_self_cuda_ms": c_tp.get("total_self_cuda_ms"),
        "before_cuda_event_calls": b_tp.get("total_cuda_event_calls"),
        "after_cuda_event_calls": c_tp.get("total_cuda_event_calls"),
        "after_top5_cprofile": cand_primary.get("perf_detail", {}).get("cprofile_top15_self", [])[:5],
    }

    final = {
        "build": build_res,
        "correctness": corr,
        "verdict": verdict_obj["verdict"],
        "reasons": verdict_obj["reasons"],
        "scorecard": verdict_obj["scorecard"],
        "perf_micro_before_after": micro_ba,
        "cand_perf_full": cand_primary,
    }
    Path(args.out).write_text(json.dumps(final, indent=2, ensure_ascii=False))
    print(f"[check_candidate] Verdict={final['verdict']} | Reasons={final['reasons']}")


if __name__ == "__main__":
    main()
