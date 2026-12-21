#!/usr/bin/env python3
"""
run_round.py: End-to-end single-round decoupled controller.
1. Invokes propose_patch.py (Codex gpt-6.2-sol, read-only sandbox) on real measured Perf data.
2. Generates and pushes Kaggle T4 same-session Before/After evaluation kernel.
3. Polls until COMPLETE/ERROR and downloads ONLY lightweight JSON & log outputs (disk-safe).
4. Records hash-chained episode in runs/ledger.jsonl & updates accepted_patches.json on WIN.
5. Runs replay.py integrity verification.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO_ROOT
from kaggle_eval_driver import EVAL_KERNEL_SLUG, generate_eval_kernel, push_and_wait


def download_lightweight_kaggle_output(slug: str, dst_dir: Path):
    dst_dir.mkdir(parents=True, exist_ok=True)
    # Kaggle eval kernel only writes eval_result.json (~20 KB) + log (~50 KB)
    subprocess.run(
        ["kaggle", "kernels", "output", slug, "-p", str(dst_dir)],
        check=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--baseline-perf", required=True)
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--enable-graph", action="store_true")
    ap.add_argument("--skip-push", action="store_true")
    args = ap.parse_args()

    round_dir = REPO_ROOT / "runs" / f"round_{args.round:02d}"
    round_dir.mkdir(parents=True, exist_ok=True)
    accepted_path = REPO_ROOT / "runs" / "accepted_patches.json"
    accepted = json.loads(accepted_path.read_text()) if accepted_path.exists() else []

    # 1. Propose patch via Codex gpt-6.2-sol
    subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "mvp/propose_patch.py"),
            "--baseline-perf", args.baseline_perf,
            "--files", *args.files,
            "--round", str(args.round),
            "--out-dir", str(round_dir),
        ],
        check=True,
    )
    prop_path = round_dir / "proposal.json"

    # 2. Generate Kaggle eval kernel
    eval_kernel_dir = REPO_ROOT / "kaggle/eval_candidate"
    generate_eval_kernel(eval_kernel_dir, prop_path, accepted, enable_graph=args.enable_graph)
    if args.skip_push:
        print(f"[run_round] Generated {eval_kernel_dir} (--skip-push set)")
        return

    # 3. Push and wait on Kaggle T4
    status = push_and_wait(eval_kernel_dir, poll_interval_s=30, timeout_s=1800)
    out_dir = round_dir / "kaggle_out"
    download_lightweight_kaggle_output(EVAL_KERNEL_SLUG, out_dir)

    eval_res_path = out_dir / "eval_result.json"
    if status != "COMPLETE" or not eval_res_path.exists():
        # Create structured REJECT record if kernel crashed before writing eval_result.json
        log_files = list(out_dir.glob("*.log"))
        tail = log_files[0].read_text(errors="ignore")[-2500:] if log_files else f"Kaggle status={status}"
        eval_res_path.write_text(json.dumps({
            "build": {"ok": False, "stage": "kaggle_kernel_crash", "build_log": tail},
            "correctness": {"passed": False, "errors": [f"Kaggle kernel ended with status={status}"]},
            "verdict": "REJECT",
            "reasons": [f"Kaggle eval kernel failed ({status})"],
            "scorecard": {},
        }, indent=2, ensure_ascii=False))

    # 4. Record into hash-chained ledger
    subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "mvp/record_run.py"),
            "--proposal", str(prop_path),
            "--eval-result", str(eval_res_path),
            "--kaggle-url", f"https://www.kaggle.com/code/{EVAL_KERNEL_SLUG}",
        ],
        check=True,
    )

    # 5. Update accepted_patches.json if WIN
    ev = json.loads(eval_res_path.read_text(encoding="utf-8"))
    if ev.get("verdict") == "WIN":
        prop = json.loads(prop_path.read_text(encoding="utf-8"))
        accepted.extend(prop["spec"]["patches"])
        accepted_path.write_text(json.dumps(accepted, indent=2, ensure_ascii=False))
        print(f"[run_round] ROUND {args.round} WIN! Accepted patches count={len(accepted)}")
    else:
        print(f"[run_round] ROUND {args.round} {ev.get('verdict')} -> {ev.get('reasons')}")

    # 6. Verify ledger integrity via replay.py
    subprocess.run([sys.executable, str(REPO_ROOT / "mvp/replay.py")], check=True)


if __name__ == "__main__":
    main()
