#!/usr/bin/env python3
"""
record_run.py: Append a hash-chained, fully auditable episode entry to runs/ledger.jsonl
and regenerate runs/scorecard.md with Before vs After numerical Perf tables.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CONTRACT_PATH, REPO_ROOT, sha256_file, sha256_text


def read_ledger(ledger_path: Path):
    if not ledger_path.exists():
        return []
    return [json.loads(l) for l in ledger_path.read_text(encoding="utf-8").splitlines() if l.strip()]


def render_scorecard_md(entries: list, out_md: Path):
    lines = [
        "# InfiniEvo MVP 演化审计与 Before/After 性能记分板",
        "",
        "> 代理验证声明：所有 Kaggle Tesla T4 + Qwen2.5-0.5B-Instruct 数据均为 `proxy_only`，仅用于验证自主优化闭环与端到端数值门禁，不冒充最终边端成绩。",
        "",
        "| Round | Verdict | Model | Target Hotspot | TTFT Before->After (Δ%) | TPOT Before->After (Δ%) | Tok/s Before->After | VRAM Resv MB (Δ%) | RSS MB (Δ%) | Correctness |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for e in entries:
        sc = e.get("scorecard", {})
        b = sc.get("before", {})
        a = sc.get("after", {})
        d = sc.get("conservative_delta_pct", {})
        corr = "PASS" if e.get("correctness", {}).get("passed") else "FAIL"
        ttft_s = f"{b.get('ttft_avg_ms', '-')} -> {a.get('ttft_avg_ms', '-')} ({d.get('ttft_improve_pct', '-')}%)"
        tpot_s = f"{b.get('tpot_avg_ms', '-')} -> {a.get('tpot_avg_ms', '-')} ({d.get('tpot_improve_pct', '-')}%)"
        tps_s = f"{b.get('decode_tps_avg', '-')} -> {a.get('decode_tps_avg', '-')}"
        vram_s = f"{b.get('gpu_reserved_peak_mb', '-')} -> {a.get('gpu_reserved_peak_mb', '-')} ({d.get('vram_increase_pct', '-')}%)"
        rss_s = f"{b.get('host_rss_peak_mb', '-')} -> {a.get('host_rss_peak_mb', '-')} ({d.get('rss_increase_pct', '-')}%)"
        lines.append(
            f"| R{e.get('round')} | {e.get('verdict')} | `{e.get('model')}` | `{e.get('target_hotspot', '')[:36]}` | {ttft_s} | {tpot_s} | {tps_s} | {vram_s} | {rss_s} | {corr} |"
        )
    lines.append("")
    for e in entries:
        lines.append(f"## Round {e.get('round')} — {e.get('verdict')}")
        lines.append(f"- Timestamp: `{e.get('timestamp')}` | Entry SHA256: `{e.get('entry_sha256', '')[:16]}`")
        lines.append(f"- Hypothesis: {e.get('hypothesis')}")
        lines.append(f"- Touched files: `{e.get('touched_files')}` | Patch SHA256: `{e.get('patch_sha256', '')[:16]}`")
        lines.append(f"- Reasons: {'; '.join(e.get('reasons', []))}")
        if e.get("kaggle_url"):
            lines.append(f"- Kaggle run: {e.get('kaggle_url')}")
        lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proposal", required=True)
    ap.add_argument("--eval-result", required=True)
    ap.add_argument("--kaggle-url", default="")
    ap.add_argument("--ledger", default=str(REPO_ROOT / "runs/ledger.jsonl"))
    args = ap.parse_args()

    prop = json.loads(Path(args.proposal).read_text(encoding="utf-8"))
    ev = json.loads(Path(args.eval_result).read_text(encoding="utf-8"))
    ledger_path = Path(args.ledger)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)

    existing = read_ledger(ledger_path)
    prev_hash = existing[-1]["entry_sha256"] if existing else "GENESIS"

    entry = {
        "episode_id": f"ep-{len(existing)+1:03d}-r{prop['round']}",
        "round": prop["round"],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "proxy_only": True,
        "contract_sha256": sha256_file(CONTRACT_PATH),
        "prev_entry_sha256": prev_hash,
        "model": prop["model"],
        "prompt_sha256": prop["prompt_sha256"],
        "input_file_sha256": prop["input_file_sha256"],
        "patch_sha256": prop["patch_sha256"],
        "hypothesis": prop["spec"].get("hypothesis"),
        "target_hotspot": prop["spec"].get("target_hotspot"),
        "expected_effect": prop["spec"].get("expected_effect"),
        "touched_files": [p["file"] for p in prop["spec"].get("patches", [])],
        "proposal_path": str(Path(args.proposal).resolve().relative_to(REPO_ROOT)),
        "eval_result_path": str(Path(args.eval_result).resolve().relative_to(REPO_ROOT)),
        "kaggle_url": args.kaggle_url,
        "build": ev.get("build", {}),
        "correctness": ev.get("correctness", {}),
        "verdict": ev.get("verdict", "REJECT"),
        "reasons": ev.get("reasons", []),
        "scorecard": ev.get("scorecard", {}),
        "perf_micro_before_after": ev.get("perf_micro_before_after", {}),
    }
    entry["entry_sha256"] = sha256_text(json.dumps(entry, sort_keys=True, ensure_ascii=False))

    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    all_entries = existing + [entry]
    render_scorecard_md(all_entries, ledger_path.parent / "scorecard.md")
    print(f"[record_run] Appended {entry['episode_id']} ({entry['verdict']}) -> {ledger_path}")


if __name__ == "__main__":
    main()
