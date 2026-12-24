#!/usr/bin/env python3
"""
replay_v4.py: Independent standalone integrity & replay verifier for InfiniEvo v4 Two-Loop runs.
Verifies:
  1. ledger.jsonl & agent_memory.jsonl hash chains and round alignment
  2. contract_snapshot.json, aa_calibration.json, roofline_diag.json SHA256
  3. Per-round tool_trace.jsonl (+ every inner_kernels/iter_XX.cuh & tool_trace_results/q_XXX.json),
     proposal.json, eval_result.json, round_status.json, prompts, replies, and strict zero-tool codex_*.jsonl
  4. Promoted source SHA256 matches outer build device_source_sha256 (source-only handoff!)
  5. Optional `--re-eval-round N`: independently replays round N on Modal L4 AB/BA and checks verdict match.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS_DIR = REPO_ROOT / "runs_v4"
ALLOWED_TOP = {"thread.started", "turn.started", "turn.completed", "item.started", "item.updated", "item.completed"}
ALLOWED_ITEM = {"agent_message", "reasoning"}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_chain(path: Path, label: str):
    if not path.exists():
        return [f"Missing {label}"], []
    entries = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    errs = []
    prev = "GENESIS"
    for i, e in enumerate(entries):
        if e.get("prev_entry_sha256") != prev:
            errs.append(f"{label}[{i}] prev_entry_sha256 mismatch")
        c = dict(e)
        got = c.pop("entry_sha256", None)
        exp = sha256_text(json.dumps(c, sort_keys=True, ensure_ascii=False))
        if got != exp:
            errs.append(f"{label}[{i}] entry_sha256 tampered")
        prev = got
    return errs, entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    ap.add_argument("--re-eval-round", type=int, default=None)
    args = ap.parse_args()

    rdir = Path(args.runs_dir).resolve()
    errs_l, ledger = verify_chain(rdir / "ledger.jsonl", "ledger.jsonl")
    errs_m, mem = verify_chain(rdir / "agent_memory.jsonl", "agent_memory.jsonl")
    errors = list(errs_l) + list(errs_m)

    if not ledger:
        errors.append("ledger.jsonl is empty")
    if [e.get("round") for e in ledger] != [m.get("round") for m in mem]:
        errors.append("Round mismatch between ledger and agent_memory")

    c_snap = rdir / "contract_snapshot.json"
    aa_p = rdir / "aa_calibration.json"
    rf_p = rdir / "roofline_diag.json"
    fs_p = rdir / "whole_engine_factsheet.json"
    c_sha = sha256_file(c_snap) if c_snap.exists() else None
    aa_sha = sha256_file(aa_p) if aa_p.exists() else None
    rf_sha = sha256_file(rf_p) if rf_p.exists() else None
    fs_sha = sha256_file(fs_p) if fs_p.exists() else None

    for e in ledger:
        ep = e.get("episode_id")
        rn = e.get("round", -1)
        rsub = rdir / f"round_{rn:02d}"
        if e.get("autonomy_mode") != "two_loop_zero_hint_rd_agent" or e.get("manual_intervention") is not False:
            errors.append(f"{ep}: autonomy_mode/manual_intervention violation")
        if not c_sha or e.get("contract_sha256") != c_sha:
            errors.append(f"{ep}: contract_sha256 mismatch")
        if not aa_sha or e.get("aa_calibration_sha256") != aa_sha:
            errors.append(f"{ep}: aa_calibration_sha256 mismatch")
        if e.get("whole_engine_factsheet_sha256"):
            if not fs_sha or e.get("whole_engine_factsheet_sha256") != fs_sha:
                errors.append(f"{ep}: whole_engine_factsheet_sha256 mismatch")
        elif not rf_sha or e.get("roofline_diag_sha256") != rf_sha:
            errors.append(f"{ep}: roofline_diag_sha256 mismatch")

        if e.get("research_plan_sha256"):
            rp_fp = rdir / e["research_plan_path"]
            if not rp_fp.exists() or sha256_file(rp_fp) != e.get("research_plan_sha256"):
                errors.append(f"{ep}: research_plan_sha256 missing or mismatch")

        # Verify evolution_archive.json, manual_interventions.jsonl, input_memory_snapshot, tool_versions, spend_ledger when present
        if e.get("evolution_archive_sha256"):
            arch_fp = rdir / "evolution_archive.json"
            if not arch_fp.exists():
                errors.append(f"{ep}: evolution_archive.json missing")
            elif e == ledger[-1] and sha256_file(arch_fp) != e.get("evolution_archive_sha256"):
                errors.append(f"{ep}: final evolution_archive_sha256 mismatch")
        if e.get("manual_interventions_sha256"):
            mi_fp = rdir / e.get("manual_interventions_path", "manual_interventions.jsonl")
            if not mi_fp.exists() or sha256_file(mi_fp) != e.get("manual_interventions_sha256"):
                errors.append(f"{ep}: manual_interventions_sha256 mismatch")
            else:
                mi_cnt = len([l for l in mi_fp.read_text(encoding="utf-8").splitlines() if l.strip()])
                if bool(e.get("manual_intervention")) != (mi_cnt > 0):
                    errors.append(f"{ep}: manual_intervention flag mismatches manual_interventions.jsonl")
        if e.get("input_memory_snapshot_sha256"):
            ms_fp = rdir / e["input_memory_snapshot_path"]
            if not ms_fp.exists() or sha256_file(ms_fp) != e.get("input_memory_snapshot_sha256"):
                errors.append(f"{ep}: input_memory_snapshot_sha256 mismatch")
        if e.get("spend_ledger_sha256"):
            sl_fp = rdir / e.get("spend_ledger_path", "spend_ledger.json")
            if not sl_fp.exists():
                errors.append(f"{ep}: spend_ledger.json missing")
            elif e == ledger[-1] and sha256_file(sl_fp) != e.get("spend_ledger_sha256"):
                errors.append(f"{ep}: final spend_ledger_sha256 mismatch")

        for rel_k, sha_k in (("proposal_path", "proposal_sha256"), ("eval_result_path", "eval_result_sha256"), ("round_status_path", "round_status_sha256")):
            fp = rdir / e[rel_k]
            if not fp.exists() or sha256_file(fp) != e.get(sha_k):
                errors.append(f"{ep}: {sha_k} missing or mismatch")

        # Verify tool_trace + archived kernel sources / repo_query results
        tp = rsub / "tool_trace.jsonl"
        if e.get("tool_trace_sha256"):
            if not tp.exists() or sha256_file(tp) != e["tool_trace_sha256"]:
                errors.append(f"{ep}: tool_trace_sha256 mismatch")
            else:
                for idx, line in enumerate(tp.read_text(encoding="utf-8").splitlines()):
                    if not line.strip(): continue
                    tr = json.loads(line)
                    if tr.get("kernel_file"):
                        kf = rsub / tr["kernel_file"]
                        expected_fsha = tr.get("kernel_file_sha256") or tr.get("source_sha256")
                        if not kf.exists() or sha256_file(kf) != expected_fsha:
                            errors.append(f"{ep}: inner kernel SHA mismatch {tr['kernel_file']}")
                    if tr.get("result_file"):
                        rf = rsub / tr["result_file"]
                        if not rf.exists() or sha256_file(rf) != tr["output_sha256"]:
                            errors.append(f"{ep}: tool result SHA mismatch {tr['result_file']}")

        # Verify source-only handoff between proposal and outer eval build
        pobj = json.loads((rdir / e["proposal_path"]).read_text(encoding="utf-8"))
        eobj = json.loads((rdir / e["eval_result_path"]).read_text(encoding="utf-8"))
        if pobj.get("promoted") and eobj.get("build", {}).get("device_source_sha256"):
            if pobj.get("source_sha256") != eobj["build"]["device_source_sha256"]:
                errors.append(f"{ep}: promoted source SHA != outer build device_source_sha256")

        # Verify zero-tool Codex JSONL isolation
        for glob_p, key in (("prompt_*.txt", "prompt_hashes"), ("reply_*.txt", "reply_hashes"), ("codex_*.jsonl", "codex_log_hashes")):
            actual = {p.name: sha256_file(p) for p in sorted(rsub.glob(glob_p))}
            if actual != e.get(key, {}):
                errors.append(f"{ep}: {key} mismatch")
            if glob_p == "codex_*.jsonl":
                for fname in actual:
                    saw_turn = False
                    for lno, line in enumerate((rsub / fname).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                        s = line.strip()
                        if not s: continue
                        try:
                            ev = json.loads(s)
                        except Exception as je:
                            errors.append(f"{ep}: non-JSON in {fname}:{lno} ({je})")
                            continue
                        et = str(ev.get("type", ""))
                        if et not in ALLOWED_TOP:
                            errors.append(f"{ep}: disallowed Codex top event '{et}' in {fname}:{lno}")
                        if et == "turn.completed":
                            saw_turn = True
                        if et.startswith("item."):
                            it = str((ev.get("item") or {}).get("type", ""))
                            if it not in ALLOWED_ITEM:
                                errors.append(f"{ep}: side-channel Codex tool '{it}' in {fname}:{lno}")
                    if not saw_turn and e.get("verdict") != "INFRA_ERROR":
                        errors.append(f"{ep}: {fname} missing turn.completed")

    status = "integrity_verified" if not errors else "INTEGRITY_FAILED"
    print(f"[replay_v4] Status={status} | runs_dir={rdir} | episodes={len(ledger)}")
    for e in ledger:
        pd = e.get("scorecard", {}).get("paired_delta_pct", {})
        ch = e.get("chosen_channel", "gemv_two_loop")
        dirs = e.get("chosen_directions", ["compute_kernel"])
        print(
            f"  - {e['episode_id']}: verdict={e['verdict']} | dir={dirs} ch={ch} | inner={e.get('inner_passed')}/{e.get('inner_total')} (best={e.get('best_inner_speedup')}x) "
            f"| TPOT={pd.get('tpot_median_improve_pct')}% | ConcTPS={pd.get('concurrent_tps_median_improve_pct')}%"
        )
    if errors:
        for er in errors:
            print("  *", er)
        sys.exit(1)

    if args.re_eval_round is not None:
        target = next((e for e in ledger if e["round"] == args.re_eval_round), None)
        if not target:
            sys.exit(f"Round {args.re_eval_round} not found")
        contract = json.loads(c_snap.read_text(encoding="utf-8"))
        prop = json.loads((rdir / target["proposal_path"]).read_text(encoding="utf-8"))
        os.environ["MODAL_PROFILE"] = contract["target"].get("modal_profile", "modal2")
        import modal
        fn = modal.Function.from_name(contract["target"].get("modal_app", "infinievo-v4-l4"), "eval_v4_e2e_l4")
        if prop.get("chosen_channel") == "source_patch":
            re_res = fn.remote(contract=contract, mode="paired_ab", source_patch={"patches": prop["spec"]["patches"]})
        elif prop.get("spec", {}).get("variants"):
            re_res = fn.remote(contract=contract, mode="paired_ab", candidate_kernel={"variants": prop["spec"]["variants"]})
        else:
            re_res = fn.remote(contract=contract, mode="paired_ab", candidate_kernel={"device_source": prop["spec"]["device_source"], "launch_params": prop["spec"]["launch_params"]})
        matched = re_res.get("verdict") == target["verdict"]
        print(f"[replay_v4] Status={'experiment_replayed' if matched else 'REPLAY_VERDICT_MISMATCH'} | round={args.re_eval_round} | orig={target['verdict']} | replay={re_res.get('verdict')} | delta={re_res.get('scorecard', {}).get('paired_delta_pct')}")
        if not matched:
            sys.exit(1)


if __name__ == "__main__":
    main()
