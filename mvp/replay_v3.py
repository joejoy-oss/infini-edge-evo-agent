#!/usr/bin/env python3
"""
replay_v3.py: Independent standalone audit & replay verifier for InfiniEvo v3.

Explicitly separates:
  1. `integrity_verified`: standalone cryptographic verification relative to --runs-dir:
     - Non-empty ledger.jsonl and agent_memory.jsonl with exact round alignment
     - Hash chains of ledger.jsonl and agent_memory.jsonl
     - Frozen contract_snapshot.json, aa_calibration.json, static_facts_trace.jsonl
       (+ archived static_facts_trace_results/*.json)
     - Per-round research_plan.json, tool_trace.jsonl (+ every archived tool_trace_results/*.json),
       proposal.json, patch_sha256, eval_result.json, round_status.json, and EVERY prompt/reply file
     - Trace-to-patch binding: every edited file in a non-empty proposal MUST have a
       successful read_ranges entry in that round's tool_trace.jsonl
     - Prompt hygiene scan: confirms zero external --focus-hint / --files directives
  2. `experiment_replayed` (optional --re-eval-round N): reconstructs exact accumulated
     accepted_patches from all WIN rounds < N, re-submits round N to Modal L4 symmetric
     paired A/B evaluator, and exits with code 1 if replay_verdict != orig_verdict.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS_DIR = REPO_ROOT / "runs_v3"
EXPECTED_MODE = "controller_constrained_zero_hint_loop"
FORBIDDEN_PROMPT_MARKERS = [
    r"--focus-hint",
    r"--files\s+\S",
    r"HUMAN_FOCUS_HINT",
    r"EXTERNAL_FILES_LIST",
]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_chain(jsonl_path: Path, label: str) -> tuple[bool, list, list]:
    if not jsonl_path.exists():
        return False, [f"Missing {label}: {jsonl_path}"], []
    entries = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    errors = []
    prev = "GENESIS"
    for idx, e in enumerate(entries):
        if e.get("prev_entry_sha256") != prev:
            errors.append(f"{label}[{idx}] prev_entry_sha256 mismatch")
        check = dict(e)
        got = check.pop("entry_sha256", None)
        exp = sha256_text(json.dumps(check, sort_keys=True, ensure_ascii=False))
        if got != exp:
            errors.append(f"{label}[{idx}] entry_sha256 tampered ({got} != {exp})")
        prev = got
    return len(errors) == 0, errors, entries


def verify_trace_results(trace_path: Path, label: str) -> tuple[list, list]:
    """Verify every accepted query entry in a tool_trace jsonl has matching archived JSON result."""
    errors = []
    entries = []
    if not trace_path.exists():
        return [f"{label}: missing trace file {trace_path.name}"], entries
    for idx, line in enumerate(trace_path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        rec = json.loads(line)
        entries.append(rec)
        if not rec.get("budget_blocked"):
            rf = rec.get("result_file")
            if not rf:
                errors.append(f"{label}[{idx}]: missing archived result_file")
            else:
                rp = trace_path.parent / rf
                if not rp.exists():
                    errors.append(f"{label}[{idx}]: archived result_file missing ({rf})")
                elif sha256_file(rp) != rec.get("output_sha256"):
                    errors.append(f"{label}[{idx}]: archived result_file SHA256 mismatch ({rf})")
    return errors, entries


def main():
    ap = argparse.ArgumentParser(description="Standalone audit & replay verifier for InfiniEvo v3")
    ap.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    ap.add_argument("--re-eval-round", type=int, default=None, help="Optionally replay round N on Modal L4")
    args = ap.parse_args()

    rdir = Path(args.runs_dir).resolve()
    ok_l, errs_l, ledger = verify_chain(rdir / "ledger.jsonl", "ledger.jsonl")
    ok_m, errs_m, mem = verify_chain(rdir / "agent_memory.jsonl", "agent_memory.jsonl")
    errors = list(errs_l) + list(errs_m)

    # P0-6: Reject empty logs and verify exact round alignment between ledger and memory
    if len(ledger) == 0:
        errors.append("ledger.jsonl is empty; at least 1 recorded episode is required")
    if [e.get("round") for e in ledger] != [m.get("round") for m in mem]:
        errors.append(
            f"Round mismatch between ledger ({[e.get('round') for e in ledger]}) and agent_memory ({[m.get('round') for m in mem]})"
        )

    contract_snap = rdir / "contract_snapshot.json"
    aa_path = rdir / "aa_calibration.json"
    static_trace = rdir / "static_facts_trace.jsonl"
    if not contract_snap.exists():
        errors.append("Missing frozen contract_snapshot.json in runs_dir")
    if not aa_path.exists():
        errors.append("Missing aa_calibration.json in runs_dir")

    contract_sha_actual = sha256_file(contract_snap) if contract_snap.exists() else None
    aa_sha_actual = sha256_file(aa_path) if aa_path.exists() else None
    static_sha_actual = sha256_file(static_trace) if static_trace.exists() else None
    if static_trace.exists():
        sf_errs, _ = verify_trace_results(static_trace, "static_facts_trace.jsonl")
        errors.extend(sf_errs)

    for e in ledger:
        ep = e.get("episode_id", f"round_{e.get('round')}")
        rnum = e.get("round", -1)
        r_sub = rdir / f"round_{rnum:02d}"

        if e.get("autonomy_mode") != EXPECTED_MODE or e.get("manual_intervention") is not False:
            errors.append(f"{ep}: autonomy_mode ({e.get('autonomy_mode')}) or manual_intervention violation")
        ci = e.get("controller_inputs", {})
        if ci.get("external_focus_hint") is not None or ci.get("external_files_list") is not None:
            errors.append(f"{ep}: external hint/files detected in controller_inputs")

        if contract_sha_actual and e.get("contract_sha256") != contract_sha_actual:
            errors.append(f"{ep}: contract_sha256 mismatch vs contract_snapshot.json")
        if aa_sha_actual and e.get("aa_calibration_sha256") != aa_sha_actual:
            errors.append(f"{ep}: aa_calibration_sha256 mismatch vs aa_calibration.json")
        if rnum > 0:
            if not static_sha_actual or e.get("static_facts_trace_sha256") != static_sha_actual:
                errors.append(f"{ep}: static_facts_trace_sha256 missing or mismatch")

        # Verify proposal, eval_result, round_status strictly relative to rdir
        prop_p = rdir / e.get("proposal_path", f"round_{rnum:02d}/proposal.json")
        eval_p = rdir / e.get("eval_result_path", f"round_{rnum:02d}/eval_result.json")
        stat_p = rdir / e.get("round_status_path", f"round_{rnum:02d}/round_status.json")

        pobj = None
        if not prop_p.exists():
            errors.append(f"{ep}: missing proposal {prop_p.name}")
        else:
            if sha256_file(prop_p) != e.get("proposal_sha256"):
                errors.append(f"{ep}: proposal_sha256 mismatch")
            pobj = json.loads(prop_p.read_text(encoding="utf-8"))
            patches = pobj.get("spec", {}).get("patches", [])
            if patches:
                calc_p = sha256_text(json.dumps(patches, sort_keys=True))
                if calc_p != e.get("patch_sha256"):
                    errors.append(f"{ep}: patch_sha256 mismatch")

        if not eval_p.exists():
            errors.append(f"{ep}: missing eval_result.json")
        elif sha256_file(eval_p) != e.get("eval_result_sha256"):
            errors.append(f"{ep}: eval_result_sha256 mismatch")

        if not stat_p.exists():
            errors.append(f"{ep}: missing round_status.json")
        elif sha256_file(stat_p) != e.get("round_status_sha256"):
            errors.append(f"{ep}: round_status_sha256 mismatch")

        # Verify prompts, replies, and Codex JSONL isolation logs (P0-6 & P0-7)
        if r_sub.exists():
            for kind, key in (("prompt_*.txt", "prompt_hashes"), ("reply_*.txt", "reply_hashes"), ("codex_*.jsonl", "codex_log_hashes")):
                actual_files = {p.name: sha256_file(p) for p in sorted(r_sub.glob(kind))}
                recorded = e.get(key, {})
                if actual_files != recorded:
                    errors.append(f"{ep}: {key} mismatch (disk={sorted(actual_files.keys())} vs ledger={sorted(recorded.keys())})")
                if kind == "prompt_*.txt":
                    for fname in actual_files:
                        ptxt = (r_sub / fname).read_text(encoding="utf-8")
                        for pat in FORBIDDEN_PROMPT_MARKERS:
                            if re.search(pat, ptxt):
                                errors.append(f"{ep}: forbidden external hint pattern '{pat}' found in {fname}")
                if kind == "codex_*.jsonl":
                    allowed_top = {
                        "thread.started",
                        "turn.started",
                        "turn.completed",
                        "item.started",
                        "item.updated",
                        "item.completed",
                    }
                    allowed_item = {"agent_message", "reasoning"}
                    for fname in actual_files:
                        saw_turn = False
                        for lno, line in enumerate((r_sub / fname).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                            s = line.strip()
                            if not s:
                                continue
                            try:
                                ev = json.loads(s)
                            except Exception as je:
                                errors.append(f"{ep}: non-JSON/malformed line in {fname}:{lno} ({je})")
                                continue
                            if not isinstance(ev, dict):
                                errors.append(f"{ep}: non-object JSON line in {fname}:{lno}")
                                continue
                            et = str(ev.get("type", ""))
                            if et not in allowed_top:
                                errors.append(f"{ep}: disallowed top-level Codex event '{et}' detected in {fname}:{lno}")
                                continue
                            if et == "turn.completed":
                                saw_turn = True
                            if et.startswith("item."):
                                itype = str((ev.get("item") or {}).get("type", ""))
                                if itype not in allowed_item:
                                    errors.append(f"{ep}: side-channel Codex tool call '{itype}' detected in {fname}:{lno}")
                        if not saw_turn and e.get("verdict") != "INFRA_ERROR":
                            errors.append(f"{ep}: {fname} missing turn.completed event")
            if rnum > 0 and e.get("verdict") != "INFRA_ERROR":
                if len(e.get("codex_log_hashes", {})) != len(e.get("prompt_hashes", {})) or len(e.get("codex_log_hashes", {})) == 0:
                    errors.append(f"{ep}: missing Codex --json isolation event logs for prompts")

        # Verify tool_trace, research_plan, and trace-to-patch binding for real autonomous rounds
        if rnum > 0 and e.get("verdict") != "INFRA_ERROR":
            trace_p = r_sub / "tool_trace.jsonl"
            rp_p = r_sub / "research_plan.json"
            if e.get("tool_trace_sha256"):
                if not trace_p.exists() or sha256_file(trace_p) != e["tool_trace_sha256"]:
                    errors.append(f"{ep}: tool_trace_sha256 mismatch")
                t_errs, t_entries = verify_trace_results(trace_p, f"{ep}/tool_trace.jsonl")
                errors.extend(t_errs)
            else:
                t_entries = []

            patches = (pobj or {}).get("spec", {}).get("patches", [])
            if patches:
                if not rp_p.exists() or sha256_file(rp_p) != e.get("research_plan_sha256"):
                    errors.append(f"{ep}: non-empty proposal missing valid research_plan.json / SHA256")
                if not trace_p.exists() or not e.get("tool_trace_sha256"):
                    errors.append(f"{ep}: non-empty proposal missing tool_trace.jsonl")
                read_files = {
                    str(te.get("params", {}).get("file", "")).lstrip("./")
                    for te in t_entries
                    if te.get("ok") and not te.get("budget_blocked") and te.get("action") == "read_ranges"
                }
                for p in patches:
                    pf = str(p.get("file", "")).lstrip("./")
                    if pf not in read_files:
                        errors.append(f"{ep}: edited file '{pf}' has no matching successful read_ranges in tool_trace.jsonl")

    status = "integrity_verified" if not errors else "INTEGRITY_FAILED"
    print(f"[replay_v3] Status={status} | runs_dir={rdir} | ledger_episodes={len(ledger)} | memory_entries={len(mem)}")
    for e in ledger:
        pd = e.get("scorecard", {}).get("paired_delta_pct", {})
        bu = e.get("budget_used", {})
        print(
            f"  - {e['episode_id']}: mode={e['autonomy_mode']} | verdict={e['verdict']} "
            f"| queries_acc={bu.get('queries_accepted', bu.get('queries_used', 0))} blk={bu.get('queries_blocked', 0)} "
            f"| files={e.get('touched_files')} | TPOT_med={pd.get('tpot_median_improve_pct')}% TTFT_med={pd.get('ttft_median_improve_pct')}%"
        )
    if errors:
        print("ERRORS:")
        for er in errors:
            print("  *", er)
        sys.exit(1)

    if args.re_eval_round is not None:
        target = next((e for e in ledger if e["round"] == args.re_eval_round), None)
        if not target:
            sys.exit(f"Round {args.re_eval_round} not found in ledger")
        contract = json.loads(contract_snap.read_text(encoding="utf-8"))
        prop = json.loads((rdir / target["proposal_path"]).read_text(encoding="utf-8"))

        # P0-6: Reconstruct exact accumulated accepted_patches from all WIN rounds < N
        prior_accepted = []
        for prev_e in sorted(ledger, key=lambda x: x["round"]):
            if 0 < prev_e["round"] < args.re_eval_round and prev_e.get("verdict") == "WIN":
                prev_prop = json.loads((rdir / prev_e["proposal_path"]).read_text(encoding="utf-8"))
                prior_accepted.extend(prev_prop.get("spec", {}).get("patches", []))

        os.environ["MODAL_PROFILE"] = contract["target"].get("modal_profile", "modal2")
        import modal

        fn = modal.Function.from_name("infinievo-v3-l4", "eval_on_l4")
        re_res = fn.remote(contract=contract, mode="paired_ab", proposal=prop, accepted_patches=prior_accepted)
        re_verdict = re_res.get("verdict")
        matched = re_verdict == target["verdict"]
        print(
            f"[replay_v3] Status={'experiment_replayed' if matched else 'REPLAY_VERDICT_MISMATCH'} "
            f"| round={args.re_eval_round} | prior_accepted_patches={len(prior_accepted)} "
            f"| orig_verdict={target['verdict']} | replay_verdict={re_verdict} "
            f"| replay_delta={re_res.get('scorecard', {}).get('paired_delta_pct')}"
        )
        if not matched:
            sys.exit(1)


if __name__ == "__main__":
    main()
