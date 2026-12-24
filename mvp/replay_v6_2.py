#!/usr/bin/env python3
"""
replay_v6_2.py: Standalone integrity, isolation, and direction-ranking auditor for InfiniEvo v6.2 runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_verifier import verify_diagnosis_report
from evo_loop_v6 import ALLOWED_CODEX_ITEM_TYPES, ALLOWED_CODEX_TOP_TYPES, verify_codex_session_isolation
from evo_loop_v6_2 import verify_direction_ranking_table
from replay_v6 import sha256_file, verify_chain

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS_DIR = REPO_ROOT / "runs_v6_2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    args = ap.parse_args()

    rdir = Path(args.runs_dir).resolve()
    errors, ledger = verify_chain(rdir / "ledger.jsonl", "ledger.jsonl")
    if not ledger:
        errors.append("ledger.jsonl is empty")

    for e in ledger:
        ep = e.get("episode_id")
        if e.get("entry_type") == "eval_hardening_verification":
            rp = rdir / e["receipt_path"]
            if not rp.exists() or sha256_file(rp) != e.get("receipt_sha256"):
                errors.append(f"{ep}: receipt_sha256 mismatch")
            continue
        rid = e.get("run_id", -1)
        rsub = rdir / f"run_{rid:02d}"

        c_snap = rdir / e["contract_snapshot_path"]
        if not c_snap.exists() or sha256_file(c_snap) != e.get("contract_sha256"):
            errors.append(f"{ep}: contract_sha256 mismatch")
        contract = json.loads(c_snap.read_text(encoding="utf-8")) if c_snap.exists() else {}
        kb_p = (REPO_ROOT / contract.get("knowledge_base", {}).get("path", "")).resolve() if contract else None
        if not kb_p or not kb_p.exists() or sha256_file(kb_p) != e.get("kb_sha256"):
            errors.append(f"{ep}: kb_sha256 mismatch")

        st_p = rdir / e["selftest_path"]
        if not st_p.exists() or sha256_file(st_p) != e.get("selftest_sha256"):
            errors.append(f"{ep}: selftest_sha256 mismatch")
        else:
            st_obj = json.loads(st_p.read_text(encoding="utf-8"))
            if not st_obj.get("passed"):
                errors.append(f"{ep}: selftest did not pass")
            for tn in st_obj.get("selected_memory_selftest_tensors") or []:
                if any(b in str(tn).lower() for b in ("lm_head", "embed_tokens", "embed")):
                    errors.append(f"{ep}: selftest used forbidden tensor '{tn}'")

        mi_p = rdir / e.get("manual_interventions_path", "manual_interventions.jsonl")
        if not mi_p.exists():
            errors.append(f"{ep}: missing manual_interventions.jsonl")
        else:
            non_empty = [l for l in mi_p.read_text(encoding="utf-8").splitlines(keepends=True) if l.strip()]
            cnt = int(e.get("manual_interventions_count", len(non_empty)))
            prefix_sha = hashlib.sha256("".join(non_empty[:cnt]).encode("utf-8")).hexdigest()
            if prefix_sha != e.get("manual_interventions_sha256") and sha256_file(mi_p) != e.get("manual_interventions_sha256"):
                errors.append(f"{ep}: manual_interventions prefix SHA mismatch")

        for rel_k, sha_k in (
            ("input_memory_snapshot_path", "input_memory_snapshot_sha256"),
            ("spend_ledger_path", "spend_ledger_sha256"),
            ("diagnosis_report_path", "diagnosis_report_sha256"),
            ("direction_ranking_path", "direction_ranking_sha256"),
            ("rd_summary_path", "rd_summary_sha256"),
            ("run_status_path", "run_status_sha256"),
            ("tool_trace_path", "tool_trace_sha256"),
        ):
            fp = rdir / e[rel_k]
            if not fp.exists() or sha256_file(fp) != e.get(sha_k):
                errors.append(f"{ep}: {sha_k} mismatch")

        ev_dir = rsub / "evidence"
        actual_ev = {p.name: sha256_file(p) for p in sorted(ev_dir.glob("ev_*.json"))} if ev_dir.exists() else {}
        if actual_ev != e.get("evidence_hashes", {}):
            errors.append(f"{ep}: evidence_hashes mismatch")

        diag_store, diag_fresh, diag_cached = {}, set(), set()
        for fn in actual_ev:
            obj = json.loads((ev_dir / fn).read_text(encoding="utf-8"))
            if obj.get("stage") == "diag":
                diag_store[obj["evidence_id"]] = obj
                (diag_cached if obj.get("cached") else diag_fresh).add(obj["evidence_id"])
        dw = json.loads((rdir / e["diagnosis_report_path"]).read_text(encoding="utf-8"))
        if dw.get("verified") and dw.get("report"):
            ok_v, v_errs = verify_diagnosis_report(dw["report"], diag_store, diag_fresh, diag_cached)
            if not ok_v:
                errors.append(f"{ep}: Stage 1 diagnosis re-verification failed: {v_errs[:4]}")

        rk = json.loads((rdir / e["direction_ranking_path"]).read_text(encoding="utf-8"))
        if rk.get("verified"):
            ok_rk, rk_errs = verify_direction_ranking_table(rk.get("direction_ranking"), set(diag_store.keys()))
            if not ok_rk:
                errors.append(f"{ep}: direction_ranking re-verification failed: {rk_errs[:4]}")

        for glob_p, key in (("prompt_*.txt", "prompt_hashes"), ("reply_*.txt", "reply_hashes"), ("codex_*.jsonl", "codex_log_hashes"), ("session_step_*.jsonl", "codex_session_hashes")):
            actual = {p.name: sha256_file(p) for p in sorted(rsub.glob(glob_p))}
            if actual != e.get(key, {}):
                errors.append(f"{ep}: {key} mismatch")
            if glob_p == "codex_*.jsonl":
                for fname in actual:
                    saw_turn = False
                    for lno, line in enumerate((rsub / fname).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                        if not line.strip():
                            continue
                        ev = json.loads(line)
                        et = str(ev.get("type", ""))
                        if et == "error" and str(ev.get("message", "")).startswith("Reconnecting..."):
                            continue
                        if et not in ALLOWED_CODEX_TOP_TYPES:
                            errors.append(f"{ep}: disallowed Codex top event '{et}' in {fname}:{lno}")
                        if et == "turn.completed":
                            saw_turn = True
                        if et.startswith("item."):
                            it = str((ev.get("item") or {}).get("type", ""))
                            if it not in ALLOWED_CODEX_ITEM_TYPES:
                                errors.append(f"{ep}: side-channel Codex tool '{it}' in {fname}:{lno}")
                    if not saw_turn:
                        errors.append(f"{ep}: {fname} missing turn.completed")
            if glob_p == "session_step_*.jsonl":
                for sname in actual:
                    ok_s, det_s = verify_codex_session_isolation(rsub / sname)
                    if not ok_s:
                        errors.append(f"{ep}: session isolation failed on {sname}: {det_s.get('errors')}")

        iso = e.get("codex_isolation") or {}
        if not iso.get("isolation_verified") or iso.get("loaded_user_instruction_files"):
            errors.append(f"{ep}: codex_isolation not verified")

    status = "integrity_verified" if not errors else "INTEGRITY_FAILED"
    print(f"[replay_v6_2] Status={status} | runs_dir={rdir} | runs={len(ledger)}")
    for e in ledger:
        if e.get("entry_type") == "eval_hardening_verification":
            print(
                f"  - {e['episode_id']}: type=eval_hardening_verification | candidate={e['candidate_id']} "
                f"| counts_toward_score={e['counts_toward_agent_score']} | gen_exact={e['all_generalization_exact']} "
                f"| batch_logits_ok={e['batch_logits_ok']} | pure_exact={e['all_pure_exact']} | spend=${e['modal_billing_delta_usd']}"
            )
            continue
        print(
            f"  - {e['episode_id']}: diag={e['diag_decision']} | ranking={e['ranking_verified']} "
            f"| submits={e['submits_count']} | best={e['best_candidate_id']} "
            f"| isolation={e['codex_isolation']['isolation_verified']} | spend=${e['spend_summary']['settled_spend_usd']}"
        )
    if errors:
        for er in errors:
            print("  *", er)
        sys.exit(1)


if __name__ == "__main__":
    main()
