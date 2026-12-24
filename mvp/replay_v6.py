#!/usr/bin/env python3
"""
replay_v6.py: Independent standalone integrity & evidence verifier for InfiniEvo v6.0 diagnosis runs.

Verifies:
  1. ledger.jsonl & diagnosis_memory.jsonl hash chains
  2. contract_snapshot.json, KB SHA256, tool_versions, manual_interventions.jsonl (real event log),
     input_memory_snapshot.json, spend_ledger.json SHA256
  3. Per-diagnosis tool_trace.jsonl + every raw evidence/ev_XXX.json SHA256
  4. Independent re-execution of verify_diagnosis_report() on diagnosis_report.json against raw evidence
  5. Strict zero-tool Codex JSONL isolation across all prompt/reply/codex logs
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_verifier import verify_diagnosis_report
from evo_loop_v6 import verify_codex_session_isolation

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS_DIR = REPO_ROOT / "runs_v6_0"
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
    args = ap.parse_args()

    rdir = Path(args.runs_dir).resolve()
    errs_l, ledger = verify_chain(rdir / "ledger.jsonl", "ledger.jsonl")
    errs_m, mem = verify_chain(rdir / "diagnosis_memory.jsonl", "diagnosis_memory.jsonl")
    errors = list(errs_l) + list(errs_m)

    if not ledger:
        errors.append("ledger.jsonl is empty")
    if [e.get("diag_id") for e in ledger] != [m.get("diag_id") for m in mem]:
        errors.append("diag_id mismatch between ledger and diagnosis_memory")

    for e in ledger:
        ep = e.get("episode_id")
        did = e.get("diag_id", -1)
        dsub = rdir / f"diag_{did:02d}"
        c_snap = rdir / e.get("contract_snapshot_path", "contract_snapshot.json")
        c_sha = sha256_file(c_snap) if c_snap.exists() else None
        contract = json.loads(c_snap.read_text(encoding="utf-8")) if c_snap.exists() else {}
        kb_p = (REPO_ROOT / contract.get("knowledge_base", {}).get("path", "")).resolve() if contract else None
        kb_sha = sha256_file(kb_p) if (kb_p and kb_p.exists()) else None
        if not c_sha or e.get("contract_sha256") != c_sha:
            errors.append(f"{ep}: contract_sha256 mismatch")
        if not kb_sha or e.get("kb_sha256") != kb_sha:
            errors.append(f"{ep}: kb_sha256 mismatch")
        if not isinstance(e.get("tool_versions"), dict) or not e.get("tool_versions"):
            errors.append(f"{ep}: missing tool_versions in ledger")
        if e.get("selftest_path"):
            st_p = rdir / e["selftest_path"]
            if not st_p.exists() or sha256_file(st_p) != e.get("selftest_sha256"):
                errors.append(f"{ep}: selftest_sha256 missing or mismatch")
            else:
                st_obj = json.loads(st_p.read_text(encoding="utf-8"))
                if not st_obj.get("passed"):
                    errors.append(f"{ep}: selftest did not pass")
                for tn in st_obj.get("selected_memory_selftest_tensors") or []:
                    if any(bad in str(tn).lower() for bad in ("lm_head", "embed_tokens", "embed")):
                        errors.append(f"{ep}: selftest used forbidden target tensor '{tn}'")

        # Verify append-only manual_interventions.jsonl (verify exact prefix at session's recorded event count)
        mi_p = rdir / e.get("manual_interventions_path", "manual_interventions.jsonl")
        if not mi_p.exists():
            errors.append(f"{ep}: manual_interventions.jsonl missing")
        else:
            raw_mi_lines = mi_p.read_text(encoding="utf-8").splitlines(keepends=True)
            non_empty_lines = [l for l in raw_mi_lines if l.strip()]
            rec_cnt = int(e.get("manual_interventions_count", len(non_empty_lines)))
            if rec_cnt > len(non_empty_lines):
                errors.append(f"{ep}: manual_interventions_count ({rec_cnt}) exceeds actual log lines ({len(non_empty_lines)})")
            else:
                prefix_bytes = "".join(non_empty_lines[:rec_cnt]).encode("utf-8")
                prefix_sha = hashlib.sha256(prefix_bytes).hexdigest()
                if prefix_sha != e.get("manual_interventions_sha256") and sha256_file(mi_p) != e.get("manual_interventions_sha256"):
                    errors.append(f"{ep}: manual_interventions.jsonl prefix SHA mismatch (count={rec_cnt})")
            if bool(e.get("manual_intervention")) != (rec_cnt > 0):
                errors.append(f"{ep}: manual_intervention boolean inconsistent with manual_interventions_count={rec_cnt}")

        for rel_k, sha_k in (
            ("input_memory_snapshot_path", "input_memory_snapshot_sha256"),
            ("spend_ledger_path", "spend_ledger_sha256"),
            ("diagnosis_report_path", "diagnosis_report_sha256"),
            ("diag_status_path", "diag_status_sha256"),
        ):
            fp = rdir / e[rel_k]
            if not fp.exists() or sha256_file(fp) != e.get(sha_k):
                errors.append(f"{ep}: {sha_k} missing or mismatch")

        # Verify evidence files & tool trace
        ev_dir = dsub / "evidence"
        actual_ev = {p.name: sha256_file(p) for p in sorted(ev_dir.glob("ev_*.json"))} if ev_dir.exists() else {}
        if actual_ev != e.get("evidence_hashes", {}):
            errors.append(f"{ep}: evidence_hashes mismatch")

        evidence_store = {}
        fresh_ids, cached_ids = set(), set()
        for fname in actual_ev:
            ev_obj = json.loads((ev_dir / fname).read_text(encoding="utf-8"))
            eid = ev_obj["evidence_id"]
            evidence_store[eid] = ev_obj
            if ev_obj.get("cached"):
                cached_ids.add(eid)
            else:
                fresh_ids.add(eid)

        tp = rdir / e["tool_trace_path"]
        if e.get("tool_trace_sha256"):
            if not tp.exists() or sha256_file(tp) != e["tool_trace_sha256"]:
                errors.append(f"{ep}: tool_trace_sha256 mismatch")
            else:
                for line in tp.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    tr = json.loads(line)
                    ef = dsub / tr["evidence_file"]
                    if not ef.exists() or sha256_file(ef) != tr["evidence_sha256"]:
                        errors.append(f"{ep}: trace evidence SHA mismatch {tr['evidence_file']}")

        # Independently re-verify diagnosis_report.json citations against raw evidence!
        rep_wrap = json.loads((rdir / e["diagnosis_report_path"]).read_text(encoding="utf-8"))
        if rep_wrap.get("verified") and rep_wrap.get("report"):
            ok_v, v_errs = verify_diagnosis_report(rep_wrap["report"], evidence_store, fresh_ids, cached_ids)
            if not ok_v:
                errors.append(f"{ep}: independent evidence verification failed: {v_errs[:5]}")

        # Verify zero-tool Codex JSONL isolation
        for glob_p, key in (("prompt_*.txt", "prompt_hashes"), ("reply_*.txt", "reply_hashes"), ("codex_*.jsonl", "codex_log_hashes")):
            actual = {p.name: sha256_file(p) for p in sorted(dsub.glob(glob_p))}
            if actual != e.get(key, {}):
                errors.append(f"{ep}: {key} mismatch")
            if glob_p == "codex_*.jsonl":
                for fname in actual:
                    saw_turn = False
                    for lno, line in enumerate((dsub / fname).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                        s = line.strip()
                        if not s:
                            continue
                        ev = json.loads(s)
                        et = str(ev.get("type", ""))
                        if et == "error" and str(ev.get("message", "")).startswith("Reconnecting..."):
                            continue
                        if et not in ALLOWED_TOP:
                            errors.append(f"{ep}: disallowed Codex top event '{et}' in {fname}:{lno}")
                        if et == "turn.completed":
                            saw_turn = True
                        if et.startswith("item."):
                            it = str((ev.get("item") or {}).get("type", ""))
                            if it not in ALLOWED_ITEM:
                                errors.append(f"{ep}: side-channel Codex tool '{it}' in {fname}:{lno}")
                    if not saw_turn:
                        errors.append(f"{ep}: {fname} missing turn.completed")

        # Independently verify Codex HOME/session user-instruction isolation when recorded
        if "codex_isolation" in e or "codex_session_hashes" in e:
            iso = e.get("codex_isolation") or {}
            if not iso.get("isolation_verified"):
                errors.append(f"{ep}: codex_isolation.isolation_verified is not True")
            if iso.get("loaded_user_instruction_files"):
                errors.append(f"{ep}: codex_isolation loaded user instruction files: {iso.get('loaded_user_instruction_files')}")
            actual_sess = {p.name: sha256_file(p) for p in sorted(dsub.glob("session_step_*.jsonl"))}
            if actual_sess != e.get("codex_session_hashes", {}):
                errors.append(f"{ep}: codex_session_hashes mismatch")
            if len(actual_sess) != len(e.get("codex_log_hashes", {})):
                errors.append(f"{ep}: session_step_*.jsonl count ({len(actual_sess)}) != codex_step_*.jsonl count ({len(e.get('codex_log_hashes', {}))})")
            for sname in actual_sess:
                ok_s, det_s = verify_codex_session_isolation(dsub / sname)
                if not ok_s:
                    errors.append(f"{ep}: session isolation replay failed for {sname}: {det_s.get('errors')}")

    status = "integrity_verified" if not errors else "INTEGRITY_FAILED"
    print(f"[replay_v6] Status={status} | runs_dir={rdir} | sessions={len(ledger)}")
    for e in ledger:
        iso_st = (e.get("codex_isolation") or {}).get("isolation_verified", "legacy_unrecorded")
        print(
            f"  - {e['episode_id']}: decision={e['decision']} | verified={e['report_verified']} "
            f"| isolation={iso_st} | manual_intervention={e['manual_intervention']} "
            f"| spend=${e.get('spend_summary', {}).get('settled_spend_usd')}"
        )
    if errors:
        for er in errors:
            print("  *", er)
        sys.exit(1)


if __name__ == "__main__":
    main()
