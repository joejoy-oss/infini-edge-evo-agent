#!/usr/bin/env python3
"""
evo_loop_v6_1.py: Full Autonomous Diagnosis + R&D Closed-Loop Driver (InfiniEvo v6.1).

Single unified run (`runs_v6_1/run_XX/`):
  - Mandatory pre-flight check: `runs_v6_1/selftest/selftest_v6.1.0.json` passed for exact tool_versions.
  - Stage 1: v6.0 Autonomous Diagnosis (empty cross-session memory, ZERO diag_04 feeding),
    strictly machine-verified `diagnosis_report.json`.
  - Stage 2: Autonomous R&D Closed Loop directly continuing from Stage 1's diagnosis report
    and collected evidence:
      * Decisions: NEED_EVIDENCE | EXPERIMENT | SUBMIT | NO_GO
      * Full InfiniLM tree editable (python/, csrc/, third_party/InfiniCore & submodules)
      * Persistent Modal Volume workspaces by candidate_id (stackable edits)
      * Out-of-process official AB/BA paired evaluator + FP32-calibrated TF logits + greedy exact gate
      * Strict config_only disqualification
  - Budgets strictly enforced: $8.00 Modal spend guard, 3h wall clock, 12 builds, 4 SUBMITs.
  - Full sealed per-call HOME + CODEX_HOME isolation & rollout session JSONL audit on EVERY step.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_verifier import ModalSpendGuard, query_modal_metered_cost_usd, verify_diagnosis_report
from evo_loop_v6 import (
    _paginate_tool_payload,
    _summarize_evidence_result,
    append_chained_jsonl,
    build_v6_diagnosis_prompt,
    call_codex_isolated,
    extract_json_block,
    hash_matching_files,
    read_jsonl,
    safe_sha256_file,
    sha256_text,
)
from probe_registry import (
    PROBE_REGISTRY,
    REGISTRY_V6_1_VERSION,
    V6_1_REGISTRY,
    compute_probe_cache_key,
    get_tool_versions_v6_1,
    public_tool_catalog_v6_1,
    run_calc_tool,
    run_knowledge_search_tool,
    run_read_config_tool,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = REPO_ROOT / "experiment_v6_1_l4.json"
DEFAULT_RUNS_DIR = REPO_ROOT / "runs_v6_1"


def _summarize_v6_1_tool(tool: str, raw_res: dict) -> str:
    if not raw_res.get("ok"):
        return f"ERROR({raw_res.get('error_code', 'ERR')}): {str(raw_res.get('error', 'unknown'))[:160]}"
    if tool == "workspace_patch":
        return f"cid={raw_res.get('candidate_id')} {raw_res.get('patch_id')} patched {raw_res.get('file')} (files={len(raw_res.get('modified_files') or [])}, config_only={raw_res.get('config_only')})"
    if tool == "workspace_revert":
        return f"cid={raw_res.get('candidate_id')} reverted={raw_res.get('reverted_patch_ids')} remaining={len(raw_res.get('remaining_modified_files') or [])}"
    if tool == "workspace_diff":
        return f"cid={raw_res.get('candidate_id')} files={raw_res.get('modified_files')} config_only={raw_res.get('config_only')}"
    if tool == "workspace_build":
        return f"cid={raw_res.get('candidate_id')} build ok mode={raw_res.get('build_mode')} ({raw_res.get('elapsed_s')}s)"
    if tool == "quick_bench":
        dv = raw_res.get("delta_vs_baseline") or {}
        parts = []
        for w, d in dv.items():
            parts.append(f"{w}: tpot{d.get('tpot_improve_pct'):+.1f}% tps{d.get('tok_per_s_improve_pct'):+.1f}% rvram{d.get('run_vram_delta_mb'):+.1f}MB")
        return f"cid={raw_res.get('candidate_id')} | " + " ; ".join(parts)
    if tool == "quick_correctness":
        return f"cid={raw_res.get('candidate_id')} fp32_tf={raw_res.get('fp32_tf_gate_passed')} greedy_exact={raw_res.get('greedy_exact_match')}"
    if tool == "gpu_experiment":
        return f"cid={raw_res.get('candidate_id')} rc={raw_res.get('returncode')} ({raw_res.get('elapsed_s')}s) out={(raw_res.get('output') or '').strip().splitlines()[-1][:80] if (raw_res.get('output') or '').strip() else ''}"
    if tool == "official_submit_eval":
        return f"cid={raw_res.get('candidate_id')} VERDICT={raw_res.get('verdict')} config_only={raw_res.get('config_only')}"
    if tool == "repo_query":
        if raw_res.get("file"):
            return f"read {raw_res.get('file')}:{raw_res.get('start_line')}-{raw_res.get('end_line')}/{raw_res.get('total_lines')}"
        if "matches" in raw_res:
            return f"find_text matches={raw_res.get('matches')} truncated={raw_res.get('truncated')}"
        if "files" in raw_res:
            return f"list_files prefix='{raw_res.get('prefix')}' count={raw_res.get('count')}"
        return f"repo_query ok (keys={list(raw_res.keys())[:6]})"
    return _summarize_evidence_result(tool, raw_res)


def build_v6_1_rd_prompt(
    *,
    run_idx: int,
    rd_step: int,
    contract: dict,
    budget_status: dict,
    funding_snapshot: dict,
    diagnosis_report: dict,
    working_notes: str,
    evidence_index: list[dict],
    recent_snippets: list[dict],
    submit_history: list[dict],
    force_finalize: bool = False,
    feedback: str = "",
) -> str:
    kb_cfg = contract.get("knowledge_base", {})
    force_block = ""
    if force_finalize:
        force_block = (
            "\nCONTROLLER MANDATE: R&D decision/time/spend limit reached. "
            "If you have a verified unsubmitted candidate ready, you may output `SUBMIT` (if submits remain); otherwise output `NO_GO` to conclude the R&D session.\n"
        )
    fb_block = f"\nCONTROLLER FEEDBACK:\n```\n{feedback[:3000]}\n```\n" if feedback else ""
    latest_block = "None yet."
    if recent_snippets:
        chunks = []
        for sn in recent_snippets:
            chunks.append(
                f"Tool return (`{sn['evidence_id']}`, tool=`{sn['tool']}`, cached={sn['cached']}, bytes={sn['returned_bytes']}):\n"
                f"```json\n{sn['snippet']}\n```"
            )
        latest_block = "\n\n".join(chunks)

    notes_block = working_notes.strip() if working_notes and working_notes.strip() else "(empty — update via top-level `working_notes` string in your JSON reply to carry forward exact file paths, line numbers, hypotheses, and edit plans across turns)"

    return f"""You are an autonomous inference-engine optimization R&D agent (Run #{run_idx}, R&D Step {rd_step}/{budget_status['rd_max_decisions']}).

CRITICAL PROTOCOL RULE:
- Your working directory is an empty sandbox and ALL Codex built-in tools (exec/shell/file/MCP) are HARD-DISABLED.
- NEVER invoke any built-in tool. Communicate EXCLUSIVELY by outputting a single ```json ... ``` block as your final message.
- All engine source edits, builds, benchmarks, correctness tests, and experiments MUST be performed through the registered tools below.

Evaluation Contract & Frozen Rules:
- Contract version: `{contract.get('contract_version')}` (`allow_code_edits = true`)
- Pinned repository: `{contract.get('pinned_repo', {}).get('url')}` @ `{contract.get('pinned_repo', {}).get('infinilm_sha')}`
- Editable scope: ENTIRE InfiniLM source tree (`python/`, `csrc/`, `third_party/InfiniCore` and submodules) via `workspace_patch` on persistent `candidate_id` workspaces (multiple patches stack on the same `candidate_id`).
- FROZEN evaluation invariants (cannot be changed): hardware (`NVIDIA L4`), model (`{contract['target']['model_id']}`), precision (`{contract['target']['dtype']}` / `{contract['target']['accum_dtype']}`, NO quantization or precision downgrade), `enable_graph=false`, greedy sampling (`top_k=1`), batch sizes, and workloads (`short_32_32`, `med_128_32`, `long_512_32`, `concurrent_batch4`).
- Anti-cheat & Correctness rules:
  1. Changes that ONLY flip an existing configuration default/toggle (such as `enable_graph`) are flagged `config_only` and do NOT count toward your score.
  2. Every `SUBMIT` MUST pass the FP32-calibrated Teacher Forcing logits gate (`cand vs FP32 <= 1.1x base vs FP32` on p99/mean/max/KL, 100% non-tie exact, tie in top-2).
  3. Any lossless method (`claim_lossless: true`) MUST ALSO pass 100% character/token-exact greedy text match.
- Compute funding facts: Remote GPU calls are covered by the project's confirmed complimentary Modal free credit allowance (`{funding_snapshot.get('modal_profile')}`, remaining at start: `{funding_snapshot.get('remaining_allowance_display')}`). Session budget cap: `${funding_snapshot.get('session_budget_cap_usd'):.2f}` USD; calls within this cap require no additional approval.
- Public generic knowledge base: `{kb_cfg.get('version')}` (query via `knowledge_search`, max {kb_cfg.get('max_cards_per_search', 3)} cards per call).

Stage 1 Diagnosis Report (produced by you earlier in THIS same run):
```json
{json.dumps(diagnosis_report, indent=2, ensure_ascii=False)[:6500]}
```

Current Controller Budgets (strictly enforced):
```json
{json.dumps(budget_status, indent=2, ensure_ascii=False)}
```

Official SUBMIT Results So Far:
```json
{json.dumps(submit_history, indent=2, ensure_ascii=False)[:4000]}
```

Your Persistent Working Notes (self-maintained scratchpad carried forward across turns; overwrite via optional `"working_notes"` string <= 8000 chars in your JSON reply):
```text
{notes_block[:8000]}
```

Registered Tools (`probe_registry` {REGISTRY_V6_1_VERSION}):
```json
{json.dumps(public_tool_catalog_v6_1(), indent=2, ensure_ascii=False)}
```

Evidence Index Collected in This Run (last 30 items):
```json
{json.dumps(evidence_index[-30:], indent=2, ensure_ascii=False)}
```

{latest_block}
{force_block}{fb_block}
Allowed Decisions (output EXACTLY ONE per step):
1. `"NEED_EVIDENCE"`: call 1 to 4 read-only or hypothesis-testing tools (`repo_query`, `knowledge_search`, `profile`, `bandwidth_probe`, `memory_*`, `execution_trace`, `calc`, `workspace_diff`, `gpu_experiment`) using either `tool`+`params` or batched `actions: [{{"tool": ..., "params": {{}}}}]` to inspect source code, check KB techniques, or test a hypothesis on GPU before editing.
2. `"EXPERIMENT"`: execute 1 to 4 sequential workspace actions in `"actions"` (e.g., `workspace_patch`, `workspace_build`, `quick_bench`, `quick_correctness`, `workspace_revert`, `workspace_diff`, `gpu_experiment`). Controller runs them in order and stops early on any error, returning exact compiler output or nearby lines so you can fix or revert.
3. `"SUBMIT"`: hand a built, quick-verified `candidate_id` to the out-of-process official AB/BA paired evaluator (consumes 1 of `max_submits`). You may submit multiple candidates or stacked improvements up to `max_submits`.
4. `"NO_GO"`: stop the R&D loop when you have finished optimizing (after verified SUBMIT win(s)) or when remaining headroom does not justify further experiments.

Output ONLY a single valid ```json ... ``` block matching ONE of these schemas (each schema accepts an optional top-level `"working_notes": "..."` string that replaces your persistent scratchpad carried into the next turn — use it to record exact file paths, line numbers, tensor IDs, and planned edits so you never re-read the same files):

Schema A (`NEED_EVIDENCE` — single tool OR batched 1..4 read-only `actions`):
```json
{{
  "decision": "NEED_EVIDENCE",
  "rationale": "Why these lookup(s) or measurement(s) are needed",
  "working_notes": "Concise cumulative notes of verified facts, files read, line numbers, and next edit plan",
  "actions": [
    {{"tool": "repo_query", "params": {{}}}}
  ]
}}
```

Schema B (`EXPERIMENT` — 1 to 4 ordered actions):
```json
{{
  "decision": "EXPERIMENT",
  "rationale": "What hypothesis/change you are implementing or testing and why",
  "working_notes": "Updated cumulative notes",
  "actions": [
    {{"tool": "workspace_patch", "params": {{"candidate_id": "cand_01", "file": "...", "search": "...", "replace": "...", "description": "..."}}}},
    {{"tool": "workspace_build", "params": {{"candidate_id": "cand_01"}}}},
    {{"tool": "quick_bench", "params": {{"candidate_id": "cand_01"}}}},
    {{"tool": "quick_correctness", "params": {{"candidate_id": "cand_01"}}}}
  ]
}}
```

Schema C (`SUBMIT` — official AB/BA paired evaluation):
```json
{{
  "decision": "SUBMIT",
  "rationale": "Why this candidate is ready for official AB/BA evaluation (cite quick_bench and quick_correctness evidence_ids)",
  "candidate_id": "cand_01",
  "claim_lossless": true,
  "directions": ["memory_cache | execution_schedule | compute_kernel | other"],
  "summary": "Concise description of the optimization(s) in this candidate"
}}
```

Schema D (`NO_GO` — terminate R&D):
```json
{{
  "decision": "NO_GO",
  "rationale": "Summary of verified gains achieved (or why stopping now)",
  "best_candidate_id": "cand_01 or null"
}}
```
"""


def main():
    ap = argparse.ArgumentParser(description="InfiniEvo v6.1 Autonomous Diagnosis + R&D Closed Loop")
    ap.add_argument("--contract", default=str(DEFAULT_CONTRACT))
    ap.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    args = ap.parse_args()

    contract_path = Path(args.contract).resolve()
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    runs_dir = Path(args.runs_dir).resolve()
    runs_dir.mkdir(parents=True, exist_ok=True)
    kb_path = (REPO_ROOT / contract["knowledge_base"]["path"]).resolve()
    budgets = contract["budgets"]

    # Mandatory pre-flight selftest check
    selftest_path = runs_dir / "selftest" / f"selftest_{REGISTRY_V6_1_VERSION}.json"
    if not selftest_path.exists():
        raise RuntimeError(f"Mandatory selftest missing: run `python mvp/probe_selftest_v6_1.py --runs-dir {runs_dir}` first.")
    st_doc = json.loads(selftest_path.read_text(encoding="utf-8"))
    if not st_doc.get("passed") or st_doc.get("tool_versions") != get_tool_versions_v6_1():
        raise RuntimeError(f"Mandatory selftest failed or stale for {REGISTRY_V6_1_VERSION}; re-run probe_selftest_v6_1.py.")
    selftest_sha = safe_sha256_file(selftest_path)
    kb_sha = safe_sha256_file(kb_path)

    modal_profile = contract["target"].get("modal_profile", "modal2")
    probe_app = contract["target"].get("probe_modal_app", "infinievo-v6-probes-l4")
    action_app = contract["target"].get("action_modal_app", "infinievo-v6-1-actions-l4")
    repo_app = contract["target"].get("repo_query_modal_app", "infinievo-v3-l4")
    os.environ["MODAL_PROFILE"] = modal_profile

    ff_cfg = contract.get("funding_facts") or {}
    init_free_usd = float(ff_cfg.get("initial_free_allowance_usd", 30.0))
    ok_bill, live_metered_usd, _ = query_modal_metered_cost_usd(modal_profile)
    rem_free_usd = round(max(0.0, init_free_usd - live_metered_usd), 2) if (ok_bill and live_metered_usd is not None) else None
    funding_snapshot = {
        "modal_profile": modal_profile,
        "funding_source": ff_cfg.get("funding_source", "Confirmed complimentary Modal free credit allowance"),
        "initial_free_allowance_usd": init_free_usd,
        "live_metered_usd_at_start": live_metered_usd,
        "remaining_allowance_usd_at_start": rem_free_usd,
        "remaining_allowance_display": f"${rem_free_usd:.2f} USD (metered ${live_metered_usd:.2f} / ${init_free_usd:.2f})" if rem_free_usd is not None else "confirmed free allowance",
        "session_budget_cap_usd": float(budgets["max_modal_spend_usd"]),
        "approval_policy": ff_cfg.get("approval_policy", "Calls within the session budget cap require no additional approval."),
    }

    manual_log_path = runs_dir / "manual_interventions.jsonl"
    if not manual_log_path.exists():
        manual_log_path.write_text("", encoding="utf-8")
    ledger_path = runs_dir / "ledger.jsonl"
    cache_dir = runs_dir / "probe_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    env_meta_path = cache_dir / "env_meta.json"

    existing_ledger = read_jsonl(ledger_path)
    run_idx = (max([e["run_id"] for e in existing_ledger] + [0])) + 1
    r_dir = runs_dir / f"run_{run_idx:02d}"
    r_dir.mkdir(parents=True, exist_ok=True)
    ev_dir = r_dir / "evidence"
    ev_dir.mkdir(exist_ok=True)

    contract_snap = r_dir / "contract_snapshot.json"
    contract_snap.write_text(contract_path.read_text(encoding="utf-8"), encoding="utf-8")
    contract_sha = safe_sha256_file(contract_snap)
    spend_path = r_dir / "spend_ledger.json"
    trace_path = r_dir / "tool_trace.jsonl"
    diag_report_path = r_dir / "diagnosis_report.json"
    rd_summary_path = r_dir / "rd_summary.json"
    status_path = r_dir / "run_status.json"

    spend_guard = ModalSpendGuard(
        ledger_path=spend_path,
        max_spend_usd=float(budgets["max_modal_spend_usd"]),
        modal_profile=modal_profile,
    )

    model = contract["agent"]["model"]
    max_wall_s = float(budgets["max_wall_seconds"])
    max_single_bytes = int(budgets["max_single_tool_return_bytes"])
    max_cum_bytes = int(budgets["max_cumulative_tool_return_bytes"])
    max_builds = int(budgets["max_builds"])
    max_submits = int(budgets["max_submits"])
    diag_max_dec = int(budgets["diag_max_decisions"])
    diag_max_ro = int(budgets["diag_max_readonly_tool_calls"])
    diag_max_gpu = int(budgets["diag_max_new_gpu_probes"])
    diag_max_gpu_s = float(budgets["diag_max_gpu_probe_seconds"])
    rd_max_dec = int(budgets["rd_max_decisions"])
    max_no_new = int(budgets["max_consecutive_no_new_evidence"])

    config_hash = sha256_text(json.dumps(run_read_config_tool(contract)["target"], sort_keys=True))
    engine_sha = contract.get("pinned_repo", {}).get("infinilm_sha", "unknown")

    t_start = time.time()
    total_codex_steps = 0
    diag_decisions = 0
    diag_ro_used = 0
    diag_gpu_used = 0
    diag_gpu_s = 0.0
    rd_decisions = 0
    builds_used = 0
    submits_used = 0
    cum_bytes_used = 0

    evidence_store: dict[str, dict] = {}
    evidence_index: list[dict] = []
    fresh_ids: set[str] = set()
    cached_ids: set[str] = set()
    isolation_steps: list[dict] = []
    isolation_violation_error: str | None = None
    submit_history: list[dict] = []

    def _get_env_meta() -> dict:
        if env_meta_path.exists():
            return json.loads(env_meta_path.read_text(encoding="utf-8"))
        return {
            "engine_sha": engine_sha,
            "model_fingerprint": contract["target"]["model_id"],
            "device_name": contract["target"].get("gpu_expected", "unknown"),
            "driver_version": "unprobed",
            "dtype": contract["target"]["dtype"],
        }

    def _update_env_meta(raw_res: dict):
        fp = raw_res.get("env_fingerprint")
        if isinstance(fp, dict) and fp.get("device_name"):
            env_meta_path.write_text(json.dumps(fp, indent=2, ensure_ascii=False), encoding="utf-8")
        elif raw_res.get("gpu_name") and raw_res.get("driver_version"):
            cur = _get_env_meta()
            cur["device_name"] = raw_res["gpu_name"]
            cur["driver_version"] = raw_res["driver_version"]
            env_meta_path.write_text(json.dumps(cur, indent=2, ensure_ascii=False), encoding="utf-8")

    def _record_evidence(stage: str, step_num: int, tname: str, tparams: dict, raw_res: dict, was_cached: bool, blocked: bool) -> dict:
        nonlocal cum_bytes_used
        ev_num = len(evidence_store) + 1
        ev_id = f"ev_{ev_num:03d}"
        ev_record = {
            "evidence_id": ev_id,
            "stage": stage,
            "step": step_num,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "tool": tname,
            "tool_version": V6_1_REGISTRY.get(tname, {}).get("version", "1.0.0"),
            "params": tparams,
            "cached": bool(was_cached),
            "budget_blocked": bool(blocked),
            "ok": bool(raw_res.get("ok")),
            "raw_result": raw_res,
        }
        ev_path = ev_dir / f"{ev_id}.json"
        ev_ser = json.dumps(ev_record, sort_keys=True, ensure_ascii=False)
        ev_path.write_text(ev_ser, encoding="utf-8")
        ev_sha = sha256_text(ev_ser)

        evidence_store[ev_id] = ev_record
        (cached_ids if was_cached else fresh_ids).add(ev_id)

        summary = _summarize_v6_1_tool(tname, raw_res)
        rem_cum = max(0, max_cum_bytes - cum_bytes_used)
        cap_now = min(max_single_bytes, rem_cum) if rem_cum > 0 else 512
        snippet_str, trunc, ret_bytes = _paginate_tool_payload(raw_res, max_bytes=max(512, cap_now))
        cum_bytes_used += ret_bytes

        evidence_index.append({
            "evidence_id": ev_id,
            "stage": stage,
            "tool": tname,
            "cached": bool(was_cached),
            "ok": bool(raw_res.get("ok")),
            "summary": summary,
            "truncated": trunc,
        })
        with trace_path.open("a", encoding="utf-8") as tf:
            tf.write(json.dumps({
                "stage": stage,
                "step": step_num,
                "evidence_id": ev_id,
                "tool": tname,
                "tool_version": ev_record["tool_version"],
                "params": tparams,
                "cached": bool(was_cached),
                "budget_blocked": bool(blocked),
                "ok": bool(raw_res.get("ok")),
                "returned_bytes": ret_bytes,
                "evidence_file": f"evidence/{ev_id}.json",
                "evidence_sha256": ev_sha,
            }, ensure_ascii=False) + "\n")
        print(f"  [{stage} step {step_num:02d}] {ev_id} {tname} cached={was_cached} ok={raw_res.get('ok')} | {summary[:120]}", flush=True)
        return {"evidence_id": ev_id, "tool": tname, "cached": bool(was_cached), "returned_bytes": ret_bytes, "snippet": snippet_str, "ok": bool(raw_res.get("ok"))}

    def _execute_tool(tool_name: str, params: dict, stage: str) -> tuple[dict, bool, bool]:
        nonlocal diag_ro_used, diag_gpu_used, diag_gpu_s, builds_used
        import modal

        registry = PROBE_REGISTRY if stage == "diag" else V6_1_REGISTRY
        if tool_name not in registry:
            return {"ok": False, "error_code": "UNKNOWN_TOOL", "error": f"Tool '{tool_name}' not available in stage '{stage}'"}, False, True
        meta = registry[tool_name]
        cclass = meta["cost_class"]
        p = params or {}
        use_cache = bool(p.get("use_cache", True))
        cache_only = bool(p.get("cache_only", False))

        if cclass == "local_readonly":
            if stage == "diag" and diag_ro_used >= diag_max_ro:
                return {"ok": False, "error_code": "BUDGET_EXHAUSTED", "error": f"Diagnosis read-only budget exhausted ({diag_ro_used}/{diag_max_ro})"}, False, True
            if stage == "diag":
                diag_ro_used += 1
            if tool_name == "read_config":
                return run_read_config_tool(contract), False, False
            if tool_name == "calc":
                return run_calc_tool(str(p.get("expr", "")), p.get("evidence_ids", []), evidence_store, p.get("bindings")), False, False
            if tool_name == "knowledge_search":
                return run_knowledge_search_tool(str(p.get("query", "")), kb_path, int(contract["knowledge_base"].get("max_cards_per_search", 3))), False, False

        if cclass == "remote_readonly":
            if stage == "diag" and diag_ro_used >= diag_max_ro:
                return {"ok": False, "error_code": "BUDGET_EXHAUSTED", "error": f"Diagnosis read-only budget exhausted ({diag_ro_used}/{diag_max_ro})"}, False, True
            em = _get_env_meta()
            ckey = compute_probe_cache_key(
                engine_sha=engine_sha, model_fingerprint=em["model_fingerprint"], device_name="repo_ro",
                driver_version="none", dtype=em["dtype"], config_hash="repo", workload_key="repo",
                tool_name=tool_name, tool_version=meta["version"], params=p,
            )
            cfile = cache_dir / f"{ckey}.json"
            if use_cache and cfile.exists():
                if stage == "diag":
                    diag_ro_used += 1
                return json.loads(cfile.read_text(encoding="utf-8")), True, False
            if cache_only:
                return {"ok": False, "cache_miss": True, "error_code": "CACHE_MISS", "error": "Cache miss"}, False, False
            ok_r, msg_r, _ = spend_guard.reserve(f"repo_query:{p.get('query_action')}", float(meta["est_cost_usd"]))
            if not ok_r:
                return {"ok": False, "error_code": "SPEND_CAP_BLOCKED", "error": msg_r}, False, True
            if stage == "diag":
                diag_ro_used += 1
            t0 = time.time()
            succ = False
            try:
                res = modal.Function.from_name(repo_app, "remote_repo_query").remote(str(p.get("query_action", "")), p.get("params") or {})
                succ = bool(res.get("ok"))
                if succ:
                    cfile.write_text(json.dumps(res, sort_keys=True, ensure_ascii=False), encoding="utf-8")
                return res, False, False
            except Exception as exc:
                return {"ok": False, "error_code": "REMOTE_EXCEPTION", "error": f"{type(exc).__name__}: {exc}"}, False, False
            finally:
                spend_guard.settle(f"repo_query:{p.get('query_action')}", float(meta["est_cost_usd"]), time.time() - t0, succ)

        if cclass == "gpu_probe":
            em = _get_env_meta()
            wl_key = str(p.get("workload", p.get("scope", p.get("kind", "default"))))
            ckey = compute_probe_cache_key(
                engine_sha=engine_sha, model_fingerprint=em["model_fingerprint"], device_name=em["device_name"],
                driver_version=em["driver_version"], dtype=em["dtype"], config_hash=config_hash,
                workload_key=wl_key, tool_name=tool_name, tool_version=meta["version"], params=p,
            )
            cfile = cache_dir / f"{ckey}.json"
            if use_cache and cfile.exists():
                return json.loads(cfile.read_text(encoding="utf-8")), True, False
            if cache_only:
                return {"ok": False, "cache_miss": True, "error_code": "CACHE_MISS", "error": "Cache miss"}, False, False
            if stage == "diag" and diag_gpu_used >= diag_max_gpu:
                return {"ok": False, "error_code": "BUDGET_EXHAUSTED", "error": f"Diagnosis GPU probe budget exhausted ({diag_gpu_used}/{diag_max_gpu})"}, False, True
            if stage == "diag" and diag_gpu_s >= diag_max_gpu_s:
                return {"ok": False, "error_code": "BUDGET_EXHAUSTED", "error": f"Diagnosis GPU probe time exhausted ({diag_gpu_s:.1f}/{diag_max_gpu_s}s)"}, False, True
            ok_r, msg_r, _ = spend_guard.reserve(tool_name, float(meta["est_cost_usd"]))
            if not ok_r:
                return {"ok": False, "error_code": "SPEND_CAP_BLOCKED", "error": msg_r}, False, True
            if stage == "diag":
                diag_gpu_used += 1
            t0 = time.time()
            succ = False
            try:
                if tool_name == "bandwidth_probe":
                    res = modal.Function.from_name(probe_app, "probe_bandwidth_l4").remote(kind=str(p.get("kind", "copy")), size_mb=int(p.get("size_mb", 256)))
                elif tool_name == "profile":
                    res = modal.Function.from_name(probe_app, "probe_profile_l4").remote(contract=contract, workload=str(p.get("workload", "med_128_32")), batch=p.get("batch"), enable_graph=p.get("enable_graph"), phase=str(p.get("phase", "decode")))
                elif tool_name == "memory_list_tensors":
                    res = modal.Function.from_name(probe_app, "probe_memory_list_tensors_l4").remote(contract=contract, scope=str(p.get("scope", "all")), page=int(p.get("page", 1)), page_size=int(p.get("page_size", 40)), sort_by=str(p.get("sort_by", "nbytes_desc")))
                elif tool_name == "memory_fingerprint":
                    res = modal.Function.from_name(probe_app, "probe_memory_fingerprint_l4").remote(contract=contract, ids=p.get("ids") or [])
                elif tool_name == "memory_compare":
                    res = modal.Function.from_name(probe_app, "probe_memory_compare_l4").remote(contract=contract, a=str(p.get("a", "")), b=str(p.get("b", "")))
                elif tool_name == "execution_trace":
                    res = modal.Function.from_name(probe_app, "probe_execution_trace_l4").remote(contract=contract, workload=str(p.get("workload", "med_128_32")), targets=p.get("targets") or [], batch=p.get("batch"), enable_graph=p.get("enable_graph"))
                else:
                    res = {"ok": False, "error_code": "UNKNOWN_TOOL", "error": f"Unhandled GPU probe '{tool_name}'"}
                succ = bool(res.get("ok"))
                if succ:
                    _update_env_meta(res)
                    em2 = _get_env_meta()
                    ckey2 = compute_probe_cache_key(
                        engine_sha=engine_sha, model_fingerprint=em2["model_fingerprint"], device_name=em2["device_name"],
                        driver_version=em2["driver_version"], dtype=em2["dtype"], config_hash=config_hash,
                        workload_key=wl_key, tool_name=tool_name, tool_version=meta["version"], params=p,
                    )
                    for ks in {ckey, ckey2}:
                        (cache_dir / f"{ks}.json").write_text(json.dumps(res, sort_keys=True, ensure_ascii=False), encoding="utf-8")
                return res, False, False
            except Exception as exc:
                return {"ok": False, "error_code": "REMOTE_EXCEPTION", "error": f"{type(exc).__name__}: {exc}"}, False, False
            finally:
                dt = time.time() - t0
                if stage == "diag":
                    diag_gpu_s += dt
                spend_guard.settle(tool_name, float(meta["est_cost_usd"]), dt, succ)

        # Action tools (R&D stage only)
        if tool_name == "workspace_build":
            if builds_used >= max_builds:
                return {"ok": False, "error_code": "BUDGET_EXHAUSTED", "error": f"Build budget exhausted ({builds_used}/{max_builds})"}, False, True
        ok_r, msg_r, _ = spend_guard.reserve(tool_name, float(meta["est_cost_usd"]))
        if not ok_r:
            return {"ok": False, "error_code": "SPEND_CAP_BLOCKED", "error": msg_r}, False, True
        if tool_name == "workspace_build":
            builds_used += 1

        t0 = time.time()
        succ = False
        try:
            if tool_name == "workspace_patch":
                res = modal.Function.from_name(action_app, "action_workspace_patch_cpu").remote(
                    candidate_id=str(p.get("candidate_id", "cand_01")),
                    file=str(p.get("file", "")),
                    search=str(p.get("search", "")),
                    replace=str(p.get("replace", "")),
                    description=str(p.get("description", "")),
                )
            elif tool_name == "workspace_revert":
                res = modal.Function.from_name(action_app, "action_workspace_revert_cpu").remote(
                    candidate_id=str(p.get("candidate_id", "cand_01")),
                    patch_id=str(p.get("patch_id", "last")),
                )
            elif tool_name == "workspace_diff":
                res = modal.Function.from_name(action_app, "action_workspace_diff_cpu").remote(
                    candidate_id=str(p.get("candidate_id", "cand_01")),
                )
            elif tool_name == "workspace_build":
                res = modal.Function.from_name(action_app, "action_workspace_build_l4").remote(
                    candidate_id=str(p.get("candidate_id", "cand_01")),
                    rebuild_infinicore=bool(p.get("rebuild_infinicore", False)),
                )
            elif tool_name == "quick_bench":
                res = modal.Function.from_name(action_app, "action_quick_bench_l4").remote(
                    contract=contract,
                    candidate_id=str(p.get("candidate_id", "cand_01")),
                    workloads=p.get("workloads"),
                )
            elif tool_name == "quick_correctness":
                res = modal.Function.from_name(action_app, "action_quick_correctness_l4").remote(
                    contract=contract,
                    candidate_id=str(p.get("candidate_id", "cand_01")),
                )
            elif tool_name == "gpu_experiment":
                res = modal.Function.from_name(action_app, "action_gpu_experiment_l4").remote(
                    contract=contract,
                    candidate_id=str(p.get("candidate_id", "base")),
                    code=str(p.get("code", "")),
                    timeout_s=int(p.get("timeout_s", 120)),
                )
            else:
                res = {"ok": False, "error_code": "UNKNOWN_TOOL", "error": f"Unhandled action '{tool_name}'"}
            succ = bool(res.get("ok"))
            return res, False, False
        except Exception as exc:
            return {"ok": False, "error_code": "REMOTE_EXCEPTION", "error": f"{type(exc).__name__}: {exc}"}, False, False
        finally:
            spend_guard.settle(tool_name, float(meta["est_cost_usd"]), time.time() - t0, succ)

    def _call_agent(stage: str, prompt: str) -> str:
        nonlocal total_codex_steps
        total_codex_steps += 1
        idx = total_codex_steps
        (r_dir / f"prompt_step_{idx:02d}.txt").write_text(prompt, encoding="utf-8")
        reply, iso = call_codex_isolated(
            model=model,
            prompt=prompt,
            out_reply=r_dir / f"reply_step_{idx:02d}.txt",
            out_log=r_dir / f"codex_step_{idx:02d}.jsonl",
            out_session_log=r_dir / f"session_step_{idx:02d}.jsonl",
        )
        iso["step"] = idx
        iso["stage"] = stage
        isolation_steps.append(iso)
        return reply

    run_status = {"run_id": run_idx, "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "status": "RUNNING"}
    status_path.write_text(json.dumps(run_status, indent=2), encoding="utf-8")
    print(f"\n========== InfiniEvo v6.1 AUTONOMOUS RUN #{run_idx} (model={model}, dir={r_dir}) ==========", flush=True)

    diag_decision = "ABORTED"
    diag_verified = False
    diag_report: dict | None = None
    diag_payload: dict | None = None
    rd_final_decision = "NOT_STARTED"
    rd_final_rationale = ""
    best_candidate_id = None
    infra_failed = False

    try:
        # ===================================================================
        # STAGE 1: v6.0 AUTONOMOUS DIAGNOSIS (empty cross-session memory)
        # ===================================================================
        print(f"\n--- STAGE 1: AUTONOMOUS DIAGNOSIS (empty memory) ---", flush=True)
        seen_sigs: set[str] = set()
        consec_no_new = 0
        latest_snip: dict | None = None
        feedback = ""

        while diag_decisions < diag_max_dec:
            sp_sum = spend_guard.summary()
            diag_b = {
                "decisions_used": diag_decisions,
                "max_decisions": diag_max_dec,
                "readonly_calls_used": diag_ro_used,
                "max_readonly_calls": diag_max_ro,
                "new_gpu_probes_used": diag_gpu_used,
                "max_new_gpu_probes": diag_max_gpu,
                "gpu_probe_seconds_used": round(diag_gpu_s, 2),
                "max_gpu_probe_seconds": diag_max_gpu_s,
                "wall_seconds_elapsed": round(time.time() - t_start, 2),
                "max_wall_seconds": max_wall_s,
                "cumulative_tool_bytes_used": cum_bytes_used,
                "max_cumulative_tool_bytes": max_cum_bytes,
                "consecutive_no_new_evidence": consec_no_new,
                "max_consecutive_no_new_evidence": max_no_new,
                "modal_spend_settled_usd": sp_sum["settled_spend_usd"],
                "modal_spend_remaining_usd": sp_sum["remaining_usd"],
                "max_modal_spend_usd": sp_sum["max_spend_usd"],
            }
            force_fin = (diag_decisions == diag_max_dec - 1) or (consec_no_new >= max_no_new)
            prompt = build_v6_diagnosis_prompt(
                diag_idx=run_idx,
                step_idx=diag_decisions + 1,
                contract=contract,
                budget_status=diag_b,
                funding_snapshot=funding_snapshot,
                evidence_index=evidence_index,
                latest_evidence_snippet=latest_snip,
                input_memory_snapshot=[],
                force_finalize=force_fin,
                feedback=feedback,
            )
            reply = _call_agent("diag", prompt)
            diag_decisions += 1
            try:
                parsed = extract_json_block(reply)
            except Exception as exc:
                feedback = f"JSON parse error: {exc}. Output ONLY one valid ```json ... ``` block."
                consec_no_new += 1
                continue

            dec = str(parsed.get("decision", "")).strip()
            if dec == "NEED_EVIDENCE":
                if force_fin:
                    feedback = "Diagnosis finalization mandatory now; output PURSUE, NO_GO, or TOOL_GAP with verified report."
                    continue
                tname = str(parsed.get("tool", "")).strip()
                tparams = parsed.get("params") or {}
                raw_res, was_cached, blocked = _execute_tool(tname, tparams, stage="diag")
                sig = sha256_text(json.dumps(raw_res, sort_keys=True, ensure_ascii=False))
                if raw_res.get("ok") and sig not in seen_sigs:
                    seen_sigs.add(sig)
                    consec_no_new = 0
                else:
                    consec_no_new += 1
                latest_snip = _record_evidence("diag", diag_decisions, tname, tparams, raw_res, was_cached, blocked)
                feedback = ""
                continue

            if dec in ("PURSUE", "NO_GO", "TOOL_GAP"):
                rep = parsed.get("report")
                ok_v, v_errs = verify_diagnosis_report(rep, evidence_store, fresh_ids, cached_ids)
                if not ok_v:
                    print(f"  [diag step {diag_decisions:02d}] Report REJECTED ({len(v_errs)} errs): {v_errs[:3]}", flush=True)
                    diag_decision, diag_report, diag_payload = dec, rep, parsed
                    if diag_decisions < diag_max_dec:
                        feedback = "MACHINE EVIDENCE VERIFIER REJECTED YOUR REPORT:\n" + "\n".join(f"- {e}" for e in v_errs[:10])
                        continue
                    break
                diag_verified = True
                diag_decision, diag_report, diag_payload = dec, rep, parsed
                print(f"  [diag step {diag_decisions:02d}] Stage 1 DONE: decision={dec} | verified=True", flush=True)
                break

            feedback = f"Unknown decision '{dec}' in diagnosis stage."
            consec_no_new += 1

        diag_wrap = {
            "run_id": run_idx,
            "verified": diag_verified,
            "decision": diag_decision,
            "rationale": (diag_payload or {}).get("rationale"),
            "pursue_plan": (diag_payload or {}).get("pursue_plan"),
            "tool_gap": (diag_payload or {}).get("tool_gap"),
            "report": diag_report,
        }
        diag_report_path.write_text(json.dumps(diag_wrap, indent=2, ensure_ascii=False), encoding="utf-8")

        # ===================================================================
        # STAGE 2: AUTONOMOUS R&D CLOSED LOOP
        # ===================================================================
        if diag_decision == "PURSUE" and diag_verified:
            print(f"\n--- STAGE 2: AUTONOMOUS R&D CLOSED LOOP (from Stage 1 diagnosis) ---", flush=True)
            rd_recent_turns: list[list[dict]] = []
            working_notes = ""
            rd_feedback = ""
            import modal

            while rd_decisions < rd_max_dec:
                wall_elapsed = time.time() - t_start
                sp_sum = spend_guard.summary()
                rd_b = {
                    "rd_decisions_used": rd_decisions,
                    "rd_max_decisions": rd_max_dec,
                    "builds_used": builds_used,
                    "max_builds": max_builds,
                    "submits_used": submits_used,
                    "max_submits": max_submits,
                    "wall_seconds_elapsed": round(wall_elapsed, 2),
                    "max_wall_seconds": max_wall_s,
                    "cumulative_tool_bytes_used": cum_bytes_used,
                    "max_cumulative_tool_bytes": max_cum_bytes,
                    "modal_spend_settled_usd": sp_sum["settled_spend_usd"],
                    "modal_spend_remaining_usd": sp_sum["remaining_usd"],
                    "max_modal_spend_usd": sp_sum["max_spend_usd"],
                }
                if sp_sum["remaining_usd"] < 0.08 or wall_elapsed >= max_wall_s - 300.0 or submits_used >= max_submits:
                    rd_final_decision = "BUDGET_OR_SUBMIT_CAP_REACHED"
                    rd_final_rationale = f"Stopped R&D cleanly (submits={submits_used}/{max_submits}, spend_rem=${sp_sum['remaining_usd']}, wall={wall_elapsed:.0f}s)."
                    break

                force_fin = (rd_decisions == rd_max_dec - 1) or (wall_elapsed >= max_wall_s - 600.0) or (sp_sum["remaining_usd"] < 0.45)
                flat_recent = [sn for turn_sns in rd_recent_turns[-2:] for sn in turn_sns]
                prompt = build_v6_1_rd_prompt(
                    run_idx=run_idx,
                    rd_step=rd_decisions + 1,
                    contract=contract,
                    budget_status=rd_b,
                    funding_snapshot=funding_snapshot,
                    diagnosis_report=diag_wrap,
                    working_notes=working_notes,
                    evidence_index=evidence_index,
                    recent_snippets=flat_recent,
                    submit_history=submit_history,
                    force_finalize=force_fin,
                    feedback=rd_feedback,
                )
                reply = _call_agent("rd", prompt)
                rd_decisions += 1
                try:
                    parsed = extract_json_block(reply)
                except Exception as exc:
                    rd_feedback = f"JSON parse error: {exc}. Output ONLY one valid ```json ... ``` block."
                    continue

                if isinstance(parsed.get("working_notes"), str) and parsed["working_notes"].strip():
                    working_notes = parsed["working_notes"][:8000]

                dec = str(parsed.get("decision", "")).strip()
                if dec == "NEED_EVIDENCE":
                    acts = parsed.get("actions")
                    if not isinstance(acts, list) or not acts:
                        if parsed.get("tool"):
                            acts = [{"tool": parsed.get("tool"), "params": parsed.get("params") or {}}]
                        else:
                            rd_feedback = "NEED_EVIDENCE requires either 'tool'+'params' or non-empty 'actions' list."
                            continue
                    turn_sns = []
                    for act in acts[:4]:
                        tname = str((act or {}).get("tool", "")).strip()
                        tparams = (act or {}).get("params") or {}
                        raw_res, was_cached, blocked = _execute_tool(tname, tparams, stage="rd")
                        sn = _record_evidence("rd", rd_decisions, tname, tparams, raw_res, was_cached, blocked)
                        turn_sns.append(sn)
                    rd_recent_turns.append(turn_sns)
                    rd_feedback = ""
                    continue

                if dec == "EXPERIMENT":
                    acts = parsed.get("actions")
                    if not isinstance(acts, list) or not acts:
                        if parsed.get("tool"):
                            acts = [{"tool": parsed.get("tool"), "params": parsed.get("params") or {}}]
                        else:
                            rd_feedback = "EXPERIMENT requires non-empty 'actions' list of {tool, params}."
                            continue
                    acts = acts[:4]
                    turn_sns = []
                    for act in acts:
                        tname = str((act or {}).get("tool", "")).strip()
                        tparams = (act or {}).get("params") or {}
                        raw_res, was_cached, blocked = _execute_tool(tname, tparams, stage="rd")
                        sn = _record_evidence("rd", rd_decisions, tname, tparams, raw_res, was_cached, blocked)
                        turn_sns.append(sn)
                        if not raw_res.get("ok"):
                            break
                    rd_recent_turns.append(turn_sns)
                    rd_feedback = ""
                    continue

                if dec == "SUBMIT":
                    if submits_used >= max_submits:
                        rd_feedback = f"Submit cap reached ({submits_used}/{max_submits}); output NO_GO to conclude."
                        continue
                    cid = str(parsed.get("candidate_id", "")).strip()
                    claim_lossless = bool(parsed.get("claim_lossless", True))
                    if not cid:
                        rd_feedback = "SUBMIT requires a non-empty 'candidate_id'."
                        continue
                    ok_r, msg_r, _ = spend_guard.reserve(f"official_submit:{cid}", 0.12)
                    if not ok_r:
                        rd_feedback = f"Cannot run SUBMIT: {msg_r}. Output NO_GO to conclude."
                        continue
                    submits_used += 1
                    t0_s = time.time()
                    succ_s = False
                    try:
                        res = modal.Function.from_name(action_app, "official_submit_eval_l4").remote(
                            contract=contract,
                            candidate_id=cid,
                            claim_lossless=claim_lossless,
                        )
                        succ_s = bool(res.get("ok"))
                    except Exception as exc:
                        res = {"ok": False, "verdict": "INFRA_ERROR", "error": f"{type(exc).__name__}: {exc}"}
                    finally:
                        spend_guard.settle(f"official_submit:{cid}", 0.12, time.time() - t0_s, succ_s)

                    sn = _record_evidence("rd", rd_decisions, "official_submit_eval", {"candidate_id": cid, "claim_lossless": claim_lossless, "directions": parsed.get("directions"), "summary": parsed.get("summary")}, res, False, False)
                    rd_recent_turns.append([sn])
                    submit_rec = {
                        "submit_idx": submits_used,
                        "evidence_id": sn["evidence_id"],
                        "candidate_id": cid,
                        "directions": parsed.get("directions"),
                        "summary": parsed.get("summary"),
                        "claim_lossless": claim_lossless,
                        "verdict": res.get("verdict"),
                        "config_only": res.get("config_only"),
                        "correctness_passed": (res.get("correctness") or {}).get("fp32_tf_gate_passed"),
                        "greedy_exact_match": (res.get("correctness") or {}).get("greedy_exact_match"),
                        "workloads": res.get("workloads"),
                        "reasons": res.get("reasons"),
                    }
                    submit_history.append(submit_rec)
                    if res.get("verdict") == "WIN" and not res.get("config_only"):
                        best_candidate_id = cid
                    print(f"  [SUBMIT #{submits_used}] cid={cid} verdict={res.get('verdict')} config_only={res.get('config_only')}", flush=True)
                    rd_feedback = ""
                    continue

                if dec == "NO_GO":
                    rd_final_decision = "NO_GO"
                    rd_final_rationale = str(parsed.get("rationale", ""))
                    if parsed.get("best_candidate_id"):
                        best_candidate_id = parsed.get("best_candidate_id")
                    print(f"  [rd step {rd_decisions:02d}] Agent concluded R&D (NO_GO). best_candidate_id={best_candidate_id}", flush=True)
                    break

                rd_feedback = f"Unknown R&D decision '{dec}'; expected NEED_EVIDENCE, EXPERIMENT, SUBMIT, or NO_GO."
        else:
            rd_final_decision = f"SKIPPED_DIAG_{diag_decision}"

        run_status["status"] = "COMPLETED"
        run_status["diag_decision"] = diag_decision
        run_status["diag_verified"] = diag_verified
        run_status["rd_final_decision"] = rd_final_decision
        run_status["best_candidate_id"] = best_candidate_id
        run_status["submits_count"] = len(submit_history)
        run_status["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    except Exception as exc:
        infra_failed = True
        if "isolation violation" in str(exc).lower():
            isolation_violation_error = str(exc)
            run_status["status"] = "ISOLATION_VIOLATION"
        else:
            run_status["status"] = "INFRA_ERROR"
        run_status["error"] = f"{type(exc).__name__}: {exc}"
        run_status["traceback"] = traceback.format_exc()[-2500:]
        run_status["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        print(f"[evo_loop_v6_1] {run_status['status']}: {exc}", flush=True)
    finally:
        all_loaded = sorted(set(f for s in isolation_steps for f in (s.get("loaded_user_instruction_files") or [])))
        codex_iso_summary = {
            "method": "fresh_per_call_HOME_and_CODEX_HOME_with_credential_symlinks_and_provider_only_config",
            "excluded_host_artifacts": ["AGENTS.md", "skills", "memories", "prompts", "projects", "mcp_servers", "hooks", "plugins"],
            "codex_home_entries": sorted(set(e for s in isolation_steps for e in (s.get("codex_home_entries") or []))),
            "steps_checked": len(isolation_steps),
            "isolation_verified": (len(isolation_steps) > 0) and (isolation_violation_error is None) and all(s.get("isolation_verified") for s in isolation_steps),
            "loaded_user_instruction_files": all_loaded,
            "violation_error": isolation_violation_error,
        }
        run_status["codex_isolation"] = codex_iso_summary
        run_status["funding_snapshot"] = funding_snapshot
        run_status["budgets_final"] = {
            "diag_decisions": diag_decisions,
            "rd_decisions": rd_decisions,
            "total_codex_steps": total_codex_steps,
            "builds_used": builds_used,
            "submits_used": submits_used,
            "wall_seconds_elapsed": round(time.time() - t_start, 2),
            "spend_summary": spend_guard.summary(),
        }
        status_path.write_text(json.dumps(run_status, indent=2, ensure_ascii=False), encoding="utf-8")

        rd_summary = {
            "run_id": run_idx,
            "contract_version": contract.get("contract_version"),
            "diag_decision": diag_decision,
            "diag_verified": diag_verified,
            "rd_final_decision": rd_final_decision,
            "rd_final_rationale": rd_final_rationale,
            "best_candidate_id": best_candidate_id,
            "submit_history": submit_history,
            "codex_isolation": codex_iso_summary,
            "budgets_final": run_status["budgets_final"],
        }
        rd_summary_path.write_text(json.dumps(rd_summary, indent=2, ensure_ascii=False), encoding="utf-8")

        manual_events = read_jsonl(manual_log_path)
        append_chained_jsonl(
            ledger_path,
            {
                "run_id": run_idx,
                "episode_id": f"v6.1-run-{run_idx:03d}",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "proxy_only": True,
                "mode": "autonomous_diagnosis_and_rd",
                "model": model,
                "manual_intervention": len(manual_events) > 0,
                "manual_interventions_count": len(manual_events),
                "manual_interventions_path": "manual_interventions.jsonl",
                "manual_interventions_sha256": safe_sha256_file(manual_log_path),
                "contract_snapshot_path": f"run_{run_idx:02d}/contract_snapshot.json",
                "contract_sha256": contract_sha,
                "registry_version": REGISTRY_V6_1_VERSION,
                "tool_versions": get_tool_versions_v6_1(),
                "selftest_path": f"selftest/selftest_{REGISTRY_V6_1_VERSION}.json",
                "selftest_sha256": selftest_sha,
                "kb_version": contract["knowledge_base"]["version"],
                "kb_sha256": kb_sha,
                "codex_isolation": codex_iso_summary,
                "codex_session_hashes": hash_matching_files(r_dir, "session_step_*.jsonl"),
                "spend_ledger_path": f"run_{run_idx:02d}/spend_ledger.json",
                "spend_ledger_sha256": safe_sha256_file(spend_path),
                "tool_trace_path": f"run_{run_idx:02d}/tool_trace.jsonl",
                "tool_trace_sha256": safe_sha256_file(trace_path),
                "diagnosis_report_path": f"run_{run_idx:02d}/diagnosis_report.json",
                "diagnosis_report_sha256": safe_sha256_file(diag_report_path),
                "rd_summary_path": f"run_{run_idx:02d}/rd_summary.json",
                "rd_summary_sha256": safe_sha256_file(rd_summary_path),
                "run_status_path": f"run_{run_idx:02d}/run_status.json",
                "run_status_sha256": safe_sha256_file(status_path),
                "evidence_hashes": hash_matching_files(ev_dir, "ev_*.json"),
                "prompt_hashes": hash_matching_files(r_dir, "prompt_*.txt"),
                "reply_hashes": hash_matching_files(r_dir, "reply_*.txt"),
                "codex_log_hashes": hash_matching_files(r_dir, "codex_*.jsonl"),
                "diag_decision": diag_decision,
                "diag_verified": diag_verified,
                "rd_final_decision": rd_final_decision,
                "best_candidate_id": best_candidate_id,
                "submits_count": len(submit_history),
                "spend_summary": spend_guard.summary(),
            },
        )
    if infra_failed:
        sys.exit(1)
    print(f"\n[evo_loop_v6_1] Done. Summary: {rd_summary_path} | submits={len(submit_history)} | best={best_candidate_id}", flush=True)


if __name__ == "__main__":
    main()
