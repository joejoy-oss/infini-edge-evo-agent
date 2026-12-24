#!/usr/bin/env python3
"""
probe_selftest_v6_1.py: Mandatory pre-run self-test for ALL 17 tools in InfiniEvo v6.1
(10 diagnostic probes + 7 workspace/action tools).

Rules:
  - Tests all 10 diagnostic probes (memory_* strictly on small norm weights, NEVER lm_head/embed_tokens).
  - Tests all 7 action tools via a harmless comment patch on python/infinilm/__init__.py,
    diff, build, gpu_experiment, quick_bench, quick_correctness, and full revert.
  - Also verifies workspace_patch returns nearby_lines on search mismatch.
  - Writes results ONLY to <runs_dir>/selftest/selftest_v6.1.0.json (NEVER into probe_cache or prompts).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_verifier import query_modal_metered_cost_usd
from probe_registry import (
    REGISTRY_V6_1_VERSION,
    V6_1_REGISTRY,
    get_tool_versions_v6_1,
    run_calc_tool,
    run_knowledge_search_tool,
    run_read_config_tool,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = REPO_ROOT / "experiment_v6_1_l4.json"
DEFAULT_RUNS_DIR = REPO_ROOT / "runs_v6_1"
FORBIDDEN_SELFTEST_SUBSTRINGS = ("lm_head", "embed_tokens", "embed")


def _is_forbidden_tensor_name(name: str) -> bool:
    nl = str(name).lower()
    return any(tok in nl for tok in FORBIDDEN_SELFTEST_SUBSTRINGS)


def main():
    ap = argparse.ArgumentParser(description="Mandatory pre-run self-test for all 17 InfiniEvo v6.1 tools")
    ap.add_argument("--contract", default=str(DEFAULT_CONTRACT))
    ap.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    args = ap.parse_args()

    contract = json.loads(Path(args.contract).resolve().read_text(encoding="utf-8"))
    runs_dir = Path(args.runs_dir).resolve()
    selftest_dir = runs_dir / "selftest"
    selftest_dir.mkdir(parents=True, exist_ok=True)
    out_path = selftest_dir / f"selftest_{REGISTRY_V6_1_VERSION}.json"

    modal_profile = contract["target"].get("modal_profile", "modal2")
    probe_app = contract["target"].get("probe_modal_app", "infinievo-v6-probes-l4")
    action_app = contract["target"].get("action_modal_app", "infinievo-v6-1-actions-l4")
    repo_app = contract["target"].get("repo_query_modal_app", "infinievo-v3-l4")
    kb_path = (REPO_ROOT / contract["knowledge_base"]["path"]).resolve()
    os.environ["MODAL_PROFILE"] = modal_profile

    ok_b0, bill_before, _ = query_modal_metered_cost_usd(modal_profile)
    t_start = time.time()
    checks: dict[str, dict] = {}
    errors: list[str] = []

    def _record(name: str, ok: bool, detail: dict):
        checks[name] = {"ok": bool(ok), **detail}
        st = "PASS" if ok else "FAIL"
        print(f"  [selftest-v6.1] {name:24s} -> {st} | {detail.get('summary', '')}", flush=True)
        if not ok:
            errors.append(f"{name}: {detail.get('error') or detail.get('summary')}")

    print(f"========== probe_selftest_v6_1 ({REGISTRY_V6_1_VERSION}, profile={modal_profile}) ==========", flush=True)

    # --- Part A: 10 diagnostic tools ---
    rc_res = run_read_config_tool(contract)
    _record("read_config", bool(rc_res.get("ok")), {"summary": f"model={rc_res.get('target', {}).get('model_id')}"})

    ks_res = run_knowledge_search_tool("speculative prompt lookup weight tying", kb_path, max_cards=3)
    _record("knowledge_search", bool(ks_res.get("ok") and 1 <= int(ks_res.get("returned_count", 0)) <= 3), {"summary": f"kb={ks_res.get('kb_version')} returned={ks_res.get('returned_count')}"})

    dummy_store = {"ev_st": {"evidence_id": "ev_st", "raw_result": {"a": 10.0, "b": 2.5}}}
    c_res = run_calc_tool("a / b", ["ev_st"], dummy_store, {"a": {"evidence_id": "ev_st", "field": "a"}, "b": {"evidence_id": "ev_st", "field": "b"}})
    _record("calc", bool(c_res.get("ok") and abs(float(c_res.get("result", 0)) - 4.0) < 1e-6), {"summary": f"result={c_res.get('result')}"})

    import modal

    try:
        rq_res = modal.Function.from_name(repo_app, "remote_repo_query").remote("list_files", {"max_results": 5})
        _record("repo_query", bool(rq_res.get("ok")), {"summary": f"files={rq_res.get('total_indexed_files')}"})
    except Exception as exc:
        _record("repo_query", False, {"error": f"{type(exc).__name__}: {exc}"})

    try:
        bw_res = modal.Function.from_name(probe_app, "probe_bandwidth_l4").remote(kind="copy", size_mb=32)
        _record("bandwidth_probe", bool(bw_res.get("ok") and float(bw_res.get("bandwidth_gbs", 0)) > 0), {"summary": f"{bw_res.get('bandwidth_gbs')} GB/s", "error": bw_res.get("error")})
    except Exception as exc:
        _record("bandwidth_probe", False, {"error": f"{type(exc).__name__}: {exc}"})

    try:
        pf_res = modal.Function.from_name(probe_app, "probe_profile_l4").remote(contract=contract, workload="short_32_32", batch=1, enable_graph=False, phase="decode")
        ut = pf_res.get("uninstrumented_timing") or {}
        _record("profile", bool(pf_res.get("ok") and float(ut.get("ttft_ms", 0)) > 0), {"summary": f"ttft={ut.get('ttft_ms')}ms dstep={ut.get('decode_step_median_ms')}ms", "error": pf_res.get("error")})
    except Exception as exc:
        _record("profile", False, {"error": f"{type(exc).__name__}: {exc}"})

    try:
        et_res = modal.Function.from_name(probe_app, "probe_execution_trace_l4").remote(contract=contract, workload="short_32_32", targets=["gemm"], batch=1, enable_graph=False)
        _record("execution_trace", bool(et_res.get("ok") and len(et_res.get("trace_results") or []) == 1), {"summary": f"status={(et_res.get('trace_results') or [{}])[0].get('status')}", "error": et_res.get("error")})
    except Exception as exc:
        _record("execution_trace", False, {"error": f"{type(exc).__name__}: {exc}"})

    t1, t2 = None, None
    selected_tensor_names: list[str] = []
    try:
        ml_res = modal.Function.from_name(probe_app, "probe_memory_list_tensors_l4").remote(contract=contract, scope="weights", page=1, page_size=80, sort_by="name_asc")
        tensors = ml_res.get("tensors") or []
        safe_norms = [t for t in tensors if (not _is_forbidden_tensor_name(t.get("name", ""))) and ("norm" in str(t.get("name", "")).lower()) and int(t.get("nbytes", 0)) <= 65536]
        if len(safe_norms) >= 2:
            t1, t2 = safe_norms[0], safe_norms[1]
            selected_tensor_names = [t1["name"], t2["name"]]
        _record("memory_list_tensors", bool(ml_res.get("ok") and t1 and t2), {"summary": f"selected={selected_tensor_names}", "error": ml_res.get("error")})
    except Exception as exc:
        _record("memory_list_tensors", False, {"error": f"{type(exc).__name__}: {exc}"})

    cmp_sha = None
    if t1 and t2:
        try:
            assert not _is_forbidden_tensor_name(t1["name"]) and not _is_forbidden_tensor_name(t2["name"])
            fn_mc = modal.Function.from_name(probe_app, "probe_memory_compare_l4")
            c_same = fn_mc.remote(contract=contract, a=t1["tensor_id"], b=t1["name"])
            c_diff = fn_mc.remote(contract=contract, a=t1["tensor_id"], b=t2["tensor_id"])
            cmp_sha = (c_same.get("a") or {}).get("content_sha256")
            ok_mc = bool(c_same.get("ok") and c_same.get("same_storage") is True and c_same.get("bitwise_equal") is True and c_diff.get("ok") and c_diff.get("bitwise_equal") is False)
            _record("memory_compare", ok_mc, {"summary": f"same={c_same.get('bitwise_equal')} diff={c_diff.get('bitwise_equal')}", "error": c_same.get("error") or c_diff.get("error")})
        except Exception as exc:
            _record("memory_compare", False, {"error": f"{type(exc).__name__}: {exc}"})
    else:
        _record("memory_compare", False, {"error": "Missing selftest norm tensors"})

    if t1:
        try:
            fn_mf = modal.Function.from_name(probe_app, "probe_memory_fingerprint_l4")
            fp1 = fn_mf.remote(contract=contract, ids=[t1["tensor_id"], t1["name"]])
            h1a = ((fp1.get("fingerprints") or [{}])[0]).get("content_sha256")
            h1b = ((fp1.get("fingerprints") or [{}, {}])[1]).get("content_sha256") if len(fp1.get("fingerprints") or []) > 1 else None
            ok_mf = bool(fp1.get("ok") and h1a and h1a == h1b and (cmp_sha is None or h1a == cmp_sha))
            _record("memory_fingerprint", ok_mf, {"summary": f"sha_match={ok_mf} sha16={str(h1a)[:16]}", "error": fp1.get("error")})
        except Exception as exc:
            _record("memory_fingerprint", False, {"error": f"{type(exc).__name__}: {exc}"})
    else:
        _record("memory_fingerprint", False, {"error": "Missing selftest norm tensor"})

    # --- Part B: 7 v6.1 action tools (harmless comment patch -> diff -> build -> gpu_experiment -> quick_bench -> quick_correctness -> revert) ---
    cid = "selftest_v6_1_ws"
    fn_patch = modal.Function.from_name(action_app, "action_workspace_patch_cpu")
    fn_diff = modal.Function.from_name(action_app, "action_workspace_diff_cpu")
    fn_revert = modal.Function.from_name(action_app, "action_workspace_revert_cpu")
    fn_build = modal.Function.from_name(action_app, "action_workspace_build_l4")
    fn_qb = modal.Function.from_name(action_app, "action_quick_bench_l4")
    fn_qc = modal.Function.from_name(action_app, "action_quick_correctness_l4")
    fn_exp = modal.Function.from_name(action_app, "action_gpu_experiment_l4")

    # Clean workspace first if leftover
    try:
        fn_revert.remote(candidate_id=cid, patch_id="all")
    except Exception:
        pass

    # 11. workspace_patch (also verify mismatch returns nearby_lines)
    try:
        read_init = modal.Function.from_name(repo_app, "remote_repo_query").remote("read_ranges", {"file": "python/infinilm/__init__.py", "start_line": 1, "end_line": 10})
        raw_lines = [ln.split(": ", 1)[-1] if ": " in ln else ln for ln in (read_init.get("content", "").splitlines())]
        anchor_block = "\n".join(raw_lines[:5])
        # Check mismatch helper
        bad_p = fn_patch.remote(candidate_id=cid, file="python/infinilm/__init__.py", search="NONEXISTENT_SENTINEL_XYZ", replace="X", description="mismatch test")
        ok_mismatch = (bad_p.get("ok") is False and bad_p.get("error_code") == "PATCH_SEARCH_NOT_FOUND" and bool(bad_p.get("nearby_lines")))
        good_p = fn_patch.remote(
            candidate_id=cid,
            file="python/infinilm/__init__.py",
            search=anchor_block,
            replace=f"# v6.1 selftest harmless comment\n{anchor_block}",
            description="harmless comment for selftest",
        )
        _record("workspace_patch", bool(ok_mismatch and good_p.get("ok")), {"summary": f"patch_id={good_p.get('patch_id')} mismatch_nearby={ok_mismatch}", "error": good_p.get("error")})
    except Exception as exc:
        _record("workspace_patch", False, {"error": f"{type(exc).__name__}: {exc}"})

    # 12. workspace_diff
    try:
        d_res = fn_diff.remote(candidate_id=cid)
        ok_d = bool(d_res.get("ok") and "python/infinilm/__init__.py" in (d_res.get("modified_files") or []) and d_res.get("config_only") is False)
        _record("workspace_diff", ok_d, {"summary": f"files={d_res.get('modified_files')} config_only={d_res.get('config_only')}", "error": d_res.get("error")})
    except Exception as exc:
        _record("workspace_diff", False, {"error": f"{type(exc).__name__}: {exc}"})

    # 13. workspace_build
    try:
        b_res = fn_build.remote(candidate_id=cid, rebuild_infinicore=False)
        _record("workspace_build", bool(b_res.get("ok")), {"summary": f"mode={b_res.get('build_mode')} ({b_res.get('elapsed_s')}s)", "error": b_res.get("error")})
    except Exception as exc:
        _record("workspace_build", False, {"error": f"{type(exc).__name__}: {exc}"})

    # 14. gpu_experiment
    try:
        exp_code = "import os, torch, infinilm\nprint('GPU:', torch.cuda.get_device_name(0), 'MODEL_DIR_EXISTS:', os.path.isdir(os.environ['INFINIEVO_MODEL_DIR']))\n"
        e_res = fn_exp.remote(contract=contract, candidate_id=cid, code=exp_code, timeout_s=60)
        ok_e = bool(e_res.get("ok") and "MODEL_DIR_EXISTS: True" in (e_res.get("output") or ""))
        _record("gpu_experiment", ok_e, {"summary": (e_res.get("output") or "").strip()[:80], "error": e_res.get("error")})
    except Exception as exc:
        _record("gpu_experiment", False, {"error": f"{type(exc).__name__}: {exc}"})

    # 15. quick_bench (short_32_32 to keep selftest fast)
    try:
        qb_res = fn_qb.remote(contract=contract, candidate_id=cid, workloads=["short_32_32"])
        cm = (qb_res.get("candidate") or {}).get("short_32_32") or {}
        ok_qb = bool(qb_res.get("ok") and float(cm.get("ttft_ms", 0)) > 0 and float(cm.get("tpot_ms", 0)) > 0 and float(cm.get("run_phase_peak_vram_mb", 0)) > 0)
        _record("quick_bench", ok_qb, {"summary": f"short_32_32 ttft={cm.get('ttft_ms')}ms tpot={cm.get('tpot_ms')}ms vram={cm.get('run_phase_peak_vram_mb')}MB", "error": qb_res.get("error")})
    except Exception as exc:
        _record("quick_bench", False, {"error": f"{type(exc).__name__}: {exc}"})

    # 16. quick_correctness (FP32-calibrated TF logits + greedy exact match; also warms permanent v6.1 oracle!)
    try:
        qc_res = fn_qc.remote(contract=contract, candidate_id=cid)
        ok_qc = bool(qc_res.get("ok") and qc_res.get("fp32_tf_gate_passed") is True and qc_res.get("greedy_exact_match") is True)
        _record("quick_correctness", ok_qc, {"summary": f"fp32_tf={qc_res.get('fp32_tf_gate_passed')} greedy_exact={qc_res.get('greedy_exact_match')}", "error": qc_res.get("error") or str(qc_res.get("errors") or "")})
    except Exception as exc:
        _record("quick_correctness", False, {"error": f"{type(exc).__name__}: {exc}"})

    # 17. workspace_revert
    try:
        r_res = fn_revert.remote(candidate_id=cid, patch_id="all")
        ok_r = bool(r_res.get("ok") and len(r_res.get("remaining_modified_files") or []) == 0)
        _record("workspace_revert", ok_r, {"summary": f"reverted={r_res.get('reverted_patch_ids')} remaining={r_res.get('remaining_modified_files')}", "error": r_res.get("error")})
    except Exception as exc:
        _record("workspace_revert", False, {"error": f"{type(exc).__name__}: {exc}"})

    missing_tools = sorted(set(V6_1_REGISTRY.keys()) - set(checks.keys()))
    if missing_tools:
        errors.append(f"Untested tools: {missing_tools}")

    ok_b1, bill_after, _ = query_modal_metered_cost_usd(modal_profile)
    bill_delta = round(max(0.0, bill_after - bill_before), 4) if (ok_b0 and ok_b1 and bill_before is not None and bill_after is not None) else None
    passed = len(errors) == 0

    report = {
        "passed": passed,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "registry_version": REGISTRY_V6_1_VERSION,
        "tool_versions": get_tool_versions_v6_1(),
        "modal_profile": modal_profile,
        "selected_memory_selftest_tensors": selected_tensor_names,
        "forbidden_target_tensors_excluded": list(FORBIDDEN_SELFTEST_SUBSTRINGS),
        "elapsed_s": round(time.time() - t_start, 2),
        "modal_billing_before_usd": bill_before,
        "modal_billing_after_usd": bill_after,
        "modal_billing_delta_usd": bill_delta,
        "checks": checks,
        "errors": errors,
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[probe_selftest_v6_1] passed={passed} | tools={len(checks)}/{len(V6_1_REGISTRY)} | delta=${bill_delta} | saved={out_path}", flush=True)
    if not passed:
        for e in errors:
            print("  FAIL:", e, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
