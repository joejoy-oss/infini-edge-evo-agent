#!/usr/bin/env python3
"""
probe_selftest_v6_2.py: Mandatory pre-run self-test for InfiniEvo v6.2 (all 17 tools +
proactive KB index <= 4 KiB + __pycache__/.pyc hygiene + from_candidate_id cloning).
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
    REGISTRY_V6_2_VERSION,
    V6_1_REGISTRY,
    build_compact_kb_index,
    get_tool_versions_v6_1,
    run_calc_tool,
    run_knowledge_search_tool,
    run_read_config_tool,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = REPO_ROOT / "experiment_v6_2_l4.json"
DEFAULT_RUNS_DIR = REPO_ROOT / "runs_v6_2"
FORBIDDEN_SELFTEST_SUBSTRINGS = ("lm_head", "embed_tokens", "embed")


def _is_forbidden_tensor_name(name: str) -> bool:
    nl = str(name).lower()
    return any(tok in nl for tok in FORBIDDEN_SELFTEST_SUBSTRINGS)


def main():
    ap = argparse.ArgumentParser(description="Mandatory pre-run self-test for InfiniEvo v6.2")
    ap.add_argument("--contract", default=str(DEFAULT_CONTRACT))
    ap.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    args = ap.parse_args()

    contract = json.loads(Path(args.contract).resolve().read_text(encoding="utf-8"))
    runs_dir = Path(args.runs_dir).resolve()
    selftest_dir = runs_dir / "selftest"
    selftest_dir.mkdir(parents=True, exist_ok=True)
    out_path = selftest_dir / f"selftest_{REGISTRY_V6_2_VERSION}.json"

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
        print(f"  [selftest-v6.2] {name:24s} -> {st} | {detail.get('summary', '')}", flush=True)
        if not ok:
            errors.append(f"{name}: {detail.get('error') or detail.get('summary')}")

    print(f"========== probe_selftest_v6_2 ({REGISTRY_V6_2_VERSION}, profile={modal_profile}) ==========", flush=True)

    # Check proactive KB index <= 4096 bytes covering all 30 cards
    kb_idx = build_compact_kb_index(kb_path, max_bytes=3950)
    kb_data = json.loads(kb_path.read_text(encoding="utf-8"))
    all_ids_present = all(c["card_id"] in kb_idx for c in kb_data["cards"])
    kb_bytes = len(kb_idx.encode("utf-8"))
    _record("kb_index_check", bool(all_ids_present and kb_bytes <= 4096), {"summary": f"cards={len(kb_data['cards'])} all_present={all_ids_present} bytes={kb_bytes}/4096"})

    # 1..3 Local tools
    rc_res = run_read_config_tool(contract)
    _record("read_config", bool(rc_res.get("ok")), {"summary": f"model={rc_res.get('target', {}).get('model_id')}"})
    ks_res = run_knowledge_search_tool("speculative prompt lookup cuda graph", kb_path, max_cards=3)
    _record("knowledge_search", bool(ks_res.get("ok") and 1 <= int(ks_res.get("returned_count", 0)) <= 3), {"summary": f"returned={ks_res.get('returned_count')}"})
    dummy_store = {"ev_st": {"evidence_id": "ev_st", "raw_result": {"a": 12.0, "b": 3.0}}}
    c_res = run_calc_tool("a / b", ["ev_st"], dummy_store, {"a": {"evidence_id": "ev_st", "field": "a"}, "b": {"evidence_id": "ev_st", "field": "b"}})
    _record("calc", bool(c_res.get("ok") and abs(float(c_res.get("result", 0)) - 4.0) < 1e-6), {"summary": f"result={c_res.get('result')}"})

    import modal

    # 4..10 Remote diagnostic probes
    rq_res = modal.Function.from_name(repo_app, "remote_repo_query").remote("list_files", {"max_results": 5})
    _record("repo_query", bool(rq_res.get("ok")), {"summary": f"files={rq_res.get('total_indexed_files')}"})

    bw_res = modal.Function.from_name(probe_app, "probe_bandwidth_l4").remote(kind="copy", size_mb=32)
    _record("bandwidth_probe", bool(bw_res.get("ok") and float(bw_res.get("bandwidth_gbs", 0)) > 0), {"summary": f"{bw_res.get('bandwidth_gbs')} GB/s"})

    pf_res = modal.Function.from_name(probe_app, "probe_profile_l4").remote(contract=contract, workload="short_32_32", batch=1, enable_graph=False, phase="decode")
    ut = pf_res.get("uninstrumented_timing") or {}
    _record("profile", bool(pf_res.get("ok") and float(ut.get("ttft_ms", 0)) > 0), {"summary": f"ttft={ut.get('ttft_ms')}ms dstep={ut.get('decode_step_median_ms')}ms"})

    et_res = modal.Function.from_name(probe_app, "probe_execution_trace_l4").remote(contract=contract, workload="short_32_32", targets=["gemm"], batch=1, enable_graph=False)
    _record("execution_trace", bool(et_res.get("ok") and len(et_res.get("trace_results") or []) == 1), {"summary": f"status={(et_res.get('trace_results') or [{}])[0].get('status')}"})

    ml_res = modal.Function.from_name(probe_app, "probe_memory_list_tensors_l4").remote(contract=contract, scope="weights", page=1, page_size=80, sort_by="name_asc")
    safe_norms = [t for t in (ml_res.get("tensors") or []) if (not _is_forbidden_tensor_name(t.get("name", ""))) and ("norm" in str(t.get("name", "")).lower()) and int(t.get("nbytes", 0)) <= 65536]
    t1, t2 = (safe_norms[0], safe_norms[1]) if len(safe_norms) >= 2 else (None, None)
    selected_names = [t1["name"], t2["name"]] if (t1 and t2) else []
    _record("memory_list_tensors", bool(ml_res.get("ok") and t1 and t2), {"summary": f"selected={selected_names}"})

    fn_mc = modal.Function.from_name(probe_app, "probe_memory_compare_l4")
    c_same = fn_mc.remote(contract=contract, a=t1["tensor_id"], b=t1["name"])
    c_diff = fn_mc.remote(contract=contract, a=t1["tensor_id"], b=t2["tensor_id"])
    cmp_sha = (c_same.get("a") or {}).get("content_sha256")
    _record("memory_compare", bool(c_same.get("ok") and c_same.get("same_storage") is True and c_same.get("bitwise_equal") is True and c_diff.get("ok") and c_diff.get("bitwise_equal") is False), {"summary": f"same={c_same.get('bitwise_equal')} diff={c_diff.get('bitwise_equal')}"})

    fp1 = modal.Function.from_name(probe_app, "probe_memory_fingerprint_l4").remote(contract=contract, ids=[t1["tensor_id"], t1["name"]])
    h1a = ((fp1.get("fingerprints") or [{}])[0]).get("content_sha256")
    h1b = ((fp1.get("fingerprints") or [{}, {}])[1]).get("content_sha256") if len(fp1.get("fingerprints") or []) > 1 else None
    _record("memory_fingerprint", bool(fp1.get("ok") and h1a and h1a == h1b and h1a == cmp_sha), {"summary": f"sha16={str(h1a)[:16]}"})

    # 11..17 Action tools + hygiene check (NO __pycache__/.pyc!) + cloning from cand_01
    cid = "selftest_v6_2_ws"
    fn_patch = modal.Function.from_name(action_app, "action_workspace_patch_cpu")
    fn_diff = modal.Function.from_name(action_app, "action_workspace_diff_cpu")
    fn_revert = modal.Function.from_name(action_app, "action_workspace_revert_cpu")
    fn_build = modal.Function.from_name(action_app, "action_workspace_build_l4")
    fn_qb = modal.Function.from_name(action_app, "action_quick_bench_l4")
    fn_qc = modal.Function.from_name(action_app, "action_quick_correctness_l4")
    fn_exp = modal.Function.from_name(action_app, "action_gpu_experiment_l4")

    try:
        fn_revert.remote(candidate_id=cid, patch_id="all")
    except Exception:
        pass

    read_init = modal.Function.from_name(repo_app, "remote_repo_query").remote("read_ranges", {"file": "python/infinilm/__init__.py", "start_line": 1, "end_line": 10})
    raw_lines = [ln.split(": ", 1)[-1] if ": " in ln else ln for ln in (read_init.get("content", "").splitlines())]
    anchor = "\n".join(raw_lines[:5])
    bad_p = fn_patch.remote(candidate_id=cid, file="python/infinilm/__init__.py", search="NONEXISTENT_SENTINEL", replace="X")
    bad_pyc = fn_patch.remote(candidate_id=cid, file="python/infinilm/__pycache__/x.pyc", search="", replace="x")
    good_p = fn_patch.remote(candidate_id=cid, file="python/infinilm/__init__.py", search=anchor, replace=f"# v6.2 selftest comment\n{anchor}", description="selftest harmless comment")
    _record("workspace_patch", bool(bad_p.get("error_code") == "PATCH_SEARCH_NOT_FOUND" and bad_pyc.get("error_code") == "INVALID_PARAMS" and good_p.get("ok")), {"summary": f"patch={good_p.get('patch_id')} pyc_blocked={not bad_pyc.get('ok')}"})

    b_res = fn_build.remote(candidate_id=cid, rebuild_infinicore=False)
    _record("workspace_build", bool(b_res.get("ok")), {"summary": f"mode={b_res.get('build_mode')} ({b_res.get('elapsed_s')}s)"})

    d_res = fn_diff.remote(candidate_id=cid)
    has_pyc = any("__pycache__" in f or f.endswith(".pyc") for f in (d_res.get("modified_files") or []))
    _record("workspace_diff", bool(d_res.get("ok") and not has_pyc and d_res.get("modified_files") == ["python/infinilm/__init__.py"]), {"summary": f"files={d_res.get('modified_files')} pyc_clean={not has_pyc}"})

    e_res = fn_exp.remote(contract=contract, candidate_id=cid, code="import torch\nprint('OK_GPU', torch.cuda.get_device_name(0))\n", timeout_s=60)
    _record("gpu_experiment", bool(e_res.get("ok") and "OK_GPU" in (e_res.get("output") or "")), {"summary": (e_res.get("output") or "").strip()[:60]})

    qb_res = fn_qb.remote(contract=contract, candidate_id=cid, workloads=["short_32_32"])
    cm = (qb_res.get("candidate") or {}).get("short_32_32") or {}
    _record("quick_bench", bool(qb_res.get("ok") and float(cm.get("ttft_ms", 0)) > 0), {"summary": f"short_32_32 ttft={cm.get('ttft_ms')}ms tpot={cm.get('tpot_ms')}ms"})

    qc_res = fn_qc.remote(contract=contract, candidate_id=cid)
    _record("quick_correctness", bool(qc_res.get("ok") and qc_res.get("fp32_tf_gate_passed") is True and qc_res.get("greedy_exact_match") is True), {"summary": f"fp32={qc_res.get('fp32_tf_gate_passed')} greedy={qc_res.get('greedy_exact_match')}"})

    r_res = fn_revert.remote(candidate_id=cid, patch_id="all")
    _record("workspace_revert", bool(r_res.get("ok") and len(r_res.get("remaining_modified_files") or []) == 0), {"summary": f"remaining={r_res.get('remaining_modified_files')}"})

    # Verify cand_01 is intact on Volume for stacked self-evolution
    d_c1 = fn_diff.remote(candidate_id="cand_01")
    c1_pyc = any("__pycache__" in f or f.endswith(".pyc") for f in (d_c1.get("modified_files") or []))
    _record("prior_cand_01_check", bool(d_c1.get("ok") and len(d_c1.get("modified_files") or []) >= 6 and not c1_pyc), {"summary": f"cand_01 files={len(d_c1.get('modified_files') or [])} pyc_clean={not c1_pyc}"})

    missing = sorted(set(V6_1_REGISTRY.keys()) - set(checks.keys()))
    if missing:
        errors.append(f"Untested tools: {missing}")

    ok_b1, bill_after, _ = query_modal_metered_cost_usd(modal_profile)
    bill_delta = round(max(0.0, bill_after - bill_before), 4) if (ok_b0 and ok_b1 and bill_before is not None and bill_after is not None) else None
    passed = len(errors) == 0

    report = {
        "passed": passed,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "registry_version": REGISTRY_V6_2_VERSION,
        "tool_versions": get_tool_versions_v6_1(),
        "modal_profile": modal_profile,
        "selected_memory_selftest_tensors": selected_names,
        "forbidden_target_tensors_excluded": list(FORBIDDEN_SELFTEST_SUBSTRINGS),
        "elapsed_s": round(time.time() - t_start, 2),
        "modal_billing_delta_usd": bill_delta,
        "checks": checks,
        "errors": errors,
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[probe_selftest_v6_2] passed={passed} | checks={len(checks)} | delta=${bill_delta} | saved={out_path}", flush=True)
    if not passed:
        for e in errors:
            print("  FAIL:", e, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
