#!/usr/bin/env python3
"""
probe_selftest.py: Mandatory pre-diagnosis self-test for every tool in InfiniEvo v6.0 probe_registry.

Rules:
  - Tests EVERY registered tool with generic, model-agnostic parameters on Modal.
  - Memory tools MUST ONLY be tested on small unrelated tensors (e.g., norm weights);
    NEVER uses lm_head or embed_tokens tensors for self-test.
  - Self-test results are written ONLY to `<runs_dir>/selftest/selftest_<REGISTRY_VERSION>.json`
    and NEVER written to `<runs_dir>/probe_cache/` or exposed in any diagnosis prompt.
  - Diagnosis runs are refused unless self-test passes for the exact current REGISTRY_VERSION
    and tool_versions.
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
    PROBE_REGISTRY,
    REGISTRY_VERSION,
    get_tool_versions,
    run_calc_tool,
    run_knowledge_search_tool,
    run_read_config_tool,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = REPO_ROOT / "experiment_v6_0_l4.json"
DEFAULT_RUNS_DIR = REPO_ROOT / "runs_v6_0"
FORBIDDEN_SELFTEST_SUBSTRINGS = ("lm_head", "embed_tokens", "embed")


def _is_forbidden_tensor_name(name: str) -> bool:
    nl = str(name).lower()
    return any(tok in nl for tok in FORBIDDEN_SELFTEST_SUBSTRINGS)


def main():
    ap = argparse.ArgumentParser(description="Mandatory pre-diagnosis probe_registry self-test")
    ap.add_argument("--contract", default=str(DEFAULT_CONTRACT))
    ap.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    args = ap.parse_args()

    contract = json.loads(Path(args.contract).resolve().read_text(encoding="utf-8"))
    runs_dir = Path(args.runs_dir).resolve()
    selftest_dir = runs_dir / "selftest"
    selftest_dir.mkdir(parents=True, exist_ok=True)
    out_path = selftest_dir / f"selftest_{REGISTRY_VERSION}.json"

    modal_profile = contract["target"].get("modal_profile", "modal2")
    probe_app = contract["target"].get("probe_modal_app", "infinievo-v6-probes-l4")
    repo_app = contract["target"].get("repo_query_modal_app", "infinievo-v3-l4")
    kb_path = (REPO_ROOT / contract["knowledge_base"]["path"]).resolve()
    os.environ["MODAL_PROFILE"] = modal_profile

    ok_b0, bill_before, _ = query_modal_metered_cost_usd(modal_profile)
    t_start = time.time()
    checks: dict[str, dict] = {}
    errors: list[str] = []

    def _record(name: str, ok: bool, detail: dict):
        checks[name] = {"ok": bool(ok), **detail}
        status = "PASS" if ok else "FAIL"
        print(f"  [selftest] {name:24s} -> {status} | {detail.get('summary', '')}", flush=True)
        if not ok:
            errors.append(f"{name}: {detail.get('error') or detail.get('summary')}")

    print(f"========== probe_selftest ({REGISTRY_VERSION}, profile={modal_profile}) ==========", flush=True)

    # 1. read_config
    rc_res = run_read_config_tool(contract)
    _record(
        "read_config",
        bool(rc_res.get("ok") and rc_res.get("target", {}).get("model_id")),
        {"summary": f"model={rc_res.get('target', {}).get('model_id')}"},
    )

    # 2. knowledge_search
    ks_res = run_knowledge_search_tool("roofline bandwidth", kb_path, max_cards=3)
    _record(
        "knowledge_search",
        bool(ks_res.get("ok") and 1 <= int(ks_res.get("returned_count", 0)) <= 3),
        {"summary": f"returned={ks_res.get('returned_count')}"},
    )

    # 3. calc
    dummy_store = {"ev_st": {"evidence_id": "ev_st", "raw_result": {"a": 12.5, "b": 7.5}}}
    calc_res = run_calc_tool(
        expr="x + y",
        evidence_ids=["ev_st"],
        evidence_store=dummy_store,
        bindings={"x": {"evidence_id": "ev_st", "field": "a"}, "y": {"evidence_id": "ev_st", "field": "b"}},
    )
    _record(
        "calc",
        bool(calc_res.get("ok") and abs(float(calc_res.get("result", 0)) - 20.0) < 1e-6),
        {"summary": f"result={calc_res.get('result')}"},
    )

    import modal

    # 4. repo_query
    try:
        fn_rq = modal.Function.from_name(repo_app, "remote_repo_query")
        rq_res = fn_rq.remote("list_files", {"max_results": 5})
        _record("repo_query", bool(rq_res.get("ok")), {"summary": f"keys={list(rq_res.keys())[:4]}"})
    except Exception as exc:
        _record("repo_query", False, {"error": f"{type(exc).__name__}: {exc}"})

    # 5. bandwidth_probe (small 32MB copy)
    try:
        fn_bw = modal.Function.from_name(probe_app, "probe_bandwidth_l4")
        bw_res = fn_bw.remote(kind="copy", size_mb=32)
        ok_bw = bool(bw_res.get("ok") and float(bw_res.get("bandwidth_gbs", 0)) > 0)
        _record("bandwidth_probe", ok_bw, {"summary": f"{bw_res.get('bandwidth_gbs')} GB/s", "error": bw_res.get("error")})
    except Exception as exc:
        _record("bandwidth_probe", False, {"error": f"{type(exc).__name__}: {exc}"})

    # 6. profile (short_32_32 decode, verify TTFT present!)
    try:
        fn_pf = modal.Function.from_name(probe_app, "probe_profile_l4")
        pf_res = fn_pf.remote(contract=contract, workload="short_32_32", batch=1, enable_graph=False, phase="decode")
        ut = pf_res.get("uninstrumented_timing") or {}
        ok_pf = bool(
            pf_res.get("ok")
            and float(ut.get("ttft_ms", 0)) > 0
            and float(ut.get("decode_step_median_ms", 0)) > 0
            and len(pf_res.get("top_ops") or []) > 0
        )
        _record(
            "profile",
            ok_pf,
            {
                "summary": f"ttft={ut.get('ttft_ms')}ms dstep={ut.get('decode_step_median_ms')}ms ops={len(pf_res.get('top_ops') or [])}",
                "error": pf_res.get("error"),
            },
        )
    except Exception as exc:
        _record("profile", False, {"error": f"{type(exc).__name__}: {exc}"})

    # 7. execution_trace
    try:
        fn_et = modal.Function.from_name(probe_app, "probe_execution_trace_l4")
        et_res = fn_et.remote(contract=contract, workload="short_32_32", targets=["gemm"], batch=1, enable_graph=False)
        ok_et = bool(et_res.get("ok") and len(et_res.get("trace_results") or []) == 1)
        _record(
            "execution_trace",
            ok_et,
            {"summary": f"results={et_res.get('trace_results')}", "error": et_res.get("error")},
        )
    except Exception as exc:
        _record("execution_trace", False, {"error": f"{type(exc).__name__}: {exc}"})

    # 8. memory_list_tensors -> pick two small non-embedding, non-lm_head tensors (e.g. norm weights)
    t1, t2 = None, None
    selected_tensor_names: list[str] = []
    try:
        fn_ml = modal.Function.from_name(probe_app, "probe_memory_list_tensors_l4")
        ml_res = fn_ml.remote(contract=contract, scope="weights", page=1, page_size=80, sort_by="name_asc")
        tensors = ml_res.get("tensors") or []
        # Strictly exclude lm_head / embed_tokens; prefer small norm weights
        safe_norms = [
            t for t in tensors
            if (not _is_forbidden_tensor_name(t.get("name", "")))
            and ("norm" in str(t.get("name", "")).lower())
            and int(t.get("nbytes", 0)) <= 65536
        ]
        safe_small = safe_norms if len(safe_norms) >= 2 else [
            t for t in tensors
            if (not _is_forbidden_tensor_name(t.get("name", "")))
            and int(t.get("nbytes", 0)) <= 1048576
        ]
        if len(safe_small) >= 2:
            t1, t2 = safe_small[0], safe_small[1]
            selected_tensor_names = [t1["name"], t2["name"]]
        ok_ml = bool(ml_res.get("ok") and t1 is not None and t2 is not None and ml_res.get("storage_id_scope"))
        _record(
            "memory_list_tensors",
            ok_ml,
            {
                "summary": f"total={ml_res.get('total_tensors_in_scope')} selected={selected_tensor_names}",
                "selected_tensors": selected_tensor_names,
                "error": ml_res.get("error"),
            },
        )
    except Exception as exc:
        _record("memory_list_tensors", False, {"error": f"{type(exc).__name__}: {exc}"})

    # 9. memory_compare (self-equal via tensor_id vs name, AND distinct-unequal via two different small norm tensors)
    cmp_self_sha = None
    if t1 and t2:
        try:
            assert not _is_forbidden_tensor_name(t1["name"]) and not _is_forbidden_tensor_name(t2["name"])
            fn_mc = modal.Function.from_name(probe_app, "probe_memory_compare_l4")
            cmp_same = fn_mc.remote(contract=contract, a=t1["tensor_id"], b=t1["name"])
            cmp_diff = fn_mc.remote(contract=contract, a=t1["tensor_id"], b=t2["tensor_id"])
            cmp_self_sha = (cmp_same.get("a") or {}).get("content_sha256")
            ok_same = bool(
                cmp_same.get("ok")
                and cmp_same.get("same_storage") is True
                and cmp_same.get("bitwise_equal") is True
                and cmp_self_sha
            )
            ok_diff = bool(
                cmp_diff.get("ok")
                and cmp_diff.get("same_storage") is False
                and cmp_diff.get("bitwise_equal") is False
            )
            _record(
                "memory_compare",
                ok_same and ok_diff,
                {
                    "summary": f"self({t1['name']}): eq={cmp_same.get('bitwise_equal')} same_storage={cmp_same.get('same_storage')} | diff({t1['name']} vs {t2['name']}): eq={cmp_diff.get('bitwise_equal')}",
                    "error": cmp_same.get("error") or cmp_diff.get("error"),
                },
            )
        except Exception as exc:
            _record("memory_compare", False, {"error": f"{type(exc).__name__}: {exc}"})
    else:
        _record("memory_compare", False, {"error": "Skipped because memory_list_tensors did not yield 2 safe small tensors"})

    # 10. memory_fingerprint (run twice on same small norm tensor via tensor_id and name; hashes must match each other & memory_compare)
    if t1:
        try:
            assert not _is_forbidden_tensor_name(t1["name"])
            fn_mf = modal.Function.from_name(probe_app, "probe_memory_fingerprint_l4")
            fp1 = fn_mf.remote(contract=contract, ids=[t1["tensor_id"], t1["name"]])
            fp2 = fn_mf.remote(contract=contract, ids=[t1["tensor_id"]])
            h1a = ((fp1.get("fingerprints") or [{}])[0]).get("content_sha256")
            h1b = ((fp1.get("fingerprints") or [{}, {}])[1]).get("content_sha256") if len(fp1.get("fingerprints") or []) > 1 else None
            h2 = ((fp2.get("fingerprints") or [{}])[0]).get("content_sha256")
            ok_fp = bool(
                fp1.get("ok")
                and fp2.get("ok")
                and h1a
                and h1a == h1b
                and h1a == h2
                and (cmp_self_sha is None or h1a == cmp_self_sha)
            )
            _record(
                "memory_fingerprint",
                ok_fp,
                {
                    "summary": f"tensor={t1['name']} sha_match_2x_and_cmp={ok_fp} sha16={str(h1a)[:16]}",
                    "error": fp1.get("error") or fp2.get("error"),
                },
            )
        except Exception as exc:
            _record("memory_fingerprint", False, {"error": f"{type(exc).__name__}: {exc}"})
    else:
        _record("memory_fingerprint", False, {"error": "Skipped because memory_list_tensors did not yield a safe small tensor"})

    # Ensure every tool in PROBE_REGISTRY was tested
    missing_tools = sorted(set(PROBE_REGISTRY.keys()) - set(checks.keys()))
    if missing_tools:
        errors.append(f"Untested registered tools: {missing_tools}")

    ok_b1, bill_after, _ = query_modal_metered_cost_usd(modal_profile)
    bill_delta = round(max(0.0, bill_after - bill_before), 4) if (ok_b0 and ok_b1 and bill_before is not None and bill_after is not None) else None
    passed = len(errors) == 0

    report = {
        "passed": passed,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "registry_version": REGISTRY_VERSION,
        "tool_versions": get_tool_versions(),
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
    print(f"\n[probe_selftest] passed={passed} | tools={len(checks)}/{len(PROBE_REGISTRY)} | delta=${bill_delta} | saved={out_path}", flush=True)
    if not passed:
        for e in errors:
            print("  FAIL:", e, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
