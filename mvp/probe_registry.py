#!/usr/bin/env python3
"""
probe_registry.py: Unified, model-agnostic & hardware-agnostic diagnostic probe registry
for InfiniEvo v6.0 autonomous diagnosis closed loop.

Every registered tool declares:
  - name, version, cost_class ('local_readonly' | 'remote_readonly' | 'gpu_probe')
  - est_duration_s, est_cost_usd
  - params_schema & generic description (valid on any model and any device)

Also provides deterministic local tools (`read_config`, `calc`, `knowledge_search`)
and deterministic cache key computation.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import operator
import re
from pathlib import Path
from typing import Any

REGISTRY_VERSION = "v6.0.4"

PROBE_REGISTRY: dict[str, dict[str, Any]] = {
    "profile": {
        "name": "profile",
        "version": "1.1.0",
        "cost_class": "gpu_probe",
        "est_duration_s": 40.0,
        "est_cost_usd": 0.03,
        "params_schema": {
            "workload": "string (workload name from read_config, e.g. 'med_128_32' or 'concurrent_batch4')",
            "batch": "int >= 1 (default from workload)",
            "enable_graph": "bool (default from contract target.enable_graph)",
            "phase": "string in ['prefill', 'decode', 'all'] (default 'decode')",
            "use_cache": "bool (default true)",
            "cache_only": "bool (default false; free local cache check without launching GPU)",
        },
        "description": "Diagnostic-only runtime profile returning raw operator durations, call counts, device busy time, uninstrumented wall time, TTFT (ttft_ms and prefill_phase_median_ms), decode step latency, throughput, and kernel launch counts for a chosen workload, batch size, graph setting, and phase. Not an official benchmark score.",
    },
    "bandwidth_probe": {
        "name": "bandwidth_probe",
        "version": "1.1.0",
        "cost_class": "gpu_probe",
        "est_duration_s": 12.0,
        "est_cost_usd": 0.01,
        "params_schema": {
            "kind": "string in ['read', 'copy', 'triad'] (default 'copy')",
            "size_mb": "int in [16, 512] (default 256)",
            "use_cache": "bool (default true)",
            "cache_only": "bool (default false)",
        },
        "description": "Measure sustained device memory bandwidth on the target accelerator for a streaming read, copy, or triad kernel at the requested buffer size, plus instantaneous device clock/power telemetry.",
    },
    "memory_list_tensors": {
        "name": "memory_list_tensors",
        "version": "1.1.0",
        "cost_class": "gpu_probe",
        "est_duration_s": 35.0,
        "est_cost_usd": 0.03,
        "params_schema": {
            "scope": "string in ['all', 'weights', 'runtime', 'cache'] (default 'all')",
            "page": "int >= 1 (default 1)",
            "page_size": "int in [10, 80] (default 40)",
            "sort_by": "string in ['nbytes_desc', 'name_asc'] (default 'nbytes_desc')",
            "use_cache": "bool (default true)",
            "cache_only": "bool (default false)",
        },
        "description": "List live engine tensors (stable cross-process tensor_id derived from name/shape/dtype, exact name, shape, dtype, device, current-process storage_id, nbytes) with pagination, alongside allocator allocated/reserved bytes and both load-phase and run-phase peak VRAM/RSS watermarks. storage_id is only comparable within a single probe call.",
    },
    "memory_fingerprint": {
        "name": "memory_fingerprint",
        "version": "1.2.0",
        "cost_class": "gpu_probe",
        "est_duration_s": 30.0,
        "est_cost_usd": 0.025,
        "params_schema": {
            "ids": "list[string] of 1..16 stable tensor_ids OR exact tensor names from memory_list_tensors",
            "use_cache": "bool (default true)",
            "cache_only": "bool (default false)",
        },
        "description": "Compute exact SHA-256 content hashes and metadata for the specific tensors requested by stable tensor_id or exact tensor name.",
    },
    "memory_compare": {
        "name": "memory_compare",
        "version": "1.2.0",
        "cost_class": "gpu_probe",
        "est_duration_s": 30.0,
        "est_cost_usd": 0.025,
        "params_schema": {
            "a": "string stable tensor_id OR exact tensor name from memory_list_tensors",
            "b": "string stable tensor_id OR exact tensor name from memory_list_tensors",
            "use_cache": "bool (default true)",
            "cache_only": "bool (default false)",
        },
        "description": "Compare two explicitly specified tensors (by stable tensor_id or exact tensor name) within the same probe process for storage identity, shape/dtype match, and exact bitwise content equality.",
    },
    "execution_trace": {
        "name": "execution_trace",
        "version": "1.1.0",
        "cost_class": "gpu_probe",
        "est_duration_s": 40.0,
        "est_cost_usd": 0.03,
        "params_schema": {
            "workload": "string (workload name from read_config)",
            "targets": "list[string] of 1..12 runtime kernel or function names to observe",
            "batch": "int >= 1 (default from workload)",
            "enable_graph": "bool (default from contract)",
            "use_cache": "bool (default true)",
            "cache_only": "bool (default false)",
        },
        "description": "Measure actual runtime invocation counts for specified CUDA kernels or Python functions during workload execution. Returns status='unmeasurable' for any target not observable by active runtime instrumentation; never infers hits from configuration.",
    },
    "read_config": {
        "name": "read_config",
        "version": "1.0.0",
        "cost_class": "local_readonly",
        "est_duration_s": 0.05,
        "est_cost_usd": 0.0,
        "params_schema": {},
        "description": "Return raw key-value configuration from the evaluation contract and engine initialization parameters without explanatory prose.",
    },
    "repo_query": {
        "name": "repo_query",
        "version": "1.0.0",
        "cost_class": "remote_readonly",
        "est_duration_s": 2.0,
        "est_cost_usd": 0.002,
        "params_schema": {
            "query_action": "string in ['list_files', 'find_text', 'read_ranges', 'find_symbols', 'map_profile_event', 'inspect_build_capability']",
            "params": "object with parameters for query_action",
        },
        "description": "Read-only source inspection over the pinned inference engine repository.",
    },
    "calc": {
        "name": "calc",
        "version": "1.0.0",
        "cost_class": "local_readonly",
        "est_duration_s": 0.01,
        "est_cost_usd": 0.0,
        "params_schema": {
            "expr": "string arithmetic expression (supports + - * / ** () min max abs round sum len and variables bound from bindings)",
            "evidence_ids": "list[string] of existing evidence IDs referenced by this calculation",
            "bindings": "optional object mapping variable names to exact {evidence_id, field} references for automatic value lookup",
        },
        "description": "Deterministic calculator that evaluates only the caller-supplied arithmetic expression using referenced evidence IDs. Never proposes opportunities or ranks candidates.",
    },
    "knowledge_search": {
        "name": "knowledge_search",
        "version": "1.0.0",
        "cost_class": "local_readonly",
        "est_duration_s": 0.02,
        "est_cost_usd": 0.0,
        "params_schema": {
            "query": "string search keywords over the public generic knowledge base (returns at most 3 cards)",
        },
        "description": "Search the curated public generic knowledge base (competition specification, performance methodology, and published paper technique cards). Returns at most 3 cards per call.",
    },
}


def get_tool_versions() -> dict[str, str]:
    return {name: meta["version"] for name, meta in sorted(PROBE_REGISTRY.items())}


def public_tool_catalog() -> list[dict[str, Any]]:
    return [
        {
            "name": m["name"],
            "version": m["version"],
            "cost_class": m["cost_class"],
            "est_duration_s": m["est_duration_s"],
            "est_cost_usd": m["est_cost_usd"],
            "params_schema": m["params_schema"],
            "description": m["description"],
        }
        for m in PROBE_REGISTRY.values()
    ]


REGISTRY_V6_1_VERSION = "v6.1.2"
REGISTRY_V6_2_VERSION = "v6.2.0"

ACTION_REGISTRY: dict[str, dict[str, Any]] = {
    "workspace_patch": {
        "name": "workspace_patch",
        "version": "1.1.0",
        "cost_class": "action_cpu",
        "est_duration_s": 3.0,
        "est_cost_usd": 0.005,
        "params_schema": {
            "candidate_id": "string identifier for persistent candidate workspace (e.g. 'cand_02')",
            "from_candidate_id": "optional string source workspace to clone cleanly on first patch (e.g. 'cand_01' to stack new edits onto a prior winning candidate without mutating it)",
            "file": "string relative path inside InfiniLM tree (python/, csrc/, third_party/InfiniCore and submodules allowed; __pycache__ and .pyc forbidden)",
            "search": "string exact text block to locate and replace",
            "replace": "string replacement text",
            "description": "optional short summary of the patch",
        },
        "description": "Apply a SEARCH/REPLACE patch to any file in the persistent candidate InfiniLM workspace (including python, csrc, and third_party/InfiniCore submodules). Supports optional from_candidate_id to clone a prior workspace cleanly before patching. On match failure, returns nearby real file lines and line numbers so indentation/context can be corrected.",
    },
    "workspace_build": {
        "name": "workspace_build",
        "version": "1.1.0",
        "cost_class": "action_gpu",
        "est_duration_s": 25.0,
        "est_cost_usd": 0.025,
        "params_schema": {
            "candidate_id": "string candidate workspace ID",
            "rebuild_infinicore": "optional bool (default false; auto-detected from modified third_party/InfiniCore files)",
        },
        "description": "Incrementally compile the candidate workspace (hygienic py_compile without creating __pycache__/.pyc for Python-only edits; incremental xmake+ccache for csrc; CMake+Ninja+ccache for modified third_party/InfiniCore submodules). Returns truncated compiler error on failure.",
    },
    "quick_bench": {
        "name": "quick_bench",
        "version": "1.0.0",
        "cost_class": "action_gpu",
        "est_duration_s": 50.0,
        "est_cost_usd": 0.04,
        "params_schema": {
            "candidate_id": "string candidate workspace ID",
            "workloads": "optional list of frozen workload names (default ['med_128_32', 'concurrent_batch4'])",
        },
        "description": "Run frozen evaluation workloads on the candidate workspace and return TTFT, TPOT, E2E, tok/s, load peak VRAM, run peak VRAM, and host RSS alongside cached clean baseline comparisons.",
    },
    "quick_correctness": {
        "name": "quick_correctness",
        "version": "1.0.0",
        "cost_class": "action_gpu",
        "est_duration_s": 55.0,
        "est_cost_usd": 0.04,
        "params_schema": {
            "candidate_id": "string candidate workspace ID",
        },
        "description": "Run FP32-calibrated Teacher Forcing logits gate (cand vs FP32 <= 1.1x base vs FP32 on p99/mean/max/KL, 100% non-tie exact, tie in top-2) plus exact greedy generated text/token comparison against clean baseline.",
    },
    "gpu_experiment": {
        "name": "gpu_experiment",
        "version": "1.0.1",
        "cost_class": "action_gpu",
        "est_duration_s": 35.0,
        "est_cost_usd": 0.03,
        "params_schema": {
            "candidate_id": "string candidate workspace ID (or 'base' for clean engine)",
            "code": "string self-contained Python script to run on GPU inside the candidate environment (INFINIEVO_MODEL_DIR and INFINIEVO_WORKLOADS_JSON env vars provided)",
            "timeout_s": "optional int <= 120 (default 120)",
        },
        "description": "Execute a time-limited (<=120s) Agent-written Python hypothesis test inside the candidate GPU environment (output truncated to 8 KiB), e.g., to measure n-gram draft acceptance rates or memory layout properties before patching.",
    },
    "workspace_revert": {
        "name": "workspace_revert",
        "version": "1.1.0",
        "cost_class": "action_cpu",
        "est_duration_s": 3.0,
        "est_cost_usd": 0.005,
        "params_schema": {
            "candidate_id": "string candidate workspace ID",
            "patch_id": "string patch ID (e.g. 'patch_001'), 'last', or 'all'",
        },
        "description": "Revert a specific patch, the most recent patch ('last'), or all patches ('all') in the candidate workspace.",
    },
    "workspace_diff": {
        "name": "workspace_diff",
        "version": "1.1.0",
        "cost_class": "action_cpu",
        "est_duration_s": 2.0,
        "est_cost_usd": 0.003,
        "params_schema": {
            "candidate_id": "string candidate workspace ID",
        },
        "description": "Inspect cumulative unified diff, modified files list (excluding __pycache__ and .pyc), patch history, and config_only classification for a candidate workspace.",
    },
}

V6_1_REGISTRY: dict[str, dict[str, Any]] = {**PROBE_REGISTRY, **ACTION_REGISTRY}


def get_tool_versions_v6_1() -> dict[str, str]:
    return {name: meta["version"] for name, meta in sorted(V6_1_REGISTRY.items())}


def public_tool_catalog_v6_1() -> list[dict[str, Any]]:
    return [
        {
            "name": m["name"],
            "version": m["version"],
            "cost_class": m["cost_class"],
            "est_duration_s": m["est_duration_s"],
            "est_cost_usd": m["est_cost_usd"],
            "params_schema": m["params_schema"],
            "description": m["description"],
        }
        for m in V6_1_REGISTRY.values()
    ]


def compute_probe_cache_key(
    *,
    engine_sha: str,
    model_fingerprint: str,
    device_name: str,
    driver_version: str,
    dtype: str,
    config_hash: str,
    workload_key: str,
    tool_name: str,
    tool_version: str,
    params: dict[str, Any],
) -> str:
    clean_p = {k: v for k, v in (params or {}).items() if k not in ("use_cache", "cache_only")}
    key_obj = {
        "engine_sha": engine_sha,
        "model_fingerprint": model_fingerprint,
        "device_name": device_name,
        "driver_version": driver_version,
        "dtype": dtype,
        "config_hash": config_hash,
        "workload_key": workload_key,
        "tool_name": tool_name,
        "tool_version": tool_version,
        "params": clean_p,
    }
    raw = json.dumps(key_obj, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def resolve_dot_field(obj: Any, field_path: str) -> tuple[bool, Any]:
    """Resolve dot/index paths like 'timing.tpot_ms' or 'top_ops[0].ms_per_step' strictly against raw JSON."""
    if not isinstance(field_path, str) or not field_path.strip():
        return False, None
    cur = obj
    tokens = re.findall(r"[^.\[\]]+|\[\d+\]", field_path.strip())
    for tok in tokens:
        if tok.startswith("[") and tok.endswith("]"):
            idx = int(tok[1:-1])
            if not isinstance(cur, list) or idx < 0 or idx >= len(cur):
                return False, None
            cur = cur[idx]
        else:
            if isinstance(cur, dict) and tok in cur:
                cur = cur[tok]
            elif isinstance(cur, list) and tok.isdigit():
                idx = int(tok)
                if 0 <= idx < len(cur):
                    cur = cur[idx]
                else:
                    return False, None
            else:
                return False, None
    return True, cur


# Safe AST-based deterministic calculator
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_SAFE_FUNCS = {
    "min": min,
    "max": max,
    "abs": abs,
    "round": round,
    "sum": sum,
    "len": len,
    "sqrt": math.sqrt,
    "log": math.log,
    "log2": math.log2,
}


def _eval_ast(node: ast.AST, env: dict[str, Any]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body, env)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        raise ValueError(f"Unknown variable '{node.id}'")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_ast(node.operand, env))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_ast(node.left, env)
        right = _eval_ast(node.right, env)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent magnitude > 100 blocked")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.List):
        return [_eval_ast(el, env) for el in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_ast(el, env) for el in node.elts)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        args = [_eval_ast(a, env) for a in node.args]
        return _SAFE_FUNCS[node.func.id](*args)
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def run_calc_tool(expr: str, evidence_ids: list[str], evidence_store: dict[str, dict], bindings: dict | None = None) -> dict:
    if not isinstance(expr, str) or not expr.strip():
        return {"ok": False, "error_code": "INVALID_PARAMS", "error": "expr must be a non-empty string"}
    if not isinstance(evidence_ids, list):
        return {"ok": False, "error_code": "INVALID_PARAMS", "error": "evidence_ids must be a list of strings"}
    missing_evs = [eid for eid in evidence_ids if eid not in evidence_store]
    if missing_evs:
        return {"ok": False, "error_code": "EVIDENCE_NOT_FOUND", "error": f"Unknown evidence_ids referenced: {missing_evs}"}

    env: dict[str, Any] = {}
    resolved_bindings: dict[str, Any] = {}
    for var_name, spec in (bindings or {}).items():
        if not isinstance(spec, dict) or "evidence_id" not in spec or "field" not in spec:
            return {"ok": False, "error_code": "INVALID_PARAMS", "error": f"Binding '{var_name}' must be {{'evidence_id': ..., 'field': ...}}"}
        eid = str(spec["evidence_id"])
        fld = str(spec["field"])
        if eid not in evidence_store:
            return {"ok": False, "error_code": "EVIDENCE_NOT_FOUND", "error": f"Binding '{var_name}' references unknown evidence_id '{eid}'"}
        raw_ev = evidence_store[eid]
        ok_f, val = resolve_dot_field(raw_ev.get("raw_result", raw_ev), fld)
        if not ok_f:
            ok_f, val = resolve_dot_field(raw_ev, fld)
        if not ok_f or not isinstance(val, (int, float)):
            return {"ok": False, "error_code": "FIELD_NOT_FOUND", "error": f"Binding '{var_name}' field '{fld}' not found or non-numeric in '{eid}'"}
        env[var_name] = float(val)
        resolved_bindings[var_name] = {"evidence_id": eid, "field": fld, "value": float(val)}
        if eid not in evidence_ids:
            evidence_ids = list(evidence_ids) + [eid]

    try:
        tree = ast.parse(expr.strip(), mode="eval")
        val = _eval_ast(tree, env)
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            return {"ok": False, "error": "Calculation produced NaN or Inf"}
        result_val = round(float(val), 6) if isinstance(val, (int, float)) else val
        return {
            "ok": True,
            "expr": expr.strip(),
            "evidence_ids": evidence_ids,
            "resolved_bindings": resolved_bindings,
            "result": result_val,
        }
    except Exception as exc:
        return {"ok": False, "error": f"calc error: {exc}"}


def run_read_config_tool(contract: dict) -> dict:
    """Raw key-value view of contract and engine init kwargs ONLY (zero explanatory prose)."""
    t = contract.get("target", {})
    return {
        "ok": True,
        "contract_version": contract.get("contract_version"),
        "mode": contract.get("mode"),
        "allow_code_edits": contract.get("allow_code_edits"),
        "pinned_repo": contract.get("pinned_repo"),
        "target": {
            "model_id": t.get("model_id"),
            "device": t.get("device"),
            "gpu_expected": t.get("gpu_expected"),
            "cuda_arch": t.get("cuda_arch"),
            "dtype": t.get("dtype"),
            "accum_dtype": t.get("accum_dtype"),
            "cache_type": t.get("cache_type"),
            "enable_graph": t.get("enable_graph"),
            "batch_size": t.get("batch_size"),
            "max_cache_len": t.get("max_cache_len"),
            "num_blocks": t.get("num_blocks"),
            "block_size": t.get("block_size"),
            "enable_prefix_caching": t.get("enable_prefix_caching"),
            "attn_backend": t.get("attn_backend"),
            "seed": t.get("seed"),
        },
        "workloads": {
            k: {wk: wv for wk, wv in v.items() if wk not in ("prompt", "prompts")}
            for k, v in contract.get("workloads", {}).items()
        },
        "evaluation_metrics": contract.get("evaluation_metrics"),
        "budgets": contract.get("budgets"),
        "funding_facts": contract.get("funding_facts"),
    }


def build_compact_kb_index(kb_path: Path, max_bytes: int = 3950) -> str:
    """Build a compact <=4 KiB index covering EVERY card in the public KB (1 line per card: id | title | principle | applicability)."""
    if not kb_path.exists():
        return "(KB index unavailable)"
    kb = json.loads(kb_path.read_text(encoding="utf-8"))
    cards = kb.get("cards", [])
    header = f"KB Index ({kb.get('kb_version')}, {len(cards)} cards; call knowledge_search(query) for full card text):"

    def _clip(s: str, n: int) -> str:
        s = re.sub(r"\s+", " ", str(s or "")).strip()
        return s if len(s) <= n else (s[: n - 1].rstrip() + "…")

    rows = []
    for c in cards:
        cid = c.get("card_id", "")
        title = _clip(c.get("title", ""), 36)
        cat = c.get("category", "")
        content = c.get("content") or {}
        if cat == "technique_card":
            prin = _clip(content.get("principle", ""), 46)
            app = _clip(content.get("applicability_and_risks", ""), 34)
        elif cat == "paper_card":
            prin = _clip(c.get("technique_summary", ""), 46)
            orig = c.get("original_experiment") or {}
            app = _clip(orig.get("workload", orig.get("hardware", "")), 34)
        elif cat == "methodology":
            vals = [str(v) for v in content.values() if isinstance(v, str)]
            prin = _clip(vals[0] if vals else "", 46)
            app = _clip(vals[1] if len(vals) > 1 else "general diagnostic method", 34)
        else:
            vals = [str(v) for v in content.values() if isinstance(v, str)]
            prin = _clip(vals[0] if vals else "", 46)
            app = "all competition runs"
        rows.append(f"- {cid} | {title} | {prin} | {app}")

    out = header + "\n" + "\n".join(rows)
    # If slightly over max_bytes, tighten field widths uniformly so ALL cards remain covered within <= 4 KiB
    for p_len, a_len, t_len in ((38, 26, 30), (30, 20, 26), (24, 16, 22)):
        if len(out.encode("utf-8")) <= max_bytes:
            break
        rows = []
        for c in cards:
            cid = c.get("card_id", "")
            title = _clip(c.get("title", ""), t_len)
            cat = c.get("category", "")
            content = c.get("content") or {}
            if cat == "technique_card":
                prin = _clip(content.get("principle", ""), p_len)
                app = _clip(content.get("applicability_and_risks", ""), a_len)
            elif cat == "paper_card":
                prin = _clip(c.get("technique_summary", ""), p_len)
                orig = c.get("original_experiment") or {}
                app = _clip(orig.get("workload", orig.get("hardware", "")), a_len)
            else:
                vals = [str(v) for v in content.values() if isinstance(v, str)]
                prin = _clip(vals[0] if vals else "", p_len)
                app = _clip(vals[1] if len(vals) > 1 else "all runs", a_len)
            rows.append(f"- {cid} | {title} | {prin} | {app}")
        out = header + "\n" + "\n".join(rows)
    return out


def run_knowledge_search_tool(query: str, kb_path: Path, max_cards: int = 3) -> dict:
    if not isinstance(query, str) or not query.strip():
        return {"ok": False, "error": "query must be a non-empty string"}
    if not kb_path.exists():
        return {"ok": False, "error": f"Knowledge base file not found: {kb_path}"}
    kb = json.loads(kb_path.read_text(encoding="utf-8"))
    cards = kb.get("cards", [])
    q_tokens = [tok for tok in re.findall(r"[a-z0-9_]+", query.lower()) if len(tok) >= 2]
    scored = []
    for c in cards:
        blob = json.dumps(c, ensure_ascii=False).lower()
        tags = set(str(x).lower() for x in c.get("tags", []))
        title_l = str(c.get("title", "")).lower()
        score = 0.0
        for tok in q_tokens:
            if tok in tags:
                score += 4.0
            if tok in title_l:
                score += 2.5
            cnt = blob.count(tok)
            if cnt > 0:
                score += min(3.0, 0.5 * cnt)
        if score > 0:
            scored.append((score, c))
    scored.sort(key=lambda x: (-x[0], x[1].get("card_id", "")))
    top_cards = [c for _s, c in scored[:max_cards]]
    return {
        "ok": True,
        "kb_version": kb.get("kb_version"),
        "query": query.strip(),
        "returned_count": len(top_cards),
        "max_cards": max_cards,
        "cards": top_cards,
    }
