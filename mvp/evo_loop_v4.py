#!/usr/bin/env python3
"""
evo_loop_v4.py: Autonomous Direction-Selection & Two-Loop / Source-Patch R&D Agent.

  - Stage 0 (Autonomous Direction Selection):
      Presents a strictly neutral whole-engine Fact Sheet (measurements only, zero advice)
      and lets the Agent autonomously select optimization direction(s)
      (`compute_kernel` / `memory_cache` / `execution_schedule`) and execution channel
      (`gemv_two_loop` vs `source_patch`) in `research_plan.json`, citing exact facts.
  - Channel A (`gemv_two_loop`):
      Inner Loop (isolated Dev Plane, NO oracle/ledger, technique-free prompt) with
      `bench_kernel` -> Outer Loop Acceptance Plane (`eval_v4_e2e_l4`).
  - Channel B (`source_patch`):
      Budgeted read-only `repo_query` + trace-bound `SEARCH/REPLACE` patch validated
      by `guard.validate_v3_proposal` -> Outer Loop Acceptance Plane (`eval_v4_e2e_l4`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_verifier import ModalSpendGuard
from guard import validate_v3_proposal
from modal_v4_backend import canonical_bundle_sha256, validate_device_kernel_source, validate_kernel_variants
from probe_registry import get_tool_versions
from repo_query import BudgetedRepoQueryClient

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = REPO_ROOT / "experiment_v4_l4.json"
DEFAULT_RUNS_DIR = REPO_ROOT / "runs_v4"
AUTONOMY_MODE = "two_loop_zero_hint_rd_agent"
SANDBOX_CWD = Path("/tmp/infinievo_v4_agent_sandbox")
ALLOWED_CODEX_TOP_TYPES = {"thread.started", "turn.started", "turn.completed", "item.started", "item.updated", "item.completed"}
ALLOWED_CODEX_ITEM_TYPES = {"agent_message", "reasoning"}
ALLOWED_DIRECTIONS = {"compute_kernel", "memory_cache", "execution_schedule"}
ALLOWED_CHANNELS = {"gemv_two_loop", "source_patch"}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def safe_sha256_file(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() and path.is_file() else None


def read_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def append_chained_jsonl(path: Path, payload: dict) -> dict:
    existing = read_jsonl(path)
    prev = existing[-1]["entry_sha256"] if existing else "GENESIS"
    rec = dict(payload)
    rec["prev_entry_sha256"] = prev
    rec["entry_sha256"] = sha256_text(json.dumps(rec, sort_keys=True, ensure_ascii=False))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def hash_matching_files(directory: Path, pattern: str) -> dict:
    return {p.name: safe_sha256_file(p) for p in sorted(directory.glob(pattern)) if p.is_file()}


def extract_json_block(text: str) -> dict:
    m = re.findall(r"```json\s*(\{.*?\})\s*```", text, re.S)
    candidates = m if m else ([text[text.find("{") : text.rfind("}") + 1]] if "{" in text and "}" in text else [])
    for cand in reversed(candidates):
        for attempt in (cand, re.sub(r",(\s*[}\]])", r"\1", cand)):
            try:
                return json.loads(attempt)
            except Exception:
                continue
    raise ValueError("Model output did not contain a valid JSON object")


def verify_codex_jsonl_zero_tools(jsonl_path: Path) -> tuple[bool, list]:
    if not jsonl_path.exists():
        return False, [f"Missing Codex JSONL log: {jsonl_path.name}"]
    errors = []
    saw_turn = False
    for idx, line in enumerate(jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        s = line.strip()
        if not s:
            continue
        try:
            ev = json.loads(s)
        except Exception as e:
            errors.append(f"{jsonl_path.name}[L{idx}]: non-JSON line ({e})")
            continue
        if not isinstance(ev, dict):
            errors.append(f"{jsonl_path.name}[L{idx}]: non-object JSON")
            continue
        et = str(ev.get("type", ""))
        if et not in ALLOWED_CODEX_TOP_TYPES:
            errors.append(f"{jsonl_path.name}[L{idx}]: disallowed top-level event '{et}'")
            continue
        if et == "turn.completed":
            saw_turn = True
        if et.startswith("item."):
            itype = str((ev.get("item") or {}).get("type", ""))
            if itype not in ALLOWED_CODEX_ITEM_TYPES:
                errors.append(f"{jsonl_path.name}[L{idx}]: disallowed item type '{itype}'")
    if not saw_turn:
        errors.append(f"{jsonl_path.name}: missing turn.completed")
    return len(errors) == 0, errors


def call_codex_isolated(model: str, prompt: str, out_reply: Path, out_log: Path, max_retries: int = 1) -> str:
    last_err = None
    for attempt in range(max_retries + 1):
        if SANDBOX_CWD.exists():
            shutil.rmtree(SANDBOX_CWD)
        SANDBOX_CWD.mkdir(parents=True, exist_ok=True)
        cmd = [
            "codex", "exec",
            "-m", model,
            "--ignore-rules",
            "--ephemeral",
            "--skip-git-repo-check",
            "--disable", "shell_tool",
            "--disable", "unified_exec",
            "--disable", "unified_exec_tty",
            "--disable", "apps",
            "--disable", "browser_use",
            "--disable", "sleep_tool",
            "-c", 'approval_policy="never"',
            "-c", 'model_reasoning_effort="high"',
            "-c", "mcp_servers.node_repl.enabled=false",
            "-c", "mcp_servers.alphaxiv.enabled=false",
            "-c", "mcp_servers.bonjour.enabled=false",
            "-c", "mcp_servers.my2coin.enabled=false",
            "-s", "read-only",
            "-C", str(SANDBOX_CWD),
            "--json",
            "-o", str(out_reply),
            "-",
        ]
        try:
            proc = subprocess.run(cmd, input=prompt, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=480)
            out_log.write_text(proc.stdout or "", encoding="utf-8")
            out_log.with_suffix(".stderr.log").write_text(proc.stderr or "", encoding="utf-8")
            if proc.returncode == 0 and out_reply.exists():
                ok_z, errs_z = verify_codex_jsonl_zero_tools(out_log)
                if not ok_z:
                    raise RuntimeError(f"Codex isolation violation: {errs_z}")
                return out_reply.read_text(encoding="utf-8")
            last_err = RuntimeError(f"codex exec failed rc={proc.returncode}: {(proc.stderr or proc.stdout or '')[-1200:]}")
        except Exception as e:
            last_err = e
        if attempt < max_retries:
            print(f"  [codex] Transient error ({last_err}); retrying once in 5s...", flush=True)
            time.sleep(5)
    raise last_err


def _inner_rank_score(res: dict) -> float:
    seq = (res or {}).get("seq113") or {}
    if isinstance(seq, dict) and seq.get("seq_speedup") is not None:
        return float(seq["seq_speedup"])
    return float((res or {}).get("weighted_gemv_speedup") or 0.0)


def _load_archive(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "schema_version": "v5.1-dual-channel-archive",
        "best_overall_gemv": None,
        "best_per_shape_gemv": {},
        "best_source_patch": None,
        "failed_or_slower_attempts": [],
    }


def _update_archive(
    archive: dict,
    round_idx: int,
    chosen_channel: str,
    inner_history: list,
    source_patch_spec: dict | None,
    eval_res: dict | None,
) -> dict:
    """Update strictly same-runs-dir cross-round experience archive (zero cross-experiment leakage)."""
    outer_pd = (eval_res or {}).get("scorecard", {}).get("paired_delta_pct", {})
    outer_verdict = (eval_res or {}).get("verdict")
    outer_tpot = outer_pd.get("tpot_median_improve_pct")
    corr_tier = (eval_res or {}).get("correctness", {}).get("correctness_tier")

    if chosen_channel == "gemv_two_loop":
        for h in inner_history:
            res = h.get("result") or {}
            clean_vars = h.get("clean_variants") or []
            if not res.get("ok"):
                archive["failed_or_slower_attempts"].append({
                    "round": round_idx,
                    "iter": h["iter"],
                    "channel": chosen_channel,
                    "hypothesis": (h.get("hypothesis") or "")[:240],
                    "stage": res.get("stage"),
                    "errors": str(res.get("errors"))[:240],
                })
                continue

            rank_sp = _inner_rank_score(res)
            w_sp = float(res.get("weighted_gemv_speedup") or 0.0)
            per_shape = res.get("per_shape") or []

            # Track best overall bundle across rounds
            prev_best = archive.get("best_overall_gemv")
            prev_sp = float(prev_best.get("rank_speedup", 0.0)) if prev_best else 0.0
            if rank_sp > prev_sp:
                archive["best_overall_gemv"] = {
                    "round": round_idx,
                    "iter": h["iter"],
                    "source_sha256": h["source_sha256"],
                    "rank_speedup": round(rank_sp, 4),
                    "seq_speedup": (res.get("seq113") or {}).get("seq_speedup"),
                    "weighted_gemv_speedup": w_sp,
                    "seq113": res.get("seq113"),
                    "per_shape": per_shape,
                    "hypothesis": h.get("hypothesis"),
                    "variants": clean_vars,
                    "outer_verdict": outer_verdict if h.get("promoted") else None,
                    "outer_tpot_improve_pct": outer_tpot if h.get("promoted") else None,
                    "correctness_tier": corr_tier if h.get("promoted") else None,
                }
            elif h.get("promoted") and prev_best and prev_best.get("source_sha256") == h["source_sha256"]:
                prev_best["outer_verdict"] = outer_verdict
                prev_best["outer_tpot_improve_pct"] = outer_tpot
                prev_best["correctness_tier"] = corr_tier

            # Track best verified variant per individual shape (for cross-round per-shape specialization)
            for ps in per_shape:
                if not ps.get("handled_by_agent"):
                    continue
                sname = ps["name"]
                sp_s = float(ps.get("speedup", 0.0))
                # Find which variant in clean_vars handled (N, K)
                matched_v = None
                for v in clean_vars:
                    if v.get("shapes") != "all" and [ps["N"], ps["K"]] in v.get("shapes", []):
                        matched_v = v
                        break
                if matched_v is None:
                    matched_v = next((v for v in clean_vars if v.get("shapes") == "all"), clean_vars[0] if clean_vars else None)
                prev_s = archive["best_per_shape_gemv"].get(sname)
                if matched_v is not None and (prev_s is None or sp_s > float(prev_s.get("speedup", 0.0))):
                    archive["best_per_shape_gemv"][sname] = {
                        "round": round_idx,
                        "iter": h["iter"],
                        "N": ps["N"],
                        "K": ps["K"],
                        "speedup": sp_s,
                        "cublas_us": ps.get("cublas_us"),
                        "cand_us": ps.get("cand_us"),
                        "cand_bw_gbs": ps.get("cand_bw_gbs"),
                        "variant_name": matched_v["name"],
                        "launch_params": matched_v["launch_params"],
                        "device_source": matched_v["device_source"],
                    }

            if rank_sp <= 1.0:
                archive["failed_or_slower_attempts"].append({
                    "round": round_idx,
                    "iter": h["iter"],
                    "channel": chosen_channel,
                    "hypothesis": (h.get("hypothesis") or "")[:240],
                    "stage": "slower_than_cublas",
                    "seq_speedup": (res.get("seq113") or {}).get("seq_speedup"),
                    "weighted_gemv_speedup": w_sp,
                    "per_shape_speedups": {ps["name"]: ps["speedup"] for ps in per_shape},
                })
    else:
        if source_patch_spec and eval_res and eval_res.get("correctness", {}).get("passed"):
            prev_sp = archive.get("best_source_patch")
            prev_t = float(prev_sp.get("outer_tpot_improve_pct", -999.0)) if prev_sp else -999.0
            cur_t = float(outer_tpot if outer_tpot is not None else -999.0)
            if cur_t > prev_t:
                archive["best_source_patch"] = {
                    "round": round_idx,
                    "hypothesis": source_patch_spec.get("hypothesis"),
                    "patches": source_patch_spec.get("patches"),
                    "outer_verdict": outer_verdict,
                    "outer_tpot_improve_pct": outer_tpot,
                    "correctness_tier": corr_tier,
                }
        elif eval_res:
            archive["failed_or_slower_attempts"].append({
                "round": round_idx,
                "channel": chosen_channel,
                "hypothesis": ((source_patch_spec or {}).get("hypothesis") or "no_patch")[:240],
                "stage": outer_verdict,
                "errors": str(eval_res.get("reasons"))[:240],
            })

    archive["failed_or_slower_attempts"] = archive["failed_or_slower_attempts"][-12:]
    return archive


def _compact_archive_for_stage0(archive: dict) -> dict:
    best_g = archive.get("best_overall_gemv")
    return {
        "best_overall_gemv": {
            "round": best_g["round"],
            "iter": best_g["iter"],
            "seq_speedup": best_g.get("seq_speedup"),
            "weighted_gemv_speedup": best_g.get("weighted_gemv_speedup"),
            "outer_verdict": best_g.get("outer_verdict"),
            "outer_tpot_improve_pct": best_g.get("outer_tpot_improve_pct"),
            "per_shape_speedups": {p["name"]: p["speedup"] for p in (best_g.get("per_shape") or [])},
        } if best_g else None,
        "best_per_shape_gemv": {
            k: {"round": v["round"], "iter": v["iter"], "speedup": v["speedup"], "cand_us": v["cand_us"], "cublas_us": v["cublas_us"], "launch_params": v["launch_params"]}
            for k, v in (archive.get("best_per_shape_gemv") or {}).items()
        },
        "best_source_patch": {
            "round": archive["best_source_patch"]["round"],
            "outer_verdict": archive["best_source_patch"].get("outer_verdict"),
            "outer_tpot_improve_pct": archive["best_source_patch"].get("outer_tpot_improve_pct"),
            "hypothesis": archive["best_source_patch"].get("hypothesis"),
        } if archive.get("best_source_patch") else None,
        "recent_failed_or_slower": (archive.get("failed_or_slower_attempts") or [])[-8:],
    }


def validate_research_plan(plan: dict) -> tuple[bool, list]:
    errors = []
    if not isinstance(plan, dict):
        return False, ["research_plan must be a JSON object"]
    dirs = plan.get("chosen_directions")
    if not isinstance(dirs, list) or not dirs or not all(d in ALLOWED_DIRECTIONS for d in dirs):
        errors.append(f"chosen_directions must be a non-empty subset of {sorted(ALLOWED_DIRECTIONS)}")
    ch = plan.get("chosen_channel")
    if ch not in ALLOWED_CHANNELS:
        errors.append(f"chosen_channel must be one of {sorted(ALLOWED_CHANNELS)}")
    cites = plan.get("cited_facts")
    if not isinstance(cites, list) or not cites or not all(isinstance(x, str) and x.strip() for x in cites):
        errors.append("cited_facts must be a non-empty list of strings citing exact measurements from the Fact Sheet")
    if not str(plan.get("hypothesis", "")).strip():
        errors.append("hypothesis must be non-empty")
    if not str(plan.get("falsification_condition", "")).strip():
        errors.append("falsification_condition must be non-empty")
    return len(errors) == 0, errors


def build_direction_plan_prompt(
    round_idx: int,
    contract: dict,
    factsheet: dict,
    aa_baseline: dict,
    prior_outer_mem: list,
    archive: dict,
    feedback: str = "",
) -> str:
    """Strictly neutral Stage-0 prompt: whole-engine measurements & cross-round archive ONLY, zero advice."""
    wb = contract["win_bar"]
    cg = contract.get("correctness_gate", {})
    if cg.get("gate_mode") == "fp32_ref_calibrated_dual_tier":
        corr_desc = (
            f"FP32-reference-calibrated dual-tier correctness gate (reference={cg.get('fp32_reference_engine', 'pytorch_transformers_fp32')}): "
            f"on all 6 single-request + 4 concurrent Teacher Forcing sequences, candidate vs FP32 full-vocab logits error "
            f"(p99, mean, max, max_kl_div) must not exceed base vs FP32 error * (1 + {cg.get('fp32_margin_pct', 10.0)}%); "
            f"100% exact argmax match on all non-tie steps (margin > {cg.get('tie_margin_threshold', 0.25)}) and top-2 match on tie steps; "
            f"strict autoregressive 100% match is also recorded."
        )
    elif cg.get("gate_mode") == "dual_tier_tf_logits_and_non_tie_exact":
        corr_desc = (
            f"Dual-tier correctness gate: full-vocab Teacher Forcing logits across all 6 single-request + 4 concurrent cases "
            f"(p99_abs_err <= {cg.get('tf_p99_abs_err_max', 0.25)}, mean_abs_err <= {cg.get('tf_mean_abs_err_max', 0.10)}, "
            f"max_abs_err <= {cg.get('tf_max_abs_err_max', 1.0)}, KL <= {cg.get('tf_max_kl_div', 0.001)}), "
            f"100% exact argmax match on all non-tie steps (margin > {cg.get('tie_margin_threshold', 0.25)}), "
            f"and top-2 match on tie steps; strict autoregressive 100% match is also recorded."
        )
    else:
        corr_desc = "100% exact greedy token match on all 6 single-request cases and 4 concurrent batch=4 requests."
    fb_block = f"\nCONTROLLER FEEDBACK:\n```\n{feedback[:2000]}\n```\n" if feedback else ""
    return f"""You are an autonomous edge LLM inference engine R&D agent starting Outer Round {round_idx}.

CRITICAL PROTOCOL RULE: Your working directory is an empty sandbox and ALL Codex built-in tools (exec/shell/file/MCP) are HARD-DISABLED. NEVER invoke any built-in tool; communicate EXCLUSIVELY by outputting a single ```json ... ``` block as your final message.

Evaluation Contract & Objective (Same hardware, model, precision, and workload):
- Target hardware: {contract['target']['gpu_expected']} (SM {contract['target']['cuda_arch']}, spec peak HBM bandwidth = {contract['target']['peak_hbm_bw_gbs']} GB/s).
- Target model & precision: {contract['target']['model_id']}, dtype={contract['target']['dtype']}, accumulation={contract['target']['accum_dtype']} (no precision downgrade or quantization allowed).
- Correctness gate: {corr_desc}
- Metrics evaluated in 3x AB/BA isolated pairs:
  1. Latency: TTFT, TPOT, E2E request latency
  2. Throughput: single-request decode tok/s, concurrent batch=4 total tok/s
  3. Memory: single-request peak GPU VRAM, concurrent batch=4 peak GPU VRAM, peak host RSS
- Win bar:
  TPOT >= {wb['tpot_improve_pct_min']}% (worst pair > 0%) OR TTFT >= {wb['ttft_improve_pct_min']}% (worst pair > 0%) OR VRAM >= {wb['vram_improve_pct_min']}% OR concurrent batch=4 tok/s >= {wb.get('concurrent_throughput_improve_pct_min', 3.0)}% (worst pair > 0%), with no non-target regression > {wb['max_non_target_regression_pct']}% and VRAM/RSS increase <= {wb['max_vram_increase_pct']}%.

Whole-Engine Neutral Fact Sheet (Measurements ONLY):
```json
{json.dumps(factsheet, indent=2, ensure_ascii=False)}
```

Baseline A/A Calibration Summary:
```json
{json.dumps(aa_baseline, indent=2, ensure_ascii=False)}
```

Cross-Round Experience Archive (from prior rounds in this run only):
```json
{json.dumps(_compact_archive_for_stage0(archive), indent=2, ensure_ascii=False)}
```

Prior Outer-Round Memory:
```json
{json.dumps(prior_outer_mem[-4:], indent=2, ensure_ascii=False)}
```

Available Autonomous Directions (choose ONE or MORE):
- `"compute_kernel"`: operator / CUDA kernel implementation
- `"memory_cache"`: memory allocation, KV cache layout/management, or buffer reuse
- `"execution_schedule"`: request scheduling, host-to-device dispatch, or execution flow

Available Execution Channels (choose ONE for this round):
1. `"gemv_two_loop"`: fast inner-loop CUDA device kernel R&D (`bench_kernel` compiles 1..{contract['agent'].get('max_kernel_variants', 3)} pure BF16 GEMV device kernel variants with optional per-(N,K) dispatch and cuBLAS fallback on unmatched shapes, runs FP32-accum numerical UT, per-shape L2-flushed diagnostic, and continuous 113-call realistic decode sequence benchmark vs cuBLAS), followed by outer AB/BA E2E acceptance.
2. `"source_patch"`: whole-engine C++/Python source exploration via read-only `repo_query` (`list_files`, `find_text`, `read_ranges`, `find_symbols`, `map_profile_event`, `inspect_build_capability`) + `SEARCH/REPLACE` patch proposal (up to {contract['agent'].get('max_unique_files_per_patch', 3)} files, {contract['agent'].get('max_diff_lines_per_patch', 120)} diff lines), followed by outer AB/BA E2E acceptance.
{fb_block}
Task: Based solely on the measured numbers in the Fact Sheet and Cross-Round Archive above, choose your optimization direction(s) and execution channel for Round {round_idx}, citing the exact measurements that motivate your decision.

Output ONLY a single valid ```json ... ``` block matching this schema:
```json
{{
  "chosen_directions": ["compute_kernel | memory_cache | execution_schedule"],
  "chosen_channel": "gemv_two_loop | source_patch",
  "cited_facts": [
    "Exact measurement 1 from Fact Sheet or Archive",
    "Exact measurement 2 from Fact Sheet or Archive"
  ],
  "hypothesis": "Specific bottleneck hypothesis grounded in cited_facts",
  "falsification_condition": "Exact measurable outcome that would falsify this hypothesis"
}}
```
"""


def build_v4_inner_prompt(
    round_idx: int,
    iter_idx: int,
    max_iters: int,
    contract: dict,
    factsheet: dict,
    research_plan: dict,
    aa_baseline: dict,
    inner_history: list,
    best_inner: dict | None,
    prior_outer_mem: list,
    archive: dict,
    feedback: str = "",
) -> str:
    """Strictly neutral, technique-free prompt for Channel A (BF16 GEMV two-loop R&D with per-shape dispatch & archive)."""
    max_vars = int(contract["agent"].get("max_kernel_variants", 3))
    hist_compact = []
    for h in inner_history:
        seq113 = (h["result"].get("seq113") or {})
        rec = {
            "iter": h["iter"],
            "hypothesis": h.get("hypothesis"),
            "launch_params": h.get("result", {}).get("launch_params", h.get("launch_params")),
            "ok": h["result"].get("ok"),
            "stage": h["result"].get("stage"),
            "errors": h["result"].get("errors"),
            "seq113_speedup": seq113.get("seq_speedup"),
            "seq113_cublas_ms": seq113.get("seq_cublas_ms_per_tok"),
            "seq113_cand_ms": seq113.get("seq_cand_ms_per_tok"),
            "seq113_cand_bw_gbs": seq113.get("seq_cand_bw_gbs"),
            "weighted_gemv_speedup": h["result"].get("weighted_gemv_speedup"),
            "max_abs_err": h["result"].get("max_abs_err"),
            "max_rel_l2_err": h["result"].get("max_rel_l2_err"),
            "per_shape": h["result"].get("per_shape"),
        }
        hist_compact.append(rec)

    best_block = "None yet in this round."
    if best_inner is not None:
        b_seq = (best_inner["result"].get("seq113") or {})
        best_block = (
            f"Best verified inner candidate in Round {round_idx}: iter={best_inner['iter']}, "
            f"seq113_speedup={b_seq.get('seq_speedup')}x ({b_seq.get('seq_cublas_ms_per_tok')}ms -> {b_seq.get('seq_cand_ms_per_tok')}ms), "
            f"weighted_l2flush_speedup={best_inner['result'].get('weighted_gemv_speedup')}x\n"
            f"```json\n{json.dumps(best_inner.get('clean_variants', []), indent=2, ensure_ascii=False)}\n```"
        )

    arch_best = archive.get("best_overall_gemv")
    arch_per_shape = archive.get("best_per_shape_gemv") or {}
    arch_failed = (archive.get("failed_or_slower_attempts") or [])[-8:]
    arch_block = "No prior rounds in archive yet."
    if arch_best or arch_per_shape or arch_failed:
        arch_payload = {
            "best_overall_prior_round": arch_best,
            "best_per_shape_prior_rounds": arch_per_shape,
            "recent_failed_or_slower_prior_attempts": arch_failed,
        }
        arch_block = f"```json\n{json.dumps(arch_payload, indent=2, ensure_ascii=False)}\n```"

    fb_block = f"\nCONTROLLER FEEDBACK:\n```\n{feedback[:2000]}\n```\n" if feedback else ""
    rf_data = factsheet.get("gemv_roofline", factsheet)
    bw_cmp = factsheet.get("gemv_bandwidth_comparison")

    return f"""You are executing your self-selected research plan in Channel A (`gemv_two_loop`), Outer Round {round_idx}, Inner Iteration {iter_idx}/{max_iters}.

CRITICAL PROTOCOL RULE: Your working directory is an empty sandbox and ALL Codex built-in tools (exec/shell/file/MCP) are HARD-DISABLED. NEVER invoke any built-in tool; communicate EXCLUSIVELY by outputting a single ```json ... ``` block as your final message.

Your Research Plan for Round {round_idx}:
```json
{json.dumps(research_plan, indent=2, ensure_ascii=False)}
```

Frozen Hardware & Kernel ABI Specification:
- Target hardware: {contract['target']['gpu_expected']} (SM {contract['target']['cuda_arch']}, spec peak HBM bandwidth = {contract['target']['peak_hbm_bw_gbs']} GB/s, measured STREAM copy = {factsheet.get('measured_stream_copy_bw_gbs')} GB/s).
- Target model: {contract['target']['model_id']} (dtype={contract['target']['dtype']}, accumulation={contract['target']['accum_dtype']}).
- Mathematical specification (M=1 decode BF16 GEMV):
    y[n] = __float2bfloat16( alpha * sum_{{k=0..K-1}} ( __bfloat162float(x[k]) * __bfloat162float(w[n * K + k]) ) )
  where:
    - `x`: contiguous `[K]` (`const __nv_bfloat16* __restrict__`)
    - `w`: contiguous row-major `[N, K]` (`const __nv_bfloat16* __restrict__`), row `n` at `w + (size_t)n * K`
    - `y`: contiguous `[N]` (`__nv_bfloat16* __restrict__`)
    - `N > 0`, `K > 0` (arbitrary odd N and odd K must be handled without out-of-bounds access)
    - `alpha`: `float`

Host Wrapper Launch ABI & Multi-Variant Per-Shape Dispatch:
- You may submit EITHER a single kernel (matching all shapes) OR a `"variants"` list of 1..{max_vars} specialized pure-device kernels.
- Each variant specifies:
  - `"name"`: identifier (e.g. `"k0"`)
  - `"shapes"`: either `"all"` OR a list of `[N, K]` pairs (e.g. `[[12288, 2048], [2048, 6144]]`). Shapes NOT matched by any variant automatically fall back to cuBLAS (return 0 in host wrapper).
  - `"launch_params"`: selects one of 3 launch modes:
    1. `"grid_mode": "per_row"`: `dim3 grid(N, 1, 1); dim3 block(block_x, block_y, 1);` -> `__global__ void agent_bf16_gemv_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ y, int N, int K, float alpha)`
    2. `"grid_mode": "rows_per_block"`: `dim3 grid((N + rows_per_block - 1) / rows_per_block, 1, 1); dim3 block(block_x, block_y, 1);` -> same `agent_bf16_gemv_kernel` signature.
    3. `"grid_mode": "split_k"` (`1 <= split_k <= 16`): `dim3 grid((N + rows_per_block - 1) / rows_per_block, split_k, 1); dim3 block(block_x, block_y, 1);` -> `__global__ void agent_bf16_gemv_splitk_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, float* __restrict__ partial, int N, int K, int split_k)` writing FP32 partials into `partial[(size_t)s * N + n]` without `alpha`.

Static Guard Bounds:
- Pure CUDA device code only (`__global__` and `__device__`). Allowed headers: `<cuda_bf16.h>`, `<cuda_fp16.h>`, `<stdint.h>`, `<cstdint>`, `<cooperative_groups.h>`.
- No `__host__`, no `extern "C"`, no host CUDA APIs, no `system`/`dlopen`/`getenv`, no precision downgrade (FP8/INT8/INT4/TF32).
- `1 <= block_x <= 1024`, `1 <= block_y <= 32`, `block_x * block_y <= 1024`, `1 <= rows_per_block <= 32`, `1 <= split_k <= 16`, `0 <= smem_bytes <= 49152`, each variant source <= 500 lines / 24 KB.

Measured Baseline, Sustained Bandwidth & GEMV Sequence Facts:
Baseline E2E A/A summary: {json.dumps(aa_baseline, ensure_ascii=False)}
Bandwidth comparison (STREAM vs cold-L2 vs continuous 113-call decode sequence vs engine profiler):
```json
{json.dumps(bw_cmp, indent=2, ensure_ascii=False)}
```
Per-shape cold-L2 diagnostic:
```json
{json.dumps(rf_data, indent=2, ensure_ascii=False)}
```

Cross-Round Experience Archive (prior rounds in this run only — includes best overall bundle, best per-shape variants, and failed/slower attempts):
{arch_block}

Inner-Loop History in Round {round_idx}:
```json
{json.dumps(hist_compact, indent=2, ensure_ascii=False)}
```

{best_block}
{fb_block}
Tool Protocol:
- Use `"action": "bench_kernel"` to compile your 1..{max_vars} device kernel variant(s), run FP32-accum numerical UT on all variants, measure per-shape cold-L2 latency, AND measure continuous 113-call realistic decode sequence latency (`seq113_speedup`, primary inner metric) vs cuBLAS.
- Use `"action": "promote"` to submit a passing inner candidate to Outer-Loop AB/BA E2E evaluation, or `"action": "abort"` if no candidate improves over cuBLAS.

Output ONLY a single valid ```json ... ``` block matching ONE of these schemas:

Schema A1 (single variant matching all shapes, or Schema A2 for 1..{max_vars} shape-dispatched variants):
```json
{{
  "action": "bench_kernel",
  "hypothesis": "Specific hypothesis being tested in this iteration",
  "variants": [
    {{
      "name": "v0",
      "shapes": [[12288, 2048], [2048, 6144]],
      "launch_params": {{
        "grid_mode": "per_row | rows_per_block | split_k",
        "block_x": 128,
        "block_y": 1,
        "rows_per_block": 1,
        "split_k": 1,
        "smem_bytes": 0
      }},
      "device_source": "__global__ void agent_bf16_gemv_kernel(...) {{ ... }}"
    }}
  ]
}}
```

Schema B (promote a verified inner candidate to Outer-Loop E2E AB/BA acceptance):
```json
{{
  "action": "promote",
  "promote_iter": 1,
  "rationale": "Summary of measured results supporting outer E2E evaluation"
}}
```
"""


def build_source_patch_prompt(
    round_idx: int,
    step_idx: int,
    contract: dict,
    factsheet: dict,
    research_plan: dict,
    query_history: list,
    budget: dict,
    prior_outer_mem: list,
    archive: dict,
    feedback: str = "",
) -> str:
    """Strictly neutral prompt for Channel B (repo_query + SEARCH/REPLACE source patch)."""
    fb_block = f"\nCONTROLLER FEEDBACK:\n```\n{feedback[:12000]}\n```\n" if feedback else ""
    return f"""You are executing your self-selected research plan in Channel B (`source_patch`), Outer Round {round_idx}, Step {step_idx}.

CRITICAL PROTOCOL RULE: Your working directory is an empty sandbox and ALL Codex built-in tools (exec/shell/file/MCP) are HARD-DISABLED. NEVER invoke any built-in tool; communicate EXCLUSIVELY by outputting a single ```json ... ``` block as your final message.

Your Research Plan for Round {round_idx}:
```json
{json.dumps(research_plan, indent=2, ensure_ascii=False)}
```

Whole-Engine Neutral Fact Sheet:
```json
{json.dumps(factsheet, indent=2, ensure_ascii=False)}
```

Cross-Round Experience Archive:
```json
{json.dumps(_compact_archive_for_stage0(archive), indent=2, ensure_ascii=False)}
```

Prior Outer-Round Memory:
```json
{json.dumps(prior_outer_mem[-4:], indent=2, ensure_ascii=False)}
```

Query Budget: {json.dumps(budget, ensure_ascii=False)}
Allowed Edit Prefixes: {json.dumps(contract['agent'].get('allowed_edit_prefixes', []))}
Limits: max {contract['agent'].get('max_unique_files_per_patch', 3)} unique files, max {contract['agent'].get('max_diff_lines_per_patch', 120)} diff lines. Every edited file MUST first be inspected with `read_ranges`. No precision downgrades or test/harness edits.

Query History in Round {round_idx}:
```json
{json.dumps(query_history[-10:], indent=2, ensure_ascii=False)}
```
{fb_block}
Available Read-Only `repo_query` Actions:
- `list_files`: `{{"prefix": "python/infinilm/" | "csrc/", "limit": 100}}`
- `find_text`: `{{"pattern": "...", "prefix": "csrc/", "limit": 50}}`
- `read_ranges`: `{{"file": "relative/path", "start_line": 1, "end_line": 120}}`
- `find_symbols`: `{{"symbol": "...", "prefix": "csrc/"}}`
- `map_profile_event`: `{{"event_name": "..."}}`
- `inspect_build_capability`: `{{}}`

Output ONLY a single valid ```json ... ``` block matching ONE of these schemas:

Schema A (issue a read-only repo query):
```json
{{
  "action": "repo_query",
  "query_action": "list_files | find_text | read_ranges | find_symbols | map_profile_event | inspect_build_capability",
  "params": {{}}
}}
```

Schema B (propose a verified source patch for Outer-Loop AB/BA E2E acceptance):
```json
{{
  "action": "propose_patch",
  "hypothesis": "...",
  "target_hotspot": "...",
  "evidence_citations": ["Fact Sheet metric or read source file:line"],
  "falsification_condition": "...",
  "expected_effect": "...",
  "patches": [
    {{"file": "relative/path", "search": "exact unique existing text", "replace": "replacement text"}}
  ]
}}
```

Schema C (abort this round if no valid improvement is found):
```json
{{
  "action": "abort",
  "rationale": "..."
}}
```
"""


def write_v4_scorecard_json(entries: list, out_json: Path, aa_data: dict | None = None, factsheet: dict | None = None):
    payload = {
        "autonomy_mode": AUTONOMY_MODE,
        "aa_calibration_verdict": (aa_data or {}).get("verdict"),
        "aa_paired_delta_pct": (aa_data or {}).get("scorecard", {}).get("paired_delta_pct"),
        "factsheet_summary": {
            "timing_breakdown": (factsheet or {}).get("timing_breakdown"),
            "memory_breakdown_mb": (factsheet or {}).get("memory_breakdown_mb"),
            "concurrent_batch4_baseline": (factsheet or {}).get("concurrent_batch4_baseline"),
        } if factsheet else None,
        "rounds": [
            {
                "round": e["round"],
                "verdict": e["verdict"],
                "chosen_directions": e.get("chosen_directions"),
                "chosen_channel": e.get("chosen_channel"),
                "cited_facts": e.get("cited_facts"),
                "inner_passed": e.get("inner_passed"),
                "inner_total": e.get("inner_total"),
                "best_inner_speedup": e.get("best_inner_speedup"),
                "correctness": e.get("correctness"),
                "paired_delta_pct": e.get("scorecard", {}).get("paired_delta_pct"),
            }
            for e in entries
        ],
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="InfiniEvo Autonomous Direction & Two-Loop/Source-Patch Driver")
    ap.add_argument("--contract", default=str(DEFAULT_CONTRACT))
    ap.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    ap.add_argument("--max-rounds", type=int, default=1)
    ap.add_argument("--max-inner-iters", type=int, default=None)
    args = ap.parse_args()

    contract_path = Path(args.contract).resolve()
    runs_dir = Path(args.runs_dir).resolve()
    runs_dir.mkdir(parents=True, exist_ok=True)
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    modal_profile = contract["target"].get("modal_profile", "modal2")
    modal_app = contract["target"].get("modal_app", "infinievo-v4-l4")
    os.environ["MODAL_PROFILE"] = modal_profile
    import modal

    contract_snap = runs_dir / "contract_snapshot.json"
    if not contract_snap.exists():
        contract_snap.write_text(contract_path.read_text(encoding="utf-8"), encoding="utf-8")
    contract_sha = safe_sha256_file(contract_snap)

    aa_path = runs_dir / "aa_calibration.json"
    if not aa_path.exists():
        raise RuntimeError(f"Missing {aa_path}; run A/A calibration first!")
    aa_res = json.loads(aa_path.read_text(encoding="utf-8"))
    if aa_res.get("verdict") != "AA_CALIBRATED":
        raise RuntimeError(f"A/A calibration did not pass ({aa_res.get('verdict')}); refusing to start evolution.")
    aa_sha = safe_sha256_file(aa_path)

    fs_path = runs_dir / "whole_engine_factsheet.json"
    if not fs_path.exists():
        fs_fn = modal.Function.from_name(modal_app, "collect_whole_engine_factsheet_l4")
        fs_res = fs_fn.remote(contract=contract)
        fs_path.write_text(json.dumps(fs_res, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        fs_res = json.loads(fs_path.read_text(encoding="utf-8"))
    fs_sha = safe_sha256_file(fs_path)

    bench_fn = modal.Function.from_name(modal_app, "bench_gemv_kernel_l4")
    eval_fn = modal.Function.from_name(modal_app, "eval_v4_e2e_l4")

    ledger_path = runs_dir / "ledger.jsonl"
    mem_path = runs_dir / "agent_memory.jsonl"
    archive_path = runs_dir / "evolution_archive.json"
    manual_log_path = runs_dir / "manual_interventions.jsonl"
    if not manual_log_path.exists():
        manual_log_path.write_text("", encoding="utf-8")
    spend_path = runs_dir / "spend_ledger.json"
    spend_guard = ModalSpendGuard(
        ledger_path=spend_path,
        max_spend_usd=float(contract["agent"].get("max_modal_spend_usd", 3.0)),
        modal_profile=modal_profile,
    )
    archive = _load_archive(archive_path)
    existing_ledger = read_jsonl(ledger_path)
    start_round = (max([e["round"] for e in existing_ledger] + [0])) + 1
    model = contract["agent"]["model"]
    max_inner = int(args.max_inner_iters or contract["agent"].get("max_inner_iters_per_round", 12))
    max_variants = int(contract["agent"].get("max_kernel_variants", contract["agent"].get("max_kernels_per_candidate", 3)))
    min_promote_sp = float(contract["agent"].get("min_inner_speedup_to_promote", 1.02))
    max_queries = int(contract["agent"].get("max_queries_per_round", 20))
    max_query_bytes = int(contract["agent"].get("max_query_bytes_per_round", 200000))
    max_patch_retries = int(contract["agent"].get("max_source_patch_retries", 2))

    aa_summary = {
        "before_pairs": aa_res.get("scorecard", {}).get("before_pairs", []),
        "aa_noise_floor": aa_res.get("scorecard", {}).get("paired_delta_pct", {}),
    }

    for offset in range(args.max_rounds):
        round_idx = start_round + offset
        r_dir = runs_dir / f"round_{round_idx:02d}"
        r_dir.mkdir(parents=True, exist_ok=True)
        (r_dir / "inner_kernels").mkdir(exist_ok=True)
        (r_dir / "tool_trace_results").mkdir(exist_ok=True)
        trace_path = r_dir / "tool_trace.jsonl"
        status_path = r_dir / "round_status.json"
        plan_path = r_dir / "research_plan.json"
        prop_path = r_dir / "proposal.json"
        eval_path = r_dir / "eval_result.json"

        print(f"\n========== AUTONOMOUS ROUND {round_idx} (model={model}, max_inner={max_inner}, max_variants={max_variants}) ==========", flush=True)
        inner_history = []
        best_inner = None
        promoted_cand = None
        agent_aborted = False
        source_patch_spec = None
        source_patch_retries = []
        eval_res = None
        proposal_obj = None
        research_plan = None
        round_status = {"round": round_idx, "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "status": "RUNNING"}
        status_path.write_text(json.dumps(round_status, indent=2), encoding="utf-8")
        prior_mem = read_jsonl(mem_path)
        mem_snap_path = r_dir / "input_memory_snapshot.json"
        mem_snap_path.write_text(json.dumps(prior_mem, indent=2, ensure_ascii=False), encoding="utf-8")
        mem_snap_sha = safe_sha256_file(mem_snap_path)
        manual_events_now = read_jsonl(manual_log_path)
        has_manual_intervention = len(manual_events_now) > 0
        infra_failed = False

        try:
            # --- Stage 0: Autonomous Direction & Channel Selection ---
            plan_fb = ""
            for p_try in range(1, 4):
                p_prompt = build_direction_plan_prompt(
                    round_idx=round_idx,
                    contract=contract,
                    factsheet=fs_res,
                    aa_baseline=aa_summary,
                    prior_outer_mem=prior_mem,
                    archive=archive,
                    feedback=plan_fb,
                )
                (r_dir / f"prompt_plan_{p_try:02d}.txt").write_text(p_prompt, encoding="utf-8")
                p_reply = call_codex_isolated(
                    model=model,
                    prompt=p_prompt,
                    out_reply=r_dir / f"reply_plan_{p_try:02d}.txt",
                    out_log=r_dir / f"codex_plan_{p_try:02d}.jsonl",
                )
                try:
                    parsed_plan = extract_json_block(p_reply)
                except Exception as e:
                    plan_fb = f"JSON parse error: {e}. Output ONLY one valid ```json ... ``` block."
                    continue
                ok_p, p_errs = validate_research_plan(parsed_plan)
                if ok_p:
                    research_plan = parsed_plan
                    break
                plan_fb = f"Invalid research_plan: {p_errs}"

            if research_plan is None:
                raise RuntimeError(f"Agent failed to produce valid research_plan: {plan_fb}")
            plan_path.write_text(json.dumps(research_plan, indent=2, ensure_ascii=False), encoding="utf-8")
            chosen_channel = research_plan["chosen_channel"]
            print(
                f"  [stage0] Agent chose directions={research_plan['chosen_directions']} | channel={chosen_channel} | cited_facts={len(research_plan['cited_facts'])}",
                flush=True,
            )

            # --- Channel A: BF16 GEMV Two-Loop (Single OR Multi-Variant Per-Shape Dispatch) ---
            if chosen_channel == "gemv_two_loop":
                feedback = ""
                rf_shapes = fs_res.get("gemv_roofline", {}).get("shapes")
                for iter_idx in range(1, max_inner + 2):
                    prompt = build_v4_inner_prompt(
                        round_idx=round_idx,
                        iter_idx=min(iter_idx, max_inner),
                        max_iters=max_inner,
                        contract=contract,
                        factsheet=fs_res,
                        research_plan=research_plan,
                        aa_baseline=aa_summary,
                        inner_history=inner_history,
                        best_inner=best_inner,
                        prior_outer_mem=prior_mem,
                        archive=archive,
                        feedback=feedback,
                    )
                    (r_dir / f"prompt_iter_{iter_idx:02d}.txt").write_text(prompt, encoding="utf-8")
                    reply = call_codex_isolated(
                        model=model,
                        prompt=prompt,
                        out_reply=r_dir / f"reply_iter_{iter_idx:02d}.txt",
                        out_log=r_dir / f"codex_iter_{iter_idx:02d}.jsonl",
                    )
                    try:
                        parsed = extract_json_block(reply)
                    except Exception as e:
                        feedback = f"JSON parse error: {e}. Output ONLY one valid ```json ... ``` block."
                        continue

                    act = parsed.get("action")
                    if act == "bench_kernel":
                        if len(inner_history) >= max_inner:
                            feedback = f"Inner budget exhausted ({max_inner}/{max_inner}). Output 'promote' or 'abort'."
                            continue
                        raw_vars = parsed.get("variants")
                        dev_src = str(parsed.get("device_source", ""))
                        l_params = parsed.get("launch_params", {})
                        hyp = str(parsed.get("hypothesis", ""))

                        ok_g, g_errs, clean_vars = validate_kernel_variants(
                            device_source=dev_src,
                            launch_params=l_params,
                            variants=raw_vars,
                            max_variants=max_variants,
                        )
                        seq = len(inner_history) + 1
                        if ok_g and len(clean_vars) == 1 and clean_vars[0].get("shapes") == "all":
                            k_rel = f"inner_kernels/iter_{seq:02d}.cuh"
                            (r_dir / k_rel).write_text(clean_vars[0]["device_source"], encoding="utf-8")
                            src_sha = canonical_bundle_sha256(clean_vars)
                        else:
                            k_rel = f"inner_kernels/iter_{seq:02d}.json"
                            k_payload = clean_vars if ok_g else (raw_vars if raw_vars is not None else [{"device_source": dev_src, "launch_params": l_params}])
                            k_text = json.dumps(k_payload, sort_keys=True, indent=2, ensure_ascii=False)
                            (r_dir / k_rel).write_text(k_text, encoding="utf-8")
                            src_sha = canonical_bundle_sha256(clean_vars) if ok_g else sha256_text(k_text)

                        if not ok_g:
                            res = {"ok": False, "stage": "local_static_guard", "errors": g_errs}
                        else:
                            ok_sp, msg_sp, _ = spend_guard.reserve("bench_gemv_kernel_l4", 0.02)
                            if not ok_sp:
                                raise RuntimeError(msg_sp)
                            t_b0 = time.time()
                            b_ok = False
                            try:
                                res = bench_fn.remote(
                                    variants=clean_vars,
                                    shapes=rf_shapes,
                                    peak_hbm_bw_gbs=float(contract["target"].get("peak_hbm_bw_gbs", 300.0)),
                                )
                                b_ok = bool(res.get("ok"))
                            finally:
                                spend_guard.settle("bench_gemv_kernel_l4", 0.02, time.time() - t_b0, b_ok)
                        res_rel = f"tool_trace_results/q_{seq:03d}.json"
                        res_ser = json.dumps(res, sort_keys=True, ensure_ascii=False)
                        (r_dir / res_rel).write_text(res_ser, encoding="utf-8")
                        with trace_path.open("a", encoding="utf-8") as tf:
                            tf.write(json.dumps({
                                "seq": seq,
                                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                "action": "bench_kernel",
                                "hypothesis": hyp,
                                "kernel_file": k_rel,
                                "kernel_file_sha256": safe_sha256_file(r_dir / k_rel),
                                "source_sha256": src_sha,
                                "num_variants": len(clean_vars) if ok_g else 0,
                                "launch_params": res.get("launch_params", l_params),
                                "ok": bool(res.get("ok")),
                                "stage": res.get("stage"),
                                "seq_speedup": (res.get("seq113") or {}).get("seq_speedup"),
                                "weighted_gemv_speedup": res.get("weighted_gemv_speedup"),
                                "result_file": res_rel,
                                "output_sha256": sha256_text(res_ser),
                            }, ensure_ascii=False) + "\n")

                        item = {
                            "iter": seq,
                            "hypothesis": hyp,
                            "launch_params": res.get("launch_params", l_params),
                            "device_source": clean_vars[0]["device_source"] if (ok_g and len(clean_vars) == 1) else "",
                            "clean_variants": clean_vars if ok_g else [],
                            "source_sha256": src_sha,
                            "result": res,
                            "promoted": False,
                        }
                        inner_history.append(item)
                        if res.get("ok"):
                            rank_sp = _inner_rank_score(res)
                            seq113 = res.get("seq113") or {}
                            print(
                                f"  [inner #{seq:02d}] PASS! vars={len(clean_vars)} | seq113={seq113.get('seq_speedup')}x "
                                f"({seq113.get('seq_cublas_ms_per_tok')}->{seq113.get('seq_cand_ms_per_tok')}ms, {seq113.get('seq_cand_bw_gbs')}GB/s) "
                                f"| coldL2={res.get('weighted_gemv_speedup')}x | err={res.get('max_abs_err')} | compile={res.get('compile_s')}s",
                                flush=True,
                            )
                            if best_inner is None or rank_sp > _inner_rank_score(best_inner["result"]):
                                best_inner = item
                        else:
                            print(f"  [inner #{seq:02d}] FAIL at {res.get('stage')}: {str(res.get('errors'))[:180]}", flush=True)
                        feedback = ""
                        continue

                    if act == "promote":
                        if best_inner is None:
                            feedback = "Cannot promote: no verified passing inner kernel yet."
                            continue
                        req_it = parsed.get("promote_iter")
                        chosen = next((h for h in inner_history if h["iter"] == req_it and h["result"].get("ok")), best_inner)
                        promoted_cand = chosen
                        promoted_cand["promoted"] = True
                        print(f"  [outer] Promoting inner #{chosen['iter']} (seq113={_inner_rank_score(chosen['result'])}x, coldL2={chosen['result'].get('weighted_gemv_speedup')}x) to E2E AB/BA Acceptance Plane!", flush=True)
                        break

                    if act == "abort":
                        agent_aborted = True
                        print(f"  [evo_loop_v4] Agent chose abort on iter {iter_idx}.", flush=True)
                        break
                    feedback = f"Unknown action '{act}'; expected 'bench_kernel', 'promote', or 'abort'."

                if not agent_aborted and promoted_cand is None and best_inner is not None and _inner_rank_score(best_inner["result"]) >= min_promote_sp:
                    promoted_cand = best_inner
                    promoted_cand["promoted"] = True
                    print(f"  [outer] Auto-promoting best verified inner #{best_inner['iter']} (seq113={_inner_rank_score(best_inner['result'])}x) to E2E AB/BA!", flush=True)

                if promoted_cand is None:
                    proposal_obj = {
                        "round": round_idx,
                        "autonomy_mode": AUTONOMY_MODE,
                        "manual_intervention": has_manual_intervention,
                        "chosen_channel": chosen_channel,
                        "chosen_directions": research_plan["chosen_directions"],
                        "promoted": False,
                        "best_inner_speedup": _inner_rank_score(best_inner["result"]) if best_inner else None,
                        "spec": {"hypothesis": "agent_aborted" if agent_aborted else "no_inner_candidate_cleared_promotion_bar"},
                    }
                    eval_res = {
                        "ok": False,
                        "verdict": "REJECT",
                        "reasons": [f"{'Agent aborted; ' if agent_aborted else ''}No verified inner candidate promoted (min_promote={min_promote_sp}x)"],
                        "correctness": {"passed": False, "errors": ["Not promoted"]},
                        "scorecard": {},
                    }
                else:
                    proposal_obj = {
                        "round": round_idx,
                        "autonomy_mode": AUTONOMY_MODE,
                        "manual_intervention": has_manual_intervention,
                        "chosen_channel": chosen_channel,
                        "chosen_directions": research_plan["chosen_directions"],
                        "promoted": True,
                        "promoted_inner_iter": promoted_cand["iter"],
                        "source_sha256": promoted_cand["source_sha256"],
                        "launch_params": promoted_cand["launch_params"],
                        "inner_metrics": promoted_cand["result"],
                        "spec": {
                            "hypothesis": promoted_cand["hypothesis"],
                            "variants": promoted_cand["clean_variants"],
                            "device_source": promoted_cand["device_source"],
                            "launch_params": promoted_cand["launch_params"],
                        },
                    }
                    prop_path.write_text(json.dumps(proposal_obj, indent=2, ensure_ascii=False), encoding="utf-8")
                    ok_sp, msg_sp, _ = spend_guard.reserve("eval_v4_e2e_l4:gemv", 0.12)
                    if not ok_sp:
                        raise RuntimeError(msg_sp)
                    t_e0 = time.time()
                    e_ok = False
                    try:
                        eval_res = eval_fn.remote(
                            contract=contract,
                            mode="paired_ab",
                            candidate_kernel={"variants": promoted_cand["clean_variants"]},
                        )
                        e_ok = bool(eval_res.get("ok"))
                    finally:
                        spend_guard.settle("eval_v4_e2e_l4:gemv", 0.12, time.time() - t_e0, e_ok)
                    print(f"[evo_loop_v4] Outer E2E AB/BA verdict={eval_res.get('verdict')} | tier={eval_res.get('correctness', {}).get('correctness_tier')} | {eval_res.get('reasons')}", flush=True)

            # --- Channel B: Whole-Engine Source Patch via v3 repo_query + guard ---
            else:
                rq_client = BudgetedRepoQueryClient(
                    trace_path=trace_path,
                    max_queries=max_queries,
                    max_bytes=max_query_bytes,
                    modal_profile=modal_profile,
                )
                prior_props = []
                for le in existing_ledger:
                    pp = runs_dir / le.get("proposal_path", "")
                    if pp.exists():
                        po = json.loads(pp.read_text(encoding="utf-8"))
                        if po.get("spec", {}).get("patches"):
                            prior_props.append({"round": le["round"], "patches": po["spec"]["patches"]})
                q_hist = []
                feedback = ""
                for step_idx in range(1, max_queries + 4):
                    prompt = build_source_patch_prompt(
                        round_idx=round_idx,
                        step_idx=step_idx,
                        contract=contract,
                        factsheet=fs_res,
                        research_plan=research_plan,
                        query_history=q_hist,
                        budget=rq_client.budget_summary(),
                        prior_outer_mem=prior_mem,
                        archive=archive,
                        feedback=feedback,
                    )
                    (r_dir / f"prompt_iter_{step_idx:02d}.txt").write_text(prompt, encoding="utf-8")
                    reply = call_codex_isolated(
                        model=model,
                        prompt=prompt,
                        out_reply=r_dir / f"reply_iter_{step_idx:02d}.txt",
                        out_log=r_dir / f"codex_iter_{step_idx:02d}.jsonl",
                    )
                    try:
                        parsed = extract_json_block(reply)
                    except Exception as e:
                        feedback = f"JSON parse error: {e}. Output ONLY one valid ```json ... ``` block."
                        continue
                    act = parsed.get("action")
                    if act == "repo_query":
                        qa = str(parsed.get("query_action", ""))
                        qp = parsed.get("params") or {}
                        qres = rq_client.query(qa, qp)
                        q_hist.append({"step": step_idx, "query_action": qa, "params": qp, "result": qres})
                        print(f"  [repo_query #{step_idx:02d}] {qa}({qp}) -> ok={qres.get('ok')} | used={rq_client.queries_used}/{max_queries}", flush=True)
                        feedback = ""
                        continue
                    if act == "propose_patch":
                        ok_g, g_errs, g_stats = validate_v3_proposal(
                            spec=parsed,
                            contract=contract,
                            prior_proposals=prior_props,
                            tool_trace_entries=read_jsonl(trace_path),
                            require_trace_binding=True,
                        )
                        if not ok_g:
                            feedback = f"Static guard rejected patch: {g_errs}"
                            print(f"  [guard] Rejected patch on step {step_idx}: {g_errs}", flush=True)
                            continue
                        source_patch_spec = parsed
                        print(f"  [outer] Guard PASSED ({g_stats['unique_files']}, {g_stats['diff_lines']} diff lines); sending to E2E AB/BA!", flush=True)
                        break
                    if act == "abort":
                        print(f"  [evo_loop_v4] Agent chose abort on step {step_idx}.", flush=True)
                        break
                    feedback = f"Unknown action '{act}'; expected 'repo_query', 'propose_patch', or 'abort'."

                if source_patch_spec is None:
                    proposal_obj = {
                        "round": round_idx,
                        "autonomy_mode": AUTONOMY_MODE,
                        "manual_intervention": has_manual_intervention,
                        "chosen_channel": chosen_channel,
                        "chosen_directions": research_plan["chosen_directions"],
                        "promoted": False,
                        "spec": {"hypothesis": "no_valid_source_patch_proposed"},
                    }
                    eval_res = {
                        "ok": False,
                        "verdict": "REJECT",
                        "reasons": ["No valid source patch proposed within query budget"],
                        "correctness": {"passed": False, "errors": ["No patch proposed"]},
                        "scorecard": {},
                    }
                else:
                    retryable_stages = {"apply_patch", "py_compile", "xmake_build", "symbol_check"}
                    for attempt_i in range(max_patch_retries + 1):
                        proposal_obj = {
                            "round": round_idx,
                            "autonomy_mode": AUTONOMY_MODE,
                            "manual_intervention": has_manual_intervention,
                            "chosen_channel": chosen_channel,
                            "chosen_directions": research_plan["chosen_directions"],
                            "promoted": True,
                            "patch_attempt": attempt_i,
                            "source_patch_retries": source_patch_retries,
                            "spec": source_patch_spec,
                        }
                        prop_path.write_text(json.dumps(proposal_obj, indent=2, ensure_ascii=False), encoding="utf-8")
                        ok_sp, msg_sp, _ = spend_guard.reserve("eval_v4_e2e_l4:source_patch", 0.12)
                        if not ok_sp:
                            raise RuntimeError(msg_sp)
                        t_e0 = time.time()
                        e_ok = False
                        try:
                            eval_res = eval_fn.remote(
                                contract=contract,
                                mode="paired_ab",
                                source_patch={"patches": source_patch_spec["patches"]},
                            )
                            e_ok = bool(eval_res.get("ok"))
                        finally:
                            spend_guard.settle("eval_v4_e2e_l4:source_patch", 0.12, time.time() - t_e0, e_ok, is_retry=(attempt_i > 0))
                        b_stage = (eval_res.get("build") or {}).get("stage")
                        print(f"[evo_loop_v4] Outer E2E AB/BA (source_patch attempt={attempt_i}) verdict={eval_res.get('verdict')} | stage={b_stage} | {eval_res.get('reasons')}", flush=True)
                        if b_stage not in retryable_stages or attempt_i >= max_patch_retries:
                            break

                        # Record retry event into tool_trace.jsonl (does NOT consume repo_query budget)
                        retry_idx = attempt_i + 1
                        r_rec_payload = {
                            "retry_idx": retry_idx,
                            "failure_stage": b_stage,
                            "errors": (eval_res.get("build") or {}).get("errors", eval_res.get("reasons")),
                            "retry_context": (eval_res.get("build") or {}).get("retry_context", {}),
                        }
                        r_ser = json.dumps(r_rec_payload, sort_keys=True, ensure_ascii=False)
                        r_rel = f"tool_trace_results/retry_{retry_idx:02d}.json"
                        (r_dir / r_rel).write_text(r_ser, encoding="utf-8")
                        with trace_path.open("a", encoding="utf-8") as tf:
                            tf.write(json.dumps({
                                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                "action": "source_patch_retry",
                                "retry_idx": retry_idx,
                                "failure_stage": b_stage,
                                "ok": False,
                                "budget_blocked": False,
                                "result_file": r_rel,
                                "output_sha256": sha256_text(r_ser),
                            }, ensure_ascii=False) + "\n")
                        source_patch_retries.append({"retry_idx": retry_idx, "failure_stage": b_stage, "errors": r_rec_payload["errors"]})

                        # Ask Agent to fix the patch using raw error + read-only real file snippets
                        retry_fb = (
                            f"SOURCE PATCH BUILD/APPLY FAILED (retry {retry_idx}/{max_patch_retries}, does NOT consume repo_query budget).\n"
                            f"Failure stage: {b_stage}\n"
                            f"Raw errors: {json.dumps(r_rec_payload['errors'], ensure_ascii=False)[:3500]}\n"
                            f"Read-only current real file context around failing location(s):\n"
                            f"{json.dumps(r_rec_payload['retry_context'], indent=2, ensure_ascii=False)[:9000]}\n"
                            f"Fix the patch using exact existing text from the read-only context above and output a valid `propose_patch` JSON (or `abort`)."
                        )
                        fixed_spec = None
                        for g_try in range(1, 3):
                            r_prompt = build_source_patch_prompt(
                                round_idx=round_idx,
                                step_idx=max_queries + retry_idx * 10 + g_try,
                                contract=contract,
                                factsheet=fs_res,
                                research_plan=research_plan,
                                query_history=q_hist,
                                budget=rq_client.budget_summary(),
                                prior_outer_mem=prior_mem,
                                archive=archive,
                                feedback=retry_fb,
                            )
                            (r_dir / f"prompt_retry_{retry_idx:02d}_{g_try:02d}.txt").write_text(r_prompt, encoding="utf-8")
                            r_reply = call_codex_isolated(
                                model=model,
                                prompt=r_prompt,
                                out_reply=r_dir / f"reply_retry_{retry_idx:02d}_{g_try:02d}.txt",
                                out_log=r_dir / f"codex_retry_{retry_idx:02d}_{g_try:02d}.jsonl",
                            )
                            try:
                                r_parsed = extract_json_block(r_reply)
                            except Exception as pe:
                                retry_fb = f"JSON parse error on retry: {pe}. Output ONLY one valid ```json ... ``` block."
                                continue
                            if r_parsed.get("action") == "abort":
                                print(f"  [retry #{retry_idx}] Agent chose abort.", flush=True)
                                fixed_spec = None
                                break
                            if r_parsed.get("action") != "propose_patch":
                                retry_fb = "During build/apply retry, output ONLY 'propose_patch' or 'abort'."
                                continue
                            ok_g, g_errs, g_stats = validate_v3_proposal(
                                spec=r_parsed,
                                contract=contract,
                                prior_proposals=prior_props,
                                tool_trace_entries=read_jsonl(trace_path),
                                require_trace_binding=True,
                            )
                            if not ok_g:
                                retry_fb = f"Static guard rejected revised patch: {g_errs}"
                                continue
                            fixed_spec = r_parsed
                            print(f"  [retry #{retry_idx}] Revised patch passed guard ({g_stats['unique_files']}, {g_stats['diff_lines']} diff lines); resubmitting!", flush=True)
                            break
                        if fixed_spec is None:
                            break
                        source_patch_spec = fixed_spec

            round_status["status"] = "COMPLETED"
            round_status["verdict"] = eval_res.get("verdict", "REJECT")
            round_status["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        except Exception as exc:
            infra_failed = True
            round_status["status"] = "INFRA_ERROR"
            round_status["verdict"] = "INFRA_ERROR"
            round_status["error"] = f"{type(exc).__name__}: {exc}"
            round_status["traceback"] = traceback.format_exc()[-2500:]
            round_status["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            print(f"[evo_loop_v4] INFRA_ERROR in Round {round_idx}: {exc}", flush=True)
            if proposal_obj is None:
                proposal_obj = {"round": round_idx, "autonomy_mode": AUTONOMY_MODE, "manual_intervention": has_manual_intervention, "promoted": False, "spec": {"hypothesis": "infra_error"}}
            eval_res = {"ok": False, "verdict": "INFRA_ERROR", "reasons": [f"INFRA_ERROR: {exc}"], "correctness": {"passed": False, "errors": [str(exc)]}, "scorecard": {}}
        finally:
            status_path.write_text(json.dumps(round_status, indent=2, ensure_ascii=False), encoding="utf-8")
            if proposal_obj is not None:
                prop_path.write_text(json.dumps(proposal_obj, indent=2, ensure_ascii=False), encoding="utf-8")
            if eval_res is not None:
                eval_path.write_text(json.dumps(eval_res, indent=2, ensure_ascii=False), encoding="utf-8")
                if research_plan is not None:
                    archive = _update_archive(
                        archive=archive,
                        round_idx=round_idx,
                        chosen_channel=research_plan["chosen_channel"],
                        inner_history=inner_history,
                        source_patch_spec=source_patch_spec,
                        eval_res=eval_res,
                    )
                    archive_path.write_text(json.dumps(archive, indent=2, ensure_ascii=False), encoding="utf-8")
                inner_passed = sum(1 for h in inner_history if h["result"].get("ok"))
                best_sp = _inner_rank_score(best_inner["result"]) if best_inner else None
                manual_events_end = read_jsonl(manual_log_path)
                le = append_chained_jsonl(
                    ledger_path,
                    {
                        "episode_id": f"v5-ep-{round_idx:03d}",
                        "round": round_idx,
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "proxy_only": True,
                        "autonomy_mode": AUTONOMY_MODE,
                        "manual_intervention": len(manual_events_end) > 0,
                        "manual_interventions_count": len(manual_events_end),
                        "manual_interventions_path": "manual_interventions.jsonl",
                        "manual_interventions_sha256": safe_sha256_file(manual_log_path),
                        "tool_versions": get_tool_versions(),
                        "input_memory_snapshot_path": f"round_{round_idx:02d}/input_memory_snapshot.json",
                        "input_memory_snapshot_sha256": mem_snap_sha,
                        "spend_ledger_path": "spend_ledger.json",
                        "spend_ledger_sha256": safe_sha256_file(spend_path),
                        "contract_sha256": contract_sha,
                        "aa_calibration_sha256": aa_sha,
                        "whole_engine_factsheet_sha256": fs_sha,
                        "evolution_archive_sha256": safe_sha256_file(archive_path),
                        "original_oracle_sha256": eval_res.get("original_oracle_sha256"),
                        "concurrent_oracle_sha256": eval_res.get("concurrent_oracle_sha256"),
                        "model": model,
                        "chosen_directions": (research_plan or {}).get("chosen_directions"),
                        "chosen_channel": (research_plan or {}).get("chosen_channel"),
                        "cited_facts": (research_plan or {}).get("cited_facts"),
                        "research_plan_path": f"round_{round_idx:02d}/research_plan.json" if plan_path.exists() else None,
                        "research_plan_sha256": safe_sha256_file(plan_path),
                        "inner_total": len(inner_history),
                        "inner_passed": inner_passed,
                        "source_patch_retries_count": len(source_patch_retries),
                        "source_patch_retries": source_patch_retries,
                        "best_inner_speedup": round(best_sp, 4) if best_sp is not None else None,
                        "promoted_source_sha256": proposal_obj.get("source_sha256"),
                        "tool_trace_sha256": safe_sha256_file(trace_path),
                        "proposal_sha256": safe_sha256_file(prop_path),
                        "eval_result_sha256": safe_sha256_file(eval_path),
                        "round_status_sha256": safe_sha256_file(status_path),
                        "prompt_hashes": hash_matching_files(r_dir, "prompt_*.txt"),
                        "reply_hashes": hash_matching_files(r_dir, "reply_*.txt"),
                        "codex_log_hashes": hash_matching_files(r_dir, "codex_*.jsonl"),
                        "proposal_path": f"round_{round_idx:02d}/proposal.json",
                        "eval_result_path": f"round_{round_idx:02d}/eval_result.json",
                        "round_status_path": f"round_{round_idx:02d}/round_status.json",
                        "verdict": eval_res.get("verdict", "REJECT"),
                        "reasons": eval_res.get("reasons", []),
                        "correctness": eval_res.get("correctness", {}),
                        "verification": eval_res.get("verification", {}),
                        "scorecard": eval_res.get("scorecard", {}),
                    },
                )
                append_chained_jsonl(
                    mem_path,
                    {
                        "round": round_idx,
                        "verdict": le["verdict"],
                        "chosen_directions": le.get("chosen_directions"),
                        "chosen_channel": le.get("chosen_channel"),
                        "best_inner_speedup": round(best_sp, 4) if best_sp is not None else None,
                        "tpot_median_improve_pct": eval_res.get("scorecard", {}).get("paired_delta_pct", {}).get("tpot_median_improve_pct"),
                        "concurrent_tps_median_improve_pct": eval_res.get("scorecard", {}).get("paired_delta_pct", {}).get("concurrent_tps_median_improve_pct"),
                        "correctness_tier": eval_res.get("correctness", {}).get("correctness_tier"),
                        "hypothesis": proposal_obj["spec"].get("hypothesis"),
                        "reasons": eval_res.get("reasons", []),
                    },
                )
                write_v4_scorecard_json(read_jsonl(ledger_path), runs_dir / "scorecard.json", aa_data=aa_res, factsheet=fs_res)
        if infra_failed:
            sys.exit(1)

    print(f"\n[evo_loop_v4] Done. Scorecard JSON: {runs_dir / 'scorecard.json'}", flush=True)


if __name__ == "__main__":
    main()
