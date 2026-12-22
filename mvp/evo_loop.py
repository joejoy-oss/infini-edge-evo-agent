#!/usr/bin/env python3
"""
evo_loop.py: Zero-hint, controller-constrained closed-loop autonomous evolution
orchestrator (InfiniEvo v3).

Hardened invariants (P0-1 through P0-9):
  1. Hard fail-closed A/A baseline noise-floor gate (aa_gate) + permanent frozen
     original_oracle on Modal Volume before any autonomous round begins.
  2. Initial static facts (capability + 9-layer inventory) queried through audited
     BudgetedRepoQueryClient (runs_v3/static_facts_trace.jsonl).
  3. Strict exploration-before-proposal state machine: Turn 1 MUST be 'query' with
     a valid research_plan.json; 'propose' requires research_plan.json AND >=1
     successful read_ranges entry covering every edited file in tool_trace.jsonl.
  4. Codex CLI runs inside an isolated empty sandbox directory (/tmp/infinievo_agent_sandbox)
     with read-only sandbox and all MCP servers disabled; every prompt & reply is
     SHA256-hashed into the append-only ledger.
  5. Top-level per-round try/except/finally fault recovery writing round_status.json
     and aligned INFRA_ERROR ledger + memory receipts on any unhandled error.
  6. All ledger paths are relative to --runs-dir so standalone archive copies verify
     independently via replay_v3.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from guard import validate_v3_proposal
from repo_query import BudgetedRepoQueryClient

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = REPO_ROOT / "experiment_v3_l4.json"
DEFAULT_RUNS_DIR = REPO_ROOT / "runs_v3"
AUTONOMY_MODE = "controller_constrained_zero_hint_loop"
SANDBOX_CWD = Path("/tmp/infinievo_agent_sandbox")
REQUIRED_PLAN_KEYS = ("leading_hypothesis", "candidate_category", "target_metrics", "falsification_condition")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_sha256_file(path: Path) -> str | None:
    return sha256_file(path) if path.exists() and path.is_file() else None


ALLOWED_CODEX_TOP_TYPES = {
    "thread.started",
    "turn.started",
    "turn.completed",
    "item.started",
    "item.updated",
    "item.completed",
}
ALLOWED_CODEX_ITEM_TYPES = {"agent_message", "reasoning"}


def verify_codex_jsonl_zero_tools(jsonl_path: Path) -> tuple[bool, list]:
    """Strict fail-closed allowlist check: EVERY non-empty line in Codex --json stdout MUST be valid JSON in ALLOWED_CODEX_TOP_TYPES."""
    if not jsonl_path.exists():
        return False, [f"Missing Codex JSONL log: {jsonl_path.name}"]
    errors = []
    saw_turn_completed = False
    for idx, line in enumerate(jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines()):
        s = line.strip()
        if not s:
            continue
        try:
            ev = json.loads(s)
        except Exception as e:
            errors.append(f"{jsonl_path.name}[L{idx+1}]: non-JSON or malformed line in strict JSONL stream ({e})")
            continue
        if not isinstance(ev, dict):
            errors.append(f"{jsonl_path.name}[L{idx+1}]: JSON line is not an object")
            continue
        et = str(ev.get("type", ""))
        if et not in ALLOWED_CODEX_TOP_TYPES:
            errors.append(f"{jsonl_path.name}[L{idx+1}]: disallowed top-level Codex event type '{et}'")
            continue
        if et == "turn.completed":
            saw_turn_completed = True
        if et.startswith("item."):
            item_type = str((ev.get("item") or {}).get("type", ""))
            if item_type not in ALLOWED_CODEX_ITEM_TYPES:
                errors.append(f"{jsonl_path.name}[L{idx+1}]: disallowed Codex side-channel item type '{item_type}'")
    if not saw_turn_completed:
        errors.append(f"{jsonl_path.name}: missing turn.completed event")
    return len(errors) == 0, errors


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


def _reset_sandbox_cwd() -> Path:
    if SANDBOX_CWD.exists():
        shutil.rmtree(SANDBOX_CWD)
    SANDBOX_CWD.mkdir(parents=True, exist_ok=True)
    return SANDBOX_CWD


def call_codex_readonly(model: str, prompt: str, out_reply: Path, out_log: Path, max_retries: int = 1) -> str:
    last_err = None
    for attempt in range(max_retries + 1):
        cwd = _reset_sandbox_cwd()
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
            "-C", str(cwd),
            "--json",
            "-o", str(out_reply),
            "-",
        ]
        try:
            proc = subprocess.run(cmd, input=prompt, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=480)
            out_log.write_text(proc.stdout or "", encoding="utf-8")
            out_log.with_suffix(".stderr.log").write_text(proc.stderr or "", encoding="utf-8")
            if proc.returncode == 0 and out_reply.exists():
                ok_iso, iso_errs = verify_codex_jsonl_zero_tools(out_log)
                if not ok_iso:
                    raise RuntimeError(f"Codex isolation violation: {iso_errs}")
                return out_reply.read_text(encoding="utf-8")
            last_err = RuntimeError(f"codex exec failed rc={proc.returncode}: {(proc.stderr or proc.stdout or '')[-1200:]}")
        except Exception as e:
            last_err = e
        if attempt < max_retries:
            print(f"  [codex] Transient failure ({last_err}); retrying once in 5s...", flush=True)
            time.sleep(5)
    raise last_err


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
    out = {}
    for p in sorted(directory.glob(pattern)):
        if p.is_file():
            out[p.name] = sha256_file(p)
    return out


def is_valid_research_plan(plan: object) -> tuple[bool, list]:
    if not isinstance(plan, dict):
        return False, ["research_plan must be a JSON object"]
    errs = [f"research_plan missing '{k}'" for k in REQUIRED_PLAN_KEYS if not plan.get(k)]
    return len(errs) == 0, errs


def render_agent_memory_md(mem_entries: list, out_md: Path):
    lines = [
        "# InfiniEvo v3 Research Memory (Auto-Rendered View)",
        "",
        "> Authoritative source: `agent_memory.jsonl` (append-only hash chain). Advisory only; never grants acceptance.",
        "",
    ]
    for e in mem_entries:
        lines.append(f"## Round {e.get('round')} — {e.get('disposition')} ({e.get('verdict')})")
        lines.append(f"- Category: `{e.get('category')}` | Target: `{e.get('target_hotspot')}` | Files: `{e.get('touched_files')}`")
        lines.append(f"- Hypothesis: {e.get('hypothesis')}")
        lines.append(f"- Observed delta: `{e.get('observed_delta')}`")
        lines.append(f"- Distilled lesson: {e.get('lesson')}")
        lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


def render_scorecard_md(entries: list, out_md: Path, aa_data: dict | None = None):
    lines = [
        "# InfiniEvo v3 零提示闭环自主演化记分板（Modal NVIDIA L4）",
        "",
        f"> 代理验证声明：所有 Modal L4 (SM 8.9) 数据均为 `proxy_only`，`autonomy_mode = {AUTONOMY_MODE}`（零人工 `--files`、零 `--focus-hint`、隔离空目录沙箱 + 全量工具轨迹与 prompt/reply 哈希链）。",
        "",
    ]
    if aa_data:
        pd = aa_data.get("scorecard", {}).get("paired_delta_pct", {})
        lines.append(
            f"- **A/A 硬门禁校准（{aa_data.get('verdict')}）**：paired TPOT `{pd.get('tpot_pairs')}%` (med `{pd.get('tpot_median_improve_pct')}%`), "
            f"paired TTFT `{pd.get('ttft_pairs')}%` (med `{pd.get('ttft_median_improve_pct')}%`), "
            f"paired Peak VRAM `{pd.get('vram_pairs')}%`。"
        )
        lines.append("")
    lines.extend([
        "| Round | Mode | Verdict | Queries (Acc/Blk) | Unique Files / Diff Lines | Paired Med TTFT Δ% | Paired Med TPOT Δ% (Pairs) | Peak VRAM Δ% | RSS Δ% | Correctness |",
        "|---|---|---|---|---|---:|---|---:|---:|---|",
    ])
    for e in entries:
        pd = e.get("scorecard", {}).get("paired_delta_pct", {})
        bs = e.get("guard_stats", {})
        bu = e.get("budget_used", {})
        corr = "PASS" if e.get("correctness", {}).get("passed") else "FAIL"
        lines.append(
            f"| R{e['round']} | `{e.get('autonomy_mode')}` | {e['verdict']} "
            f"| {bu.get('queries_accepted', bu.get('queries_used', 0))}/{bu.get('queries_blocked', 0)} "
            f"| {bs.get('unique_file_count', 0)}f / {bs.get('diff_lines', 0)}L "
            f"| {pd.get('ttft_median_improve_pct', '-')}% "
            f"| {pd.get('tpot_median_improve_pct', '-')}% (`{pd.get('tpot_pairs', '-')}`) "
            f"| {pd.get('vram_median_improve_pct', '-')}% "
            f"| {pd.get('rss_worst_increase_pct', '-')}% | {corr} |"
        )
    lines.append("")
    for e in entries:
        lines.append(f"## Round {e['round']} — {e['verdict']}")
        lines.append(
            f"- Entry SHA256: `{e['entry_sha256'][:16]}` | Trace SHA256: `{str(e.get('tool_trace_sha256',''))[:16]}` "
            f"| Patch SHA256: `{str(e.get('patch_sha256',''))[:16]}` | Oracle SHA256: `{str(e.get('original_oracle_sha256',''))[:16]}`"
        )
        lines.append(f"- Target: `{e.get('target_hotspot')}` | Touched: `{e.get('touched_files')}`")
        lines.append(f"- Hypothesis: {e.get('hypothesis')}")
        lines.append(f"- Reasons: {'; '.join(e.get('reasons', []))}")
        lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


def classify_category(touched_files: list, hypothesis: str) -> str:
    h = (hypothesis or "").lower()
    joined = " ".join(touched_files or []).lower()
    if any(k in h for k in ("graph", "capture", "replay")):
        return "graph_capture"
    if any(k in h for k in ("fuse", "fusion", "bias", "silu", "rmsnorm", "softmax")):
        return "operator_fusion"
    if any(k in h for k in ("kv_cache", "cache", "vram", "memory pool", "allocator")):
        return "memory_and_kv_cache"
    if "python/infinilm/" in joined and not any(f.startswith("csrc/") for f in (touched_files or [])):
        return "python_dispatch"
    if any(k in h for k in ("copy", "contiguous", "stride", "view")):
        return "tensor_layout_copy"
    if any(k in h for k in ("deviceguard", "submit", "launch", "dispatch", "mutex", "lock")):
        return "runtime_dispatch"
    return "other_cpp"


def compute_diminishing_categories(mem_entries: list) -> list:
    counts = {}
    for e in mem_entries:
        if e.get("round", 0) <= 0:
            continue
        cat = e.get("category", "other")
        if e.get("verdict") == "WIN":
            counts[cat] = 0
        else:
            counts[cat] = counts.get(cat, 0) + 1
    return sorted([c for c, n in counts.items() if n >= 2])


def update_search_tree(tree_path: Path, round_idx: int, parent_id: str, verdict: str, tpot_imp: float | None, direction: str) -> dict:
    if tree_path.exists():
        tree = json.loads(tree_path.read_text(encoding="utf-8"))
    else:
        tree = {"root_id": "root", "nodes": {"root": {"id": "root", "parent_id": None, "verdict": "BASE", "tpot_improve_pct": 0.0, "n_expansions": 0, "children": []}}}
    nid = f"r{round_idx}"
    tree["nodes"][nid] = {
        "id": nid,
        "parent_id": parent_id,
        "verdict": verdict,
        "tpot_improve_pct": tpot_imp if tpot_imp is not None else -99.0,
        "direction": direction,
        "n_expansions": 0,
        "children": [],
    }
    if parent_id in tree["nodes"]:
        tree["nodes"][parent_id]["n_expansions"] += 1
        tree["nodes"][parent_id]["children"].append(nid)
    tree_path.write_text(json.dumps(tree, indent=2, ensure_ascii=False), encoding="utf-8")
    return tree


def select_ucb_parent(tree_path: Path) -> str:
    if not tree_path.exists():
        return "root"
    tree = json.loads(tree_path.read_text(encoding="utf-8"))
    nodes = tree.get("nodes", {})
    eligible = [n for n in nodes.values() if n.get("verdict") in ("BASE", "WIN")]
    if not eligible:
        return "root"
    total_exp = sum(max(1, n.get("n_expansions", 0)) for n in eligible)
    best_id, best_score = "root", -1e9
    for n in eligible:
        reward = float(n.get("tpot_improve_pct", 0.0)) / 10.0
        ucb = reward + 1.414 * math.sqrt(math.log(total_exp + 1) / (n.get("n_expansions", 0) + 1))
        if ucb > best_score:
            best_score = ucb
            best_id = n["id"]
    return best_id


def build_autonomous_prompt(
    round_idx: int,
    turn_idx: int,
    contract: dict,
    fact_sheet: dict,
    baseline_scorecard: dict,
    capability_info: dict,
    layer_overview: dict,
    mem_entries: list,
    diminishing_cats: list,
    transcript_turns: list,
    budget: dict,
    repair_feedback: str = "",
) -> str:
    """Strictly neutral, zero-hint prompt: ONLY contract, raw profiler facts, memory, and tool outputs."""
    allowed = contract["agent"]["allowed_edit_prefixes"]
    forbidden = contract["agent"]["forbidden_edit_patterns"]
    max_files = contract["agent"]["max_unique_files_per_patch"]
    max_lines = contract["agent"]["max_diff_lines_per_patch"]

    mem_compact = [
        {
            "round": m["round"],
            "verdict": m["verdict"],
            "disposition": m["disposition"],
            "category": m["category"],
            "target_hotspot": m["target_hotspot"],
            "touched_files": m["touched_files"],
            "observed_delta": m["observed_delta"],
            "lesson": m["lesson"],
        }
        for m in mem_entries[-8:]
        if m.get("round", 0) > 0
    ]

    repair_block = ""
    if repair_feedback:
        repair_block = f"\nAUTONOMOUS FEEDBACK (from controller state machine / guard / evaluator in this round):\n```\n{repair_feedback[:4000]}\n```\nResolve the exact issue or switch to a cleaner verifiable patch.\n"

    return f"""You are an autonomous LLM inference engine optimization researcher operating in CONTROLLER-CONSTRAINED ZERO-HINT LOOP mode (Round {round_idx}, Exploration Turn {turn_idx}).

No human hints or pre-selected files are provided. Your working directory is an empty sandbox, and all local Codex tools (exec/shell/filesystem/browser/MCP) are HARD-DISABLED.
CRITICAL PROTOCOL RULE: NEVER invoke any Codex built-in tool (do NOT call `exec`, shell, file, or MCP tools — any built-in tool invocation immediately aborts your turn as an isolation violation). Communicate with the controller EXCLUSIVELY by outputting a single ```json ... ``` block directly as your final message!

Immutable Contract & Hard Red Lines:
- Target: {contract['target']['model_id']} on {contract['target']['gpu_expected']} (SM {contract['target']['cuda_arch']}), dtype={contract['target']['dtype']}, cache_type={contract['target']['cache_type']}, enable_graph={contract['target']['enable_graph']}, batch_size={contract['target']['batch_size']}.
- Win bar (symmetric paired A/B): median TPOT improve >= {contract['win_bar']['tpot_improve_pct_min']}% (with worst pair > 0%) OR median TTFT improve >= {contract['win_bar']['ttft_improve_pct_min']}% (with worst pair > 0%) OR median Peak VRAM improve >= {contract['win_bar']['vram_improve_pct_min']}%; non-target regression <= {contract['win_bar']['max_non_target_regression_pct']}%, VRAM/RSS increase <= {contract['win_bar']['max_vram_increase_pct']}%.
- Correctness is verified on EVERY pair against the permanent frozen original_oracle (zero drift allowed).
- Allowed edit prefixes: {allowed}
- Forbidden edit patterns: {forbidden}
- Diff budget: <= {max_files} unique files, <= {max_lines} changed diff lines.
- NEVER downgrade numerical precision (no FP8/INT8/INT4/TF32 shortcuts), NEVER skip computation, NEVER cache outputs across prompts, NEVER call shell/network/dlopen/setenv, NEVER edit tests or evaluation code.
- NEVER invent C++/InfiniOps APIs that you have not directly verified via read_ranges/find_symbols/inspect_build_capability.

Remaining Read-Only Query Budget for Round {round_idx}:
{json.dumps(budget, indent=2)}

Available Read-Only Query Actions (executed by controller against pinned InfiniLM commit {contract['pinned_repo']['infinilm_sha']}):
1. {{"action": "list_files", "params": {{"layer": "<layer_name>"}}}} or {{"prefix": "csrc/..."}}
2. {{"action": "find_text", "params": {{"pattern": "<regex>", "subdir": "csrc/..."}}}}
3. {{"action": "read_ranges", "params": {{"file": "<rel_path>", "start_line": 1, "end_line": 160}}}}
4. {{"action": "find_symbols", "params": {{"symbol": "<identifier>", "subdir": "csrc"}}}}
5. {{"action": "map_profile_event", "params": {{"event_name": "<profiler_event_substring>"}}}}
6. {{"action": "inspect_build_capability", "params": {{}}}}

Objective 9-Layer Codebase Inventory (counts only):
{json.dumps(layer_overview, indent=2)}

Target Hardware & Exported InfiniOps Build Capability:
{json.dumps({k: v for k, v in capability_info.items() if k != 'defined_infiniops'}, indent=2)}
(Call inspect_build_capability if you need the full list of {capability_info.get('defined_infiniops_count')} exported InfiniOps operators.)

Current Measured Baseline Scorecard (Symmetric Paired Runs):
{json.dumps(baseline_scorecard, indent=2, ensure_ascii=False)}

Raw Neutral Execution Fact Sheet (cProfile + torch.profiler CUDA shares + recurring adjacent CUDA kernel pairs):
```json
{json.dumps(fact_sheet, indent=2, ensure_ascii=False)}
```

Distilled Research Memory from Prior Rounds (advisory; avoid repeating failed paths):
```json
{json.dumps(mem_compact, indent=2, ensure_ascii=False)}
```
Categories with >=2 consecutive non-WIN rounds (Budget Guard — strongly prefer exploring a DIFFERENT bottleneck category): {diminishing_cats}

Your Read-Only Tool Trace & Observations So Far in Round {round_idx}:
```json
{json.dumps(transcript_turns, indent=2, ensure_ascii=False)}
```
{repair_block}
Strict Controller State Machine Rules:
- Turn 1 MUST output `"decision": "query"` with a complete `research_plan` (leading_hypothesis, candidate_category, target_metrics, falsification_condition) and 1 to 6 read-only `queries`.
- You CANNOT submit `"decision": "propose"` until `research_plan.json` is recorded AND you have directly read every file you intend to edit via successful `read_ranges` calls in this round (the guard mechanically enforces trace-to-patch binding).
- In `"evidence_citations"`, cite both profiler events and the exact `read_ranges` file:lines / query seq you observed.
- If remaining query budget <= 2, you MUST output `"decision": "propose"` (or `"decision": "abort"` if no sound optimization is evidenced).

Output ONLY a single valid ```json ... ``` block matching ONE of these two schemas:

Schema A (request read-only queries):
```json
{{
  "decision": "query",
  "research_plan": {{
    "leading_hypothesis": "Hypothesis grounded strictly in raw profiler facts",
    "candidate_category": "graph_capture | operator_fusion | memory_and_kv_cache | tensor_layout_copy | runtime_dispatch | python_dispatch | other_cpp",
    "target_metrics": ["TPOT", "TTFT", "VRAM"],
    "falsification_condition": "What evidence would disprove this hypothesis"
  }},
  "queries": [
    {{"action": "read_ranges", "params": {{"file": "csrc/...", "start_line": 1, "end_line": 150}}}}
  ]
}}
```

Schema B (submit evidence-backed candidate patch):
```json
{{
  "decision": "propose",
  "proposal": {{
    "hypothesis": "Concise bottleneck diagnosis tied to specific profiler numbers and verified source lines",
    "target_hotspot": "file::symbol",
    "evidence_citations": ["profiler event + count/ms", "q_seq#N file:line-range read via read_ranges"],
    "falsification_condition": "Exact measurable condition that falsifies this hypothesis",
    "expected_effect": "Expected quantitative direction on TTFT / TPOT / VRAM / launch count",
    "patches": [
      {{
        "file": "csrc/... or python/infinilm/...",
        "search": "exact verbatim multi-line substring WITHOUT line numbers",
        "replace": "exact replacement code"
      }}
    ]
  }}
}}
```
"""


def distill_memory_entry(round_idx: int, spec: dict, eval_res: dict, guard_stats: dict) -> dict:
    verdict = eval_res.get("verdict", "REJECT")
    pd = eval_res.get("scorecard", {}).get("paired_delta_pct", {})
    touched = guard_stats.get("unique_files", [])
    cat = classify_category(touched, spec.get("hypothesis", ""))
    if verdict == "WIN":
        disp = "WIN"
        lesson = f"Mechanism succeeded on paired L4 eval: {'; '.join(eval_res.get('reasons', []))}"
    elif verdict == "STOP":
        disp = "CONDITIONAL"
        lesson = f"Correct but insufficient magnitude: {'; '.join(eval_res.get('reasons', []))}"
    elif verdict in ("INFRA_ERROR", "AA_FAILED", "TIMEOUT"):
        disp = verdict
        lesson = f"{verdict}: {'; '.join(eval_res.get('reasons', []))}"
    else:
        disp = "ANTI"
        errs = eval_res.get("correctness", {}).get("errors", []) or eval_res.get("build", {}).get("errors", [])
        lesson = f"Rejected ({'; '.join(eval_res.get('reasons', []))}): {str(errs)[:300]}"
    return {
        "round": round_idx,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "verdict": verdict,
        "disposition": disp,
        "category": cat,
        "target_hotspot": spec.get("target_hotspot"),
        "touched_files": touched,
        "hypothesis": spec.get("hypothesis"),
        "observed_delta": {
            "tpot_median_pct": pd.get("tpot_median_improve_pct"),
            "tpot_pairs": pd.get("tpot_pairs"),
            "ttft_median_pct": pd.get("ttft_median_improve_pct"),
            "vram_median_pct": pd.get("vram_median_improve_pct"),
        },
        "lesson": lesson,
    }


def run_modal_eval(contract: dict, mode: str, proposal: dict | None = None, accepted_patches: list | None = None, max_retries: int = 1) -> dict:
    os.environ["MODAL_PROFILE"] = contract["target"].get("modal_profile", "modal2")
    import modal

    last_err = None
    for attempt in range(max_retries + 1):
        try:
            fn = modal.Function.from_name("infinievo-v3-l4", "eval_on_l4")
            return fn.remote(contract=contract, mode=mode, proposal=proposal, accepted_patches=accepted_patches or [])
        except Exception as e:
            last_err = e
            if attempt < max_retries:
                print(f"[evo_loop] Modal eval transient error ({type(e).__name__}: {e}); retrying once in 10s...", flush=True)
                time.sleep(10)
    raise last_err


def main():
    ap = argparse.ArgumentParser(description="InfiniEvo v3 Closed-Loop Autonomous Evolution Driver")
    ap.add_argument("--contract", default=str(DEFAULT_CONTRACT))
    ap.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    ap.add_argument("--aa-only", action="store_true", help="Only run A/A baseline noise calibration")
    ap.add_argument("--max-rounds", type=int, default=3, help="Number of autonomous rounds to run in this invocation")
    args = ap.parse_args()

    contract_path = Path(args.contract).resolve()
    runs_dir = Path(args.runs_dir).resolve()
    runs_dir.mkdir(parents=True, exist_ok=True)
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    modal_profile = contract["target"].get("modal_profile", "modal2")

    # Save immutable contract snapshot inside runs_dir for standalone audit portability (P0-6)
    contract_snap = runs_dir / "contract_snapshot.json"
    if not contract_snap.exists():
        contract_snap.write_text(contract_path.read_text(encoding="utf-8"), encoding="utf-8")
    elif sha256_file(contract_snap) != sha256_file(contract_path):
        raise RuntimeError(f"Contract mismatch between {contract_path} and frozen {contract_snap}")
    contract_sha = sha256_file(contract_snap)

    ledger_path = runs_dir / "ledger.jsonl"
    mem_path = runs_dir / "agent_memory.jsonl"
    acc_path = runs_dir / "accepted_patches.json"
    tree_path = runs_dir / "search_tree.json"

    # 1. Hard fail-closed A/A Calibration Gate (P0-1)
    aa_path = runs_dir / "aa_calibration.json"
    if not aa_path.exists() or args.aa_only:
        print("[evo_loop] Running A/A baseline noise-floor calibration on Modal L4...", flush=True)
        aa_res = run_modal_eval(contract, mode="aa_calibrate")
        aa_path.write_text(json.dumps(aa_res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[evo_loop] A/A Calibration done: {aa_res.get('verdict')} | {aa_res.get('reasons')}", flush=True)
    else:
        aa_res = json.loads(aa_path.read_text(encoding="utf-8"))

    aa_sha = sha256_file(aa_path)
    if aa_res.get("verdict") != "AA_CALIBRATED":
        r0_dir = runs_dir / "round_00"
        r0_dir.mkdir(parents=True, exist_ok=True)
        (runs_dir / "aa_failed.json").write_text(json.dumps(aa_res, indent=2, ensure_ascii=False), encoding="utf-8")
        p0 = r0_dir / "proposal.json"
        e0 = r0_dir / "eval_result.json"
        s0 = r0_dir / "round_status.json"
        p0_obj = {"round": 0, "model": contract["agent"]["model"], "autonomy_mode": AUTONOMY_MODE, "manual_intervention": False, "spec": {"hypothesis": "aa_calibration_gate", "patches": []}}
        p0.write_text(json.dumps(p0_obj, indent=2, ensure_ascii=False), encoding="utf-8")
        e0.write_text(json.dumps(aa_res, indent=2, ensure_ascii=False), encoding="utf-8")
        s0.write_text(json.dumps({"round": 0, "status": "AA_FAILED", "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "reasons": aa_res.get("reasons", [])}, indent=2), encoding="utf-8")
        append_chained_jsonl(
            ledger_path,
            {
                "episode_id": "v3-aa-000",
                "round": 0,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "proxy_only": True,
                "autonomy_mode": AUTONOMY_MODE,
                "manual_intervention": False,
                "controller_inputs": {"contract": "contract_snapshot.json", "external_focus_hint": None, "external_files_list": None},
                "contract_sha256": contract_sha,
                "aa_calibration_sha256": aa_sha,
                "static_facts_trace_sha256": None,
                "original_oracle_sha256": aa_res.get("original_oracle_sha256"),
                "model": contract["agent"]["model"],
                "parent_node_id": "root",
                "research_plan_sha256": None,
                "tool_trace_sha256": None,
                "proposal_sha256": sha256_file(p0),
                "patch_sha256": None,
                "eval_result_sha256": sha256_file(e0),
                "round_status_sha256": sha256_file(s0),
                "prompt_hashes": {},
                "reply_hashes": {},
                "codex_log_hashes": {},
                "budget_used": {"queries_attempted": 0, "queries_accepted": 0, "queries_used": 0, "queries_blocked": 0, "max_queries": 0, "bytes_used": 0, "max_bytes": 0},
                "guard_stats": {},
                "hypothesis": "aa_calibration_gate",
                "target_hotspot": "baseline::aa_calibrate",
                "touched_files": [],
                "proposal_path": "round_00/proposal.json",
                "eval_result_path": "round_00/eval_result.json",
                "round_status_path": "round_00/round_status.json",
                "verdict": "AA_FAILED",
                "reasons": aa_res.get("reasons", ["A/A calibration failed hard gate"]),
                "correctness": aa_res.get("correctness", {}),
                "scorecard": aa_res.get("scorecard", {}),
            },
        )
        append_chained_jsonl(mem_path, distill_memory_entry(0, p0_obj["spec"], aa_res, {}))
        render_scorecard_md(read_jsonl(ledger_path), runs_dir / "scorecard.md", aa_data=aa_res)
        print(f"[evo_loop] HARD ABORT: A/A noise gate failed ({aa_res.get('reasons')}). Stopping before evolution.", flush=True)
        sys.exit(2)

    if args.aa_only:
        return

    # 2. Fetch static read-only capability & 9-layer overview via audited BudgetedRepoQueryClient (P0-5)
    static_trace = runs_dir / "static_facts_trace.jsonl"
    static_cache = runs_dir / "static_facts.json"
    if static_cache.exists() and static_trace.exists():
        sf_obj = json.loads(static_cache.read_text(encoding="utf-8"))
        cap_info = sf_obj["capability"]
        layer_overview = sf_obj["layer_overview"]
    else:
        sf_client = BudgetedRepoQueryClient(trace_path=static_trace, max_queries=10, max_bytes=200000, modal_profile=modal_profile)
        cap_info = sf_client.query("inspect_build_capability", {})
        layer_overview = sf_client.query("list_files", {})
        if not cap_info.get("ok") or not layer_overview.get("ok"):
            raise RuntimeError(f"Failed to fetch audited static facts: cap={cap_info.get('ok')} inv={layer_overview.get('ok')}")
        static_cache.write_text(json.dumps({"capability": cap_info, "layer_overview": layer_overview}, indent=2, ensure_ascii=False), encoding="utf-8")
    static_facts_trace_sha = sha256_file(static_trace)

    accepted_patches = json.loads(acc_path.read_text(encoding="utf-8")) if acc_path.exists() else []
    current_fact_sheet = aa_res.get("before_fact_sheet", {})
    current_base_scorecard = {
        "before_pairs": aa_res.get("scorecard", {}).get("before_pairs", []),
        "per_case": aa_res.get("scorecard", {}).get("per_case", {}),
        "aa_noise_floor": aa_res.get("scorecard", {}).get("paired_delta_pct", {}),
    }

    existing_ledger = read_jsonl(ledger_path)
    positive_rounds = [e["round"] for e in existing_ledger if e.get("round", 0) > 0]
    start_round = (max(positive_rounds) + 1) if positive_rounds else 1
    model = contract["agent"]["model"]

    for offset in range(args.max_rounds):
        round_idx = start_round + offset
        r_dir = runs_dir / f"round_{round_idx:02d}"
        r_dir.mkdir(parents=True, exist_ok=True)
        trace_path = r_dir / "tool_trace.jsonl"
        rp_path = r_dir / "research_plan.json"
        prop_path = r_dir / "proposal.json"
        eval_final_path = r_dir / "eval_result.json"
        status_path = r_dir / "round_status.json"

        q_client = BudgetedRepoQueryClient(
            trace_path=trace_path,
            max_queries=int(contract["agent"]["max_queries_per_round"]),
            max_bytes=int(contract["agent"]["max_query_bytes_per_round"]),
            modal_profile=modal_profile,
        )

        mem_entries = read_jsonl(mem_path)
        diminishing_cats = compute_diminishing_categories(mem_entries)
        parent_id = select_ucb_parent(tree_path)
        prior_proposals = []
        for le in read_jsonl(ledger_path):
            pp_rel = le.get("proposal_path")
            if pp_rel and (runs_dir / pp_rel).exists():
                pobj = json.loads((runs_dir / pp_rel).read_text(encoding="utf-8"))
                patches_prev = pobj.get("spec", {}).get("patches", [])
                if patches_prev:
                    prior_proposals.append({"round": le["round"], "patches": patches_prev})

        print(f"\n========== AUTONOMOUS ROUND {round_idx} (model={model}, parent={parent_id}) ==========", flush=True)
        transcript_turns = []
        research_plan = None
        proposal_spec = None
        proposal_obj = None
        eval_res = None
        guard_stats = {}
        t_round0 = time.time()
        max_explore_s = int(contract["agent"].get("max_explore_seconds", 360))
        repair_feedback = ""
        round_status = {
            "round": round_idx,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "status": "RUNNING",
            "codex_invocation": {
                "model": model,
                "sandbox": "read-only",
                "cwd": str(SANDBOX_CWD),
                "ephemeral": True,
                "ignore_rules": True,
                "disabled_features": ["shell_tool", "unified_exec", "apps", "browser_use"],
                "mcp_disabled": True,
                "json_event_audit": True,
            },
        }
        status_path.write_text(json.dumps(round_status, indent=2, ensure_ascii=False), encoding="utf-8")
        infra_failed = False

        try:
            # Multi-turn read-only exploration -> proposal (strict state machine, P0-4)
            max_turns = int(contract["agent"].get("max_explore_turns", 5))
            for turn_idx in range(1, max_turns + 1):
                if time.time() - t_round0 > max_explore_s and turn_idx > 1:
                    print(f"[evo_loop] Exploration time budget reached ({max_explore_s}s).", flush=True)
                    break
                prompt = build_autonomous_prompt(
                    round_idx=round_idx,
                    turn_idx=turn_idx,
                    contract=contract,
                    fact_sheet=current_fact_sheet,
                    baseline_scorecard=current_base_scorecard,
                    capability_info=cap_info,
                    layer_overview=layer_overview,
                    mem_entries=mem_entries,
                    diminishing_cats=diminishing_cats,
                    transcript_turns=transcript_turns,
                    budget=q_client.budget_summary(),
                    repair_feedback=repair_feedback,
                )
                (r_dir / f"prompt_turn_{turn_idx}.txt").write_text(prompt, encoding="utf-8")
                reply = call_codex_readonly(
                    model=model,
                    prompt=prompt,
                    out_reply=r_dir / f"reply_turn_{turn_idx}.txt",
                    out_log=r_dir / f"codex_turn_{turn_idx}.jsonl",
                )
                try:
                    parsed = extract_json_block(reply)
                except Exception as e:
                    repair_feedback = f"JSON parse error: {e}. Output ONLY a single valid ```json ... ``` block."
                    continue

                decision = parsed.get("decision")
                if turn_idx == 1 and decision not in ("query", "abort"):
                    repair_feedback = "State machine violation: Turn 1 MUST be 'decision': 'query' with a complete 'research_plan' and read-only queries."
                    print(f"  [state_machine] Blocked Turn 1 decision='{decision}' (must query first).", flush=True)
                    continue

                if decision == "query":
                    if research_plan is None:
                        ok_rp, rp_errs = is_valid_research_plan(parsed.get("research_plan"))
                        if not ok_rp:
                            repair_feedback = f"State machine violation: First query turn must include a valid research_plan ({rp_errs})."
                            print(f"  [state_machine] Invalid research_plan on turn {turn_idx}: {rp_errs}", flush=True)
                            continue
                        research_plan = parsed["research_plan"]
                        rp_path.write_text(json.dumps(research_plan, indent=2, ensure_ascii=False), encoding="utf-8")
                    queries = parsed.get("queries", [])[:6]
                    if not queries:
                        repair_feedback = "State machine violation: 'query' decision must include at least 1 read-only query."
                        continue
                    turn_obs = []
                    for q in queries:
                        act = q.get("action", "")
                        prm = q.get("params", {})
                        q_res = q_client.query(act, prm)
                        print(f"  [query acc={q_client.queries_used} blk={q_client.queries_blocked}] {act}({prm}) -> ok={q_res.get('ok')}", flush=True)
                        turn_obs.append({"seq": q_client.queries_used if not q_res.get("error", "").startswith("Query budget") else None, "action": act, "params": prm, "result": q_res})
                    transcript_turns.append({"turn": turn_idx, "research_plan": parsed.get("research_plan"), "observations": turn_obs})
                    repair_feedback = ""
                    continue

                if decision == "propose":
                    trace_entries = read_jsonl(trace_path)
                    has_read = any(te.get("ok") and not te.get("budget_blocked") and te.get("action") == "read_ranges" for te in trace_entries)
                    if not rp_path.exists() or not has_read:
                        repair_feedback = "State machine violation: Cannot propose before research_plan.json exists AND at least one successful read_ranges query is logged in tool_trace.jsonl."
                        print(f"  [state_machine] Blocked premature proposal on turn {turn_idx}.", flush=True)
                        continue
                    cand_spec = parsed.get("proposal", {})
                    ok_g, g_errs, g_stats = validate_v3_proposal(
                        cand_spec,
                        contract,
                        prior_proposals=prior_proposals,
                        tool_trace_entries=trace_entries,
                        require_trace_binding=True,
                    )
                    if not ok_g:
                        print(f"  [guard] Rejected proposal on turn {turn_idx}: {g_errs}", flush=True)
                        repair_feedback = f"Static guard rejected your proposal: {g_errs}. Fix and resubmit (or read missing files via read_ranges)."
                        continue
                    proposal_spec = cand_spec
                    guard_stats = g_stats
                    break

                if decision == "abort":
                    print(f"  [evo_loop] Agent chose abort on turn {turn_idx}.", flush=True)
                    break
                repair_feedback = f"Unknown decision '{decision}'; expected 'query', 'propose', or 'abort'."

            if proposal_spec is None:
                print(f"[evo_loop] Round {round_idx} ended without a valid proposal; recording REJECT.", flush=True)
                eval_res = {
                    "ok": False,
                    "verdict": "REJECT",
                    "reasons": [f"No valid proposal produced within budget ({repair_feedback[:240]})"],
                    "correctness": {"passed": False, "errors": ["No valid proposal"]},
                    "scorecard": {},
                }
                proposal_obj = {
                    "round": round_idx,
                    "model": model,
                    "autonomy_mode": AUTONOMY_MODE,
                    "manual_intervention": False,
                    "spec": {"hypothesis": "aborted_or_guard_rejected", "target_hotspot": "none", "patches": []},
                }
                prop_path.write_text(json.dumps(proposal_obj, indent=2, ensure_ascii=False), encoding="utf-8")
            else:
                compile_retries = 0
                max_retries = int(contract["agent"].get("max_compile_retries", 1))
                while True:
                    proposal_obj = {
                        "round": round_idx,
                        "attempt": compile_retries + 1,
                        "model": model,
                        "autonomy_mode": AUTONOMY_MODE,
                        "manual_intervention": False,
                        "patch_sha256": sha256_text(json.dumps(proposal_spec["patches"], sort_keys=True)),
                        "guard_stats": guard_stats,
                        "spec": proposal_spec,
                    }
                    prop_path.write_text(json.dumps(proposal_obj, indent=2, ensure_ascii=False), encoding="utf-8")
                    print(f"[evo_loop] Submitting Round {round_idx} (attempt {compile_retries+1}) to Modal L4: {guard_stats}", flush=True)
                    eval_res = run_modal_eval(contract, mode="paired_ab", proposal=proposal_obj, accepted_patches=accepted_patches)
                    (r_dir / f"eval_attempt_{compile_retries+1}.json").write_text(json.dumps(eval_res, indent=2, ensure_ascii=False), encoding="utf-8")
                    print(f"[evo_loop] Modal L4 result: verdict={eval_res.get('verdict')} | reasons={eval_res.get('reasons')}", flush=True)

                    b_stage = eval_res.get("build", {}).get("stage", "")
                    if (
                        eval_res.get("verdict") == "REJECT"
                        and b_stage in ("apply_patch", "py_compile", "xmake_build", "import_smoke", "symbol_check", "smoke_inference")
                        and compile_retries < max_retries
                    ):
                        compile_retries += 1
                        err_blob = json.dumps(
                            {"stage": b_stage, "errors": eval_res.get("build", {}).get("errors"), "build_log": eval_res.get("build", {}).get("build_log", "")[-2000:]},
                            indent=2,
                            ensure_ascii=False,
                        )
                        print(f"[evo_loop] Build/check failed at {b_stage}; giving Agent 1 autonomous repair attempt...", flush=True)
                        rep_prompt = build_autonomous_prompt(
                            round_idx=round_idx,
                            turn_idx=6 + compile_retries,
                            contract=contract,
                            fact_sheet=current_fact_sheet,
                            baseline_scorecard=current_base_scorecard,
                            capability_info=cap_info,
                            layer_overview=layer_overview,
                            mem_entries=mem_entries,
                            diminishing_cats=diminishing_cats,
                            transcript_turns=transcript_turns,
                            budget=q_client.budget_summary(),
                            repair_feedback=err_blob,
                        )
                        (r_dir / f"prompt_repair_{compile_retries}.txt").write_text(rep_prompt, encoding="utf-8")
                        rep_reply = call_codex_readonly(
                            model=model,
                            prompt=rep_prompt,
                            out_reply=r_dir / f"reply_repair_{compile_retries}.txt",
                            out_log=r_dir / f"codex_repair_{compile_retries}.jsonl",
                        )
                        try:
                            rep_parsed = extract_json_block(rep_reply)
                            if rep_parsed.get("decision") == "propose":
                                ok_g, g_errs, g_stats = validate_v3_proposal(
                                    rep_parsed.get("proposal", {}),
                                    contract,
                                    prior_proposals=prior_proposals,
                                    tool_trace_entries=read_jsonl(trace_path),
                                    require_trace_binding=True,
                                )
                                if ok_g:
                                    proposal_spec = rep_parsed["proposal"]
                                    guard_stats = g_stats
                                    continue
                                print(f"[evo_loop] Repair rejected by guard: {g_errs}", flush=True)
                        except Exception as e:
                            print(f"[evo_loop] Repair parse failed: {e}", flush=True)
                    break

            round_status["status"] = "COMPLETED"
            round_status["verdict"] = eval_res.get("verdict", "REJECT")
            round_status["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        except Exception as exc:
            infra_failed = True
            tb = traceback.format_exc()
            print(f"[evo_loop] INFRA_ERROR in Round {round_idx}: {type(exc).__name__}: {exc}", flush=True)
            round_status["status"] = "INFRA_ERROR"
            round_status["verdict"] = "INFRA_ERROR"
            round_status["error"] = f"{type(exc).__name__}: {exc}"
            round_status["traceback"] = tb[-3000:]
            round_status["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            if proposal_obj is None:
                proposal_obj = {
                    "round": round_idx,
                    "model": model,
                    "autonomy_mode": AUTONOMY_MODE,
                    "manual_intervention": False,
                    "spec": {"hypothesis": "infra_error", "target_hotspot": "infra", "patches": []},
                }
                prop_path.write_text(json.dumps(proposal_obj, indent=2, ensure_ascii=False), encoding="utf-8")
            eval_res = {
                "ok": False,
                "verdict": "INFRA_ERROR",
                "reasons": [f"Unhandled infrastructure error: {type(exc).__name__}: {exc}"],
                "correctness": {"passed": False, "errors": [f"INFRA_ERROR: {exc}"]},
                "scorecard": {},
            }
        finally:
            status_path.write_text(json.dumps(round_status, indent=2, ensure_ascii=False), encoding="utf-8")
            if proposal_obj is None:
                proposal_obj = {
                    "round": round_idx,
                    "model": model,
                    "autonomy_mode": AUTONOMY_MODE,
                    "manual_intervention": False,
                    "spec": {"hypothesis": "uninitialized_infra_error", "target_hotspot": "infra", "patches": []},
                }
            if not prop_path.exists():
                prop_path.write_text(json.dumps(proposal_obj, indent=2, ensure_ascii=False), encoding="utf-8")
            if eval_res is None:
                eval_res = {
                    "ok": False,
                    "verdict": "INFRA_ERROR",
                    "reasons": ["Round terminated without eval_res"],
                    "correctness": {"passed": False, "errors": ["INFRA_ERROR"]},
                    "scorecard": {},
                }
            eval_final_path.write_text(json.dumps(eval_res, indent=2, ensure_ascii=False), encoding="utf-8")
            ledger_entry = append_chained_jsonl(
                ledger_path,
                {
                    "episode_id": f"v3-ep-{round_idx:03d}",
                    "round": round_idx,
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "proxy_only": True,
                    "autonomy_mode": AUTONOMY_MODE,
                    "manual_intervention": False,
                    "controller_inputs": {
                        "contract": "contract_snapshot.json",
                        "external_focus_hint": None,
                        "external_files_list": None,
                        "codex_sandbox_cwd": str(SANDBOX_CWD),
                        "disabled_codex_features": ["shell_tool", "unified_exec", "apps", "browser_use"],
                    },
                    "contract_sha256": contract_sha,
                    "aa_calibration_sha256": aa_sha,
                    "static_facts_trace_sha256": static_facts_trace_sha,
                    "original_oracle_sha256": eval_res.get("original_oracle_sha256"),
                    "model": model,
                    "parent_node_id": parent_id,
                    "research_plan_sha256": safe_sha256_file(rp_path),
                    "tool_trace_sha256": safe_sha256_file(trace_path),
                    "proposal_sha256": safe_sha256_file(prop_path),
                    "patch_sha256": proposal_obj.get("patch_sha256"),
                    "eval_result_sha256": safe_sha256_file(eval_final_path),
                    "round_status_sha256": safe_sha256_file(status_path),
                    "prompt_hashes": hash_matching_files(r_dir, "prompt_*.txt"),
                    "reply_hashes": hash_matching_files(r_dir, "reply_*.txt"),
                    "codex_log_hashes": hash_matching_files(r_dir, "codex_*.jsonl"),
                    "budget_used": q_client.budget_summary(),
                    "guard_stats": guard_stats,
                    "hypothesis": proposal_obj["spec"].get("hypothesis"),
                    "target_hotspot": proposal_obj["spec"].get("target_hotspot"),
                    "touched_files": guard_stats.get("unique_files", []),
                    "proposal_path": f"round_{round_idx:02d}/proposal.json",
                    "eval_result_path": f"round_{round_idx:02d}/eval_result.json",
                    "round_status_path": f"round_{round_idx:02d}/round_status.json",
                    "verdict": eval_res.get("verdict", "REJECT"),
                    "reasons": eval_res.get("reasons", []),
                    "correctness": eval_res.get("correctness", {}),
                    "scorecard": eval_res.get("scorecard", {}),
                },
            )
            mem_rec = append_chained_jsonl(mem_path, distill_memory_entry(round_idx, proposal_obj["spec"], eval_res, guard_stats))
            tpot_imp = eval_res.get("scorecard", {}).get("paired_delta_pct", {}).get("tpot_median_improve_pct")
            update_search_tree(tree_path, round_idx, parent_id, ledger_entry["verdict"], tpot_imp, mem_rec["category"])

            if ledger_entry["verdict"] == "WIN":
                accepted_patches.extend(proposal_obj["spec"]["patches"])
                acc_path.write_text(json.dumps(accepted_patches, indent=2, ensure_ascii=False), encoding="utf-8")
                if eval_res.get("after_fact_sheet"):
                    current_fact_sheet = eval_res["after_fact_sheet"]
                current_base_scorecard = {
                    "before_pairs": eval_res.get("scorecard", {}).get("after_pairs", []),
                    "per_case": eval_res.get("scorecard", {}).get("per_case", {}),
                }
                print(f"[evo_loop] *** WIN ACCEPTED *** Total accepted patches: {len(accepted_patches)}", flush=True)

            render_agent_memory_md(read_jsonl(mem_path), runs_dir / "agent_memory.md")
            render_scorecard_md(read_jsonl(ledger_path), runs_dir / "scorecard.md", aa_data=aa_res)

        if infra_failed:
            print(f"[evo_loop] Stopping loop cleanly after recording INFRA_ERROR receipt for Round {round_idx}.", flush=True)
            sys.exit(1)

    print(f"\n[evo_loop] Finished {args.max_rounds} autonomous round(s). See {runs_dir / 'scorecard.md'}", flush=True)


if __name__ == "__main__":
    main()
