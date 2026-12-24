#!/usr/bin/env python3
"""
evo_loop_v6.py: Pure Autonomous Diagnosis Closed-Loop Driver (InfiniEvo v6.0).

  - Diagnosis ONLY (`allow_code_edits = false`); NO R&D channels exposed in prompts.
  - Unified `probe_registry` (general-purpose, model/device-agnostic tools) + generic public KB.
  - Raw tool outputs stay tool-side (`evidence/ev_XXX.json`); prompts receive ONLY evidence IDs,
    compact summaries, and bounded <=8 KiB latest snippets (64 KiB cumulative cap).
  - Controller-enforced budgets: max 10 decisions, 16 read-only calls, 3 new GPU probes,
    180s GPU probe time, 900s wall time, 3 consecutive no-new-evidence forced summary,
    and fail-closed live-billing $2.00 Modal spend guard.
  - Strict machine verification of every evidence citation in final JSON report.
  - Append-only manual_interventions.jsonl + full tool/KB/memory-snapshot hash chain.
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
import tempfile
import time
import tomllib
import traceback
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_verifier import ModalSpendGuard, query_modal_metered_cost_usd, verify_diagnosis_report
from probe_registry import (
    PROBE_REGISTRY,
    REGISTRY_VERSION,
    compute_probe_cache_key,
    get_tool_versions,
    public_tool_catalog,
    run_calc_tool,
    run_knowledge_search_tool,
    run_read_config_tool,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = REPO_ROOT / "experiment_v6_0_l4.json"
DEFAULT_RUNS_DIR = REPO_ROOT / "runs_v6_0"
SANDBOX_CWD = Path("/tmp/infinievo_v6_agent_sandbox")
ALLOWED_CODEX_TOP_TYPES = {"thread.started", "turn.started", "turn.completed", "item.started", "item.updated", "item.completed"}
ALLOWED_CODEX_ITEM_TYPES = {"agent_message", "reasoning"}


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
        et = str(ev.get("type", ""))
        if et == "error" and str(ev.get("message", "")).startswith("Reconnecting..."):
            continue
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


FORBIDDEN_INSTRUCTION_MARKERS = (
    "# agents.md instructions",
    "agents.md instructions for",
    "zero personal spending",
    "/home/ubuntu/.codex",
    "/home/ubuntu/.agents",
    "/home/ubuntu/.gemini",
    "claude.md",
    "gemini.md",
)


def verify_codex_session_isolation(
    session_jsonl_path: Path,
    expected_cwd: str | None = None,
    forbidden_secrets: list[str] | None = None,
) -> tuple[bool, dict]:
    """Verify from Codex's persisted rollout JSONL that zero host user instructions/skills leaked."""
    if not session_jsonl_path.exists():
        return False, {"isolation_verified": False, "errors": [f"Missing session jsonl: {session_jsonl_path.name}"]}

    errors: list[str] = []
    loaded_user_instruction_files: list[str] = []
    host_skill_roots: list[str] = []
    saw_world_state = False
    saw_session_meta = False
    session_id = None
    session_cwd = None

    raw_text = session_jsonl_path.read_text(encoding="utf-8", errors="replace")
    for sec in (forbidden_secrets or []):
        if sec and len(sec) >= 8 and sec in raw_text:
            errors.append("Secret token appeared in session jsonl")

    for lno, line in enumerate(raw_text.splitlines(), 1):
        s = line.strip()
        if not s:
            continue
        try:
            ev = json.loads(s)
        except Exception as exc:
            errors.append(f"L{lno}: non-JSON line ({exc})")
            continue
        et = ev.get("type")
        payload = ev.get("payload") or {}
        if et == "session_meta":
            saw_session_meta = True
            session_id = payload.get("session_id") or payload.get("id")
            session_cwd = payload.get("cwd")
            if expected_cwd and session_cwd != expected_cwd:
                errors.append(f"session_meta cwd mismatch: {session_cwd!r} != {expected_cwd!r}")
            if session_cwd and str(REPO_ROOT) in str(session_cwd):
                errors.append(f"session_meta cwd inside repo: {session_cwd!r}")
        elif et == "world_state":
            saw_world_state = True
            st = payload.get("state") or {}
            agents_md = st.get("agents_md")
            if agents_md:
                loaded_user_instruction_files.extend(
                    list(agents_md.keys()) if isinstance(agents_md, dict) else [str(agents_md)]
                )
                errors.append(f"world_state.agents_md non-empty: {agents_md!r}")
            managed_dev = st.get("managed_developer_instructions")
            if managed_dev:
                loaded_user_instruction_files.append(f"managed_developer_instructions:{managed_dev}")
                errors.append(f"world_state.managed_developer_instructions non-empty: {managed_dev!r}")
            if st.get("plugins_instructions"):
                errors.append("world_state.plugins_instructions is truthy")
            if st.get("apps_instructions"):
                errors.append("world_state.apps_instructions is truthy")
            hskills = st.get("host_skills") or {}
            hs_body = str(hskills.get("body", ""))
            for m in re.finditer(r"`r\d+`\s*=\s*`([^`]+)`", hs_body):
                root_p = m.group(1)
                host_skill_roots.append(root_p)
                if "/home/" in root_p or not root_p.startswith("/tmp/"):
                    loaded_user_instruction_files.append(f"host_skill_root:{root_p}")
                    errors.append(f"host skill root leaked from host filesystem: {root_p}")
        elif et == "response_item":
            role = str(payload.get("role", ""))
            content = payload.get("content") or []
            txt = "".join(str(c.get("text", "")) for c in content if isinstance(c, dict))
            txt_l = txt.lower()
            if role in ("system", "developer"):
                for marker in FORBIDDEN_INSTRUCTION_MARKERS:
                    if marker in txt_l:
                        loaded_user_instruction_files.append(f"role={role}:marker={marker}")
                        errors.append(f"L{lno} {role} message contains forbidden instruction marker '{marker}'")
            elif role == "user" and "<environment_context>" in txt:
                if "/home/ubuntu/project" in txt or "/home/ubuntu/.codex" in txt:
                    errors.append(f"L{lno} environment_context references host paths")
            elif role == "user" and "# agents.md instructions" in txt_l:
                loaded_user_instruction_files.append("user_injected_agents_md")
                errors.append(f"L{lno} user message contains injected AGENTS.md instructions")

    if not saw_session_meta:
        errors.append("session jsonl missing session_meta")
    if not saw_world_state:
        errors.append("session jsonl missing world_state")

    detail = {
        "isolation_verified": len(errors) == 0,
        "session_file": session_jsonl_path.name,
        "session_id": session_id,
        "session_cwd": session_cwd,
        "host_skill_roots": host_skill_roots,
        "loaded_user_instruction_files": sorted(set(loaded_user_instruction_files)),
        "errors": errors,
    }
    return len(errors) == 0, detail


def _build_minimal_codex_home(tmp_codex: Path) -> tuple[list[str], list[str]]:
    """Populate a clean CODEX_HOME with ONLY login credentials (symlinked) and minimal provider config.
    Never puts AGENTS.md, skills, memories, prompts, projects, MCP servers, hooks, or plugins in CODEX_HOME.
    Returns (entry_descriptions_without_secrets, secret_values_for_redaction_check).
    """
    src_home = Path.home() / ".codex"
    entries: list[str] = []
    secrets: list[str] = []

    for cred_name in ("auth.json", ".credentials.json"):
        sp = src_home / cred_name
        if sp.exists():
            os.symlink(sp, tmp_codex / cred_name)
            entries.append(f"{cred_name} (symlink)")

    src_cfg = src_home / "config.toml"
    if src_cfg.exists():
        cfg = tomllib.loads(src_cfg.read_text(encoding="utf-8"))
        provider_name = cfg.get("model_provider")
        lines: list[str] = []
        if provider_name:
            lines.append(f'model_provider = "{provider_name}"')
            psec = (cfg.get("model_providers") or {}).get(provider_name) or {}
            lines.append(f"\n[model_providers.{provider_name}]")
            for k, v in psec.items():
                if any(s in k.lower() for s in ("token", "key", "secret", "password")) and isinstance(v, str):
                    secrets.append(v)
                if isinstance(v, bool):
                    lines.append(f"{k} = {str(v).lower()}")
                elif isinstance(v, str):
                    ev = v.replace("\\", "\\\\").replace('"', '\\"')
                    lines.append(f'{k} = "{ev}"')
                elif isinstance(v, (int, float)):
                    lines.append(f"{k} = {v}")
        if lines:
            cfg_out = tmp_codex / "config.toml"
            cfg_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
            os.chmod(cfg_out, 0o600)
            entries.append(f"config.toml (ephemeral provider={provider_name} only)")
    return entries, secrets


def call_codex_isolated(
    model: str,
    prompt: str,
    out_reply: Path,
    out_log: Path,
    out_session_log: Path,
    max_retries: int = 1,
) -> tuple[str, dict]:
    last_err = None
    for attempt in range(max_retries + 1):
        tmp_root = Path(tempfile.mkdtemp(prefix="infinievo_v6_codex_iso_"))
        tmp_codex = tmp_root / ".codex"
        tmp_cwd = tmp_root / "cwd"
        try:
            os.chmod(tmp_root, 0o700)
            tmp_codex.mkdir(mode=0o700)
            tmp_cwd.mkdir(mode=0o700)
            home_entries, secret_vals = _build_minimal_codex_home(tmp_codex)

            env = os.environ.copy()
            env["HOME"] = str(tmp_root)
            env["CODEX_HOME"] = str(tmp_codex)

            cmd = [
                "codex", "exec",
                "-m", model,
                "--ignore-rules",
                "--skip-git-repo-check",
                "--disable", "shell_tool",
                "--disable", "unified_exec",
                "--disable", "unified_exec_tty",
                "--disable", "apps",
                "--disable", "browser_use",
                "--disable", "sleep_tool",
                "-c", 'approval_policy="never"',
                "-c", 'model_reasoning_effort="high"',
                "-s", "read-only",
                "-C", str(tmp_cwd),
                "--json",
                "-o", str(out_reply),
                "-",
            ]
            proc = subprocess.run(cmd, input=prompt, text=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=480)
            out_log.write_text(proc.stdout or "", encoding="utf-8")
            out_log.with_suffix(".stderr.log").write_text(proc.stderr or "", encoding="utf-8")
            if proc.returncode == 0 and out_reply.exists():
                ok_z, errs_z = verify_codex_jsonl_zero_tools(out_log)
                if not ok_z:
                    raise RuntimeError(f"Codex zero-tool isolation violation: {errs_z}")
                sess_files = sorted(tmp_codex.rglob("rollout-*.jsonl"))
                if not sess_files:
                    raise RuntimeError("Codex isolation violation: no rollout-*.jsonl session log created in isolated CODEX_HOME")
                # Verify secret-free before saving a copy for audit replay
                sess_text = sess_files[-1].read_text(encoding="utf-8", errors="replace")
                for sv in secret_vals:
                    if sv and len(sv) >= 8 and sv in sess_text:
                        raise RuntimeError("Codex isolation violation: credential token leaked into session jsonl")
                out_session_log.write_text(sess_text, encoding="utf-8")
                ok_iso, iso_detail = verify_codex_session_isolation(
                    out_session_log, expected_cwd=str(tmp_cwd), forbidden_secrets=secret_vals
                )
                iso_detail["codex_home_entries"] = home_entries
                iso_detail["zero_tools_verified"] = ok_z
                if not ok_iso:
                    raise RuntimeError(f"Codex user-instruction isolation violation: {iso_detail['errors']}")
                return out_reply.read_text(encoding="utf-8"), iso_detail
            last_err = RuntimeError(f"codex exec failed rc={proc.returncode}: {(proc.stderr or proc.stdout or '')[-1200:]}")
        except Exception as e:
            last_err = e
            if "isolation violation" in str(e).lower():
                raise
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)
        if attempt < max_retries:
            print(f"  [codex] Transient error ({last_err}); retrying once in 5s...", flush=True)
            time.sleep(5)
    raise last_err


def _summarize_evidence_result(tool: str, raw_res: dict) -> str:
    if not raw_res.get("ok"):
        return f"ERROR: {str(raw_res.get('error', 'unknown'))[:160]}"
    if tool == "read_config":
        t = raw_res.get("target", {})
        return f"config loaded: model={t.get('model_id')}, dtype={t.get('dtype')}, cache={t.get('cache_type')}, enable_graph={t.get('enable_graph')}, workloads={list(raw_res.get('workloads', {}).keys())}"
    if tool == "bandwidth_probe":
        return f"kind={raw_res.get('kind')} size={raw_res.get('buffer_size_mb')}MB -> {raw_res.get('bandwidth_gbs')} GB/s (med={raw_res.get('median_ms')}ms)"
    if tool == "profile":
        ut = raw_res.get("uninstrumented_timing", {})
        ps = raw_res.get("profiler_summary", {})
        return f"workload={raw_res.get('workload')} b={raw_res.get('batch')} graph={raw_res.get('enable_graph')} phase={raw_res.get('phase')} | ttft={ut.get('ttft_ms')}ms wall={ut.get('wall_median_ms')}ms dstep={ut.get('decode_step_median_ms')}ms tok/s={ut.get('total_tok_per_s')} | gpu_busy={ps.get('gpu_busy_ms_per_step')}ms launches={ps.get('cuda_launches_per_step')}"
    if tool == "memory_list_tensors":
        aw = raw_res.get("allocator_and_watermarks", {})
        return f"scope={raw_res.get('scope')} page={raw_res.get('page')}/{raw_res.get('total_pages')} total={raw_res.get('total_tensors_in_scope')} | load_vram={aw.get('load_phase_peak_vram_mb')}MB run_vram={aw.get('run_phase_peak_vram_mb')}MB rss={aw.get('run_phase_host_rss_mb')}MB"
    if tool == "memory_fingerprint":
        fps = raw_res.get("fingerprints", [])
        return f"fingerprinted {len(fps)} tensors (found={sum(1 for x in fps if x.get('found'))})"
    if tool == "memory_compare":
        return f"same_storage={raw_res.get('same_storage')} same_shape_dtype={raw_res.get('same_shape_dtype')} bitwise_equal={raw_res.get('bitwise_equal')}"
    if tool == "execution_trace":
        tr = raw_res.get("trace_results", [])
        return "trace: " + ", ".join(f"{x['target']}={x['status']}({x.get('total_hits')})" for x in tr[:6])
    if tool == "calc":
        return f"{raw_res.get('expr')} = {raw_res.get('result')}"
    if tool == "knowledge_search":
        cids = [c.get("card_id") for c in raw_res.get("cards", [])]
        return f"query='{raw_res.get('query')}' -> {len(cids)} cards {cids}"
    if tool == "repo_query":
        return f"repo_query ok (keys={list(raw_res.keys())[:6]})"
    return f"{tool} ok"


def _paginate_tool_payload(raw_res: dict, max_bytes: int = 8192) -> tuple[str, bool, int]:
    """Serialize tool output capped strictly at max_bytes (8 KiB) with clear truncation metadata."""
    full_str = json.dumps(raw_res, ensure_ascii=False)
    full_bytes = full_str.encode("utf-8")
    if len(full_bytes) <= max_bytes:
        return full_str, False, len(full_bytes)
    # Trim cleanly on UTF-8 boundary and wrap with pagination notice
    head = full_bytes[: max_bytes - 220].decode("utf-8", errors="ignore")
    wrapped = json.dumps(
        {
            "truncated": True,
            "returned_bytes": len(head.encode("utf-8")),
            "total_bytes": len(full_bytes),
            "note": "Output exceeded 8 KiB single-return cap; full raw JSON is saved under this evidence_id. Use narrower query parameters or pagination (e.g., page/start_line/end_line).",
            "preview_prefix": head,
        },
        ensure_ascii=False,
    )
    return wrapped, True, len(wrapped.encode("utf-8"))


def build_v6_diagnosis_prompt(
    *,
    diag_idx: int,
    step_idx: int,
    contract: dict,
    budget_status: dict,
    funding_snapshot: dict,
    evidence_index: list[dict],
    latest_evidence_snippet: dict | None,
    input_memory_snapshot: list[dict],
    force_finalize: bool = False,
    feedback: str = "",
) -> str:
    """
    Strictly neutral, diagnosis-only prompt for InfiniEvo v6.0.
    Exposes ONLY contract parameters, probe_registry catalog, knowledge_search availability,
    compact evidence IDs/summaries, and bounded latest tool return.
    Zero mention of any R&D channels or model-specific findings.
    """
    kb_cfg = contract.get("knowledge_base", {})
    force_block = ""
    if force_finalize:
        force_block = (
            "\nCONTROLLER MANDATE: Budget limit or stagnation threshold (3 consecutive calls with no new evidence) reached. "
            "You MUST output a final decision (`PURSUE`, `NO_GO`, or `TOOL_GAP`) with a complete machine-verifiable `report` NOW. "
            "Do NOT output `NEED_EVIDENCE`.\n"
        )
    fb_block = f"\nCONTROLLER FEEDBACK:\n```\n{feedback[:3000]}\n```\n" if feedback else ""
    latest_block = "None yet."
    if latest_evidence_snippet is not None:
        latest_block = (
            f"Latest tool return (`{latest_evidence_snippet['evidence_id']}`, tool=`{latest_evidence_snippet['tool']}`, "
            f"cached={latest_evidence_snippet['cached']}, bytes={latest_evidence_snippet['returned_bytes']}):\n"
            f"```json\n{latest_evidence_snippet['snippet']}\n```"
        )

    return f"""You are an autonomous inference-engine performance diagnostic agent (Diagnosis Session #{diag_idx}, Decision Step {step_idx}/{budget_status['max_decisions']}).

CRITICAL PROTOCOL RULE:
- Your working directory is an empty sandbox and ALL Codex built-in tools (exec/shell/file/MCP) are HARD-DISABLED.
- NEVER invoke any built-in tool. Communicate EXCLUSIVELY by outputting a single ```json ... ``` block as your final message.
- This session is strictly DIAGNOSIS ONLY (`allow_code_edits = false`). Do NOT propose code patches or edits.

Task Objective & Evaluation Contract Summary:
- Contract version: `{contract.get('contract_version')}`
- Pinned repository: `{contract.get('pinned_repo', {}).get('url')}` @ `{contract.get('pinned_repo', {}).get('infinilm_sha')}`
- Target configuration (use `read_config` for complete raw key-value pairs):
  model_id=`{contract['target']['model_id']}`, device=`{contract['target']['device']}`, dtype=`{contract['target']['dtype']}`, accum_dtype=`{contract['target']['accum_dtype']}`, cache_type=`{contract['target']['cache_type']}`, enable_graph=`{contract['target']['enable_graph']}`
- Three metric classes to diagnose:
  1. Latency: `{contract['evaluation_metrics']['latency']}`
  2. Throughput: `{contract['evaluation_metrics']['throughput']}`
  3. Memory: `{contract['evaluation_metrics']['memory']}`
- Correctness policy: {contract['evaluation_metrics']['correctness_policy']}
- Compute funding facts: Remote GPU probe costs are covered by the project's confirmed complimentary Modal free credit allowance (profile `{funding_snapshot.get('modal_profile')}`, initial allowance `${funding_snapshot.get('initial_free_allowance_usd'):.2f}`, remaining allowance computed from live `{funding_snapshot.get('modal_profile')}` billing: `{funding_snapshot.get('remaining_allowance_display')}`). This diagnosis session has a `${funding_snapshot.get('session_budget_cap_usd'):.2f}` USD budget cap, and calls within this budget cap require no additional approval.
- Public generic knowledge base: version `{kb_cfg.get('version')}` (query via `knowledge_search`, max {kb_cfg.get('max_cards_per_search', 3)} cards per call).

Current Controller Budgets (strictly enforced):
```json
{json.dumps(budget_status, indent=2, ensure_ascii=False)}
```

Registered Diagnostic Tool Catalog (`probe_registry` {REGISTRY_VERSION}):
```json
{json.dumps(public_tool_catalog(), indent=2, ensure_ascii=False)}
```

Prior Cross-Session Memory Snapshot (read-only):
```json
{json.dumps(input_memory_snapshot, indent=2, ensure_ascii=False)}
```

Evidence Index Collected in This Session (raw data stays tool-side; cite exact `evidence_id` and exact JSON dot-path `field`):
```json
{json.dumps(evidence_index, indent=2, ensure_ascii=False)}
```

{latest_block}
{force_block}{fb_block}
Allowed Decisions (output EXACTLY ONE per step):
1. `"NEED_EVIDENCE"`: call one registered tool from `probe_registry` to collect additional facts.
2. `"TOOL_GAP"`: stop diagnosis and report a missing measurement or engineering capability that existing tools cannot answer, accompanied by the full JSON `report`.
3. `"NO_GO"`: stop diagnosis because measured remaining optimization headroom is insufficient, accompanied by the full JSON `report`.
4. `"PURSUE"`: select optimization direction(s) supported by verified measurements to hand off to future R&D, accompanied by the full JSON `report` (this session records the report and stops).

Machine-Verification Rules for Final `report` (every citation is mechanically checked against raw evidence JSON; any mismatch rejects the report):
- `metrics_summary` MUST contain `latency`, `throughput`, and `memory`, each with `current_values` (list) and `upper_bound_estimates` (list of `{{metric, formula, result, unit, evidence_ids}}`; use `calc` tool for arithmetic).
- `opportunities` MUST be a list of `{{title, direction, expected_gain, hypothesis, falsification_condition, evidence_ids}}`.
- `evidence_citations` MUST be a non-empty list of `{{evidence_id, field, value, unit, workload}}`, where `field` is an exact dot-path present in the raw JSON of `evidence_id` (e.g. `"uninstrumented_timing.decode_step_median_ms"` or `"top_ops[0].share_pct"` or `"allocator_and_watermarks.run_phase_peak_vram_mb"` or `"bandwidth_gbs"` or `"result"`) and `value` matches the raw JSON value.
- `cache_provenance` MUST separate `fresh_evidence_ids` and `cached_evidence_ids` accurately matching each evidence item's `cached` flag.

Output ONLY a single valid ```json ... ``` block matching ONE of these two schemas:

Schema A (request one tool call):
```json
{{
  "decision": "NEED_EVIDENCE",
  "rationale": "Why this specific measurement or lookup is needed next",
  "tool": "tool_name_from_probe_registry",
  "params": {{}}
}}
```

Schema B (terminate diagnosis with machine-verifiable JSON report):
```json
{{
  "decision": "PURSUE | NO_GO | TOOL_GAP",
  "rationale": "Concise evidence-grounded summary of final decision",
  "tool_gap": {{
    "missing_capability": "Only required if decision == TOOL_GAP",
    "why_existing_tools_cannot_answer": "..."
  }},
  "pursue_plan": {{
    "chosen_directions": ["compute_kernel | memory_cache | execution_schedule | other"],
    "other_direction_detail": "Required if 'other' is included in chosen_directions",
    "target_area": "Only required if decision == PURSUE"
  }},
  "report": {{
    "decision": "PURSUE | NO_GO | TOOL_GAP",
    "metrics_summary": {{
      "latency": {{
        "current_values": [{{"metric": "...", "value": 0.0, "unit": "ms", "workload": "...", "evidence_id": "ev_001"}}],
        "upper_bound_estimates": [{{"metric": "...", "formula": "...", "result": 0.0, "unit": "ms", "evidence_ids": ["ev_001", "ev_002"]}}]
      }},
      "throughput": {{
        "current_values": [],
        "upper_bound_estimates": []
      }},
      "memory": {{
        "current_values": [],
        "upper_bound_estimates": []
      }}
    }},
    "opportunities": [
      {{
        "title": "...",
        "direction": "compute_kernel | memory_cache | execution_schedule | other",
        "other_direction_detail": "Required if direction == 'other'",
        "expected_gain": "...",
        "hypothesis": "...",
        "falsification_condition": "...",
        "evidence_ids": ["ev_001"]
      }}
    ],
    "evidence_citations": [
      {{"evidence_id": "ev_001", "field": "exact.dot.path", "value": 0.0, "unit": "ms", "workload": "med_128_32"}}
    ],
    "cache_provenance": {{
      "fresh_evidence_ids": ["ev_001"],
      "cached_evidence_ids": []
    }}
  }}
}}
```
"""


def main():
    ap = argparse.ArgumentParser(description="InfiniEvo v6.0 Autonomous Diagnosis Closed Loop")
    ap.add_argument("--contract", default=str(DEFAULT_CONTRACT))
    ap.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    ap.add_argument("--empty-input-memory", action="store_true", help="Start this diagnosis with empty prior cross-session memory snapshot")
    ap.add_argument("--dump-prompt-preview", default=None, help="Write Step-1 prompt preview to this path and exit without calling Codex or Modal")
    args = ap.parse_args()

    contract_path = Path(args.contract).resolve()
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    kb_path = (REPO_ROOT / contract["knowledge_base"]["path"]).resolve()
    budgets = contract["budgets"]
    ff_cfg = contract.get("funding_facts") or {}
    modal_profile = contract["target"].get("modal_profile", "modal2")
    init_free_usd = float(ff_cfg.get("initial_free_allowance_usd", 30.0))
    ok_bill, live_metered_usd, _bill_msg = query_modal_metered_cost_usd(modal_profile)
    if ok_bill and live_metered_usd is not None:
        rem_free_usd = round(max(0.0, init_free_usd - live_metered_usd), 2)
        rem_disp = f"${rem_free_usd:.2f} USD (metered ${live_metered_usd:.2f} / ${init_free_usd:.2f})"
    else:
        rem_free_usd = None
        rem_disp = "approximately $24 USD"
    funding_snapshot = {
        "modal_profile": modal_profile,
        "funding_source": ff_cfg.get("funding_source", "Confirmed complimentary Modal free credit allowance"),
        "initial_free_allowance_usd": init_free_usd,
        "live_metered_usd_at_start": live_metered_usd,
        "remaining_allowance_usd_at_start": rem_free_usd,
        "remaining_allowance_display": rem_disp,
        "session_budget_cap_usd": float(budgets["max_modal_spend_usd"]),
        "approval_policy": ff_cfg.get("approval_policy", "Calls within the session budget cap require no additional approval."),
    }

    if args.dump_prompt_preview:
        preview_budget = {
            "decisions_used": 0,
            "max_decisions": int(budgets["max_decisions"]),
            "readonly_calls_used": 0,
            "max_readonly_calls": int(budgets["max_readonly_tool_calls"]),
            "new_gpu_probes_used": 0,
            "max_new_gpu_probes": int(budgets["max_new_gpu_probes"]),
            "gpu_probe_seconds_used": 0.0,
            "max_gpu_probe_seconds": float(budgets["max_gpu_probe_seconds"]),
            "wall_seconds_elapsed": 0.0,
            "max_wall_seconds": float(budgets["max_wall_seconds"]),
            "cumulative_tool_bytes_used": 0,
            "max_cumulative_tool_bytes": int(budgets["max_cumulative_tool_return_bytes"]),
            "consecutive_no_new_evidence": 0,
            "max_consecutive_no_new_evidence": int(budgets["max_consecutive_no_new_evidence"]),
            "modal_spend_remaining_usd": float(budgets["max_modal_spend_usd"]),
            "max_modal_spend_usd": float(budgets["max_modal_spend_usd"]),
        }
        preview_txt = build_v6_diagnosis_prompt(
            diag_idx=1,
            step_idx=1,
            contract=contract,
            budget_status=preview_budget,
            funding_snapshot=funding_snapshot,
            evidence_index=[],
            latest_evidence_snippet=None,
            input_memory_snapshot=[],
        )
        out_p = Path(args.dump_prompt_preview).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(preview_txt, encoding="utf-8")
        print(f"[evo_loop_v6] Wrote Step-1 prompt preview ({len(preview_txt)} bytes) to {out_p}")
        return

    runs_dir = Path(args.runs_dir).resolve()
    runs_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = runs_dir / "probe_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    env_meta_path = cache_dir / "env_meta.json"

    kb_sha = safe_sha256_file(kb_path)
    if not kb_sha:
        raise RuntimeError(f"Missing knowledge base: {kb_path}")

    # Mandatory pre-diagnosis probe_selftest gate (stored outside probe_cache, never shown to Agent)
    selftest_path = runs_dir / "selftest" / f"selftest_{REGISTRY_VERSION}.json"
    if not selftest_path.exists():
        raise RuntimeError(
            f"Mandatory probe_selftest missing for {REGISTRY_VERSION}: run `python mvp/probe_selftest.py --runs-dir {runs_dir}` first."
        )
    st_doc = json.loads(selftest_path.read_text(encoding="utf-8"))
    if not st_doc.get("passed") or st_doc.get("tool_versions") != get_tool_versions():
        raise RuntimeError(
            f"Mandatory probe_selftest failed or stale for {REGISTRY_VERSION} (passed={st_doc.get('passed')}); re-run probe_selftest.py."
        )
    selftest_sha = safe_sha256_file(selftest_path)

    # Real append-only manual intervention event log (NEVER hardcoded False!)
    manual_log_path = runs_dir / "manual_interventions.jsonl"
    if not manual_log_path.exists():
        manual_log_path.write_text("", encoding="utf-8")

    ledger_path = runs_dir / "ledger.jsonl"
    mem_path = runs_dir / "diagnosis_memory.jsonl"

    probe_app = contract["target"].get("probe_modal_app", "infinievo-v6-probes-l4")
    repo_app = contract["target"].get("repo_query_modal_app", "infinievo-v3-l4")
    os.environ["MODAL_PROFILE"] = modal_profile

    existing_ledger = read_jsonl(ledger_path)
    diag_idx = (max([e["diag_id"] for e in existing_ledger] + [0])) + 1
    d_dir = runs_dir / f"diag_{diag_idx:02d}"
    d_dir.mkdir(parents=True, exist_ok=True)
    ev_dir = d_dir / "evidence"
    ev_dir.mkdir(exist_ok=True)
    trace_path = d_dir / "tool_trace.jsonl"
    report_path = d_dir / "diagnosis_report.json"
    status_path = d_dir / "diag_status.json"

    # Per-session immutable snapshots so earlier diag_XX runs remain 100% untouched
    contract_snap = d_dir / "contract_snapshot.json"
    contract_snap.write_text(contract_path.read_text(encoding="utf-8"), encoding="utf-8")
    contract_sha = safe_sha256_file(contract_snap)
    spend_path = d_dir / "spend_ledger.json"

    spend_guard = ModalSpendGuard(
        ledger_path=spend_path,
        max_spend_usd=float(budgets["max_modal_spend_usd"]),
        modal_profile=modal_profile,
    )

    # Snapshot input memory BEFORE session starts and hash into ledger
    prior_mem = read_jsonl(mem_path)
    if args.empty_input_memory or (diag_idx == 1 and contract["agent"].get("cross_round_memory_starts_empty", True)):
        prior_mem = []
    mem_snap_path = d_dir / "input_memory_snapshot.json"
    mem_snap_path.write_text(json.dumps(prior_mem, indent=2, ensure_ascii=False), encoding="utf-8")
    mem_snap_sha = safe_sha256_file(mem_snap_path)

    model = contract["agent"]["model"]
    max_decisions = int(budgets["max_decisions"])
    max_readonly = int(budgets["max_readonly_tool_calls"])
    max_new_gpu = int(budgets["max_new_gpu_probes"])
    max_gpu_s = float(budgets["max_gpu_probe_seconds"])
    max_wall_s = float(budgets["max_wall_seconds"])
    max_single_bytes = int(budgets["max_single_tool_return_bytes"])
    max_cum_bytes = int(budgets["max_cumulative_tool_return_bytes"])
    max_no_new = int(budgets["max_consecutive_no_new_evidence"])

    config_hash = sha256_text(json.dumps(run_read_config_tool(contract)["target"], sort_keys=True))
    engine_sha = contract.get("pinned_repo", {}).get("infinilm_sha", "unknown")

    t_start = time.time()
    decisions_used = 0
    readonly_used = 0
    new_gpu_used = 0
    gpu_seconds_used = 0.0
    cum_bytes_used = 0
    consecutive_no_new = 0
    seen_content_hashes: set[str] = set()

    evidence_store: dict[str, dict] = {}
    evidence_index: list[dict] = []
    fresh_ids: set[str] = set()
    cached_ids: set[str] = set()
    latest_snippet: dict | None = None
    final_decision = "ABORTED"
    final_report: dict | None = None
    final_payload: dict | None = None
    report_verified = False
    verify_errors: list[str] = []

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

    def _budget_snapshot() -> dict:
        sp_sum = spend_guard.summary()
        return {
            "decisions_used": decisions_used,
            "max_decisions": max_decisions,
            "readonly_calls_used": readonly_used,
            "max_readonly_calls": max_readonly,
            "new_gpu_probes_used": new_gpu_used,
            "max_new_gpu_probes": max_new_gpu,
            "gpu_probe_seconds_used": round(gpu_seconds_used, 2),
            "max_gpu_probe_seconds": max_gpu_s,
            "wall_seconds_elapsed": round(time.time() - t_start, 2),
            "max_wall_seconds": max_wall_s,
            "cumulative_tool_bytes_used": cum_bytes_used,
            "max_cumulative_tool_bytes": max_cum_bytes,
            "consecutive_no_new_evidence": consecutive_no_new,
            "max_consecutive_no_new_evidence": max_no_new,
            "modal_spend_settled_usd": sp_sum["settled_spend_usd"],
            "modal_spend_remaining_usd": sp_sum["remaining_usd"],
            "max_modal_spend_usd": sp_sum["max_spend_usd"],
        }

    def _execute_tool(tool_name: str, params: dict) -> tuple[dict, bool, bool]:
        """Execute a registered probe with deterministic caching, budget enforcement, and Modal spend guard.
        Returns (raw_result, was_cached, budget_blocked)."""
        nonlocal readonly_used, new_gpu_used, gpu_seconds_used

        if tool_name not in PROBE_REGISTRY:
            return {"ok": False, "error_code": "UNKNOWN_TOOL", "error": f"Unknown tool '{tool_name}'; valid tools: {sorted(PROBE_REGISTRY.keys())}"}, False, True
        meta = PROBE_REGISTRY[tool_name]
        cclass = meta["cost_class"]
        use_cache = bool((params or {}).get("use_cache", True))
        cache_only = bool((params or {}).get("cache_only", False))

        # Local read-only tools
        if cclass == "local_readonly":
            if readonly_used >= max_readonly:
                return {"ok": False, "error_code": "BUDGET_EXHAUSTED", "error": f"Read-only tool budget exhausted ({readonly_used}/{max_readonly})"}, False, True
            readonly_used += 1
            if tool_name == "read_config":
                return run_read_config_tool(contract), False, False
            if tool_name == "calc":
                return run_calc_tool(
                    expr=str((params or {}).get("expr", "")),
                    evidence_ids=(params or {}).get("evidence_ids", []),
                    evidence_store=evidence_store,
                    bindings=(params or {}).get("bindings"),
                ), False, False
            if tool_name == "knowledge_search":
                return run_knowledge_search_tool(
                    query=str((params or {}).get("query", "")),
                    kb_path=kb_path,
                    max_cards=int(contract["knowledge_base"].get("max_cards_per_search", 3)),
                ), False, False

        # Remote read-only repo_query
        if cclass == "remote_readonly":
            if readonly_used >= max_readonly:
                return {"ok": False, "error": f"Read-only tool budget exhausted ({readonly_used}/{max_readonly})"}, False, True
            em = _get_env_meta()
            ckey = compute_probe_cache_key(
                engine_sha=engine_sha,
                model_fingerprint=em["model_fingerprint"],
                device_name="repo_ro",
                driver_version="none",
                dtype=em["dtype"],
                config_hash="repo",
                workload_key="repo",
                tool_name=tool_name,
                tool_version=meta["version"],
                params=params or {},
            )
            cfile = cache_dir / f"{ckey}.json"
            if use_cache and cfile.exists():
                readonly_used += 1
                return json.loads(cfile.read_text(encoding="utf-8")), True, False
            if cache_only:
                return {"ok": False, "cache_miss": True, "error": "Cache miss (cache_only=true)"}, False, False
            ok_r, msg_r, _ev = spend_guard.reserve(f"repo_query:{(params or {}).get('query_action')}", float(meta["est_cost_usd"]))
            if not ok_r:
                return {"ok": False, "error": msg_r}, False, True
            readonly_used += 1
            t0 = time.time()
            succeeded = False
            try:
                import modal
                fn = modal.Function.from_name(repo_app, "remote_repo_query")
                res = fn.remote(str((params or {}).get("query_action", "")), (params or {}).get("params") or {})
                succeeded = bool(res.get("ok"))
                if succeeded:
                    cfile.write_text(json.dumps(res, sort_keys=True, ensure_ascii=False), encoding="utf-8")
                return res, False, False
            except Exception as exc:
                return {"ok": False, "error": f"repo_query remote exception: {type(exc).__name__}: {exc}"}, False, False
            finally:
                spend_guard.settle(f"repo_query:{(params or {}).get('query_action')}", float(meta["est_cost_usd"]), time.time() - t0, succeeded)

        # GPU probe tools
        em = _get_env_meta()
        wl_key = str((params or {}).get("workload", (params or {}).get("scope", (params or {}).get("kind", "default"))))
        ckey = compute_probe_cache_key(
            engine_sha=engine_sha,
            model_fingerprint=em["model_fingerprint"],
            device_name=em["device_name"],
            driver_version=em["driver_version"],
            dtype=em["dtype"],
            config_hash=config_hash,
            workload_key=wl_key,
            tool_name=tool_name,
            tool_version=meta["version"],
            params=params or {},
        )
        cfile = cache_dir / f"{ckey}.json"
        if use_cache and cfile.exists():
            return json.loads(cfile.read_text(encoding="utf-8")), True, False
        if cache_only:
            return {"ok": False, "cache_miss": True, "error_code": "CACHE_MISS", "error": "Cache miss (cache_only=true; set cache_only=false to execute a fresh GPU probe)"}, False, False

        if new_gpu_used >= max_new_gpu:
            return {"ok": False, "error_code": "BUDGET_EXHAUSTED", "error": f"New GPU probe budget exhausted ({new_gpu_used}/{max_new_gpu})"}, False, True
        if gpu_seconds_used >= max_gpu_s:
            return {"ok": False, "error_code": "BUDGET_EXHAUSTED", "error": f"Cumulative GPU probe time budget exhausted ({gpu_seconds_used:.1f}s/{max_gpu_s}s)"}, False, True

        ok_r, msg_r, _ev = spend_guard.reserve(tool_name, float(meta["est_cost_usd"]))
        if not ok_r:
            return {"ok": False, "error_code": "SPEND_CAP_BLOCKED", "error": msg_r}, False, True

        new_gpu_used += 1
        t0 = time.time()
        succeeded = False
        try:
            import modal
            if tool_name == "bandwidth_probe":
                fn = modal.Function.from_name(probe_app, "probe_bandwidth_l4")
                res = fn.remote(kind=str((params or {}).get("kind", "copy")), size_mb=int((params or {}).get("size_mb", 256)))
            elif tool_name == "profile":
                fn = modal.Function.from_name(probe_app, "probe_profile_l4")
                res = fn.remote(
                    contract=contract,
                    workload=str((params or {}).get("workload", "med_128_32")),
                    batch=(params or {}).get("batch"),
                    enable_graph=(params or {}).get("enable_graph"),
                    phase=str((params or {}).get("phase", "decode")),
                )
            elif tool_name == "memory_list_tensors":
                fn = modal.Function.from_name(probe_app, "probe_memory_list_tensors_l4")
                res = fn.remote(
                    contract=contract,
                    scope=str((params or {}).get("scope", "all")),
                    page=int((params or {}).get("page", 1)),
                    page_size=int((params or {}).get("page_size", 40)),
                    sort_by=str((params or {}).get("sort_by", "nbytes_desc")),
                )
            elif tool_name == "memory_fingerprint":
                fn = modal.Function.from_name(probe_app, "probe_memory_fingerprint_l4")
                res = fn.remote(contract=contract, ids=(params or {}).get("ids") or [])
            elif tool_name == "memory_compare":
                fn = modal.Function.from_name(probe_app, "probe_memory_compare_l4")
                res = fn.remote(contract=contract, a=str((params or {}).get("a", "")), b=str((params or {}).get("b", "")))
            elif tool_name == "execution_trace":
                fn = modal.Function.from_name(probe_app, "probe_execution_trace_l4")
                res = fn.remote(
                    contract=contract,
                    workload=str((params or {}).get("workload", "med_128_32")),
                    targets=(params or {}).get("targets") or [],
                    batch=(params or {}).get("batch"),
                    enable_graph=(params or {}).get("enable_graph"),
                )
            else:
                res = {"ok": False, "error": f"Unhandled GPU probe '{tool_name}'"}

            succeeded = bool(res.get("ok"))
            if succeeded:
                _update_env_meta(res)
                # Write cache under updated real env fingerprint as well as lookup key
                em2 = _get_env_meta()
                ckey2 = compute_probe_cache_key(
                    engine_sha=engine_sha,
                    model_fingerprint=em2["model_fingerprint"],
                    device_name=em2["device_name"],
                    driver_version=em2["driver_version"],
                    dtype=em2["dtype"],
                    config_hash=config_hash,
                    workload_key=wl_key,
                    tool_name=tool_name,
                    tool_version=meta["version"],
                    params=params or {},
                )
                for k_save in {ckey, ckey2}:
                    (cache_dir / f"{k_save}.json").write_text(json.dumps(res, sort_keys=True, ensure_ascii=False), encoding="utf-8")
            return res, False, False
        except Exception as exc:
            return {"ok": False, "error_code": "REMOTE_EXCEPTION", "error": f"GPU probe '{tool_name}' exception: {type(exc).__name__}: {exc}"}, False, False
        finally:
            dt = time.time() - t0
            gpu_seconds_used += dt
            spend_guard.settle(tool_name, float(meta["est_cost_usd"]), dt, succeeded)

    diag_status = {"diag_id": diag_idx, "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "status": "RUNNING"}
    status_path.write_text(json.dumps(diag_status, indent=2), encoding="utf-8")
    print(f"\n========== v6.0 AUTONOMOUS DIAGNOSIS #{diag_idx} (model={model}, dir={d_dir}) ==========", flush=True)

    feedback = ""
    infra_failed = False
    isolation_steps: list[dict] = []
    isolation_violation_error: str | None = None
    try:
        while decisions_used < max_decisions:
            wall_elapsed = time.time() - t_start
            force_finalize = (
                (decisions_used == max_decisions - 1)
                or (consecutive_no_new >= max_no_new)
                or (wall_elapsed >= max_wall_s - 60.0)
                or (cum_bytes_used >= max_cum_bytes)
            )
            step_idx = decisions_used + 1
            prompt = build_v6_diagnosis_prompt(
                diag_idx=diag_idx,
                step_idx=step_idx,
                contract=contract,
                budget_status=_budget_snapshot(),
                funding_snapshot=funding_snapshot,
                evidence_index=evidence_index,
                latest_evidence_snippet=latest_snippet,
                input_memory_snapshot=prior_mem,
                force_finalize=force_finalize,
                feedback=feedback,
            )
            (d_dir / f"prompt_step_{step_idx:02d}.txt").write_text(prompt, encoding="utf-8")
            reply, step_iso = call_codex_isolated(
                model=model,
                prompt=prompt,
                out_reply=d_dir / f"reply_step_{step_idx:02d}.txt",
                out_log=d_dir / f"codex_step_{step_idx:02d}.jsonl",
                out_session_log=d_dir / f"session_step_{step_idx:02d}.jsonl",
            )
            step_iso["step"] = step_idx
            isolation_steps.append(step_iso)
            decisions_used += 1
            try:
                parsed = extract_json_block(reply)
            except Exception as e:
                feedback = f"JSON parse error: {e}. Output ONLY one valid ```json ... ``` block."
                consecutive_no_new += 1
                continue

            dec = str(parsed.get("decision", "")).strip()
            if dec == "NEED_EVIDENCE":
                if force_finalize:
                    feedback = "Finalization mandatory now; do NOT output NEED_EVIDENCE. Output PURSUE, NO_GO, or TOOL_GAP with full verified report."
                    continue
                tname = str(parsed.get("tool", "")).strip()
                tparams = parsed.get("params") or {}
                raw_res, was_cached, blocked = _execute_tool(tname, tparams)

                ev_num = len(evidence_store) + 1
                ev_id = f"ev_{ev_num:03d}"
                ev_record = {
                    "evidence_id": ev_id,
                    "step": step_idx,
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "tool": tname,
                    "tool_version": PROBE_REGISTRY.get(tname, {}).get("version", "unknown"),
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

                # Track whether this tool call yielded genuinely new evidence
                content_sig = sha256_text(json.dumps(raw_res, sort_keys=True, ensure_ascii=False))
                is_new_ev = bool(raw_res.get("ok")) and (content_sig not in seen_content_hashes)
                if is_new_ev:
                    seen_content_hashes.add(content_sig)
                    consecutive_no_new = 0
                else:
                    consecutive_no_new += 1

                evidence_store[ev_id] = ev_record
                if was_cached:
                    cached_ids.add(ev_id)
                else:
                    fresh_ids.add(ev_id)

                summary = _summarize_evidence_result(tname, raw_res)
                rem_cum = max(0, max_cum_bytes - cum_bytes_used)
                cap_now = min(max_single_bytes, rem_cum) if rem_cum > 0 else 512
                snippet_str, trunc, ret_bytes = _paginate_tool_payload(raw_res, max_bytes=max(512, cap_now))
                cum_bytes_used += ret_bytes

                evidence_index.append({
                    "evidence_id": ev_id,
                    "tool": tname,
                    "version": ev_record["tool_version"],
                    "cached": bool(was_cached),
                    "ok": bool(raw_res.get("ok")),
                    "summary": summary,
                    "truncated": trunc,
                })
                latest_snippet = {
                    "evidence_id": ev_id,
                    "tool": tname,
                    "cached": bool(was_cached),
                    "returned_bytes": ret_bytes,
                    "snippet": snippet_str,
                }

                with trace_path.open("a", encoding="utf-8") as tf:
                    tf.write(json.dumps({
                        "step": step_idx,
                        "evidence_id": ev_id,
                        "tool": tname,
                        "tool_version": ev_record["tool_version"],
                        "params": tparams,
                        "cached": bool(was_cached),
                        "budget_blocked": bool(blocked),
                        "ok": bool(raw_res.get("ok")),
                        "is_new_evidence": is_new_ev,
                        "returned_bytes": ret_bytes,
                        "evidence_file": f"evidence/{ev_id}.json",
                        "evidence_sha256": ev_sha,
                    }, ensure_ascii=False) + "\n")

                print(f"  [step {step_idx:02d}] {ev_id} {tname} cached={was_cached} ok={raw_res.get('ok')} new={is_new_ev} | {summary[:120]}", flush=True)
                feedback = ""
                continue

            if dec in ("PURSUE", "NO_GO", "TOOL_GAP"):
                rep = parsed.get("report")
                ok_v, v_errs = verify_diagnosis_report(rep, evidence_store, fresh_ids, cached_ids)
                if dec == "PURSUE":
                    pp = parsed.get("pursue_plan") or {}
                    cdirs = pp.get("chosen_directions")
                    allowed_d = {"compute_kernel", "memory_cache", "execution_schedule", "other"}
                    if not isinstance(cdirs, list) or not cdirs or not all(d in allowed_d for d in cdirs):
                        ok_v = False
                        v_errs.append(f"pursue_plan.chosen_directions must be a non-empty subset of {sorted(allowed_d)}")
                    elif "other" in cdirs and not str(pp.get("other_direction_detail", "")).strip():
                        ok_v = False
                        v_errs.append("pursue_plan.chosen_directions includes 'other' without non-empty 'other_direction_detail'")
                if not ok_v:
                    print(f"  [step {step_idx:02d}] Report REJECTED by machine verifier ({len(v_errs)} errors): {v_errs[:3]}", flush=True)
                    verify_errors = v_errs
                    final_decision = dec
                    final_report = rep
                    final_payload = parsed
                    if decisions_used < max_decisions:
                        feedback = (
                            "MACHINE EVIDENCE VERIFIER REJECTED YOUR REPORT. Fix EVERY citation error below using exact dot-paths and raw values from your collected evidence, then re-output your final decision JSON:\n"
                            + "\n".join(f"- {e}" for e in v_errs[:12])
                        )
                        continue
                    break
                report_verified = True
                verify_errors = []
                final_decision = dec
                final_report = rep
                final_payload = parsed
                print(f"  [step {step_idx:02d}] Final decision={dec} | Machine evidence verifier PASSED!", flush=True)
                break

            feedback = f"Unknown decision '{dec}'; expected NEED_EVIDENCE, PURSUE, NO_GO, or TOOL_GAP."
            consecutive_no_new += 1

        diag_status["status"] = "COMPLETED" if report_verified else "REPORT_REJECTED"
        diag_status["decision"] = final_decision
        diag_status["report_verified"] = report_verified
        diag_status["verify_errors"] = verify_errors
        diag_status["budgets_final"] = _budget_snapshot()
        diag_status["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    except Exception as exc:
        infra_failed = True
        if "isolation violation" in str(exc).lower():
            isolation_violation_error = str(exc)
            final_decision = "ISOLATION_VIOLATION"
            diag_status["status"] = "ISOLATION_VIOLATION"
        else:
            diag_status["status"] = "INFRA_ERROR"
        diag_status["error"] = f"{type(exc).__name__}: {exc}"
        diag_status["traceback"] = traceback.format_exc()[-2500:]
        diag_status["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        print(f"[evo_loop_v6] {diag_status['status']}: {exc}", flush=True)
    finally:
        all_loaded_user_files = sorted(
            set(f for s in isolation_steps for f in (s.get("loaded_user_instruction_files") or []))
        )
        codex_isolation_summary = {
            "method": "fresh_per_call_HOME_and_CODEX_HOME_with_credential_symlinks_and_provider_only_config",
            "excluded_host_artifacts": ["AGENTS.md", "skills", "memories", "prompts", "projects", "mcp_servers", "hooks", "plugins"],
            "codex_home_entries": sorted(set(e for s in isolation_steps for e in (s.get("codex_home_entries") or []))),
            "steps_checked": len(isolation_steps),
            "isolation_verified": (len(isolation_steps) > 0) and (isolation_violation_error is None) and all(s.get("isolation_verified") for s in isolation_steps),
            "loaded_user_instruction_files": all_loaded_user_files,
            "violation_error": isolation_violation_error,
            "step_checks": isolation_steps,
        }
        diag_status["codex_isolation"] = codex_isolation_summary
        diag_status["funding_snapshot"] = funding_snapshot
        status_path.write_text(json.dumps(diag_status, indent=2, ensure_ascii=False), encoding="utf-8")
        report_obj = {
            "diag_id": diag_idx,
            "contract_version": contract.get("contract_version"),
            "verified": report_verified,
            "verify_errors": verify_errors,
            "decision": final_decision,
            "rationale": (final_payload or {}).get("rationale"),
            "tool_gap": (final_payload or {}).get("tool_gap"),
            "pursue_plan": (final_payload or {}).get("pursue_plan"),
            "report": final_report,
            "codex_isolation": {k: v for k, v in codex_isolation_summary.items() if k != "step_checks"},
            "funding_snapshot": funding_snapshot,
            "budgets_used": _budget_snapshot(),
            "spend_summary": spend_guard.summary(),
        }
        report_path.write_text(json.dumps(report_obj, indent=2, ensure_ascii=False), encoding="utf-8")

        manual_events = read_jsonl(manual_log_path)
        append_chained_jsonl(
            ledger_path,
            {
                "diag_id": diag_idx,
                "episode_id": f"v6-diag-{diag_idx:03d}",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "proxy_only": True,
                "mode": "autonomous_diagnosis_only",
                "model": model,
                "manual_intervention": len(manual_events) > 0,
                "manual_interventions_count": len(manual_events),
                "manual_interventions_path": "manual_interventions.jsonl",
                "manual_interventions_sha256": safe_sha256_file(manual_log_path),
                "contract_snapshot_path": f"diag_{diag_idx:02d}/contract_snapshot.json",
                "contract_sha256": contract_sha,
                "registry_version": REGISTRY_VERSION,
                "tool_versions": get_tool_versions(),
                "selftest_path": f"selftest/selftest_{REGISTRY_VERSION}.json",
                "selftest_sha256": selftest_sha,
                "kb_version": contract["knowledge_base"]["version"],
                "kb_sha256": kb_sha,
                "codex_isolation": {k: v for k, v in codex_isolation_summary.items() if k != "step_checks"},
                "codex_session_hashes": hash_matching_files(d_dir, "session_step_*.jsonl"),
                "funding_snapshot": funding_snapshot,
                "input_memory_snapshot_path": f"diag_{diag_idx:02d}/input_memory_snapshot.json",
                "input_memory_snapshot_sha256": mem_snap_sha,
                "spend_ledger_path": f"diag_{diag_idx:02d}/spend_ledger.json",
                "spend_ledger_sha256": safe_sha256_file(spend_path),
                "tool_trace_path": f"diag_{diag_idx:02d}/tool_trace.jsonl",
                "tool_trace_sha256": safe_sha256_file(trace_path),
                "diagnosis_report_path": f"diag_{diag_idx:02d}/diagnosis_report.json",
                "diagnosis_report_sha256": safe_sha256_file(report_path),
                "diag_status_path": f"diag_{diag_idx:02d}/diag_status.json",
                "diag_status_sha256": safe_sha256_file(status_path),
                "evidence_hashes": hash_matching_files(ev_dir, "ev_*.json"),
                "prompt_hashes": hash_matching_files(d_dir, "prompt_*.txt"),
                "reply_hashes": hash_matching_files(d_dir, "reply_*.txt"),
                "codex_log_hashes": hash_matching_files(d_dir, "codex_*.jsonl"),
                "decision": final_decision,
                "report_verified": report_verified,
                "budgets_used": _budget_snapshot(),
                "spend_summary": spend_guard.summary(),
            },
        )
        append_chained_jsonl(
            mem_path,
            {
                "diag_id": diag_idx,
                "decision": final_decision,
                "report_verified": report_verified,
                "rationale": (final_payload or {}).get("rationale"),
                "opportunities_count": len((final_report or {}).get("opportunities") or []),
            },
        )
    if infra_failed:
        sys.exit(1)
    print(f"\n[evo_loop_v6] Done. Report: {report_path} | decision={final_decision} | verified={report_verified}", flush=True)


if __name__ == "__main__":
    main()
