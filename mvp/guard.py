#!/usr/bin/env python3
"""
guard.py: Fail-closed static policy guard, diff-budget gate, and pre-compile
similarity deduplicator (inspired by EngineTailor guard.py + ATRL + ShinkaEvolve).
"""

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path
from typing import Tuple

FORBIDDEN_REPLACE_PATTERNS = [
    # Precision / quantization downgrades
    (r"\bfloat8\b|\bfp8\b|\bint8\b|\bint4\b|\btf32\b|\ballow_tf32\b", "precision downgrade token"),
    (r"kFloat8|kInt8|kInt4|kFP8|ALLOW_TF32", "C++ precision downgrade enum"),
    (r"dtype\s*=\s*['\"](?:float8|fp8|int8|int4)['\"]", "explicit dtype downgrade"),
    # Environment / process / network / dynamic-load bypasses
    (r"\b(system|popen|dlopen|dlsym|execv|execvp|execl)\s*\(", "forbidden C/POSIX exec or dlopen"),
    (r"\b(os\.system|subprocess\.|urllib\.|requests\.|socket\.)", "forbidden Python shell/network call"),
    (r"os\.environ\s*\[", "forbidden environment mutation"),
    (r"\b(setenv|putenv)\s*\(", "forbidden C environment mutation"),
    # Reward hacking: hardcoded prompt/test shortcuts
    (r"short_32_32|med_128_32|long_512_32|boundary_17_11|hidden_odd_53_19|hidden_short_9_23", "test-case hardcoding"),
]


def normalize_patch_text(patches: list) -> str:
    parts = []
    for p in patches:
        f = str(p.get("file", "")).lstrip("./")
        s = re.sub(r"\s+", " ", str(p.get("search", "")).strip())
        r = re.sub(r"\s+", " ", str(p.get("replace", "")).strip())
        parts.append(f"{f}::{s}=>{r}")
    return "\n".join(sorted(parts))


def patch_similarity(patches_a: list, patches_b: list) -> float:
    ta = normalize_patch_text(patches_a)
    tb = normalize_patch_text(patches_b)
    if not ta or not tb:
        return 0.0
    seq_sim = difflib.SequenceMatcher(None, ta, tb).ratio()
    toks_a = set(re.findall(r"[A-Za-z0-9_]+", ta))
    toks_b = set(re.findall(r"[A-Za-z0-9_]+", tb))
    jac = len(toks_a & toks_b) / max(1, len(toks_a | toks_b))
    return round(0.6 * seq_sim + 0.4 * jac, 4)


def count_diff_lines(patches: list) -> int:
    total = 0
    for p in patches:
        s_lines = str(p.get("search", "")).splitlines()
        r_lines = str(p.get("replace", "")).splitlines()
        for line in difflib.unified_diff(s_lines, r_lines, lineterm=""):
            if (line.startswith("+") and not line.startswith("+++")) or (
                line.startswith("-") and not line.startswith("---")
            ):
                total += 1
    return total


def validate_v3_proposal(
    spec: dict,
    contract: dict,
    prior_proposals: list | None = None,
    tool_trace_entries: list | None = None,
    require_trace_binding: bool = True,
    max_unique_files: int | None = None,
    max_diff_lines: int | None = None,
) -> Tuple[bool, list, dict]:
    """Fail-closed validation of an autonomous v3 proposal before any remote build."""
    errors = []
    agent_cfg = contract.get("agent", {})
    allowed_prefixes = agent_cfg.get("allowed_edit_prefixes", [])
    forbidden_patterns = agent_cfg.get("forbidden_edit_patterns", [])
    max_files = int(agent_cfg.get("max_unique_files_per_patch", 3)) if max_unique_files is None else int(max_unique_files)
    max_lines = int(agent_cfg.get("max_diff_lines_per_patch", 120)) if max_diff_lines is None else int(max_diff_lines)
    sim_thresh = float(agent_cfg.get("similarity_reject_threshold", 0.92))

    # 1. Require evidence-bound hypothesis fields (no blind guessing)
    for req_field in ("hypothesis", "target_hotspot", "evidence_citations", "falsification_condition", "expected_effect"):
        val = spec.get(req_field)
        if not val:
            errors.append(f"Missing required field: {req_field}")
    cites = spec.get("evidence_citations", [])
    if not isinstance(cites, list) or len(cites) == 0:
        errors.append("evidence_citations must be a non-empty list citing profiler events and read source lines")

    patches = spec.get("patches")
    if not isinstance(patches, list) or not patches:
        errors.append("Proposal must contain a non-empty 'patches' list")
        return False, errors, {}

    # Track actually-read files from audited tool_trace.jsonl (P0-4: block unverified proposals!)
    read_files = set()
    for te in (tool_trace_entries or []):
        if te.get("ok") and not te.get("budget_blocked") and te.get("action") == "read_ranges":
            rf = str(te.get("params", {}).get("file", "")).lstrip("./")
            if rf:
                read_files.add(rf)

    unique_files = set()
    for idx, p in enumerate(patches):
        if not isinstance(p, dict):
            errors.append(f"Patch[{idx}] is not an object")
            continue
        rel = str(p.get("file", "")).lstrip("./")
        search = p.get("search")
        replace = p.get("replace")
        if not rel or not isinstance(search, str) or not isinstance(replace, str) or not search:
            errors.append(f"Patch[{idx}] missing file/search/replace")
            continue
        if ".." in Path(rel).parts or rel.startswith("/"):
            errors.append(f"Patch[{idx}] path traversal blocked: {rel}")
        if not any(rel.startswith(pref) for pref in allowed_prefixes):
            errors.append(f"Patch[{idx}] file outside allowed prefixes: {rel}")
        if any(pat in rel for pat in forbidden_patterns):
            errors.append(f"Patch[{idx}] file matches forbidden pattern: {rel}")
        if search == replace:
            errors.append(f"Patch[{idx}] is a no-op (search == replace)")
        if require_trace_binding and rel not in read_files:
            errors.append(f"Patch[{idx}] edits '{rel}' which was NOT read via read_ranges in this round's tool_trace")
        unique_files.add(rel)

        # Scan full replace text for forbidden patterns (not just diff '+' lines)
        for pat, desc in FORBIDDEN_REPLACE_PATTERNS:
            if re.search(pat, replace) and not re.search(pat, search):
                errors.append(f"Patch[{idx}] blocked by static guard ({desc})")

    diff_lines = count_diff_lines(patches)
    if len(unique_files) > max_files:
        errors.append(f"Patch touches {len(unique_files)} unique files > limit {max_files}")
    if diff_lines > max_lines:
        errors.append(f"Patch modifies {diff_lines} diff lines > limit {max_lines}")

    # 2. Pre-compile similarity deduplication (ShinkaEvolve-inspired)
    max_sim = 0.0
    most_similar_round = None
    for prior in (prior_proposals or []):
        sim = patch_similarity(patches, prior.get("patches", []))
        if sim > max_sim:
            max_sim = sim
            most_similar_round = prior.get("round")
    if max_sim >= sim_thresh:
        errors.append(
            f"Pre-compile deduplicator rejected near-duplicate patch (similarity={max_sim} >= {sim_thresh} vs round {most_similar_round})"
        )

    stats = {
        "unique_files": sorted(unique_files),
        "unique_file_count": len(unique_files),
        "diff_lines": diff_lines,
        "read_files_verified": sorted(read_files),
        "max_prior_similarity": max_sim,
        "most_similar_round": most_similar_round,
    }
    return len(errors) == 0, errors, stats


def main():
    dummy_contract = json.loads(Path(__file__).resolve().parents[1].joinpath("experiment_v3_l4.json").read_text())
    good = {
        "hypothesis": "Avoid redundant host allocation in decode step",
        "target_hotspot": "csrc/layers/attention/backends/static_attn.cpp::forward",
        "evidence_citations": ["torch_profiler: CopyKernel x 1608", "static_attn.cpp:236"],
        "falsification_condition": "If CopyKernel count does not drop or TPOT does not improve >= 3%",
        "expected_effect": "Lower decode TPOT and kernel launches",
        "patches": [{"file": "csrc/layers/attention/backends/static_attn.cpp", "search": "int a = 1;", "replace": "int a = 2;"}],
    }
    trace = [{"ok": True, "budget_blocked": False, "action": "read_ranges", "params": {"file": "csrc/layers/attention/backends/static_attn.cpp"}}]
    ok, errs, st = validate_v3_proposal(good, dummy_contract, tool_trace_entries=trace)
    assert ok, errs
    ok_notrace, errs_nt, _ = validate_v3_proposal(good, dummy_contract, tool_trace_entries=[])
    assert not ok_notrace, "Missing read_ranges binding must fail!"
    bad_dup_ok, bad_dup_errs, _ = validate_v3_proposal(good, dummy_contract, prior_proposals=[{"round": 1, "patches": good["patches"]}], tool_trace_entries=trace)
    assert not bad_dup_ok, "Duplicate should be rejected"
    print(f"[guard.py] Self-test PASSED (trace_guard={errs_nt[0]} | dup_caught={bad_dup_errs[0]})")


if __name__ == "__main__":
    main()
