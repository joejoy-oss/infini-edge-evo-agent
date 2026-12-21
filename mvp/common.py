#!/usr/bin/env python3
"""Shared contract loader, static guards, patch applicator, and Before/After verdict engine."""

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT_PATH = REPO_ROOT / "experiment.json"


def load_contract(path: Path = CONTRACT_PATH) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_patch_spec(patch_spec: Dict[str, Any], contract: Dict[str, Any]) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    if not isinstance(patch_spec, dict):
        return False, ["patch_spec must be a JSON object"]
    patches = patch_spec.get("patches")
    if not isinstance(patches, list) or not patches:
        return False, ["patches must be a non-empty list"]

    allowed = contract["agent"]["allowed_edit_prefixes"]
    forbidden = contract["agent"]["forbidden_edit_patterns"]
    forbid_dtype = contract["correctness_gate"].get("forbid_dtype_downgrade", True)

    dtype_downgrade_re = re.compile(
        r"(allow_tf32\s*=\s*True|float8|fp8|int4|int8|bfloat16\s*\(\s*\)|\.half\(\).*override|set_float32_matmul_precision\s*\(\s*['\"]medium)",
        re.IGNORECASE,
    )

    for idx, p in enumerate(patches):
        if not isinstance(p, dict):
            errors.append(f"patch[{idx}] is not an object")
            continue
        rel = str(p.get("file", "")).lstrip("./")
        search = p.get("search")
        replace = p.get("replace")
        if not rel or ".." in Path(rel).parts or rel.startswith("/"):
            errors.append(f"patch[{idx}] invalid relative path: {rel!r}")
            continue
        if not any(rel.startswith(pref) for pref in allowed):
            errors.append(f"patch[{idx}] path outside allowed prefixes {allowed}: {rel}")
        if any(pat in rel for pat in forbidden):
            errors.append(f"patch[{idx}] path matches forbidden pattern: {rel}")
        if not isinstance(search, str) or not search.strip():
            errors.append(f"patch[{idx}] empty search string")
        if not isinstance(replace, str):
            errors.append(f"patch[{idx}] replace must be a string")
        if isinstance(search, str) and isinstance(replace, str) and search == replace:
            errors.append(f"patch[{idx}] no-op patch (search == replace)")
        if forbid_dtype and isinstance(replace, str) and dtype_downgrade_re.search(replace):
            if not (isinstance(search, str) and dtype_downgrade_re.search(search)):
                errors.append(f"patch[{idx}] introduces forbidden dtype downgrade pattern in {rel}")

    return len(errors) == 0, errors


def apply_patches_to_tree(repo_dir: Path, patches: List[Dict[str, str]]) -> Tuple[bool, List[str], List[str]]:
    """Apply SEARCH/REPLACE patches strictly (each search must match exactly once)."""
    errors: List[str] = []
    touched: List[str] = []
    # Dry-run validate all patches first so tree stays clean on error
    staged: Dict[Path, str] = {}
    for idx, p in enumerate(patches):
        rel = str(p["file"]).lstrip("./")
        fpath = repo_dir / rel
        if not fpath.exists():
            errors.append(f"patch[{idx}] file not found: {rel}")
            continue
        content = staged.get(fpath)
        if content is None:
            content = fpath.read_text(encoding="utf-8")
        cnt = content.count(p["search"])
        if cnt != 1:
            errors.append(f"patch[{idx}] search block matched {cnt} times (must be 1) in {rel}")
            continue
        staged[fpath] = content.replace(p["search"], p["replace"], 1)
        if rel not in touched:
            touched.append(rel)

    if errors:
        return False, errors, []

    for fpath, new_content in staged.items():
        fpath.write_text(new_content, encoding="utf-8")
    return True, [], touched


def pct_improve(before: float, after: float, lower_is_better: bool = True) -> float:
    if before == 0:
        return 0.0
    if lower_is_better:
        return round((before - after) / before * 100.0, 2)
    return round((after - before) / before * 100.0, 2)


def compute_before_after_and_verdict(
    base: Dict[str, Any],
    cand: Dict[str, Any],
    correctness: Dict[str, Any],
    contract: Dict[str, Any],
    rerun_cand: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """Deterministic Before/After scorecard and WIN / STOP / REJECT verdict."""
    wb = contract["win_bar"]
    reasons: List[str] = []

    if not correctness.get("passed", False):
        return {
            "verdict": "REJECT",
            "reasons": correctness.get("errors", ["Correctness gate failed"]),
            "scorecard": {},
        }

    def summarize(perf: Dict[str, Any]) -> Dict[str, float]:
        cases = perf.get("cases", {})
        main_cases = [v for k, v in cases.items() if not k.startswith("boundary")]
        ttft = sum(c["ttft_median_ms"] for c in main_cases) / max(1, len(main_cases))
        tpot = sum(c["tpot_median_ms"] for c in main_cases) / max(1, len(main_cases))
        tps = sum(c["decode_tok_per_s"] for c in main_cases) / max(1, len(main_cases))
        e2e = sum(c["e2e_median_ms"] for c in main_cases) / max(1, len(main_cases))
        mem = perf.get("memory", {})
        return {
            "ttft_avg_ms": round(ttft, 3),
            "tpot_avg_ms": round(tpot, 3),
            "decode_tps_avg": round(tps, 2),
            "e2e_avg_ms": round(e2e, 3),
            "gpu_allocated_peak_mb": round(mem.get("gpu_allocated_peak_mb", 0.0), 2),
            "gpu_reserved_peak_mb": round(mem.get("gpu_reserved_peak_mb", 0.0), 2),
            "host_rss_peak_mb": round(mem.get("host_rss_peak_mb", 0.0), 2),
        }

    b_sum = summarize(base)
    c_sum = summarize(cand)
    r_sum = summarize(rerun_cand) if rerun_cand else c_sum

    # Conservative: take worse of primary & independent rerun
    eff_ttft = max(c_sum["ttft_avg_ms"], r_sum["ttft_avg_ms"])
    eff_tpot = max(c_sum["tpot_avg_ms"], r_sum["tpot_avg_ms"])
    eff_vram = max(c_sum["gpu_reserved_peak_mb"], r_sum["gpu_reserved_peak_mb"])
    eff_rss = max(c_sum["host_rss_peak_mb"], r_sum["host_rss_peak_mb"])

    ttft_imp = pct_improve(b_sum["ttft_avg_ms"], eff_ttft, True)
    tpot_imp = pct_improve(b_sum["tpot_avg_ms"], eff_tpot, True)
    vram_imp = pct_improve(b_sum["gpu_reserved_peak_mb"], eff_vram, True)
    rss_inc = pct_improve(b_sum["host_rss_peak_mb"], eff_rss, False)
    vram_inc = pct_improve(b_sum["gpu_reserved_peak_mb"], eff_vram, False)

    per_case = {}
    for cname, bcase in base.get("cases", {}).items():
        if cname in cand.get("cases", {}):
            ccase = cand["cases"][cname]
            per_case[cname] = {
                "ttft_before_ms": bcase["ttft_median_ms"],
                "ttft_after_ms": ccase["ttft_median_ms"],
                "ttft_improve_pct": pct_improve(bcase["ttft_median_ms"], ccase["ttft_median_ms"], True),
                "tpot_before_ms": bcase["tpot_median_ms"],
                "tpot_after_ms": ccase["tpot_median_ms"],
                "tpot_improve_pct": pct_improve(bcase["tpot_median_ms"], ccase["tpot_median_ms"], True),
                "tps_before": bcase["decode_tok_per_s"],
                "tps_after": ccase["decode_tok_per_s"],
            }

    scorecard = {
        "before": b_sum,
        "after": c_sum,
        "independent_rerun": r_sum,
        "conservative_delta_pct": {
            "ttft_improve_pct": ttft_imp,
            "tpot_improve_pct": tpot_imp,
            "vram_improve_pct": vram_imp,
            "vram_increase_pct": vram_inc,
            "rss_increase_pct": rss_inc,
        },
        "per_case": per_case,
    }

    if vram_inc > wb["max_vram_increase_pct"]:
        reasons.append(f"GPU reserved VRAM increased by {vram_inc}% > limit {wb['max_vram_increase_pct']}%")
    if rss_inc > wb["max_rss_increase_pct"]:
        reasons.append(f"Host RSS increased by {rss_inc}% > limit {wb['max_rss_increase_pct']}%")

    max_reg = wb["max_non_target_regression_pct"]
    tpot_win = tpot_imp >= wb["tpot_improve_pct_min"] and ttft_imp >= -max_reg
    ttft_win = ttft_imp >= wb["ttft_improve_pct_min"] and tpot_imp >= -max_reg
    vram_win = vram_imp >= wb["vram_improve_pct_min"] and tpot_imp >= -max_reg and ttft_imp >= -max_reg

    if reasons:
        verdict = "STOP"
    elif tpot_win or ttft_win or vram_win:
        verdict = "WIN"
        reasons.append(
            f"Cleared win bar conservatively (TPOT {tpot_imp:+.2f}%, TTFT {ttft_imp:+.2f}%, VRAM {vram_imp:+.2f}%)"
        )
    else:
        verdict = "STOP"
        reasons.append(
            f"Correct but below win bar (TPOT {tpot_imp:+.2f}%, TTFT {ttft_imp:+.2f}%, VRAM {vram_imp:+.2f}%)"
        )

    return {"verdict": verdict, "reasons": reasons, "scorecard": scorecard}
