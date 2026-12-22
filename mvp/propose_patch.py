#!/usr/bin/env python3
"""
propose_patch.py: Decoupled controller script that invokes Codex CLI (gpt-6.2-sol)
in read-only sandbox mode to propose a bounded, schema-validated SEARCH/REPLACE patch
for InfiniLM based on real Before/After Perf data.
"""

import argparse
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO_ROOT, load_contract, sha256_text, validate_patch_spec


def fetch_pinned_source_file(sha: str, rel_path: str, cache_dir: Path) -> str:
    local = cache_dir / rel_path
    if local.exists():
        return local.read_text(encoding="utf-8")
    url = f"https://raw.githubusercontent.com/InfiniTensor/InfiniLM/{sha}/{rel_path}"
    req = urllib.request.Request(url, headers={"User-Agent": "InfiniEvo-MVP"})
    txt = urllib.request.urlopen(req, timeout=15).read().decode("utf-8")
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(txt, encoding="utf-8")
    return txt


def extract_json_block(text: str) -> dict:
    # Prefer fenced ```json ... ``` block
    m = re.findall(r"```json\s*(\{.*?\})\s*```", text, re.S)
    candidates = m if m else [text[text.find("{") : text.rfind("}") + 1]] if "{" in text and "}" in text else []
    for cand in reversed(candidates):
        for attempt in (cand, re.sub(r",(\s*[}\]])", r"\1", cand)):
            try:
                return json.loads(attempt)
            except Exception:
                continue
    raise ValueError("Could not parse valid JSON patch proposal from model output")


def build_prompt(contract: dict, baseline_perf: dict, source_files: dict, prior_runs: list, round_idx: int, focus_hint: str = "") -> str:
    perf_summary = json.dumps(baseline_perf, indent=2, ensure_ascii=False)
    prior_summary = json.dumps(prior_runs[-5:], indent=2, ensure_ascii=False) if prior_runs else "[]"
    allowed = contract["agent"]["allowed_edit_prefixes"]
    forbidden = contract["agent"]["forbidden_edit_patterns"]

    src_sections = []
    for rel, content in source_files.items():
        lang = "cpp" if rel.endswith((".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh")) else "python"
        src_sections.append(f"=== FILE: {rel} ({len(content.splitlines())} lines) ===\n```{lang}\n{content}\n```")

    focus_block = f"\nRound Focus Guidance (derived from measured profiler data):\n{focus_hint}\n" if focus_hint else ""

    return f"""You are an autonomous LLM inference engine optimization agent for InfiniLM (Round {round_idx}).{focus_block}

Strict Rules:
1. You may ONLY propose SEARCH/REPLACE patches inside allowed prefixes: {allowed}.
2. You MUST NOT touch any forbidden paths: {forbidden}.
3. You MUST preserve exact greedy decoding correctness (fp16, temperature=0, top_k=1, >= 98% token match, exact boundary shape 17->11).
4. You MUST NOT downgrade numerical precision (no TF32/FP8/INT8/INT4 shortcuts), skip computation, or cache outputs across prompts.
5. Focus on ONE concrete, high-impact hotspot directly evidenced by the measured profiling data below (e.g., Python/pybind11 dispatch overhead, redundant tensor copies/conversions, scheduler overhead, memory allocations, KV cache bookkeeping, or decode step overhead).
6. Each `search` string MUST match the exact verbatim substring in the provided source file ONCE (do not invent code or omit indentation).
7. Prefer minimal, surgical, low-risk patches that directly target the measured bottleneck. Do NOT repeat failed ideas from prior rounds.

Target Contract Summary:
- Model: {contract['target']['model_id']} (proxy_only={contract['proxy_only']})
- Hardware: {contract['target']['gpu_expected']} (SM {contract['target']['cuda_arch']}), dtype={contract['target']['dtype']}, batch_size={contract['target']['batch_size']}
- Win bar: TPOT improve >= {contract['win_bar']['tpot_improve_pct_min']}% OR TTFT improve >= {contract['win_bar']['ttft_improve_pct_min']}% OR VRAM improve >= {contract['win_bar']['vram_improve_pct_min']}%, with non-target regression <= {contract['win_bar']['max_non_target_regression_pct']}%.

Measured Baseline & Current Profiling Data:
```json
{perf_summary}
```

Prior Rounds Ledger (avoid repeating failed/stopped approaches):
```json
{prior_summary}
```

Editable Source Files (at pinned InfiniLM commit {contract['pinned_repo']['infinilm_sha']}):
{chr(10).join(src_sections)}

Output ONLY a single ```json ... ``` block matching this exact schema:
```json
{{
  "hypothesis": "Concise bottleneck diagnosis tied to specific profiler numbers and expected mechanism",
  "target_hotspot": "file::function or subsystem",
  "expected_effect": "Expected impact on TTFT / TPOT / VRAM / launch count",
  "patches": [
    {{
      "file": "python/infinilm/...",
      "search": "exact verbatim multi-line substring from the file",
      "replace": "exact replacement code"
    }}
  ]
}}
```
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-perf", required=True, help="Path to baseline_perf.json or baseline_report.json")
    ap.add_argument("--files", nargs="+", required=True, help="Relative InfiniLM source file paths to expose")
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ledger", default=str(REPO_ROOT / "runs/ledger.jsonl"))
    ap.add_argument("--accepted-patches", default=None)
    ap.add_argument("--focus-hint", default="")
    ap.add_argument("--from-raw-reply", default=None, help="Parse/validate an existing codex_raw_reply.txt instead of re-invoking Codex")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    contract = load_contract()
    model = args.model or contract["agent"]["model"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src_cache = REPO_ROOT / ".src_cache" / contract["pinned_repo"]["infinilm_sha"][:10]

    raw_perf = json.loads(Path(args.baseline_perf).read_text(encoding="utf-8"))
    perf_payload = raw_perf.get("baseline_perf", raw_perf)

    prior_runs = []
    ledger_path = Path(args.ledger)
    if ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                prior_runs.append({
                    "round": rec.get("round"),
                    "hypothesis": rec.get("hypothesis"),
                    "target_hotspot": rec.get("target_hotspot"),
                    "touched_files": rec.get("touched_files"),
                    "verdict": rec.get("verdict"),
                    "reasons": rec.get("reasons"),
                    "delta_pct": rec.get("scorecard", {}).get("conservative_delta_pct"),
                })

    accepted_patches = []
    if args.accepted_patches and Path(args.accepted_patches).exists():
        accepted_patches = json.loads(Path(args.accepted_patches).read_text(encoding="utf-8"))

    source_files = {}
    source_hashes = {}
    for rel in args.files:
        txt = fetch_pinned_source_file(contract["pinned_repo"]["infinilm_sha"], rel, src_cache)
        for ap_item in accepted_patches:
            if str(ap_item.get("file", "")).lstrip("./") == rel:
                txt = txt.replace(ap_item["search"], ap_item["replace"], 1)
        source_files[rel] = txt
        source_hashes[rel] = sha256_text(txt)

    prompt = build_prompt(contract, perf_payload, source_files, prior_runs, args.round, focus_hint=args.focus_hint)
    prompt_path = out_dir / "prompt.txt"
    prompt_path.write_text(prompt, encoding="utf-8")

    raw_reply_path = Path(args.from_raw_reply) if args.from_raw_reply else (out_dir / "codex_raw_reply.txt")
    if not args.from_raw_reply:
        cmd = [
            "codex", "exec",
            "-m", model,
            "--skip-git-repo-check",
            "-c", 'approval_policy="never"',
            "-c", 'model_reasoning_effort="high"',
            "-c", "mcp_servers.node_repl.enabled=false",
            "-c", "mcp_servers.alphaxiv.enabled=false",
            "-c", "mcp_servers.bonjour.enabled=false",
            "-c", "mcp_servers.my2coin.enabled=false",
            "-s", "read-only",
            "-C", str(REPO_ROOT),
            "-o", str(raw_reply_path),
            "-",
        ]
        print(f"[propose_patch] Calling Codex {model} for round {args.round} (prompt {len(prompt)} chars)...", flush=True)
        proc = subprocess.run(cmd, input=prompt, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (out_dir / "codex_cli.log").write_text(proc.stdout or "", encoding="utf-8")
        if proc.returncode != 0 or not raw_reply_path.exists():
            raise RuntimeError(f"Codex exec failed (rc={proc.returncode}): {(proc.stdout or '')[-1000:]}")
    else:
        print(f"[propose_patch] Parsing existing Codex raw reply: {raw_reply_path}", flush=True)

    reply_text = raw_reply_path.read_text(encoding="utf-8")
    spec = extract_json_block(reply_text)
    ok, errs = validate_patch_spec(spec, contract)
    if not ok:
        raise RuntimeError(f"Patch spec failed static validation: {errs}")

    # Verify exact single-match against source_files
    for idx, p in enumerate(spec["patches"]):
        rel = str(p["file"]).lstrip("./")
        if rel not in source_files:
            # Fetch if within allowed prefix
            source_files[rel] = fetch_pinned_source_file(contract["pinned_repo"]["infinilm_sha"], rel, src_cache)
            source_hashes[rel] = sha256_text(source_files[rel])
        cnt = source_files[rel].count(p["search"])
        if cnt != 1:
            raise RuntimeError(f"Patch[{idx}] search block matched {cnt} times in {rel}")

    proposal = {
        "round": args.round,
        "model": model,
        "prompt_sha256": sha256_text(prompt),
        "input_file_sha256": source_hashes,
        "patch_sha256": sha256_text(json.dumps(spec["patches"], sort_keys=True)),
        "spec": spec,
    }
    prop_path = out_dir / "proposal.json"
    prop_path.write_text(json.dumps(proposal, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[propose_patch] Validated proposal saved to {prop_path}", flush=True)
    print(f"  Hypothesis: {spec.get('hypothesis')}", flush=True)
    print(f"  Files: {[p['file'] for p in spec['patches']]}", flush=True)


if __name__ == "__main__":
    main()
