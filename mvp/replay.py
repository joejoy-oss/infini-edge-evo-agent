#!/usr/bin/env python3
"""
replay.py: Independent ledger integrity verifier and episode patch replayer.
Verifies the full SHA-256 hash chain in runs/ledger.jsonl and can verify/reconstruct
any episode's exact patch against pinned InfiniLM sources.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CONTRACT_PATH, REPO_ROOT, load_contract, sha256_file, sha256_text, validate_patch_spec


def verify_ledger(ledger_path: Path):
    if not ledger_path.exists():
        raise FileNotFoundError(f"Ledger not found: {ledger_path}")
    entries = [json.loads(l) for l in ledger_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    contract = load_contract()
    prev = "GENESIS"
    for i, e in enumerate(entries):
        recorded_hash = e.get("entry_sha256")
        copy_e = {k: v for k, v in e.items() if k != "entry_sha256"}
        recomputed = sha256_text(json.dumps(copy_e, sort_keys=True, ensure_ascii=False))
        if recomputed != recorded_hash:
            raise AssertionError(f"Entry {i} ({e.get('episode_id')}) hash mismatch: {recomputed} != {recorded_hash}")
        if e.get("prev_entry_sha256") != prev:
            raise AssertionError(f"Entry {i} chain break: prev={e.get('prev_entry_sha256')} != expected {prev}")
        prop_path = REPO_ROOT / e["proposal_path"]
        if not prop_path.exists():
            raise FileNotFoundError(f"Missing proposal artifact: {prop_path}")
        prop = json.loads(prop_path.read_text(encoding="utf-8"))
        ok, errs = validate_patch_spec(prop["spec"], contract)
        if not ok:
            raise AssertionError(f"Entry {i} proposal fails static contract check: {errs}")
        recomputed_patch_hash = sha256_text(json.dumps(prop["spec"]["patches"], sort_keys=True))
        if recomputed_patch_hash != e["patch_sha256"]:
            raise AssertionError(f"Entry {i} patch_sha256 mismatch")
        prev = recorded_hash
    return entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", default=str(REPO_ROOT / "runs/ledger.jsonl"))
    ap.add_argument("--episode", default=None, help="Optional episode_id to inspect/export")
    args = ap.parse_args()

    entries = verify_ledger(Path(args.ledger))
    print(f"[replay] Verified hash chain integrity across {len(entries)} episode(s). Contract SHA256={sha256_file(CONTRACT_PATH)[:16]}")
    for e in entries:
        if args.episode is None or e["episode_id"] == args.episode:
            d = e.get("scorecard", {}).get("conservative_delta_pct", {})
            print(
                f"  - {e['episode_id']}: verdict={e['verdict']} | files={e['touched_files']} | "
                f"TTFT={d.get('ttft_improve_pct')}% TPOT={d.get('tpot_improve_pct')}% VRAM={d.get('vram_improve_pct')}%"
            )


if __name__ == "__main__":
    main()
