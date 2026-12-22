#!/usr/bin/env python3
"""
repo_query.py: Neutral, strictly read-only, budgeted source-query tool for InfiniEvo v3.
Executes queries against the immutable pinned InfiniLM source tree on Modal Volume
(keeping local disk usage ~0 MB) and records every invocation + output SHA256 into
runs_v3/round_XX/tool_trace.jsonl for full Track 2 autonomy auditing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ALLOWED_ACTIONS = {
    "list_files",
    "find_text",
    "read_ranges",
    "find_symbols",
    "map_profile_event",
    "inspect_build_capability",
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class BudgetedRepoQueryClient:
    """Enforces per-round query count and byte budgets while logging an immutable tool trace."""

    def __init__(
        self,
        trace_path: Path,
        max_queries: int = 20,
        max_bytes: int = 200000,
        modal_profile: str = "modal2",
        remote_fn=None,
    ):
        self.trace_path = Path(trace_path)
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_queries = max_queries
        self.max_bytes = max_bytes
        self.modal_profile = modal_profile
        self._remote_fn = remote_fn
        self.queries_used = 0
        self.queries_blocked = 0
        self.queries_attempted = 0
        self.bytes_used = 0

        # Resume counts if trace already exists (e.g., retry within same round)
        if self.trace_path.exists():
            for line in self.trace_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.queries_attempted += 1
                    if rec.get("budget_blocked"):
                        self.queries_blocked += 1
                    else:
                        self.queries_used += 1
                        self.bytes_used += int(rec.get("output_bytes", 0))

    def _call_remote(self, action: str, params: dict) -> dict:
        if self._remote_fn is not None:
            return self._remote_fn(action, params)
        os.environ["MODAL_PROFILE"] = self.modal_profile
        import modal

        fn = modal.Function.from_name("infinievo-v3-l4", "remote_repo_query")
        return fn.remote(action, params)

    def query(self, action: str, params: dict) -> dict:
        if action not in ALLOWED_ACTIONS:
            res = {"ok": False, "error": f"Disallowed action: {action}"}
            self._log(action, params, res, budget_blocked=True)
            return res

        if self.queries_used >= self.max_queries:
            res = {"ok": False, "error": f"Query budget exhausted ({self.queries_used}/{self.max_queries})"}
            self._log(action, params, res, budget_blocked=True)
            return res

        remaining_bytes = self.max_bytes - self.bytes_used
        if remaining_bytes <= 0:
            res = {"ok": False, "error": f"Byte budget exhausted ({self.bytes_used}/{self.max_bytes})"}
            self._log(action, params, res, budget_blocked=True)
            return res

        scoped_params = dict(params or {})
        scoped_params["max_bytes"] = min(int(scoped_params.get("max_bytes", 24000)), remaining_bytes)

        t0 = time.time()
        try:
            res = self._call_remote(action, scoped_params)
        except Exception as e:
            res = {"ok": False, "error": f"Remote query exception: {type(e).__name__}: {e}"}
        elapsed = round(time.time() - t0, 3)

        self._log(action, scoped_params, res, elapsed_s=elapsed)
        return res

    def _log(self, action: str, params: dict, res: dict, elapsed_s: float = 0.0, budget_blocked: bool = False):
        serialized = json.dumps(res, sort_keys=True, ensure_ascii=False)
        out_bytes = len(serialized.encode("utf-8"))
        self.queries_attempted += 1
        result_file_rel = None
        if budget_blocked:
            self.queries_blocked += 1
        else:
            self.queries_used += 1
            self.bytes_used += out_bytes
            results_dir = self.trace_path.parent / f"{self.trace_path.stem}_results"
            results_dir.mkdir(parents=True, exist_ok=True)
            res_path = results_dir / f"q_{self.queries_used:03d}.json"
            res_path.write_text(serialized, encoding="utf-8")
            result_file_rel = f"{results_dir.name}/{res_path.name}"
        entry = {
            "attempt_seq": self.queries_attempted,
            "seq": None if budget_blocked else self.queries_used,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "action": action,
            "params": params,
            "ok": bool(res.get("ok")),
            "budget_blocked": budget_blocked,
            "truncated": bool(res.get("truncated", False)),
            "file_sha256": res.get("file_sha256"),
            "output_bytes": out_bytes,
            "output_sha256": sha256_text(serialized),
            "result_file": result_file_rel,
            "elapsed_s": elapsed_s,
            "queries_remaining": max(0, self.max_queries - self.queries_used),
            "bytes_remaining": max(0, self.max_bytes - self.bytes_used),
        }
        with self.trace_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def budget_summary(self) -> dict:
        return {
            "queries_attempted": self.queries_attempted,
            "queries_accepted": self.queries_used,
            "queries_used": self.queries_used,
            "queries_blocked": self.queries_blocked,
            "max_queries": self.max_queries,
            "bytes_used": self.bytes_used,
            "max_bytes": self.max_bytes,
        }


def main():
    ap = argparse.ArgumentParser(description="Read-only budgeted repo query CLI")
    ap.add_argument("--action", required=True, choices=sorted(ALLOWED_ACTIONS))
    ap.add_argument("--params", default="{}", help="JSON object of query parameters")
    ap.add_argument("--trace", required=True, help="Path to tool_trace.jsonl")
    ap.add_argument("--max-queries", type=int, default=20)
    ap.add_argument("--max-bytes", type=int, default=200000)
    ap.add_argument("--modal-profile", default="modal2")
    args = ap.parse_args()

    client = BudgetedRepoQueryClient(
        trace_path=Path(args.trace),
        max_queries=args.max_queries,
        max_bytes=args.max_bytes,
        modal_profile=args.modal_profile,
    )
    res = client.query(args.action, json.loads(args.params))
    print(json.dumps(res, indent=2, ensure_ascii=False))
    sys.exit(0 if res.get("ok") else 1)


if __name__ == "__main__":
    main()
