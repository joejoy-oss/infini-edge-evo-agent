#!/usr/bin/env python3
"""
build_candidate.py: Apply validated candidate patch in an isolated InfiniLM worktree/copy,
strictly verify whitelist boundaries, and run incremental xmake rebuild if csrc/ was modified.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import apply_patches_to_tree, load_contract, validate_patch_spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-dir", required=True, help="Isolated InfiniLM git repo directory")
    ap.add_argument("--proposal", required=True, help="Path to proposal.json")
    ap.add_argument("--contract", default=None)
    ap.add_argument("--out", required=True, help="Output build_result.json")
    args = ap.parse_args()

    contract = load_contract(Path(args.contract)) if args.contract else load_contract()
    prop = json.loads(Path(args.proposal).read_text(encoding="utf-8"))
    repo_dir = Path(args.repo_dir)
    t0 = time.time()

    ok, errs = validate_patch_spec(prop["spec"], contract)
    if not ok:
        res = {"ok": False, "stage": "static_validate", "errors": errs, "seconds": round(time.time() - t0, 2)}
        Path(args.out).write_text(json.dumps(res, indent=2))
        sys.exit(1)

    ok_apply, apply_errs, touched = apply_patches_to_tree(repo_dir, prop["spec"]["patches"])
    if not ok_apply:
        res = {"ok": False, "stage": "apply_patch", "errors": apply_errs, "seconds": round(time.time() - t0, 2)}
        Path(args.out).write_text(json.dumps(res, indent=2))
        sys.exit(1)

    # Check git diff & verify syntax / build
    diff_proc = subprocess.run(["git", "diff"], cwd=repo_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    needs_cpp_build = any(f.startswith("csrc/") for f in touched)
    py_files = [f for f in touched if f.endswith(".py")]

    for pf in py_files:
        cp = subprocess.run([sys.executable, "-m", "py_compile", str(repo_dir / pf)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if cp.returncode != 0:
            res = {"ok": False, "stage": "py_compile", "errors": [cp.stdout], "touched_files": touched, "seconds": round(time.time() - t0, 2)}
            Path(args.out).write_text(json.dumps(res, indent=2))
            sys.exit(1)

    build_log = ""
    if needs_cpp_build:
        import sysconfig
        abi = os.environ.get("INFINILM_CXX11_ABI", "1")
        b_env = os.environ.copy()
        try:
            import pybind11
            b_env["PYBIND11_INCLUDE"] = pybind11.get_include()
            b_env["PYTHON_INCLUDE_DIR"] = sysconfig.get_path("include")
        except Exception:
            pass
        cmd = (
            f"xmake f -y -m release --cxx11-abi={abi} "
            f"&& xmake build infinilm_runtime && xmake install infinilm_runtime "
            f"&& xmake build _infinilm && xmake install _infinilm"
        )
        bp = subprocess.run(cmd, shell=True, cwd=repo_dir, env=b_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        build_log = (bp.stdout or "")[-4000:]
        if bp.returncode != 0:
            res = {
                "ok": False,
                "stage": "xmake_build",
                "errors": [f"xmake exited with {bp.returncode}"],
                "build_log": build_log,
                "touched_files": touched,
                "seconds": round(time.time() - t0, 2),
            }
            Path(args.out).write_text(json.dumps(res, indent=2))
            sys.exit(1)

    res = {
        "ok": True,
        "stage": "complete",
        "needs_cpp_build": needs_cpp_build,
        "touched_files": touched,
        "diff": diff_proc.stdout[:12000],
        "build_log": build_log,
        "seconds": round(time.time() - t0, 2),
    }
    Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"[build_candidate] OK (cpp_rebuild={needs_cpp_build}, files={touched}, {res['seconds']}s)")


if __name__ == "__main__":
    main()
