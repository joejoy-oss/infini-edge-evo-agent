#!/usr/bin/env python3
"""
kaggle_eval_driver.py: Generates and pushes a self-contained Kaggle T4 candidate evaluation kernel
that mounts the cached build output of `x1ngyu/infinilm-t4-build-and-baseline-profile` via
`kernel_sources`, applies accepted WIN patches + the new candidate patch, runs isolated
Before-vs-After correctness & numerical Perf evaluation, and outputs /kaggle/working/eval_result.json.
"""

import argparse
import base64
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CONTRACT_PATH, REPO_ROOT, load_contract

PREBUILT_DATASET_SLUG = "x1ngyu/infinilm-t4-prebuilt-cache"
EVAL_KERNEL_SLUG = "x1ngyu/infinilm-t4-candidate-eval"
EVAL_KERNEL_TITLE = "InfiniLM T4 Candidate Eval"


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def generate_eval_kernel(
    out_dir: Path,
    proposal_path: Path,
    accepted_patches: list,
    enable_graph: bool = False,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    mvp_dir = REPO_ROOT / "mvp"

    embedded = {
        "experiment.json": b64(CONTRACT_PATH),
        "proposal.json": b64(proposal_path),
        "accepted_patches.json": base64.b64encode(json.dumps(accepted_patches).encode("utf-8")).decode("ascii"),
        "common.py": b64(mvp_dir / "common.py"),
        "profile_once.py": b64(mvp_dir / "profile_once.py"),
        "build_candidate.py": b64(mvp_dir / "build_candidate.py"),
        "check_candidate.py": b64(mvp_dir / "check_candidate.py"),
    }

    kernel_code = f'''#!/usr/bin/env python3
"""Auto-generated Kaggle T4 candidate evaluation kernel (same-session Before vs After)."""

import base64, json, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path

WORK = Path("/kaggle/working")
CACHE_INPUT = Path("/kaggle/input/infinilm-t4-prebuilt-cache")
INFINI_ROOT = Path("/tmp/infini_root")
REPO_DIR = Path("/tmp/InfiniLM")
MODEL_DIR = Path("/tmp/models/Qwen2.5-0.5B-Instruct")
HARNESS_DIR = Path("/tmp/mvp_harness")
HARNESS_DIR.mkdir(parents=True, exist_ok=True)

EMBEDDED = {json.dumps(embedded)}
ENABLE_GRAPH = {repr(bool(enable_graph))}

for name, payload in EMBEDDED.items():
    (HARNESS_DIR / name).write_bytes(base64.b64decode(payload))

contract = json.loads((HARNESS_DIR / "experiment.json").read_text())
pinned_sha = contract["pinned_repo"]["infinilm_sha"]
accepted_patches = json.loads((HARNESS_DIR / "accepted_patches.json").read_text())


def run(cmd, cwd=None, env=None, check=True):
    print(f"\\n>>> {{cmd}}", flush=True)
    p = subprocess.run(cmd, shell=isinstance(cmd, str), cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = p.stdout or ""
    print(out[-4000:] if len(out) > 4000 else out, flush=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"Command failed rc={{p.returncode}}: {{cmd}}")
    return p


def main():
    import torch
    abi = int(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", 1))

    # 1. Locate prebuilt cache under /kaggle/input (handles both legacy /kaggle/input/<slug> and new /kaggle/input/datasets/<owner>/<slug>)
    extract_dir = Path("/tmp/cache_extract")
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    src_root = None
    for cand in [
        CACHE_INPUT,
        Path("/kaggle/input/datasets/x1ngyu/infinilm-t4-prebuilt-cache"),
    ]:
        if (cand / "infini_root").exists():
            src_root = cand
            break
        if (cand / "infinilm_t4_cache.tar.gz").exists():
            extract_dir.mkdir(parents=True)
            with tarfile.open(cand / "infinilm_t4_cache.tar.gz", "r:gz") as tar:
                tar.extractall(extract_dir)
            src_root = extract_dir
            break
    if src_root is None:
        hits = list(Path("/kaggle/input").rglob("infini_root")) if Path("/kaggle/input").exists() else []
        if hits:
            src_root = hits[0].parent
    if src_root is None:
        raise FileNotFoundError(f"Missing baseline cache under /kaggle/input: {{list(Path('/kaggle/input').rglob('*'))[:20]}}")
    print(f"Using prebuilt cache root: {{src_root}}", flush=True)
    if INFINI_ROOT.exists():
        shutil.rmtree(INFINI_ROOT)
    shutil.copytree(src_root / "infini_root", INFINI_ROOT)

    # 2. Clone pinned InfiniLM (shallow checkout of exact commit; InfiniCore already compiled!)
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    run(f"git clone --no-checkout https://github.com/InfiniTensor/InfiniLM.git {{REPO_DIR}} && git -C {{REPO_DIR}} checkout {{pinned_sha}}")
    # Restore prebuilt _lib and _infinilm*.so directly so pure-Python patches need 0s compile time
    py_lib_src = src_root / "infinilm_py_lib"
    py_lib_dst = REPO_DIR / "python/infinilm/_lib"
    if py_lib_src.exists():
        if py_lib_dst.exists():
            shutil.rmtree(py_lib_dst)
        shutil.copytree(py_lib_src, py_lib_dst)
    ext_dir = src_root / "infinilm_ext"
    if ext_dir.exists():
        for ext_so in ext_dir.glob("_infinilm*.so"):
            shutil.copy2(ext_so, REPO_DIR / "python" / ext_so.name)

    env = os.environ.copy()
    env["INFINI_ROOT"] = str(INFINI_ROOT)
    env["INFINILM_CXX11_ABI"] = str(abi)
    env["CUDA_HOME"] = env.get("CUDA_HOME") or "/usr/local/cuda"
    env["XMAKE_ROOT"] = "y"
    env["PYTHONPATH"] = f"{{REPO_DIR / 'python'}}:{{HARNESS_DIR}}:" + env.get("PYTHONPATH", "")
    env["LD_LIBRARY_PATH"] = f"{{INFINI_ROOT}}/lib:{{INFINI_ROOT}}/lib64:{{py_lib_dst}}:" + env.get("LD_LIBRARY_PATH", "")
    env["CUDA_VISIBLE_DEVICES"] = "0"

    run("pip install -q psutil janus xxhash pybind11", env=env)
    # Install xmake only if candidate touches csrc/
    proposal = json.loads((HARNESS_DIR / "proposal.json").read_text())
    all_touched = [p["file"] for p in proposal["spec"]["patches"]] + [p["file"] for p in accepted_patches]
    if any(f.startswith("csrc/") for f in all_touched):
        run(f"git -C {{REPO_DIR}} submodule update --init third_party/spdlog third_party/json", env=env)
        if not (shutil.which("xmake") or Path("/root/.local/bin/xmake").exists()):
            run("curl -fsSL https://xmake.io/shget.text | bash", env=env)
        env["PATH"] = f"/root/.local/bin:{{Path.home() / '.local/bin'}}:/usr/local/cuda/bin:" + env.get("PATH", "")

    # 3. Download model
    MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    run(
        "python3 -c \\""
        "from huggingface_hub import snapshot_download; "
        f"snapshot_download('{{contract['target']['model_id']}}', local_dir='{{MODEL_DIR}}', "
        "ignore_patterns=['*.msgpack', '*.h5', 'flax_model*', 'tf_model*'])\\"",
        env=env,
    )

    # 4. Apply previously accepted WIN patches (if any) to form the true current base
    sys.path.insert(0, str(HARNESS_DIR))
    from common import apply_patches_to_tree
    if accepted_patches:
        ok, errs, acc_touched = apply_patches_to_tree(REPO_DIR, accepted_patches)
        if not ok:
            raise RuntimeError(f"Failed applying accepted_patches: {{errs}}")
        if any(f.startswith("csrc/") for f in acc_touched):
            import pybind11, sysconfig
            b_env = env.copy()
            b_env["PYBIND11_INCLUDE"] = pybind11.get_include()
            b_env["PYTHON_INCLUDE_DIR"] = sysconfig.get_path("include")
            run(
                f"xmake f -y -m release --cxx11-abi={{abi}} "
                f"&& xmake build infinilm_runtime && xmake install infinilm_runtime "
                f"&& xmake build _infinilm && xmake install _infinilm",
                cwd=REPO_DIR,
                env=b_env,
            )
        run("git add -A && git -c user.name=InfiniEvo -c user.email=evo@local commit -m 'base: accepted wins'", cwd=REPO_DIR, env=env)

    # 5. Measure SAME-SESSION Baseline (Before) in isolated subprocess + capture reference oracle
    base_perf_path = Path("/tmp/same_session_base_perf.json")
    oracle_path = src_root / "reference_oracle.json"
    if not oracle_path.exists():
        oracle_path = Path("/tmp/session_oracle.json")
    graph_flag = ["--enable-graph"] if ENABLE_GRAPH else []
    run(
        [
            sys.executable, str(HARNESS_DIR / "profile_once.py"),
            "--model-dir", str(MODEL_DIR),
            "--contract", str(HARNESS_DIR / "experiment.json"),
            "--out", str(base_perf_path),
        ] + graph_flag,
        cwd=REPO_DIR,
        env=env,
    )
    base_data = json.loads(base_perf_path.read_text())
    if not (src_root / "reference_oracle.json").exists():
        oracle_path.write_text(json.dumps(base_data["captured_tokens"], indent=2))
    else:
        oracle_path = src_root / "reference_oracle.json"

    # 6. Build candidate (apply proposal.json + compile check)
    build_res_path = Path("/tmp/build_result.json")
    bp = run(
        [
            sys.executable, str(HARNESS_DIR / "build_candidate.py"),
            "--repo-dir", str(REPO_DIR),
            "--proposal", str(HARNESS_DIR / "proposal.json"),
            "--contract", str(HARNESS_DIR / "experiment.json"),
            "--out", str(build_res_path),
        ],
        cwd=REPO_DIR,
        env=env,
        check=False,
    )

    # 7. Run protected check_candidate (primary + independent cold rerun + verdict)
    eval_out_path = WORK / "eval_result.json"
    run(
        [
            sys.executable, str(HARNESS_DIR / "check_candidate.py"),
            "--model-dir", str(MODEL_DIR),
            "--contract", str(HARNESS_DIR / "experiment.json"),
            "--baseline-perf", str(base_perf_path),
            "--oracle", str(oracle_path),
            "--build-result", str(build_res_path),
            "--out", str(eval_out_path),
        ] + graph_flag,
        cwd=REPO_DIR,
        env=env,
    )
    print("EVAL FINISHED:", eval_out_path, flush=True)


if __name__ == "__main__":
    main()
'''
    (out_dir / "eval_candidate.py").write_text(kernel_code, encoding="utf-8")
    meta = {
        "id": EVAL_KERNEL_SLUG,
        "title": EVAL_KERNEL_TITLE,
        "code_file": "eval_candidate.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": [PREBUILT_DATASET_SLUG],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def push_and_wait(out_dir: Path, poll_interval_s: int = 30, timeout_s: int = 1800) -> str:
    subprocess.run(
        ["kaggle", "kernels", "push", "-p", str(out_dir), "--accelerator", "NvidiaTeslaT4"],
        check=True,
    )
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        time.sleep(poll_interval_s)
        p = subprocess.run(
            ["kaggle", "kernels", "status", EVAL_KERNEL_SLUG],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        line = (p.stdout or "").strip()
        print(f"[kaggle_eval] {int(time.time()-t0)}s: {line}", flush=True)
        if "COMPLETE" in line:
            return "COMPLETE"
        if "ERROR" in line or "CANCEL" in line:
            return "ERROR"
    return "TIMEOUT"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proposal", required=True)
    ap.add_argument("--accepted-patches", default=None)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "kaggle/eval_candidate"))
    ap.add_argument("--enable-graph", action="store_true")
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()

    accepted = json.loads(Path(args.accepted_patches).read_text()) if args.accepted_patches else []
    out_dir = Path(args.out_dir)
    generate_eval_kernel(out_dir, Path(args.proposal), accepted, enable_graph=args.enable_graph)
    print(f"[kaggle_eval_driver] Generated kernel in {out_dir}")
    if args.push:
        st = push_and_wait(out_dir)
        print(f"[kaggle_eval_driver] Final Kaggle status: {st}")


if __name__ == "__main__":
    main()
