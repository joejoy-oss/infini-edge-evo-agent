#!/usr/bin/env python3
"""
Phase 1 Kaggle T4x2 Build & Baseline Profiling Script for InfiniCore + InfiniLM.

Goals:
1. Probe Kaggle T4x2 hardware, CUDA, GCC, CMake, PyTorch & CXX11 ABI.
2. Clone InfiniTensor/InfiniLM with pinned third_party/InfiniCore submodules.
3. Build InfiniRT -> InfiniOps -> InfiniCCL (NVIDIA SM_75) -> InfiniLM.
4. Download a small test model (Qwen/Qwen2.5-0.5B-Instruct) and run:
   - Functional correctness sanity check
   - Baseline latency / throughput / peak VRAM & stage profiling
   - Eager vs enable_graph vs paged_attn comparison
5. Export baseline_report.json and bundle INFINI_ROOT for reuse as a Kaggle Dataset.
"""

import json
import os
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
from pathlib import Path

WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("/tmp/infinilm_work")
WORK.mkdir(parents=True, exist_ok=True)
INFINI_ROOT = Path("/tmp/infini_root")
REPO_DIR = Path("/tmp/InfiniLM")
MODEL_DIR = Path("/tmp/models/Qwen2.5-0.5B-Instruct")
REPORT_PATH = WORK / "baseline_report.json"

report = {
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "env": {},
    "steps": [],
    "benchmarks": {},
}


def run(cmd, cwd=None, env=None, check=True, step_name=None, tail_chars=2500):
    t0 = time.time()
    print(f"\n=== [{step_name or 'CMD'}] {cmd} ===", flush=True)
    proc = subprocess.run(
        cmd,
        shell=isinstance(cmd, str),
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    dt = round(time.time() - t0, 2)
    out = proc.stdout or ""
    if len(out) > 6000:
        print(out[:2000] + "\n... [truncated] ...\n" + out[-3500:], flush=True)
    else:
        print(out, flush=True)
    rec = {
        "step": step_name or str(cmd)[:80],
        "rc": proc.returncode,
        "seconds": dt,
        "tail": out[-tail_chars:],
    }
    report["steps"].append(rec)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    if check and proc.returncode != 0:
        raise RuntimeError(f"Step '{step_name}' failed with rc={proc.returncode}")
    return proc


def probe_env():
    import torch

    abi = int(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", 0))
    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count(),
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "compute_caps": [
            f"{torch.cuda.get_device_capability(i)[0]}.{torch.cuda.get_device_capability(i)[1]}"
            for i in range(torch.cuda.device_count())
        ],
        "cxx11_abi": abi,
        "cpu_count": os.cpu_count(),
    }
    report["env"] = info
    print("ENV PROBE:", json.dumps(info, indent=2), flush=True)
    run("nvidia-smi; nvcc --version; g++ --version | head -n 1; cmake --version | head -n 1; df -h /kaggle/working /tmp",
        check=False, step_name="probe_tools")
    return info


def install_xmake():
    if shutil.which("xmake") or Path("/root/.local/bin/xmake").exists():
        return
    run(
        "curl -fsSL https://xmake.io/shget.text | bash",
        step_name="install_xmake",
    )


def get_base_env(cxx11_abi: int):
    env = os.environ.copy()
    local_bins = [
        str(Path.home() / ".local/bin"),
        "/root/.local/bin",
        "/usr/local/cuda/bin",
    ]
    env["PATH"] = ":".join(local_bins) + ":" + env.get("PATH", "")
    env["INFINI_ROOT"] = str(INFINI_ROOT)
    env["INFINILM_CXX11_ABI"] = str(cxx11_abi)
    env["CUDA_HOME"] = env.get("CUDA_HOME") or "/usr/local/cuda"
    env["XMAKE_ROOT"] = "y"
    env["LD_LIBRARY_PATH"] = (
        f"{INFINI_ROOT}/lib:{INFINI_ROOT}/lib64:" + env.get("LD_LIBRARY_PATH", "")
    )
    return env


def clone_repo(env):
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    run(
        f"git clone --recursive --depth 1 https://github.com/InfiniTensor/InfiniLM.git {REPO_DIR}",
        env=env,
        step_name="clone_infinilm",
    )
    run(
        "git log -1 --oneline && git submodule status --recursive",
        cwd=REPO_DIR,
        env=env,
        step_name="repo_revisions",
    )


def find_cuda_driver_lib():
    candidates = [
        "/usr/local/cuda/lib64/stubs/libcuda.so",
        "/usr/local/cuda/targets/x86_64-linux/lib/stubs/libcuda.so",
        "/usr/lib/x86_64-linux-gnu/libcuda.so",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib64/libcuda.so",
        "/usr/lib64/libcuda.so.1",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return ""


def build_infinicore(env, cuda_arch="75"):
    core_dir = REPO_DIR / "third_party/InfiniCore"
    INFINI_ROOT.mkdir(parents=True, exist_ok=True)
    abi_flag = f"-D_GLIBCXX_USE_CXX11_ABI={env['INFINILM_CXX11_ABI']}"
    cuda_driver_lib = find_cuda_driver_lib()
    cuda_driver_flags = ""
    if cuda_driver_lib:
        stub_dir = str(Path(cuda_driver_lib).parent)
        cuda_driver_flags = (
            f"-DCUDAToolkit_ROOT={env['CUDA_HOME']} "
            f"-DCUDA_cuda_driver_LIBRARY={cuda_driver_lib} "
            f"-DCMAKE_LIBRARY_PATH={stub_dir} "
        )
    print(f"Detected CUDA driver lib: {cuda_driver_lib}", flush=True)

    # Inspect InfiniCore README and submodule CMakeLists quickly for diagnostics
    run(
        "ls -la submodules/ && ls -la /usr/local/cuda/lib64/stubs/ /usr/lib/x86_64-linux-gnu/libcuda* 2>&1 || true",
        cwd=core_dir,
        env=env,
        check=False,
        step_name="inspect_cuda_driver",
    )

    # 1. InfiniRT
    run(
        f"cmake -S submodules/InfiniRT -B build/InfiniRT "
        f"-DCMAKE_INSTALL_PREFIX={INFINI_ROOT} "
        f"-DCMAKE_BUILD_TYPE=Release "
        f"-DWITH_CPU=ON -DWITH_NVIDIA=ON "
        f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch} "
        f"{cuda_driver_flags}"
        f"-DCMAKE_CXX_FLAGS='{abi_flag}' "
        f"&& cmake --build build/InfiniRT -j$(nproc) "
        f"&& cmake --install build/InfiniRT",
        cwd=core_dir,
        env=env,
        step_name="build_infinirt",
    )

    # 2. InfiniOps (CMake direct install, fallback to pip install with scikit-build-core)
    ops_cmakelists = core_dir / "submodules/InfiniOps/CMakeLists.txt"
    if ops_cmakelists.exists():
        res = run(
            f"cmake -S submodules/InfiniOps -B build/InfiniOps "
            f"-DCMAKE_INSTALL_PREFIX={INFINI_ROOT} "
            f"-DINFINI_RT_ROOT={INFINI_ROOT} "
            f"-DCMAKE_BUILD_TYPE=Release "
            f"-DWITH_CPU=ON -DWITH_NVIDIA=ON "
            f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch} "
            f"{cuda_driver_flags}"
            f"-DCMAKE_CXX_FLAGS='{abi_flag}' "
            f"&& cmake --build build/InfiniOps -j$(nproc) "
            f"&& cmake --install build/InfiniOps",
            cwd=core_dir,
            env=env,
            check=False,
            step_name="build_infiniops_cmake",
        )
        if res.returncode != 0:
            run("pip install -q scikit-build-core", cwd=core_dir, env=env, check=False, step_name="install_skbuild")
            run(
                f"pip install --no-build-isolation ./submodules/InfiniOps "
                f"-C cmake.define.INFINI_RT_ROOT={INFINI_ROOT} "
                f"-C cmake.define.CMAKE_INSTALL_PREFIX={INFINI_ROOT} "
                f"-C cmake.define.WITH_CPU=ON "
                f"-C cmake.define.WITH_NVIDIA=ON "
                f"-C cmake.define.CMAKE_CUDA_ARCHITECTURES={cuda_arch} "
                + (f"-C cmake.define.CUDA_cuda_driver_LIBRARY={cuda_driver_lib} " if cuda_driver_lib else ""),
                cwd=core_dir,
                env=env,
                step_name="build_infiniops_pip",
            )

    # 3. InfiniCCL
    ccl_dir = core_dir / "submodules/InfiniCCL"
    if (ccl_dir / "CMakeLists.txt").exists():
        run(
            f"cmake -S . -B build "
            f"-DCMAKE_INSTALL_PREFIX={INFINI_ROOT} "
            f"-DINFINI_RT_ROOT={INFINI_ROOT} "
            f"-DCMAKE_BUILD_TYPE=Release "
            f"-DWITH_CPU=ON -DWITH_NVIDIA=ON -DWITH_NCCL=ON "
            f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch} "
            f"{cuda_driver_flags}"
            f"-DCMAKE_CXX_FLAGS='{abi_flag}' "
            f"&& cmake --build build -j$(nproc) "
            f"&& cmake --install build",
            cwd=ccl_dir,
            env=env,
            step_name="build_infiniccl",
        )

    run(
        f"ls -la {INFINI_ROOT}/lib* {INFINI_ROOT}/include",
        env=env,
        check=False,
        step_name="verify_infini_root",
    )


def build_infinilm(env):
    abi = env["INFINILM_CXX11_ABI"]
    run(
        f"xmake f -y -m release --cxx11-abi={abi} --capability-profile=release "
        f"&& pip install -e . --no-build-isolation",
        cwd=REPO_DIR,
        env=env,
        step_name="build_infinilm",
    )
    run(
        "python3 -c 'import infinilm; print(\"infinilm imported from:\", infinilm.__file__)'",
        cwd=REPO_DIR,
        env=env,
        step_name="verify_infinilm_import",
    )


def download_model(env):
    MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    run(
        "python3 -c \""
        "from huggingface_hub import snapshot_download; "
        f"snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', local_dir='{MODEL_DIR}', "
        "ignore_patterns=['*.msgpack', '*.h5', 'flax_model*', 'tf_model*'])\"",
        env=env,
        step_name="download_qwen25_05b",
    )


def run_baseline_benchmarks(env):
    # Use GPU 0 for baseline validation & profiling
    bench_env = env.copy()
    bench_env["CUDA_VISIBLE_DEVICES"] = "0"

    # 1. Quick smoke test using official examples/test_infer.py
    run(
        f"python3 examples/test_infer.py --device nvidia --model={MODEL_DIR} --max-new-tokens=32",
        cwd=REPO_DIR,
        env=bench_env,
        check=False,
        step_name="smoke_test_infer_default",
    )

    # 2. Structured baseline timing (eager vs graph vs paged) + peak VRAM
    bench_script = Path("/tmp/run_infinilm_bench.py")
    bench_script.write_text(
        f"""
import json, statistics, time, torch
from infinilm.llm.llm import LLM

MODEL_PATH = "{MODEL_DIR}"
PROMPTS = [
    "Explain why memory bandwidth limits autoregressive LLM decoding on edge devices in 3 concise sentences.",
    "Write a short C++ function to compute RMSNorm over a float array.",
    "Summarize the difference between prefill and decode phases in Transformer inference."
]

def bench_config(name, enable_graph=False, enable_paged_attn=False, max_new_tokens=64, repeats=5):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t_load0 = time.perf_counter()
    llm = LLM(
        model_path=MODEL_PATH,
        device="nvidia",
        tensor_parallel_size=1,
        cache_type="paged" if enable_paged_attn else "static",
        max_batch_size=1,
        max_tokens=max_new_tokens,
        num_blocks=256,
        block_size=64,
        temperature=0.0,
        top_k=1,
        top_p=1.0,
        enable_graph=enable_graph,
        attn_backend="paged-attn" if enable_paged_attn else "default",
    )
    load_s = time.perf_counter() - t_load0

    # Warmup
    conv0 = [[{{"role": "user", "content": [{{"type": "text", "text": PROMPTS[0]}}]}}]]
    _ = llm.generate(conv0, max_new_tokens=16)
    torch.cuda.synchronize()

    latencies = []
    sample_out = None
    for r in range(repeats):
        p = PROMPTS[r % len(PROMPTS)]
        conv = [[{{"role": "user", "content": [{{"type": "text", "text": p}}]}}]]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = llm.generate(conv, max_new_tokens=max_new_tokens)
        torch.cuda.synchronize()
        latencies.append(time.perf_counter() - t0)
        if sample_out is None:
            sample_out = str(out)[:300]

    peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    med_s = statistics.median(latencies)
    return {{
        "config": name,
        "load_s": round(load_s, 3),
        "latencies_s": [round(x, 4) for x in latencies],
        "median_s": round(med_s, 4),
        "approx_tok_per_s": round(max_new_tokens / med_s, 2) if med_s > 0 else 0.0,
        "peak_vram_mb": round(peak_mb, 1),
        "sample_out": sample_out,
    }}

results = {{}}
for cfg_name, eg, ep in [
    ("static_eager", False, False),
    ("static_graph", True, False),
    ("paged_eager", False, True),
]:
    try:
        results[cfg_name] = bench_config(cfg_name, enable_graph=eg, enable_paged_attn=ep)
    except Exception as e:
        results[cfg_name] = {{"error": repr(e)}}

out_path = "{WORK}/bench_results.json"
open(out_path, "w").write(json.dumps(results, indent=2, ensure_ascii=False))
print("BENCH RESULTS:", json.dumps(results, indent=2, ensure_ascii=False))
"""
    )
    run(
        f"python3 {bench_script}",
        cwd=REPO_DIR,
        env=bench_env,
        check=False,
        step_name="run_structured_bench",
    )
    bench_json = WORK / "bench_results.json"
    if bench_json.exists():
        report["benchmarks"] = json.loads(bench_json.read_text())


def bundle_artifacts():
    if INFINI_ROOT.exists() and any(INFINI_ROOT.iterdir()):
        bundle_path = WORK / "infinicore_t4_bundle.tar.gz"
        print(f"Packaging {INFINI_ROOT} -> {bundle_path} ...", flush=True)
        with tarfile.open(bundle_path, "w:gz") as tar:
            tar.add(INFINI_ROOT, arcname="infini_root")
        report["bundle_bytes"] = bundle_path.stat().st_size
        print(f"Bundle ready: {bundle_path} ({report['bundle_bytes']} bytes)", flush=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False))


def main():
    info = probe_env()
    install_xmake()
    env = get_base_env(info["cxx11_abi"])
    # Determine CUDA arch from actual GPU (75 for T4)
    cap = info["compute_caps"][0].replace(".", "") if info["compute_caps"] else "75"
    clone_repo(env)
    build_infinicore(env, cuda_arch=cap)
    build_infinilm(env)
    download_model(env)
    run_baseline_benchmarks(env)
    bundle_artifacts()
    print("\nALL DONE! Report saved to", REPORT_PATH, flush=True)


if __name__ == "__main__":
    main()
