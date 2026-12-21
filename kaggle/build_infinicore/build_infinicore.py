#!/usr/bin/env python3
"""
Standalone Kaggle T4 builder for pinned InfiniCore (InfiniRT + InfiniOps + InfiniCCL).
Outputs /kaggle/working/infinicore_t4_root.tar.gz so downstream InfiniLM builds &
evolution evaluations skip the 11-minute InfiniCore compilation entirely.
"""

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("/tmp/infinicore_work")
WORK.mkdir(parents=True, exist_ok=True)
INFINI_ROOT = Path("/tmp/infini_root")
REPO_DIR = Path("/tmp/InfiniLM")
META_PATH = WORK / "infinicore_build_meta.json"

PINNED_INFINILM_SHA = "1510c26127cefce87056cab15386e75e135e4aad"
EXPECTED_SUBMODULES = {
    "third_party/InfiniCore": "ad96d79e263618b96e4f95ddc86ddcbb8aa9bf4f",
    "third_party/InfiniCore/submodules/InfiniRT": "9efe3996ead72121413e17ea9edc0832a6316e64",
    "third_party/InfiniCore/submodules/InfiniOps": "6d7d280180d10533698ec0bc5e98d907eb08b1f7",
    "third_party/InfiniCore/submodules/InfiniCCL": "41d3cd01eecad1a4cd43f411630283d274e4759d",
}

meta = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "steps": [], "status": "RUNNING"}


def run(cmd, cwd=None, env=None, step_name=None):
    t0 = time.time()
    print(f"\n=== [{step_name}] {cmd} ===", flush=True)
    p = subprocess.run(cmd, shell=True, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = p.stdout or ""
    print(out[-3000:] if len(out) > 3000 else out, flush=True)
    meta["steps"].append({"step": step_name, "rc": p.returncode, "seconds": round(time.time() - t0, 2)})
    META_PATH.write_text(json.dumps(meta, indent=2))
    if p.returncode != 0:
        meta["status"] = f"FAILED_{step_name}"
        META_PATH.write_text(json.dumps(meta, indent=2))
        raise RuntimeError(f"{step_name} failed rc={p.returncode}")
    return p


def prepare_cuda_driver_stub():
    stub_dir = Path("/tmp/cuda_stub")
    stub_dir.mkdir(parents=True, exist_ok=True)
    target_so = stub_dir / "libcuda.so"
    found = None
    p = subprocess.run("ldconfig -p | grep -E 'libcuda\\.so(\\.1)?\\s' || true", shell=True, stdout=subprocess.PIPE, text=True)
    for line in (p.stdout or "").splitlines():
        if "=>" in line:
            cand = line.split("=>", 1)[1].strip()
            if os.path.exists(cand):
                found = cand
                break
    if not found:
        for cand in ["/usr/local/nvidia/lib64/libcuda.so.1", "/usr/lib/x86_64-linux-gnu/libcuda.so.1"]:
            if os.path.exists(cand):
                found = cand
                break
    if not found:
        raise RuntimeError("libcuda.so.1 not found")
    if target_so.exists() or target_so.is_symlink():
        target_so.unlink()
    target_so.symlink_to(found)
    return str(target_so), str(stub_dir)


def main():
    import torch
    abi = int(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", 1))
    cap = f"{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]}"
    meta["env"] = {"torch": torch.__version__, "cuda": torch.version.cuda, "cxx11_abi": abi, "cuda_arch": cap}

    cuda_driver_lib, stub_dir = prepare_cuda_driver_stub()
    env = os.environ.copy()
    env["CUDA_HOME"] = env.get("CUDA_HOME") or "/usr/local/cuda"
    env["INFINI_ROOT"] = str(INFINI_ROOT)
    env["LD_LIBRARY_PATH"] = f"{INFINI_ROOT}/lib:{INFINI_ROOT}/lib64:{stub_dir}:" + env.get("LD_LIBRARY_PATH", "")

    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    run(
        f"git clone https://github.com/InfiniTensor/InfiniLM.git {REPO_DIR} "
        f"&& git -C {REPO_DIR} checkout {PINNED_INFINILM_SHA} "
        f"&& git -C {REPO_DIR} submodule update --init --recursive",
        env=env,
        step_name="clone_pinned",
    )

    core_dir = REPO_DIR / "third_party/InfiniCore"
    INFINI_ROOT.mkdir(parents=True, exist_ok=True)
    abi_flag = f"-D_GLIBCXX_USE_CXX11_ABI={abi}"
    driver_flags = (
        f"-DCUDAToolkit_ROOT={env['CUDA_HOME']} "
        f"-DCUDA_cuda_driver_LIBRARY={cuda_driver_lib} "
        f"-DCMAKE_LIBRARY_PATH={stub_dir} "
    )

    run(
        f"cmake -S submodules/InfiniRT -B build/InfiniRT "
        f"-DCMAKE_INSTALL_PREFIX={INFINI_ROOT} -DCMAKE_BUILD_TYPE=Release "
        f"-DWITH_CPU=ON -DWITH_NVIDIA=ON -DCMAKE_CUDA_ARCHITECTURES={cap} "
        f"{driver_flags}-DCMAKE_CXX_FLAGS='{abi_flag}' "
        f"&& cmake --build build/InfiniRT -j$(nproc) && cmake --install build/InfiniRT",
        cwd=core_dir, env=env, step_name="build_infinirt",
    )
    run(
        f"cmake -S submodules/InfiniOps -B build/InfiniOps "
        f"-DCMAKE_INSTALL_PREFIX={INFINI_ROOT} -DINFINI_RT_ROOT={INFINI_ROOT} "
        f"-DCMAKE_BUILD_TYPE=Release -DWITH_CPU=ON -DWITH_NVIDIA=ON "
        f"-DCMAKE_CUDA_ARCHITECTURES={cap} {driver_flags}-DCMAKE_CXX_FLAGS='{abi_flag}' "
        f"&& cmake --build build/InfiniOps -j$(nproc) && cmake --install build/InfiniOps",
        cwd=core_dir, env=env, step_name="build_infiniops",
    )
    run(
        f"cmake -S . -B build -DCMAKE_INSTALL_PREFIX={INFINI_ROOT} -DINFINI_RT_ROOT={INFINI_ROOT} "
        f"-DCMAKE_BUILD_TYPE=Release -DWITH_CPU=ON -DWITH_NVIDIA=ON -DWITH_NCCL=ON "
        f"-DCMAKE_CUDA_ARCHITECTURES={cap} {driver_flags}-DCMAKE_CXX_FLAGS='{abi_flag}' "
        f"&& cmake --build build -j$(nproc) && cmake --install build",
        cwd=core_dir / "submodules/InfiniCCL", env=env, step_name="build_infiniccl",
    )

    # Ensure InfiniOps licenses exist as required by InfiniLM/setup.py
    lic_dst = INFINI_ROOT / "share/licenses/InfiniOps"
    lic_dst.mkdir(parents=True, exist_ok=True)
    ops_dir = core_dir / "submodules/InfiniOps"
    for fname in ("LICENSE", "THIRD_PARTY.txt"):
        if not (lic_dst / fname).exists():
            src = ops_dir / fname
            if src.exists():
                shutil.copy2(src, lic_dst / fname)
            else:
                (lic_dst / fname).write_text(f"InfiniOps {fname} placeholder from pinned commit\n")

    run(f"ls -lh {INFINI_ROOT}/lib* && ls -la {lic_dst}", env=env, step_name="verify_install")

    tar_path = WORK / "infinicore_t4_root.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(INFINI_ROOT, arcname="infini_root")
    meta["bundle_bytes"] = tar_path.stat().st_size
    meta["status"] = "COMPLETE"
    META_PATH.write_text(json.dumps(meta, indent=2))
    print(f"COMPLETE: {tar_path} ({meta['bundle_bytes']} bytes)", flush=True)


if __name__ == "__main__":
    main()
