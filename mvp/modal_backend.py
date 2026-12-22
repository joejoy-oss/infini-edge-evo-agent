#!/usr/bin/env python3
"""
modal_backend.py: Hardware-decoupled Modal L4 (SM 8.9) execution, build-cache,
read-only repo query, and symmetric paired A/B evaluation backend for InfiniEvo v3.

Always run with MODAL_PROFILE=modal2 so we use the dedicated theoryof42 workspace
and never touch other Modal profiles.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

APP_NAME = "infinievo-v3-l4"
VOLUME_NAME = "infinievo-v3-cache"
VOL_MOUNT = "/vol"

PINNED_INFINILM_SHA = "1510c26127cefce87056cab15386e75e135e4aad"
EXPECTED_SUBMODULES = {
    "third_party/InfiniCore": "ad96d79e263618b96e4f95ddc86ddcbb8aa9bf4f",
    "third_party/InfiniCore/submodules/InfiniRT": "9efe3996ead72121413e17ea9edc0832a6316e64",
    "third_party/InfiniCore/submodules/InfiniOps": "6d7d280180d10533698ec0bc5e98d907eb08b1f7",
    "third_party/InfiniCore/submodules/InfiniCCL": "41d3cd01eecad1a4cd43f411630283d274e4759d",
}

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install(
        "git",
        "curl",
        "ca-certificates",
        "build-essential",
        "ccache",
        "ripgrep",
        "pkg-config",
        "unzip",
        "binutils",
    )
    .pip_install(
        "torch==2.5.1",
        "numpy",
        "psutil",
        "janus",
        "xxhash",
        "pybind11",
        "transformers>=4.51.0",
        "huggingface_hub",
        "accelerate",
        "safetensors",
        "sentencepiece",
        "cmake>=3.28",
        "ninja",
    )
    .run_commands(
        "curl -fsSL https://xmake.io/shget.text | bash",
        "ln -sf /root/.local/bin/xmake /usr/local/bin/xmake",
        "XMAKE_ROOT=y xmake --version",
    )
    .pip_install(
        "pillow",
        "einops",
        "jinja2",
        "protobuf",
        "tiktoken",
        "pyyaml",
        "scipy",
    )
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _run(cmd, cwd=None, env=None, check=True, tail=4000):
    print(f"\n>>> {cmd}", flush=True)
    p = subprocess.run(
        cmd,
        shell=isinstance(cmd, str),
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    out = p.stdout or ""
    print(out[-tail:] if len(out) > tail else out, flush=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"Command failed rc={p.returncode}: {cmd}\n{out[-2000:]}")
    return p


def _find_cuda_driver_lib():
    p = subprocess.run("ldconfig -p | grep 'libcuda.so'", shell=True, stdout=subprocess.PIPE, text=True)
    found = None
    for line in (p.stdout or "").splitlines():
        if "=>" in line:
            cand = line.split("=>")[-1].strip()
            if os.path.exists(cand):
                found = cand
                break
    if not found:
        for cand in [
            "/usr/local/cuda/lib64/stubs/libcuda.so",
            "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        ]:
            if os.path.exists(cand):
                found = cand
                break
    if not found:
        raise RuntimeError("Cannot find libcuda.so")
    stub_dir = Path("/tmp/cuda_driver_link")
    stub_dir.mkdir(parents=True, exist_ok=True)
    link = stub_dir / "libcuda.so"
    if link.exists() or link.is_symlink():
        link.unlink()
    link.symlink_to(found)
    return str(link), str(stub_dir)


def _build_semantic_index(repo_dir: Path) -> dict:
    """Build an objective, zero-hint 9-layer directory/file inventory of InfiniLM."""
    layers = {
        "L1_python_api_and_llm": [],
        "L2_python_scheduler_and_processor": [],
        "L3_python_core_bindings": [],
        "L4_cpp_engine_and_worker": [],
        "L5_cpp_graph_and_compiler": [],
        "L6_cpp_runtime_and_tensor": [],
        "L7_cpp_kv_and_mamba_cache": [],
        "L8_cpp_layers_attention_linear_mlp": [],
        "L9_cpp_models_and_infiniops": [],
    }
    all_files = []
    for sub in ["python/infinilm", "csrc", "third_party/InfiniCore/submodules/InfiniOps/src"]:
        base = repo_dir / sub
        if not base.exists():
            continue
        for fp in sorted(base.rglob("*")):
            if not fp.is_file() or fp.suffix not in (".py", ".h", ".hpp", ".c", ".cc", ".cpp", ".cu", ".cuh"):
                continue
            rel = str(fp.relative_to(repo_dir))
            try:
                lines = len(fp.read_text(encoding="utf-8", errors="ignore").splitlines())
            except Exception:
                lines = 0
            rec = {"path": rel, "lines": lines, "bytes": fp.stat().st_size}
            all_files.append(rec)
            if rel.startswith("python/infinilm/_core"):
                layers["L3_python_core_bindings"].append(rel)
            elif rel.startswith(("python/infinilm/processors", "python/infinilm/llm/static_scheduler", "python/infinilm/llm/scheduler")):
                layers["L2_python_scheduler_and_processor"].append(rel)
            elif rel.startswith("python/infinilm"):
                layers["L1_python_api_and_llm"].append(rel)
            elif rel.startswith(("csrc/engine/compiler", "csrc/execution")):
                layers["L5_cpp_graph_and_compiler"].append(rel)
            elif rel.startswith("csrc/engine"):
                layers["L4_cpp_engine_and_worker"].append(rel)
            elif rel.startswith("csrc/runtime"):
                layers["L6_cpp_runtime_and_tensor"].append(rel)
            elif rel.startswith("csrc/cache"):
                layers["L7_cpp_kv_and_mamba_cache"].append(rel)
            elif rel.startswith("csrc/layers"):
                layers["L8_cpp_layers_attention_linear_mlp"].append(rel)
            else:
                layers["L9_cpp_models_and_infiniops"].append(rel)

    return {
        "infinilm_sha": PINNED_INFINILM_SHA,
        "total_indexed_files": len(all_files),
        "layer_counts": {k: len(v) for k, v in layers.items()},
        "layers": layers,
        "files": all_files,
    }


@app.function(
    image=image,
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=3600,
    volumes={VOL_MOUNT: vol},
)
def bootstrap_sm89_volume(model_id: str = "Qwen/Qwen3-1.7B", force_rebuild: bool = False):
    """One-time native SM 8.9 build of pinned InfiniCore + InfiniLM + ccache + read-only source + model."""
    import pybind11
    import sysconfig
    import torch

    t_start = time.time()
    vol_root = Path(VOL_MOUNT)
    src_ro = vol_root / "src" / "InfiniLM"
    infini_root = vol_root / "infini_root"
    base_build = vol_root / "base_build"
    ccache_dir = vol_root / "ccache"
    models_root = vol_root / "models"
    manifest_path = vol_root / "volume_manifest.json"

    # InfiniOps CUDA kernels on Ubuntu 22.04 GCC 11 export C++11 ABI=1 symbols;
    # InfiniLM links against libinfiniops/libinfinirt/libinfiniccl (not libtorch C++), so pin ABI=1.
    abi = 1
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    cuda_arch = f"{cc[0]}{cc[1]}"
    print(f"Bootstrapping on {gpu_name} (SM {cuda_arch}), torch={torch.__version__}, ABI={abi}", flush=True)

    ccache_dir.mkdir(parents=True, exist_ok=True)
    models_root.mkdir(parents=True, exist_ok=True)

    # 1. Clone pinned InfiniLM + all required submodules into /tmp first, then sync cleanly to /vol/src/InfiniLM
    local_repo = Path("/tmp/InfiniLM_build")
    if local_repo.exists():
        shutil.rmtree(local_repo)

    if src_ro.exists() and (src_ro / ".git").exists():
        head = subprocess.check_output(["git", "-C", str(src_ro), "rev-parse", "HEAD"], text=True).strip()
        if head == PINNED_INFINILM_SHA:
            print("Reusing existing pinned source tree from Volume.", flush=True)
            shutil.copytree(src_ro, local_repo, symlinks=True)
    if not local_repo.exists():
        _run(
            f"git clone https://github.com/InfiniTensor/InfiniLM.git {local_repo} "
            f"&& git -C {local_repo} checkout {PINNED_INFINILM_SHA} "
            f"&& git -C {local_repo} submodule update --init --recursive"
        )
        # Verify exact pinned SHAs
        head = subprocess.check_output(["git", "-C", str(local_repo), "rev-parse", "HEAD"], text=True).strip()
        assert head == PINNED_INFINILM_SHA, f"HEAD mismatch: {head}"
        sub_out = subprocess.check_output(["git", "-C", str(local_repo), "submodule", "status", "--recursive"], text=True)
        sub_map = {}
        for line in sub_out.splitlines():
            parts = line.strip().lstrip("+-U ").split()
            if len(parts) >= 2:
                sub_map[parts[1]] = parts[0]
        for sub, exp in EXPECTED_SUBMODULES.items():
            assert sub_map.get(sub) == exp, f"Submodule {sub} mismatch: {sub_map.get(sub)} != {exp}"
        if src_ro.exists():
            shutil.rmtree(src_ro)
        src_ro.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(local_repo, src_ro, symlinks=True)
        vol.commit()

    # 2. Build InfiniCore (InfiniRT + InfiniOps + InfiniCCL) natively for SM 8.9
    cuda_driver_lib, stub_dir = _find_cuda_driver_lib()
    local_infini = Path("/tmp/infini_root")
    if local_infini.exists():
        shutil.rmtree(local_infini)

    env = os.environ.copy()
    env["CUDA_HOME"] = "/usr/local/cuda"
    env["PATH"] = f"/usr/local/bin:/usr/local/cuda/bin:" + env.get("PATH", "")
    env["INFINI_ROOT"] = str(local_infini)
    env["INFINILM_CXX11_ABI"] = str(abi)
    env["XMAKE_ROOT"] = "y"
    env["CCACHE_DIR"] = str(ccache_dir)
    env["CCACHE_MAXSIZE"] = "8G"
    env["LD_LIBRARY_PATH"] = f"{local_infini}/lib:{local_infini}/lib64:{stub_dir}:" + env.get("LD_LIBRARY_PATH", "")

    if infini_root.exists() and (infini_root / "lib/libinfiniops.so").exists() and not force_rebuild:
        print("Reusing prebuilt SM 8.9 infini_root from Volume.", flush=True)
        shutil.copytree(infini_root, local_infini, symlinks=True)
    else:
        local_infini.mkdir(parents=True, exist_ok=True)
        core_dir = local_repo / "third_party/InfiniCore"
        abi_flag = f"-D_GLIBCXX_USE_CXX11_ABI={abi}"
        driver_flags = (
            f"-DCUDAToolkit_ROOT=/usr/local/cuda "
            f"-DCUDA_cuda_driver_LIBRARY={cuda_driver_lib} "
            f"-DCMAKE_LIBRARY_PATH={stub_dir} "
        )
        # InfiniRT
        _run(
            f"cmake -G Ninja -S submodules/InfiniRT -B build/InfiniRT "
            f"-DCMAKE_INSTALL_PREFIX={local_infini} -DCMAKE_BUILD_TYPE=Release "
            f"-DWITH_CPU=ON -DWITH_NVIDIA=ON -DCMAKE_CUDA_ARCHITECTURES={cuda_arch} "
            f"{driver_flags} -DCMAKE_CXX_FLAGS='{abi_flag}' "
            f"&& cmake --build build/InfiniRT -j$(nproc) && cmake --install build/InfiniRT",
            cwd=core_dir,
            env=env,
        )
        # InfiniOps (SM 8.9 native — full FlashAttn + BF16 + W4Marlin support!)
        _run(
            f"cmake -G Ninja -S submodules/InfiniOps -B build/InfiniOps "
            f"-DCMAKE_INSTALL_PREFIX={local_infini} -DINFINI_RT_ROOT={local_infini} "
            f"-DCMAKE_BUILD_TYPE=Release -DWITH_CPU=ON -DWITH_NVIDIA=ON "
            f"-DBUILD_NVIDIA_FLASH_INFERENCE=ON -DBUILD_NVIDIA_W4_MARLIN=ON "
            f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch} {driver_flags} -DCMAKE_CXX_FLAGS='{abi_flag}' "
            f"&& cmake --build build/InfiniOps -j$(nproc) && cmake --install build/InfiniOps",
            cwd=core_dir,
            env=env,
        )
        # InfiniCCL
        ccl_dir = core_dir / "submodules/InfiniCCL"
        _run(
            f"cmake -G Ninja -S . -B build "
            f"-DCMAKE_INSTALL_PREFIX={local_infini} -DINFINI_RT_ROOT={local_infini} "
            f"-DCMAKE_BUILD_TYPE=Release -DWITH_CPU=ON -DWITH_NVIDIA=ON -DWITH_NCCL=ON "
            f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch} {driver_flags} -DCMAKE_CXX_FLAGS='{abi_flag}' "
            f"&& cmake --build build -j$(nproc) && cmake --install build",
            cwd=ccl_dir,
            env=env,
        )
        if infini_root.exists():
            shutil.rmtree(infini_root)
        shutil.copytree(local_infini, infini_root, symlinks=True)
        vol.commit()

    # Patch operator.h & infini/ops.h with throwing fallbacks ONLY for unbuilt non-NVIDIA ops
    # (e.g., Ascend-only MatmulWeightNz referenced unconditionally by InfiniLM dense.hpp).
    op_h = local_infini / "include/operator.h"
    op_txt = op_h.read_text(encoding="utf-8")
    if "NVIDIA SM89 non-NVIDIA op fallback" not in op_txt:
        replacement = (
            "#include <stdexcept>\n"
            "namespace infini::ops {\n"
            "template <typename Key, Device::Type, std::size_t>\n"
            "class Operator;\n"
            "}\n"
            "namespace infini::ops::detail {\n\n"
            "// NVIDIA SM89 non-NVIDIA op fallback (explicit specializations always win).\n"
            "template <typename Key>\n"
            "struct OperatorFactory {\n"
            "  template <typename... Args>\n"
            "  static std::unique_ptr<infini::ops::Operator<Key, infini::ops::Device::Type::kCount, 0>> Make(Args&&...) {\n"
            "    throw std::runtime_error(\"InfiniOps non-NVIDIA operator not built on NVIDIA SM89 target\");\n"
            "  }\n"
            "  template <typename... Args>\n"
            "  static bool CanMake(Args&&...) { return false; }\n"
            "  template <typename... Args>\n"
            "  static void Call(Args&&...) {\n"
            "    throw std::runtime_error(\"InfiniOps non-NVIDIA operator not built on NVIDIA SM89 target\");\n"
            "  }\n"
            "};"
        )
        pat = r"namespace\s+infini::ops::detail\s*\{[\s\S]*?template\s*<\s*typename\s+Key\s*>\s*struct\s+OperatorFactory\s*;"
        assert re.search(pat, op_txt), "Could not find OperatorFactory forward decl in operator.h"
        op_h.write_text(re.sub(pat, replacement, op_txt, count=1), encoding="utf-8")

        ops_h = local_infini / "include/infini/ops.h"
        ops_txt = ops_h.read_text(encoding="utf-8")
        dst_base = local_infini / "include/base"
        lib_ops_p = local_infini / "lib/libinfiniops.so"
        if not lib_ops_p.exists():
            lib_ops_p = local_infini / "lib64/libinfiniops.so"
        nm_out = subprocess.check_output(f"nm -D --defined-only {lib_ops_p} | c++filt", shell=True, text=True)
        defined_default_cfg = set(re.findall(r"Operator<infini::ops::(\w+),[^>]*>::DefaultConfig\(", nm_out))
        op_to_header = {}
        for hp in sorted(dst_base.glob("*.h")):
            htxt = hp.read_text(encoding="utf-8", errors="ignore")
            for m in re.finditer(r"class\s+(\w+)\s*:\s*public\s+Operator<\1>", htxt):
                op_to_header[m.group(1)] = hp.name
        used_ops = set()
        for p in (local_repo / "csrc").rglob("*"):
            if p.is_file() and p.suffix in (".h", ".hpp", ".c", ".cc", ".cpp"):
                ct = p.read_text(encoding="utf-8", errors="ignore")
                for m in re.finditer(r"infini::ops::(\w+)", ct):
                    if m.group(1) in op_to_header:
                        used_ops.add(m.group(1))
        missing_ops = sorted(used_ops - defined_default_cfg)
        print(f"SM89 libinfiniops.so defines {len(defined_default_cfg)} ops; unbuilt non-NVIDIA ops stubbed ({len(missing_ops)}): {missing_ops}", flush=True)
        if missing_ops:
            inc_lines = []
            stub_lines = ["\nnamespace infini::ops {"]
            for op in missing_ops:
                hname = op_to_header[op]
                if hname not in ops_txt and f'base/{hname}' not in "\n".join(inc_lines):
                    inc_lines.append(f'#include "base/{hname}"')
                stub_lines.append(
                    f"template <> inline Config Operator<{op}, Device::Type::kCount, 0>::DefaultConfig(Device::Type) {{\n"
                    f"  throw std::runtime_error(\"InfiniOps operator {op} not built on NVIDIA SM89 target\");\n"
                    f"}}"
                )
            stub_lines.append("}  // namespace infini::ops\n")
            prefix = ("\n".join(inc_lines) + "\n") if inc_lines else ""
            ops_txt = ops_txt.rstrip() + "\n" + prefix + "\n".join(stub_lines)
        ops_h.write_text(ops_txt, encoding="utf-8")
        # Persist patched headers back to Volume infini_root so eval_on_l4 inherits them cleanly
        shutil.copy2(op_h, infini_root / "include/operator.h")
        shutil.copy2(ops_h, infini_root / "include/infini/ops.h")
        vol.commit()

    # 3. Build InfiniLM with ccache enabled so subsequent incremental C++ builds take ~15-30s!
    b_env = env.copy()
    b_env["PYBIND11_INCLUDE"] = pybind11.get_include()
    b_env["PYTHON_INCLUDE_DIR"] = sysconfig.get_path("include")
    _run(
        f"xmake f -y -m release --cxx11-abi={abi} --cc='ccache gcc' --cxx='ccache g++' "
        f"&& xmake build -j$(nproc) infinilm_runtime && xmake install infinilm_runtime "
        f"&& xmake build -j$(nproc) _infinilm && xmake install _infinilm",
        cwd=local_repo,
        env=b_env,
    )
    # Persist base build artifacts + ccache + capability manifest to Volume
    if base_build.exists():
        shutil.rmtree(base_build)
    base_build.mkdir(parents=True, exist_ok=True)
    shutil.copytree(local_repo / "python/infinilm/_lib", base_build / "infinilm_py_lib")
    ext_dst = base_build / "infinilm_ext"
    ext_dst.mkdir(parents=True, exist_ok=True)
    for so in (local_repo / "python").glob("_infinilm*.so"):
        shutil.copy2(so, ext_dst / so.name)
    vol.commit()

    # Verify import & collect exported InfiniOps symbols
    b_env["PYTHONPATH"] = f"{local_repo / 'python'}:" + b_env.get("PYTHONPATH", "")
    b_env["LD_LIBRARY_PATH"] = f"{local_infini}/lib:{local_infini}/lib64:{local_repo / 'python/infinilm/_lib'}:" + b_env.get("LD_LIBRARY_PATH", "")
    _run("python3 -c 'import infinilm, _infinilm; print(\"IMPORT OK:\", infinilm.__file__, _infinilm.__file__)'", cwd=local_repo, env=b_env)

    lib_ops = local_infini / "lib/libinfiniops.so"
    if not lib_ops.exists():
        lib_ops = local_infini / "lib64/libinfiniops.so"
    nm_out = subprocess.check_output(f"nm -D --defined-only {lib_ops} | c++filt", shell=True, text=True)
    defined_ops = sorted(set(re.findall(r"Operator<infini::ops::(\w+),[^>]*>::DefaultConfig\(", nm_out)))
    print(f"SM {cuda_arch} libinfiniops.so exports {len(defined_ops)} DefaultConfig operators.", flush=True)

    # 4. Download requested model into Volume
    model_slug = model_id.replace("/", "__")
    model_dir = models_root / model_slug
    if not (model_dir / "config.json").exists():
        from huggingface_hub import snapshot_download
        snapshot_download(
            model_id,
            local_dir=str(model_dir),
            ignore_patterns=["*.msgpack", "*.h5", "flax_model*", "tf_model*"],
        )

    # 5. Build objective 9-layer source index & capability manifest
    sem_index = _build_semantic_index(src_ro)
    (vol_root / "semantic_index.json").write_text(json.dumps(sem_index, indent=2), encoding="utf-8")

    # Quick smoke inference on L4
    smoke_cmd = (
        "python3 -c \""
        "import time, torch; "
        "from infinilm.llm.llm import LLM; "
        "from infinilm.llm.request import InferenceRequest; "
        "from infinilm.llm.sampling_params import SamplingParams; "
        f"t0=time.perf_counter(); "
        f"llm=LLM(model_path='{model_dir}', device='cuda', dtype='float16', tensor_parallel_size=1, "
        "cache_type='static', max_batch_size=1, max_tokens=32, max_cache_len=1024, num_blocks=128, block_size=64, "
        "temperature=1.0, top_k=1, top_p=1.0, enable_graph=False, enable_prefix_caching=False, attn_backend='default'); "
        "print('LOAD_S:', round(time.perf_counter()-t0, 2)); "
        "eng=llm.engine; tok=eng.processor.get_tokenizer(); "
        "ids=tok.encode('Explain memory bandwidth in LLM decoding.', add_special_tokens=False); "
        "sp=SamplingParams(max_tokens=16, temperature=1.0, top_p=1.0, top_k=1, ignore_eos=True, seed=42); "
        "req=InferenceRequest(request_id='s0', prompt_token_ids=ids, sampling_params=sp, eos_token_ids=eng.eos_token_ids); "
        "eng.add_request(req); "
        "ts=[]; "
        "\nwhile not req.is_finished():\n"
        "  torch.cuda.synchronize(); a=time.perf_counter(); eng.step(); torch.cuda.synchronize(); ts.append((time.perf_counter()-a)*1000)\n"
        "f,tot=torch.cuda.mem_get_info(0); "
        "print('SMOKE_OK ttft_ms=', round(ts[0],2), 'tpot_ms=', round(sorted(ts[1:])[len(ts[1:])//2],2), 'vram_mb=', round((tot-f)/1048576,1)); "
        "print('TEXT:', req.to_request_output().outputs[0].text[:120])"
        "\""
    )
    smoke_p = _run(smoke_cmd, cwd=local_repo, env=b_env, check=False)

    cc_stats = subprocess.check_output(["ccache", "-s"], env=b_env, text=True)
    manifest = {
        "infinilm_sha": PINNED_INFINILM_SHA,
        "submodules": EXPECTED_SUBMODULES,
        "gpu_name": gpu_name,
        "cuda_arch": cuda_arch,
        "torch_version": str(torch.__version__),
        "cxx11_abi": abi,
        "defined_infiniops_count": len(defined_ops),
        "defined_infiniops": defined_ops,
        "models_cached": [p.name for p in models_root.iterdir() if p.is_dir()],
        "total_indexed_files": sem_index["total_indexed_files"],
        "layer_counts": sem_index["layer_counts"],
        "bootstrap_seconds": round(time.time() - t_start, 2),
        "smoke_rc": smoke_p.returncode,
        "smoke_tail": (smoke_p.stdout or "")[-1200:],
        "ccache_summary": cc_stats[-600:],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    vol.commit()
    return manifest


@app.function(
    image=image,
    cpu=2,
    memory=2048,
    timeout=120,
    volumes={VOL_MOUNT: vol},
)
def remote_repo_query(action: str, params: dict) -> dict:
    """Neutral, strictly read-only, budgeted repo query over /vol/src/InfiniLM (no writes, no network)."""
    vol_root = Path(VOL_MOUNT)
    src_ro = vol_root / "src" / "InfiniLM"
    if not src_ro.exists():
        return {"ok": False, "error": "Source tree not bootstrapped in Volume"}

    max_bytes = min(int(params.get("max_bytes", 24000)), 32000)

    def _safe_path(rel: str) -> Path:
        clean = str(rel).lstrip("./")
        p = (src_ro / clean).resolve()
        if not str(p).startswith(str(src_ro.resolve())):
            raise ValueError(f"Path traversal blocked: {rel}")
        return p

    try:
        if action == "list_files":
            idx = json.loads((vol_root / "semantic_index.json").read_text(encoding="utf-8"))
            prefix = params.get("prefix", "")
            layer = params.get("layer", "")
            if layer:
                paths = idx["layers"].get(layer, [])
                return {"ok": True, "layer": layer, "count": len(paths), "files": paths[:200]}
            if prefix:
                hits = [f for f in idx["files"] if f["path"].startswith(prefix)]
                return {"ok": True, "prefix": prefix, "count": len(hits), "files": hits[:200]}
            return {
                "ok": True,
                "infinilm_sha": idx["infinilm_sha"],
                "total_indexed_files": idx["total_indexed_files"],
                "layer_counts": idx["layer_counts"],
            }

        if action == "find_text":
            pattern = str(params.get("pattern", "")).strip()
            if not pattern or len(pattern) > 200:
                return {"ok": False, "error": "Invalid pattern"}
            subdir = str(params.get("subdir", "")).strip().lstrip("./")
            target = _safe_path(subdir) if subdir else src_ro
            max_matches = min(int(params.get("max_matches", 40)), 80)
            cmd = [
                "rg", "-n", "--no-heading", "-m", "10",
                "--glob", "!*.git/*",
                "--glob", "!*.md",
                "--glob", "!*tests/*",
                "--glob", "!*build/*",
                pattern, str(target),
            ]
            p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=45)
            lines = (p.stdout or "").splitlines()[:max_matches]
            rel_lines = [l.replace(str(src_ro) + "/", "") for l in lines]
            out_text = "\n".join(rel_lines)
            truncated = len(out_text) > max_bytes
            out_text = out_text[:max_bytes]
            return {"ok": True, "matches": len(rel_lines), "truncated": truncated, "output": out_text}

        if action == "read_ranges":
            rel = str(params.get("file", "")).lstrip("./")
            p = _safe_path(rel)
            if not p.is_file():
                return {"ok": False, "error": f"File not found: {rel}"}
            raw = p.read_text(encoding="utf-8", errors="replace")
            all_lines = raw.splitlines()
            start = max(1, int(params.get("start_line", 1)))
            end = min(len(all_lines), int(params.get("end_line", start + 149)))
            if end - start > 220:
                end = start + 220
            snippet = "\n".join(f"{i}: {all_lines[i - 1]}" for i in range(start, end + 1))
            truncated = len(snippet) > max_bytes
            snippet = snippet[:max_bytes]
            return {
                "ok": True,
                "file": rel,
                "file_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                "total_lines": len(all_lines),
                "start_line": start,
                "end_line": end,
                "truncated": truncated,
                "content": snippet,
            }

        if action == "find_symbols":
            sym = str(params.get("symbol", "")).strip()
            if not sym or not re.match(r"^[A-Za-z0-9_~]+$", sym):
                return {"ok": False, "error": "Invalid symbol identifier"}
            subdir = str(params.get("subdir", "csrc")).strip().lstrip("./")
            target = _safe_path(subdir)
            regex = rf"(class|struct|def|void|auto|Tensor|bool|size_t|int|::)\s+.*{sym}\b"
            p = subprocess.run(
                ["rg", "-n", "--no-heading", "-m", "5", "--glob", "!*.git/*", "--glob", "!*tests/*", regex, str(target)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=45,
            )
            lines = [l.replace(str(src_ro) + "/", "") for l in (p.stdout or "").splitlines()[:50]]
            out_text = "\n".join(lines)[:max_bytes]
            return {"ok": True, "symbol": sym, "matches": len(lines), "output": out_text}

        if action == "map_profile_event":
            event = str(params.get("event_name", "")).strip()
            # Extract meaningful C++/CUDA/Python token from mangled or template profiler event name
            tokens = re.findall(r"[A-Za-z][A-Za-z0-9_]{3,}", event)
            ignore = {"void", "float", "double", "const", "type", "enable_if", "std", "true", "false", "int", "unsigned", "infini", "ops", "detail", "nvidia", "kernel", "internal"}
            keys = [t for t in tokens if t.lower() not in ignore][:3]
            results = {}
            roots = [
                src_ro / "csrc",
                src_ro / "python/infinilm",
                src_ro / "third_party/InfiniCore/submodules/InfiniOps/src",
            ]
            existing_roots = [str(r) for r in roots if r.exists()]
            for k in keys:
                p = subprocess.run(
                    ["rg", "-n", "--no-heading", "-m", "5", "--glob", "!*.git/*", "--glob", "!*tests/*", k] + existing_roots,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=45,
                )
                hits = [l.replace(str(src_ro) + "/", "") for l in (p.stdout or "").splitlines()[:20]]
                if hits:
                    results[k] = hits
            return {"ok": True, "event_name": event, "extracted_keys": keys, "searched_roots": [r.replace(str(src_ro) + "/", "") for r in existing_roots], "hits": results}

        if action == "inspect_build_capability":
            manifest = json.loads((vol_root / "volume_manifest.json").read_text(encoding="utf-8"))
            return {
                "ok": True,
                "infinilm_sha": manifest["infinilm_sha"],
                "gpu_name": manifest["gpu_name"],
                "cuda_arch": manifest["cuda_arch"],
                "torch_version": manifest["torch_version"],
                "cxx11_abi": manifest["cxx11_abi"],
                "defined_infiniops_count": manifest["defined_infiniops_count"],
                "defined_infiniops": manifest["defined_infiniops"],
                "models_cached": manifest["models_cached"],
            }

        return {"ok": False, "error": f"Unknown read-only query action: {action}"}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


@app.function(
    image=image,
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=4200,
    volumes={VOL_MOUNT: vol},
)
def eval_on_l4(
    contract: dict,
    mode: str = "paired_ab",
    proposal: dict | None = None,
    accepted_patches: list | None = None,
) -> dict:
    """
    Isolated symmetric paired A/B (or A/A baseline calibration) evaluator on Modal L4 (SM 8.9).
    - Permanent frozen original_oracle persisted on Volume (zero drift across accepted patches).
    - Incremental C++ rebuild via Volume-backed ccache (~15-30s).
    - Fail-fast dynamic import + ldd/nm symbol check + 1-request inference smoke test.
    - Symmetric alternating isolated subprocesses (B0, C0, B1, C1, B2, C2) with
      per-step true peak GPU VRAM sampling, hard A/A noise gate, and strict internal deadline guard.
    """
    import pybind11
    import statistics
    import sysconfig
    import torch

    deadline_ts = time.time() + 3600
    vol_root = Path(VOL_MOUNT)
    src_ro = vol_root / "src" / "InfiniLM"
    infini_root_vol = vol_root / "infini_root"
    base_build_vol = vol_root / "base_build"
    ccache_dir = vol_root / "ccache"
    model_id = contract["target"]["model_id"]
    model_dir = vol_root / "models" / model_id.replace("/", "__")
    if not (model_dir / "config.json").exists():
        from huggingface_hub import snapshot_download
        snapshot_download(model_id, local_dir=str(model_dir), ignore_patterns=["*.msgpack", "*.h5", "flax_model*", "tf_model*"])
        vol.commit()

    # InfiniOps CUDA kernels on Ubuntu 22.04 GCC 11 export C++11 ABI=1 symbols;
    # InfiniLM links against libinfiniops/libinfinirt/libinfiniccl (not libtorch C++), so pin ABI=1.
    abi = 1
    local_infini = Path("/tmp/infini_root")
    if not (local_infini / "lib").exists():
        if local_infini.exists():
            shutil.rmtree(local_infini)
        shutil.copytree(infini_root_vol, local_infini, symlinks=True)

    def _prepare_tree(dst: Path, patches_list: list) -> dict:
        t0 = time.time()
        if dst.exists():
            shutil.rmtree(dst)
        # Fast copy of source tree excluding heavy .git objects & third_party/InfiniCore/build
        shutil.copytree(
            src_ro,
            dst,
            symlinks=True,
            ignore=shutil.ignore_patterns(".git", "build", ".xmake", "__pycache__"),
        )
        # Restore prebuilt _lib & _infinilm*.so
        py_lib_dst = dst / "python/infinilm/_lib"
        if py_lib_dst.exists():
            shutil.rmtree(py_lib_dst)
        shutil.copytree(base_build_vol / "infinilm_py_lib", py_lib_dst)
        for so in (base_build_vol / "infinilm_ext").glob("_infinilm*.so"):
            shutil.copy2(so, dst / "python" / so.name)

        touched = []
        apply_errors = []
        for idx, p in enumerate(patches_list or []):
            rel = str(p["file"]).lstrip("./")
            fp = dst / rel
            if not fp.is_file():
                apply_errors.append(f"Patch[{idx}] file not found: {rel}")
                continue
            txt = fp.read_text(encoding="utf-8")
            cnt = txt.count(p["search"])
            if cnt != 1:
                apply_errors.append(f"Patch[{idx}] search matched {cnt} times in {rel}")
                continue
            fp.write_text(txt.replace(p["search"], p["replace"], 1), encoding="utf-8")
            touched.append(rel)

        if apply_errors:
            return {"ok": False, "stage": "apply_patch", "errors": apply_errors, "seconds": round(time.time() - t0, 2)}

        # Compute exact diff vs read-only source tree
        diff_chunks = []
        import difflib
        for rel in sorted(set(touched)):
            old_t = (src_ro / rel).read_text(encoding="utf-8").splitlines(keepends=True)
            new_t = (dst / rel).read_text(encoding="utf-8").splitlines(keepends=True)
            diff_chunks.extend(difflib.unified_diff(old_t, new_t, fromfile=f"a/{rel}", tofile=f"b/{rel}"))
        diff_str = "".join(diff_chunks)

        # Syntax check Python files
        for rel in sorted(set(touched)):
            if rel.endswith(".py"):
                cp = subprocess.run([sys.executable, "-m", "py_compile", str(dst / rel)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                if cp.returncode != 0:
                    return {"ok": False, "stage": "py_compile", "errors": [cp.stdout], "touched_files": sorted(set(touched)), "seconds": round(time.time() - t0, 2)}

        env = os.environ.copy()
        env["CUDA_HOME"] = "/usr/local/cuda"
        env["PATH"] = f"/usr/local/bin:/usr/local/cuda/bin:" + env.get("PATH", "")
        env["INFINI_ROOT"] = str(local_infini)
        env["INFINILM_CXX11_ABI"] = str(abi)
        env["XMAKE_ROOT"] = "y"
        env["CCACHE_DIR"] = str(ccache_dir)
        env["CCACHE_MAXSIZE"] = "8G"
        env["PYBIND11_INCLUDE"] = pybind11.get_include()
        env["PYTHON_INCLUDE_DIR"] = sysconfig.get_path("include")
        env["PYTHONPATH"] = f"{dst / 'python'}:" + env.get("PYTHONPATH", "")
        env["LD_LIBRARY_PATH"] = f"{local_infini}/lib:{local_infini}/lib64:{py_lib_dst}:" + env.get("LD_LIBRARY_PATH", "")

        needs_cpp = any(f.startswith("csrc/") for f in touched)
        build_log = ""
        if needs_cpp:
            rem_s = deadline_ts - time.time()
            if rem_s < 240:
                return {
                    "ok": False,
                    "stage": "timeout_guard",
                    "errors": [f"Insufficient remaining time budget before xmake build ({int(rem_s)}s < 240s)"],
                    "touched_files": sorted(set(touched)),
                    "diff": diff_str[:16000],
                    "seconds": round(time.time() - t0, 2),
                }
            try:
                bp = subprocess.run(
                    f"xmake f -y -m release --cxx11-abi={abi} --cc='ccache gcc' --cxx='ccache g++' "
                    f"&& xmake build -j$(nproc) infinilm_runtime && xmake install infinilm_runtime "
                    f"&& xmake build -j$(nproc) _infinilm && xmake install _infinilm",
                    shell=True,
                    cwd=dst,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=min(900, max(60, int(rem_s - 120))),
                )
            except subprocess.TimeoutExpired:
                return {
                    "ok": False,
                    "stage": "timeout_guard",
                    "errors": ["xmake build exceeded remaining time budget"],
                    "touched_files": sorted(set(touched)),
                    "diff": diff_str[:16000],
                    "seconds": round(time.time() - t0, 2),
                }
            build_log = (bp.stdout or "")[-4000:]
            if bp.returncode != 0:
                return {
                    "ok": False,
                    "stage": "xmake_build",
                    "errors": [f"xmake exited with {bp.returncode}"],
                    "build_log": build_log,
                    "touched_files": sorted(set(touched)),
                    "diff": diff_str[:16000],
                    "seconds": round(time.time() - t0, 2),
                }
            vol.commit()

        # Fail-fast 1: dynamic import check
        imp = subprocess.run(
            [sys.executable, "-c", "import infinilm, _infinilm; print('IMPORT_OK', _infinilm.__file__)"],
            cwd=dst,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=60,
        )
        if imp.returncode != 0:
            return {
                "ok": False,
                "stage": "import_smoke",
                "errors": [f"Dynamic import failed rc={imp.returncode}: {(imp.stdout or '')[-2000:]}"],
                "build_log": build_log,
                "touched_files": sorted(set(touched)),
                "diff": diff_str[:16000],
                "seconds": round(time.time() - t0, 2),
            }

        # Fail-fast 2: ldd -r / nm -D undefined-symbol check on built _infinilm*.so
        if needs_cpp:
            ext_sos = list((dst / "python").glob("_infinilm*.so"))
            for ext_so in ext_sos:
                sym_p = subprocess.run(
                    ["ldd", "-r", str(ext_so)],
                    cwd=dst, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30,
                )
                undef_lines = [l for l in (sym_p.stdout or "").splitlines() if "undefined symbol:" in l and "Py" not in l and "_Py" not in l]
                if undef_lines:
                    return {
                        "ok": False,
                        "stage": "symbol_check",
                        "errors": [f"Unresolved C++ symbols in {ext_so.name}: {undef_lines[:10]}"],
                        "build_log": build_log,
                        "touched_files": sorted(set(touched)),
                        "diff": diff_str[:16000],
                        "seconds": round(time.time() - t0, 2),
                    }

        # Fail-fast 3: minimal 1-request 4-token inference smoke test (only when patches were applied)
        if touched:
            smoke_py = (
                "from infinilm.llm.llm import LLM; "
                "from infinilm.llm.request import InferenceRequest; "
                "from infinilm.llm.sampling_params import SamplingParams; "
                f"llm=LLM(model_path='{model_dir}', device='{contract['target']['device']}', dtype='{contract['target']['dtype']}', "
                f"tensor_parallel_size=1, cache_type='{contract['target'].get('cache_type','static')}', max_batch_size=1, "
                "max_tokens=16, max_cache_len=256, num_blocks=32, block_size=64, temperature=1.0, top_k=1, top_p=1.0, "
                f"enable_graph={bool(contract['target'].get('enable_graph', False))}, enable_prefix_caching=False, attn_backend='default'); "
                "eng=llm.engine; tok=eng.processor.get_tokenizer(); "
                "ids=tok.encode('Hello edge inference.', add_special_tokens=False); "
                "req=InferenceRequest(request_id='sm0', prompt_token_ids=ids, sampling_params=SamplingParams(max_tokens=4, temperature=1.0, top_p=1.0, top_k=1, ignore_eos=True, seed=42), eos_token_ids=eng.eos_token_ids); "
                "eng.add_request(req); "
                "\nwhile not req.is_finished(): eng.step()\n"
                "assert len(req.to_request_output().outputs[0].token_ids) == 4; print('SMOKE_INFER_OK')"
            )
            sm_p = subprocess.run(
                [sys.executable, "-c", smoke_py],
                cwd=dst, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120,
            )
            if sm_p.returncode != 0 or "SMOKE_INFER_OK" not in (sm_p.stdout or ""):
                return {
                    "ok": False,
                    "stage": "smoke_inference",
                    "errors": [f"Minimal smoke inference failed rc={sm_p.returncode}: {(sm_p.stdout or '')[-2000:]}"],
                    "build_log": build_log,
                    "touched_files": sorted(set(touched)),
                    "diff": diff_str[:16000],
                    "seconds": round(time.time() - t0, 2),
                }

        return {
            "ok": True,
            "stage": "complete",
            "needs_cpp_build": needs_cpp,
            "touched_files": sorted(set(touched)),
            "diff": diff_str[:16000],
            "build_log": build_log[-1500:],
            "seconds": round(time.time() - t0, 2),
            "env": env,
        }

    # Prepare worker script for isolated subprocess profiling (step-sampled true peak VRAM + neutral Fact Sheet)
    worker_script = Path("/tmp/profile_v3_worker.py")
    worker_script.write_text(
        r'''
import cProfile, io, json, os, pstats, statistics, sys, time
from collections import Counter
import psutil
import torch

model_dir = sys.argv[1]
contract = json.loads(open(sys.argv[2]).read())
oracle_path = sys.argv[3]
out_path = sys.argv[4]
do_prof = sys.argv[5] == "1"

oracle = json.loads(open(oracle_path).read()) if oracle_path != "NONE" and os.path.exists(oracle_path) else None

def percentile(xs, q):
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))] if s else 0.0

def build_fixed_ids(tok, text, target_len):
    ids = tok.encode(text, add_special_tokens=False)
    return (ids * ((target_len // len(ids)) + 2))[:target_len]

def sample_vram_mb():
    f, t = torch.cuda.mem_get_info(0)
    return (t - f) / 1048576.0

from infinilm.llm.llm import LLM
from infinilm.llm.request import InferenceRequest
from infinilm.llm.sampling_params import SamplingParams

proc = psutil.Process(os.getpid())
tgt = contract["target"]
wl = contract["workload"]
torch.cuda.empty_cache()
vram_before_mb = sample_vram_mb()

t_load0 = time.perf_counter()
llm = LLM(
    model_path=model_dir,
    device=tgt["device"],
    dtype=tgt["dtype"],
    tensor_parallel_size=1,
    cache_type=tgt.get("cache_type", "static"),
    max_batch_size=tgt["batch_size"],
    max_tokens=64,
    max_cache_len=1024,
    num_blocks=128,
    block_size=64,
    temperature=1.0,
    top_k=1,
    top_p=1.0,
    enable_graph=bool(tgt.get("enable_graph", False)),
    enable_prefix_caching=False,
    attn_backend="default",
)
load_s = round(time.perf_counter() - t_load0, 3)
engine = llm.engine
tok = engine.processor.get_tokenizer()
vram_peak_mb = sample_vram_mb()
rss_peak_mb = proc.memory_info().rss / 1048576.0

def run_one(prompt_ids, out_len, req_id):
    global vram_peak_mb, rss_peak_mb
    sp = SamplingParams(max_tokens=out_len, temperature=1.0, top_p=1.0, top_k=1, ignore_eos=True, seed=tgt["seed"])
    req = InferenceRequest(request_id=req_id, prompt_token_ids=list(prompt_ids), sampling_params=sp, eos_token_ids=engine.eos_token_ids)
    engine.add_request(req)
    step_ms = []
    while not req.is_finished():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        engine.step()
        torch.cuda.synchronize()
        step_ms.append((time.perf_counter() - t0) * 1000.0)
        vm = sample_vram_mb()
        if vm > vram_peak_mb:
            vram_peak_mb = vm
        rm = proc.memory_info().rss / 1048576.0
        if rm > rss_peak_mb:
            rss_peak_mb = rm
    out = req.to_request_output()
    return step_ms, list(out.outputs[0].token_ids), out.outputs[0].text

# Warmup
w_ids = build_fixed_ids(tok, wl["cases"][0]["prompt"], wl["cases"][0]["input_len"])
for wi in range(wl["warmup_runs"]):
    run_one(w_ids, 16, f"warm-{wi}")

cases_res = {}
captured_tokens = {}
all_cases = list(wl["cases"]) + list(wl.get("boundary_cases", []))
for idx, c in enumerate(all_cases):
    is_boundary = idx >= len(wl["cases"])
    p_ids = build_fixed_ids(tok, c["prompt"], c["input_len"])
    n_rep = 2 if is_boundary else wl["timed_repeats"]
    ttfts, tpots, e2es = [], [], []
    ref_toks, ref_txt = None, ""
    for r in range(n_rep):
        sms, toks, txt = run_one(p_ids, c["output_len"], f"{c['name']}-{r}")
        if ref_toks is None:
            ref_toks, ref_txt = toks, txt
        elif toks != ref_toks:
            raise RuntimeError(f"Non-deterministic greedy tokens in {c['name']} repeat {r}")
        ttfts.append(sms[0])
        tpots.append(statistics.median(sms[1:]) if len(sms) > 1 else sms[0])
        e2es.append(sum(sms))
    tpot_med = statistics.median(tpots)
    cases_res[c["name"]] = {
        "is_boundary": is_boundary,
        "input_len": c["input_len"],
        "output_len": c["output_len"],
        "generated_len": len(ref_toks),
        "ttft_samples_ms": [round(x, 3) for x in ttfts],
        "tpot_samples_ms": [round(x, 3) for x in tpots],
        "ttft_median_ms": round(statistics.median(ttfts), 3),
        "ttft_p95_ms": round(percentile(ttfts, 0.95), 3),
        "tpot_median_ms": round(tpot_med, 3),
        "tpot_p95_ms": round(percentile(tpots, 0.95), 3),
        "decode_tok_per_s": round(1000.0 / tpot_med, 2) if tpot_med > 0 else 0.0,
        "e2e_median_ms": round(statistics.median(e2es), 3),
        "sample_text": ref_txt[:120],
    }
    captured_tokens[c["name"]] = {"prompt_ids": p_ids, "output_ids": ref_toks}

# Correctness check against frozen oracle + standing broken control
corr = {"passed": True, "token_match_ratios": {}, "standing_broken_control": {}, "errors": []}
if oracle is not None:
    req_ratio = contract["correctness_gate"]["require_exact_greedy_token_match_ratio"]
    for cname, cap in captured_tokens.items():
        if cname not in oracle:
            continue
        ref_ids = oracle[cname]["output_ids"]
        got_ids = cap["output_ids"]
        if len(got_ids) != len(ref_ids):
            corr["passed"] = False
            corr["errors"].append(f"{cname}: len {len(got_ids)} != {len(ref_ids)}")
            corr["token_match_ratios"][cname] = 0.0
            continue
        ratio = sum(1 for a, b in zip(ref_ids, got_ids) if a == b) / max(1, len(ref_ids))
        corr["token_match_ratios"][cname] = round(ratio, 4)
        is_bnd = cases_res[cname]["is_boundary"]
        if is_bnd and contract["correctness_gate"]["require_boundary_exact_match"] and ratio < 1.0:
            corr["passed"] = False
            corr["errors"].append(f"{cname} boundary mismatch ratio={ratio}")
        elif ratio < req_ratio:
            corr["passed"] = False
            corr["errors"].append(f"{cname} match ratio {ratio} < {req_ratio}")
    # Standing broken control
    first_case = wl["cases"][0]["name"]
    ref0 = oracle[first_case]["output_ids"]
    corrupted = [(x + 1) % 32000 for x in ref0]
    br = sum(1 for a, b in zip(ref0, corrupted) if a == b) / max(1, len(ref0))
    corr["standing_broken_control"] = {"match_ratio": round(br, 4), "caught": br < req_ratio}
    if not corr["standing_broken_control"]["caught"]:
        corr["passed"] = False
        corr["errors"].append("Standing broken control NOT caught")

# Neutral Execution Fact Sheet (only on primary run to keep overhead zero on timed runs)
fact_sheet = {}
if do_prof:
    med = wl["cases"][1]
    p_ids = build_fixed_ids(tok, med["prompt"], med["input_len"])
    pr = cProfile.Profile()
    pr.enable()
    run_one(p_ids, 32, "cprof-med")
    pr.disable()
    ps = pstats.Stats(pr, stream=io.StringIO())
    cprof_top = []
    for func, (cc, nc, tt, ct, _) in sorted(ps.stats.items(), key=lambda kv: kv[1][2], reverse=True)[:15]:
        cprof_top.append({
            "file": func[0], "line": func[1], "func": func[2],
            "calls": nc, "self_ms": round(tt * 1000, 3), "cum_ms": round(ct * 1000, 3),
        })

    # torch.profiler breakdown + adjacent CUDA kernel pair sequence (neutral fusibility facts!)
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
        run_one(p_ids, 16, "tprof-med")
    avgs = prof.key_averages()
    total_cpu_ms = sum(getattr(e, "self_cpu_time_total", 0) for e in avgs) / 1000.0
    total_cuda_ms = sum(getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) for e in avgs) / 1000.0
    cuda_evts = [e for e in avgs if getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) > 0]
    cuda_evts.sort(key=lambda e: getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)), reverse=True)
    top_cuda = []
    for e in cuda_evts[:12]:
        c_ms = getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) / 1000.0
        top_cuda.append({
            "name": e.key[:100],
            "count": e.count,
            "self_cuda_ms": round(c_ms, 3),
            "cuda_time_share_pct": round(100.0 * c_ms / max(total_cuda_ms, 1e-6), 2),
        })

    # Extract chronological GPU kernel pairs to neutrally surface recurring adjacent kernel chains
    raw_events = [e for e in prof.events() if getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) > 0]
    raw_events.sort(key=lambda e: getattr(e, "time_range", None).start if getattr(e, "time_range", None) else 0)
    pair_counts = Counter()
    for i in range(len(raw_events) - 1):
        a = raw_events[i].key[:48]
        b = raw_events[i + 1].key[:48]
        pair_counts[f"{a} -> {b}"] += 1

    fact_sheet = {
        "cprofile_top15_self": cprof_top,
        "torch_profiler_16tok": {
            "total_self_cpu_ms": round(total_cpu_ms, 3),
            "total_self_cuda_ms": round(total_cuda_ms, 3),
            "total_cuda_event_calls": sum(e.count for e in cuda_evts),
            "top12_cuda_events": top_cuda,
            "top10_adjacent_cuda_pairs": [{"pair": k, "count": v} for k, v in pair_counts.most_common(10)],
        },
    }

vram_end_mb = sample_vram_mb()
res = {
    "gpu_name": torch.cuda.get_device_name(0),
    "load_s": load_s,
    "memory": {
        "gpu_device_used_before_mb": round(vram_before_mb, 2),
        "gpu_device_used_peak_mb": round(vram_peak_mb, 2),
        "gpu_device_used_end_mb": round(vram_end_mb, 2),
        "host_rss_peak_mb": round(rss_peak_mb, 2),
    },
    "cases": cases_res,
    "captured_tokens": captured_tokens,
    "correctness": corr,
    "execution_fact_sheet": fact_sheet,
}
open(out_path, "w").write(json.dumps(res, indent=2, ensure_ascii=False))
''',
        encoding="utf-8",
    )

    contract_path = Path("/tmp/contract_v3.json")
    contract_path.write_text(json.dumps(contract, indent=2), encoding="utf-8")

    # Build base tree (with accepted_patches if any)
    base_dir = Path("/tmp/work_base")
    base_build = _prepare_tree(base_dir, accepted_patches or [])
    if not base_build["ok"]:
        return {"ok": False, "verdict": "REJECT", "reasons": ["Base build failed"], "build": base_build}
    base_env = base_build.pop("env")

    # Build candidate tree (same as base if aa_calibrate, otherwise accepted + proposal)
    if time.time() > deadline_ts - 180:
        return {
            "ok": False,
            "mode": mode,
            "verdict": "TIMEOUT",
            "reasons": ["Internal deadline guard triggered before candidate build"],
            "build": {"ok": False, "stage": "timeout_guard", "errors": ["Deadline exceeded before candidate build"]},
            "correctness": {"passed": False, "errors": ["Internal deadline exceeded"]},
            "scorecard": {},
        }
    cand_dir = Path("/tmp/work_cand")
    if mode == "aa_calibrate":
        cand_build = _prepare_tree(cand_dir, accepted_patches or [])
    else:
        cand_patches = list(accepted_patches or []) + list((proposal or {}).get("spec", {}).get("patches", []))
        cand_build = _prepare_tree(cand_dir, cand_patches)
    if not cand_build["ok"]:
        v_fail = "TIMEOUT" if cand_build.get("stage") == "timeout_guard" else "REJECT"
        return {
            "ok": False,
            "mode": mode,
            "build": cand_build,
            "correctness": {"passed": False, "errors": cand_build.get("errors", ["Build failed"])},
            "verdict": v_fail,
            "reasons": [f"Build failed at {cand_build.get('stage')}"],
            "scorecard": {},
        }
    cand_env = cand_build.pop("env")

    # Permanent frozen original_oracle persisted on Volume (P0-9: NEVER drifts across accepted patches!)
    oracle_dir = vol_root / "oracles"
    oracle_dir.mkdir(parents=True, exist_ok=True)
    frozen_oracle_path = oracle_dir / f"{model_id.replace('/', '__')}_original_oracle.json"
    if mode != "aa_calibrate" and not frozen_oracle_path.exists():
        return {
            "ok": False,
            "mode": mode,
            "verdict": "REJECT",
            "reasons": ["Missing frozen original_oracle on Volume; run aa_calibrate first"],
            "build": cand_build,
            "correctness": {"passed": False, "errors": ["Missing frozen original_oracle"]},
            "scorecard": {},
        }

    # Run symmetric alternating paired isolated subprocesses: B0, C0, B1, C1, ..., B_{k-1}, C_{k-1}
    n_pairs = int(contract["workload"].get("paired_isolated_runs", 3))
    base_runs = []
    cand_runs = []
    for pair_idx in range(n_pairs):
        if time.time() > deadline_ts:
            return {
                "ok": False,
                "mode": mode,
                "verdict": "TIMEOUT",
                "reasons": [f"Internal deadline exceeded before pair {pair_idx}"],
                "build": cand_build,
                "correctness": {"passed": False, "errors": ["Internal evaluation deadline exceeded"]},
                "scorecard": {},
            }
        do_prof_flag = "1" if pair_idx == 0 else "0"
        b_out = Path(f"/tmp/base_run_{pair_idx}.json")
        c_out = Path(f"/tmp/cand_run_{pair_idx}.json")

        rem_b = int(deadline_ts - time.time())
        if rem_b < 45:
            return {
                "ok": False,
                "mode": mode,
                "verdict": "TIMEOUT",
                "reasons": [f"Internal deadline exceeded before base pair {pair_idx} (remaining={rem_b}s)"],
                "build": cand_build,
                "correctness": {"passed": False, "errors": ["Internal evaluation deadline exceeded"]},
                "scorecard": {},
            }
        try:
            bp = subprocess.run(
                [sys.executable, str(worker_script), str(model_dir), str(contract_path),
                 str(frozen_oracle_path) if frozen_oracle_path.exists() else "NONE", str(b_out), do_prof_flag],
                cwd=base_dir, env=base_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                timeout=min(300, rem_b),
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "mode": mode,
                "verdict": "TIMEOUT",
                "reasons": [f"Base pair {pair_idx} timed out within clamped budget ({min(300, rem_b)}s)"],
                "build": cand_build,
                "correctness": {"passed": False, "errors": [f"Base pair {pair_idx} timeout"]},
                "scorecard": {},
            }
        if bp.returncode != 0 or not b_out.exists():
            return {"ok": False, "verdict": "REJECT", "reasons": [f"Base pair {pair_idx} crashed: {(bp.stdout or '')[-1200:]}"], "build": cand_build}
        b_data = json.loads(b_out.read_text())
        if mode == "aa_calibrate" and pair_idx == 0 and not frozen_oracle_path.exists():
            frozen_oracle_path.write_text(json.dumps(b_data["captured_tokens"], indent=2), encoding="utf-8")
            vol.commit()
        elif not b_data["correctness"]["passed"]:
            return {
                "ok": False,
                "mode": mode,
                "verdict": "REJECT",
                "reasons": [f"Accepted base drifted from permanent original_oracle in pair {pair_idx}: {b_data['correctness']['errors']}"],
                "build": cand_build,
                "correctness": b_data["correctness"],
                "scorecard": {},
            }
        base_runs.append(b_data)

        rem_c = int(deadline_ts - time.time())
        if rem_c < 45:
            return {
                "ok": False,
                "mode": mode,
                "verdict": "TIMEOUT",
                "reasons": [f"Internal deadline exceeded before candidate pair {pair_idx} (remaining={rem_c}s)"],
                "build": cand_build,
                "correctness": {"passed": False, "errors": ["Internal evaluation deadline exceeded"]},
                "scorecard": {},
            }
        try:
            cp = subprocess.run(
                [sys.executable, str(worker_script), str(model_dir), str(contract_path),
                 str(frozen_oracle_path), str(c_out), do_prof_flag],
                cwd=cand_dir, env=cand_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                timeout=min(300, rem_c),
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "mode": mode,
                "verdict": "TIMEOUT",
                "reasons": [f"Candidate pair {pair_idx} timed out within clamped budget ({min(300, rem_c)}s)"],
                "build": cand_build,
                "correctness": {"passed": False, "errors": [f"Candidate pair {pair_idx} timeout"]},
                "scorecard": {},
            }
        if cp.returncode != 0 or not c_out.exists():
            return {
                "ok": False,
                "mode": mode,
                "build": cand_build,
                "correctness": {"passed": False, "errors": [f"Candidate pair {pair_idx} crashed rc={cp.returncode}: {(cp.stdout or '')[-1500:]}"]},
                "verdict": "REJECT",
                "reasons": [f"Candidate crashed in pair {pair_idx}"],
                "scorecard": {},
            }
        c_data = json.loads(c_out.read_text())
        cand_runs.append(c_data)
        if not c_data["correctness"]["passed"]:
            return {
                "ok": True,
                "mode": mode,
                "build": cand_build,
                "correctness": c_data["correctness"],
                "verdict": "REJECT",
                "reasons": [f"Correctness failed in pair {pair_idx}: {c_data['correctness']['errors']}"],
                "scorecard": {},
            }

    # Paired symmetric statistics across all n_pairs
    std_names = [c["name"] for c in contract["workload"]["cases"]]
    all_names = std_names + [c["name"] for c in contract["workload"].get("boundary_cases", [])]

    def _agg(run_obj):
        ttft = statistics.mean(run_obj["cases"][n]["ttft_median_ms"] for n in std_names)
        tpot = statistics.mean(run_obj["cases"][n]["tpot_median_ms"] for n in std_names)
        tps = statistics.mean(run_obj["cases"][n]["decode_tok_per_s"] for n in std_names)
        e2e = statistics.mean(run_obj["cases"][n]["e2e_median_ms"] for n in std_names)
        return {
            "ttft_avg_ms": round(ttft, 3),
            "tpot_avg_ms": round(tpot, 3),
            "decode_tps_avg": round(tps, 2),
            "e2e_avg_ms": round(e2e, 3),
            "gpu_device_used_peak_mb": run_obj["memory"]["gpu_device_used_peak_mb"],
            "gpu_device_used_end_mb": run_obj["memory"]["gpu_device_used_end_mb"],
            "host_rss_peak_mb": run_obj["memory"]["host_rss_peak_mb"],
        }

    b_aggs = [_agg(r) for r in base_runs]
    c_aggs = [_agg(r) for r in cand_runs]
    paired_ttft_imp = [round((b["ttft_avg_ms"] - c["ttft_avg_ms"]) / b["ttft_avg_ms"] * 100.0, 2) for b, c in zip(b_aggs, c_aggs)]
    paired_tpot_imp = [round((b["tpot_avg_ms"] - c["tpot_avg_ms"]) / b["tpot_avg_ms"] * 100.0, 2) for b, c in zip(b_aggs, c_aggs)]
    paired_vram_imp = [round((b["gpu_device_used_peak_mb"] - c["gpu_device_used_peak_mb"]) / max(b["gpu_device_used_peak_mb"], 1e-6) * 100.0, 2) for b, c in zip(b_aggs, c_aggs)]
    paired_vram_inc = [round(-x, 2) for x in paired_vram_imp]
    paired_rss_inc = [round((c["host_rss_peak_mb"] - b["host_rss_peak_mb"]) / max(b["host_rss_peak_mb"], 1e-6) * 100.0, 2) for b, c in zip(b_aggs, c_aggs)]

    # Conservative paired metrics: median AND worst-pair (min improvement / max increase)
    med_ttft = round(statistics.median(paired_ttft_imp), 2)
    med_tpot = round(statistics.median(paired_tpot_imp), 2)
    med_vram = round(statistics.median(paired_vram_imp), 2)
    worst_ttft = min(paired_ttft_imp)
    worst_tpot = min(paired_tpot_imp)
    worst_vram_inc = max(paired_vram_inc)
    worst_rss_inc = max(paired_rss_inc)

    # Per-case median across pairs
    per_case = {}
    for cn in all_names:
        b_tt = statistics.median(r["cases"][cn]["ttft_median_ms"] for r in base_runs)
        c_tt = statistics.median(r["cases"][cn]["ttft_median_ms"] for r in cand_runs)
        b_tp = statistics.median(r["cases"][cn]["tpot_median_ms"] for r in base_runs)
        c_tp = statistics.median(r["cases"][cn]["tpot_median_ms"] for r in cand_runs)
        per_case[cn] = {
            "ttft_before_ms": round(b_tt, 3),
            "ttft_after_ms": round(c_tt, 3),
            "ttft_improve_pct": round((b_tt - c_tt) / b_tt * 100.0, 2),
            "tpot_before_ms": round(b_tp, 3),
            "tpot_after_ms": round(c_tp, 3),
            "tpot_improve_pct": round((b_tp - c_tp) / b_tp * 100.0, 2),
            "tps_before": round(1000.0 / b_tp, 2),
            "tps_after": round(1000.0 / c_tp, 2),
        }

    wb = contract["win_bar"]
    reasons = []
    if mode == "aa_calibrate":
        aa_g = contract.get("aa_gate", {"max_abs_tpot_delta_pct": 1.5, "max_abs_ttft_delta_pct": 2.5, "max_abs_vram_delta_pct": 2.0})
        max_tpot_noise = max(abs(x) for x in paired_tpot_imp)
        max_ttft_noise = max(abs(x) for x in paired_ttft_imp)
        max_vram_noise = max(abs(x) for x in paired_vram_imp)
        aa_errs = []
        if max_tpot_noise > aa_g["max_abs_tpot_delta_pct"]:
            aa_errs.append(f"A/A TPOT noise {max_tpot_noise}% > {aa_g['max_abs_tpot_delta_pct']}%")
        if max_ttft_noise > aa_g["max_abs_ttft_delta_pct"]:
            aa_errs.append(f"A/A TTFT noise {max_ttft_noise}% > {aa_g['max_abs_ttft_delta_pct']}%")
        if max_vram_noise > aa_g["max_abs_vram_delta_pct"]:
            aa_errs.append(f"A/A VRAM noise {max_vram_noise}% > {aa_g['max_abs_vram_delta_pct']}%")
        if aa_errs:
            verdict = "AA_FAILED"
            reasons.extend(aa_errs)
        else:
            verdict = "AA_CALIBRATED"
            reasons.append(f"A/A hard gate PASSED: paired TPOT {paired_tpot_imp}%, paired TTFT {paired_ttft_imp}%, paired VRAM {paired_vram_imp}%")
    else:
        if worst_vram_inc > wb["max_vram_increase_pct"]:
            verdict = "REJECT"
            reasons.append(f"Peak VRAM increased {worst_vram_inc}% > {wb['max_vram_increase_pct']}%")
        elif worst_rss_inc > wb["max_rss_increase_pct"]:
            verdict = "REJECT"
            reasons.append(f"Host RSS increased {worst_rss_inc}% > {wb['max_rss_increase_pct']}%")
        elif med_tpot < -wb["max_non_target_regression_pct"] or med_ttft < -wb["max_non_target_regression_pct"]:
            verdict = "REJECT"
            reasons.append(f"Non-target regression exceeded {wb['max_non_target_regression_pct']}% (TPOT {med_tpot}%, TTFT {med_ttft}%)")
        elif (
            (med_tpot >= wb["tpot_improve_pct_min"] and worst_tpot > 0.0)
            or (med_ttft >= wb["ttft_improve_pct_min"] and worst_ttft > 0.0)
            or (med_vram >= wb["vram_improve_pct_min"])
        ):
            verdict = "WIN"
            reasons.append(f"Passed paired symmetric win bar (median TPOT {med_tpot}% [pairs={paired_tpot_imp}], TTFT {med_ttft}%, VRAM {med_vram}%)")
        else:
            verdict = "STOP"
            reasons.append(f"Correct but below paired win bar (median TPOT {med_tpot}% [pairs={paired_tpot_imp}], TTFT {med_ttft}%, VRAM {med_vram}%)")

    b_fs = base_runs[0]["execution_fact_sheet"]
    c_fs = cand_runs[0]["execution_fact_sheet"]
    oracle_sha = hashlib.sha256(frozen_oracle_path.read_bytes()).hexdigest() if frozen_oracle_path.exists() else None
    return {
        "ok": True,
        "mode": mode,
        "gpu_name": base_runs[0]["gpu_name"],
        "original_oracle_sha256": oracle_sha,
        "build": cand_build,
        "correctness": cand_runs[-1]["correctness"],
        "verdict": verdict,
        "reasons": reasons,
        "scorecard": {
            "paired_isolated_runs": n_pairs,
            "before_pairs": b_aggs,
            "after_pairs": c_aggs,
            "paired_delta_pct": {
                "ttft_pairs": paired_ttft_imp,
                "tpot_pairs": paired_tpot_imp,
                "vram_pairs": paired_vram_imp,
                "ttft_median_improve_pct": med_ttft,
                "tpot_median_improve_pct": med_tpot,
                "vram_median_improve_pct": med_vram,
                "tpot_worst_pair_improve_pct": worst_tpot,
                "ttft_worst_pair_improve_pct": worst_ttft,
                "vram_worst_increase_pct": worst_vram_inc,
                "rss_worst_increase_pct": worst_rss_inc,
            },
            "per_case": per_case,
        },
        "before_fact_sheet": b_fs,
        "after_fact_sheet": c_fs,
    }


@app.local_entrypoint()
def main(model_id: str = "Qwen/Qwen3-1.7B", force_rebuild: bool = False):
    res = bootstrap_sm89_volume.remote(model_id=model_id, force_rebuild=force_rebuild)
    out_path = Path("runs/modal_l4_bootstrap_manifest.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Modal L4 bootstrap manifest to {out_path}")
    print(json.dumps({k: v for k, v in res.items() if k != "defined_infiniops"}, indent=2, ensure_ascii=False))
