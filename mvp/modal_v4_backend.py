#!/usr/bin/env python3
"""
modal_v4_backend.py: Two-Loop BF16 GEMV R&D & Acceptance Backend on Modal NVIDIA L4 (SM 8.9).

Three-way consensus architecture (Opus 5.5 + Astra 6.3 + Gemini):
  - Isolated Dev Plane (NO oracle/ledger mounted, volumes={}):
      1. `roofline_diag_l4`: neutral hardware measurement of real Qwen3-1.7B BF16 GEMV
         shapes [N, K], cuBLAS latency, logical-bytes effective bandwidth vs 300 GB/s L4 peak.
      2. `bench_gemv_kernel_l4`: compiles ONLY pure CUDA device kernel source inside a
         frozen trusted harness (~3s nvcc), checks strict FP32-accum numerical accuracy
         on real + odd/random shapes, benchmarks with 64 MB L2 cache flush against cuBLAS.
  - Isolated Acceptance Plane (Volume mounted read-only for base/model, versioned oracle):
      3. `bootstrap_v4_bridge_and_probe`: builds `base_build_v4` once with a frozen 35-line
         trusted hook in `csrc/layers/linear/dense.hpp`, probes actual BF16 shapes/layout,
         compares original `enable_graph` False vs True separately, and checks noop overhead.
      4. `eval_v4_e2e_l4`: source-only handoff -> clean nvcc rebuild of trusted host wrapper
         + candidate device kernel into `/tmp/work_cand/agent_lib/libinfinilm_agent_gemv.so`,
         3x AB/BA interleaved isolated subprocesses with out-of-process oracle judge,
         `/proc/self/maps` + SHA256 + `torch.profiler` GPU kernel hit verification.

ALWAYS invoke with MODAL_PROFILE=modal2.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import modal

APP_NAME = "infinievo-v4-l4"
VOLUME_NAME = "infinievo-v3-cache"
VOL_MOUNT = "/vol"

# Reuse EXACT same image definition as modal_backend.py so Modal hits 100% image cache!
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

# ---------------------------------------------------------------------------
# Frozen Trusted Bridge injected ONCE into base_build_v4's dense.hpp
# ---------------------------------------------------------------------------
DENSE_BRIDGE_SNIPPET = r'''
// === INFINIEVO_V4_FROZEN_TRUSTED_BF16_GEMV_BRIDGE ===
#include <atomic>
#include <cstdlib>
#include <cstdio>
#include <dlfcn.h>
#include <mutex>
#include <unordered_map>

namespace infinilm::layers::linear::v4_bridge {
using TryBf16GemvFn = int (*)(const void* x, const void* w, void* y, int N, int K, float alpha, int layout_nk, void* stream);
using GetHitsFn = long long (*)();

struct BridgeState {
    void* handle = nullptr;
    TryBf16GemvFn try_fn = nullptr;
    GetHitsFn hits_fn = nullptr;
    bool log_shapes = false;
    std::mutex log_mu;
    std::unordered_map<std::string, long long> shape_counts;

    BridgeState() {
        const char* env_log = std::getenv("INFINILM_LOG_GEMV_SHAPES");
        log_shapes = (env_log && env_log[0] == '1');
        const char* so_path = std::getenv("INFINILM_AGENT_GEMV_SO");
        if (so_path && so_path[0] != '\0') {
            handle = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
            if (!handle) {
                std::fprintf(stderr, "[v4_bridge] dlopen failed for %s: %s\n", so_path, dlerror());
            } else {
                try_fn = reinterpret_cast<TryBf16GemvFn>(dlsym(handle, "infinilm_agent_bf16_gemv_try"));
                hits_fn = reinterpret_cast<GetHitsFn>(dlsym(handle, "infinilm_agent_bf16_gemv_hits"));
            }
        }
    }
    ~BridgeState() {
        if (log_shapes && !shape_counts.empty()) {
            std::fprintf(stderr, "V4_GEMV_SHAPES_BEGIN\n");
            for (const auto& kv : shape_counts) {
                std::fprintf(stderr, "V4_GEMV_SHAPE %s count=%lld\n", kv.first.c_str(), kv.second);
            }
            std::fprintf(stderr, "V4_GEMV_SHAPES_END\n");
        }
        if (hits_fn) {
            std::fprintf(stderr, "V4_AGENT_GEMV_HITS=%lld\n", hits_fn());
        }
    }
};

inline BridgeState& state() {
    static BridgeState s;
    return s;
}
} // namespace infinilm::layers::linear::v4_bridge
'''

DENSE_DISPATCH_HOOK = r'''    bool handled_by_v4_agent = false;
    {
        auto& br = infinilm::layers::linear::v4_bridge::state();
        if (rows == 1 && !runtime.isGraphRecording() &&
            device == infinilm::runtime::Device::Type::kNvidia &&
            dtype == infinilm::runtime::DataType::kBFloat16 &&
            input_view->dtype() == infinilm::runtime::DataType::kBFloat16 &&
            packed_weight->dtype() == infinilm::runtime::DataType::kBFloat16 &&
            input_view->is_contiguous() && output_view->is_contiguous()) {
            const int K = static_cast<int>(packed_weight->size(0));
            const int N = static_cast<int>(packed_weight->size(1));
            const auto& st = packed_weight->strides();
            int layout_nk = -1;
            if (st.size() == 2 && st[0] == 1 && st[1] == static_cast<ptrdiff_t>(K)) {
                layout_nk = 1; // physical row-major [N, K]
            } else if (st.size() == 2 && st[0] == static_cast<ptrdiff_t>(N) && st[1] == 1) {
                layout_nk = 0; // physical row-major [K, N]
            }
            if (br.log_shapes) {
                char buf[128];
                std::snprintf(buf, sizeof(buf), "N=%d K=%d layout_nk=%d alpha=%.2f bias=%d", N, K, layout_nk, alpha, bias.has_value() ? 1 : 0);
                std::lock_guard<std::mutex> lk(br.log_mu);
                br.shape_counts[buf] += 1;
            }
            if (br.try_fn && layout_nk >= 0) {
                handled_by_v4_agent = (br.try_fn(
                    static_cast<const void*>(input_view->data()),
                    static_cast<const void*>(packed_weight->data()),
                    const_cast<void*>(static_cast<const void*>(output_view->data())),
                    N, K, alpha, layout_nk, reinterpret_cast<void*>(runtime.stream())) == 1);
            }
        }
    }
    if (!handled_by_v4_agent) {
        infinilm::execution::submit<infini::ops::Gemm>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Gemm::DefaultConfig(device), input_view, packed_weight,
            std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{alpha},
            std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, output_view);
    }'''

# ---------------------------------------------------------------------------
# Frozen Trusted Host Wrapper for Candidate Pure Device Kernel (.cuh)
# Agent submits ONLY `device_source` containing `__global__ void agent_bf16_gemv_kernel(...)`
# plus bounded `launch_params`. Host launch, workspace, hit counter, and ABI are FROZEN!
# ---------------------------------------------------------------------------
FROZEN_HOST_WRAPPER_TEMPLATE = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <atomic>
#include <cstdint>
#include <mutex>

// Candidate pure CUDA device code (static-guarded: __global__/__device__ only)
#include "agent_device_kernel.cuh"

namespace {
std::atomic<long long> g_hits{0};

constexpr int kBlockX = __BLOCK_X__;
constexpr int kBlockY = __BLOCK_Y__;
constexpr int kGridMode = __GRID_MODE__;      // 0 = per_row (grid.x=N), 1 = rows_per_block (grid.x=ceil(N/RPB)), 2 = split_k (grid.x=ceil(N/RPB), grid.y=SPLIT_K, float* workspace)
constexpr int kRowsPerBlock = __ROWS_PER_BLOCK__;
constexpr int kSplitK = __SPLIT_K__;
constexpr int kSmemBytes = __SMEM_BYTES__;
constexpr int kMaxN = 262144;

#if __GRID_MODE__ == 2
__global__ void v4_trusted_splitk_reduce_to_bf16(
    const float* __restrict__ partial,
    __nv_bfloat16* __restrict__ y,
    int N,
    int split_k,
    float alpha) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < N) {
        float acc = 0.0f;
        for (int s = 0; s < split_k; ++s) {
            acc += partial[static_cast<size_t>(s) * N + n];
        }
        y[n] = __float2bfloat16(acc * alpha);
    }
}

float* get_trusted_splitk_workspace(size_t floats_needed) {
    static std::mutex mu;
    static float* ptr = nullptr;
    static size_t cap = 0;
    std::lock_guard<std::mutex> lk(mu);
    if (floats_needed > cap) {
        if (ptr) cudaFree(ptr);
        size_t alloc_floats = floats_needed < 4194304 ? 4194304 : floats_needed;
        if (cudaMalloc(&ptr, alloc_floats * sizeof(float)) != cudaSuccess) {
            ptr = nullptr;
            cap = 0;
            return nullptr;
        }
        cap = alloc_floats;
    }
    return ptr;
}
#endif
} // namespace

extern "C" int infinilm_agent_bf16_gemv_try(
    const void* x_ptr,
    const void* w_ptr,
    void* y_ptr,
    int N,
    int K,
    float alpha,
    int layout_nk,
    void* stream_ptr) {
    if (layout_nk != 1 || N <= 0 || K <= 0 || N > kMaxN) return 0;
    const auto* x = reinterpret_cast<const __nv_bfloat16*>(x_ptr);
    const auto* w = reinterpret_cast<const __nv_bfloat16*>(w_ptr);
    auto* y = reinterpret_cast<__nv_bfloat16*>(y_ptr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 block(kBlockX, kBlockY, 1);

#if __GRID_MODE__ == 0
    dim3 grid(N, 1, 1);
    agent_bf16_gemv_kernel<<<grid, block, kSmemBytes, stream>>>(x, w, y, N, K, alpha);
#elif __GRID_MODE__ == 1
    dim3 grid((N + kRowsPerBlock - 1) / kRowsPerBlock, 1, 1);
    agent_bf16_gemv_kernel<<<grid, block, kSmemBytes, stream>>>(x, w, y, N, K, alpha);
#elif __GRID_MODE__ == 2
    size_t need = static_cast<size_t>(kSplitK) * static_cast<size_t>(N);
    float* ws = get_trusted_splitk_workspace(need);
    if (!ws) return 0;
    dim3 grid((N + kRowsPerBlock - 1) / kRowsPerBlock, kSplitK, 1);
    agent_bf16_gemv_splitk_kernel<<<grid, block, kSmemBytes, stream>>>(x, w, ws, N, K, kSplitK);
    int rblock = 256;
    int rgrid = (N + rblock - 1) / rblock;
    v4_trusted_splitk_reduce_to_bf16<<<rgrid, rblock, 0, stream>>>(ws, y, N, kSplitK, alpha);
#endif
    if (cudaGetLastError() != cudaSuccess) return 0;
    g_hits.fetch_add(1, std::memory_order_relaxed);
    return 1;
}

extern "C" long long infinilm_agent_bf16_gemv_hits() {
    return g_hits.load(std::memory_order_relaxed);
}
'''

NOOP_SO_SOURCE = r'''
extern "C" int infinilm_agent_bf16_gemv_try(const void*, const void*, void*, int, int, float, int, void*) {
    return 0;
}
extern "C" long long infinilm_agent_bf16_gemv_hits() {
    return 0;
}
'''

# ---------------------------------------------------------------------------
# Pure Device Kernel Static Guard (runs BOTH in dev plane and acceptance plane)
# ---------------------------------------------------------------------------
FORBIDDEN_DEVICE_PATTERNS = [
    (r"\bextern\s+\"C\"", "forbidden extern C host linkage in device source"),
    (r"\b(system|popen|dlopen|dlsym|execv|execvp|fopen|open|socket|getenv|setenv)\s*\(", "forbidden POSIX/IO/env call"),
    (r"\bcuda(Malloc|Free|Memcpy|Memset|Stream|Event|DeviceSynchronize|GetLastError|LaunchKernel)\b", "forbidden host CUDA runtime API inside device source"),
    (r"\bcu(Ctx|Module|Mem|Stream|Launch)\w*\b", "forbidden CUDA driver API"),
    (r"\b__host__\b", "forbidden __host__ function in pure device kernel source"),
    (r"\b(__nv_fp8|__nv_fp8x2|__nv_fp8x4|__nv_fp4|fp8|FP8|int8_t|INT8|int4|INT4|tf32|TF32|mma\.sync\.aligned\.m16n8k8\.row\.col\.f32\.tf32)\b", "forbidden precision downgrade / quantization / TF32"),
    (r"\b(infinilm_agent_bf16_gemv_try|infinilm_agent_bf16_gemv_hits|v4_trusted_splitk_reduce_to_bf16)\b", "forbidden redefinition of trusted host symbols"),
    (r"#\s*include\s*[<\"](?!cuda_bf16\.h|cuda_fp16\.h|stdint\.h|cstdint|cooperative_groups\.h)", "disallowed #include header in pure device source"),
]


def validate_device_kernel_source(source: str, launch_params: dict) -> tuple[bool, list, dict]:
    errors = []
    if not isinstance(source, str) or not source.strip():
        return False, ["Empty device kernel source"], {}
    if len(source.encode("utf-8")) > 24000:
        errors.append("Device kernel source exceeds 24000 byte limit")
    if len(source.splitlines()) > 500:
        errors.append("Device kernel source exceeds 500 line limit")
    for pat, desc in FORBIDDEN_DEVICE_PATTERNS:
        if re.search(pat, source):
            errors.append(f"Static guard blocked device source ({desc})")

    if not isinstance(launch_params, dict):
        return False, ["launch_params must be a dict"], {}
    grid_mode_str = str(launch_params.get("grid_mode", "per_row"))
    mode_map = {"per_row": 0, "rows_per_block": 1, "split_k": 2}
    if grid_mode_str not in mode_map:
        errors.append(f"Invalid grid_mode '{grid_mode_str}'; allowed: per_row, rows_per_block, split_k")
        grid_mode = 0
    else:
        grid_mode = mode_map[grid_mode_str]

    if grid_mode in (0, 1) and "agent_bf16_gemv_kernel" not in source:
        errors.append("Missing required __global__ void agent_bf16_gemv_kernel(...) definition")
    if grid_mode == 2 and "agent_bf16_gemv_splitk_kernel" not in source:
        errors.append("Missing required __global__ void agent_bf16_gemv_splitk_kernel(...) definition")
    if "__global__" not in source:
        errors.append("Device source must define a __global__ CUDA kernel")

    try:
        block_x = int(launch_params.get("block_x", 128))
        block_y = int(launch_params.get("block_y", 1))
        rows_per_block = int(launch_params.get("rows_per_block", 1))
        split_k = int(launch_params.get("split_k", 1))
        smem_bytes = int(launch_params.get("smem_bytes", 0))
    except Exception as e:
        return False, [f"Invalid numeric launch_params: {e}"], {}

    if not (1 <= block_x <= 1024 and 1 <= block_y <= 32 and block_x * block_y <= 1024):
        errors.append(f"Invalid block dims ({block_x}, {block_y})")
    if not (1 <= rows_per_block <= 32):
        errors.append(f"rows_per_block={rows_per_block} out of range [1, 32]")
    if not (1 <= split_k <= 16):
        errors.append(f"split_k={split_k} out of range [1, 16]")
    if grid_mode != 2 and split_k != 1:
        errors.append("split_k must be 1 unless grid_mode=='split_k'")
    if not (0 <= smem_bytes <= 49152):
        errors.append(f"smem_bytes={smem_bytes} out of range [0, 49152]")

    clean_params = {
        "grid_mode": grid_mode_str,
        "grid_mode_id": grid_mode,
        "block_x": block_x,
        "block_y": block_y,
        "rows_per_block": rows_per_block,
        "split_k": split_k,
        "smem_bytes": smem_bytes,
    }
    return len(errors) == 0, errors, clean_params


def _strip_allowed_includes(src: str) -> str:
    """Remove whitelisted system #include lines before placing variant inside namespace v{i}."""
    return re.sub(r"(?m)^\s*#\s*include\s*[<\"](?:cuda_bf16\.h|cuda_fp16\.h|stdint\.h|cstdint|cooperative_groups\.h)[>\"]\s*$", "", src)


def validate_kernel_variants(
    device_source: str | None = None,
    launch_params: dict | None = None,
    variants: list | None = None,
    max_variants: int = 3,
) -> tuple[bool, list, list]:
    """Validate 1..max_variants pure CUDA device kernel variants with optional (N, K) shape dispatch."""
    if variants is None:
        raw_list = [{"name": "v0", "shapes": "all", "device_source": device_source or "", "launch_params": launch_params or {}}]
    else:
        if not isinstance(variants, list) or not (1 <= len(variants) <= max_variants):
            return False, [f"variants must be a list of 1..{max_variants} items"], []
        raw_list = variants

    errors = []
    clean_variants = []
    seen_shapes = set()
    has_match_all = False

    for idx, v in enumerate(raw_list):
        if not isinstance(v, dict):
            errors.append(f"variant[{idx}] must be an object")
            continue
        vname = str(v.get("name", f"v{idx}")).strip()
        if not re.match(r"^[A-Za-z0-9_]{1,32}$", vname):
            errors.append(f"variant[{idx}] invalid name '{vname}'")
        vsrc = v.get("device_source", "")
        vlp = v.get("launch_params", {})
        ok_v, errs_v, clean_p = validate_device_kernel_source(vsrc, vlp)
        if not ok_v:
            errors.extend([f"variant[{idx}]({vname}): {e}" for e in errs_v])
            continue
        raw_shapes = v.get("shapes", "all")
        if raw_shapes == "all" or raw_shapes is None:
            if has_match_all and len(raw_list) > 1:
                errors.append(f"variant[{idx}]({vname}): duplicate match-all variant")
            has_match_all = True
            clean_shapes = "all"
        elif isinstance(raw_shapes, list) and len(raw_shapes) > 0:
            clean_shapes = []
            for sp in raw_shapes:
                if not (isinstance(sp, (list, tuple)) and len(sp) == 2):
                    errors.append(f"variant[{idx}]({vname}): invalid shape entry {sp}; expected [N, K]")
                    continue
                try:
                    sn, sk = int(sp[0]), int(sp[1])
                except Exception:
                    errors.append(f"variant[{idx}]({vname}): non-integer shape {sp}")
                    continue
                if sn <= 0 or sk <= 0:
                    errors.append(f"variant[{idx}]({vname}): non-positive shape [{sn}, {sk}]")
                    continue
                if (sn, sk) in seen_shapes:
                    errors.append(f"variant[{idx}]({vname}): overlapping shape [{sn}, {sk}] across variants")
                    continue
                seen_shapes.add((sn, sk))
                clean_shapes.append([sn, sk])
        else:
            errors.append(f"variant[{idx}]({vname}): shapes must be 'all' or non-empty [[N, K], ...]")
            clean_shapes = []

        clean_variants.append({
            "name": vname,
            "shapes": clean_shapes,
            "device_source": vsrc,
            "launch_params": clean_p,
        })

    return len(errors) == 0, errors, clean_variants


def canonical_bundle_sha256(clean_variants: list) -> str:
    if len(clean_variants) == 1 and clean_variants[0].get("shapes") == "all":
        return hashlib.sha256(clean_variants[0]["device_source"].encode("utf-8")).hexdigest()
    payload = [
        {"name": v["name"], "shapes": v["shapes"], "launch_params": v["launch_params"], "device_source": v["device_source"]}
        for v in clean_variants
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _compile_trusted_gemv_variants_so(build_dir: Path, clean_variants: list) -> tuple[bool, Path | None, str]:
    build_dir.mkdir(parents=True, exist_ok=True)
    need_splitk = any(v["launch_params"]["grid_mode_id"] == 2 for v in clean_variants)
    need_cg = any("cooperative_groups" in v["device_source"] for v in clean_variants)
    need_fp16 = any("cuda_fp16.h" in v["device_source"] for v in clean_variants)

    header_lines = [
        "#include <cuda_runtime.h>",
        "#include <cuda_bf16.h>",
        "#include <atomic>",
        "#include <cstdint>",
        "#include <mutex>",
    ]
    if need_fp16:
        header_lines.append("#include <cuda_fp16.h>")
    if need_cg:
        header_lines.append("#include <cooperative_groups.h>")

    ns_blocks = []
    for i, v in enumerate(clean_variants):
        cuh_name = f"agent_device_variant_{i}.cuh"
        (build_dir / cuh_name).write_text(_strip_allowed_includes(v["device_source"]), encoding="utf-8")
        ns_blocks.append(f'namespace v{i} {{\n#include "{cuh_name}"\n}} // namespace v{i}')

    splitk_helper = ""
    if need_splitk:
        splitk_helper = r'''
__global__ void v4_trusted_splitk_reduce_to_bf16(
    const float* __restrict__ partial,
    __nv_bfloat16* __restrict__ y,
    int N,
    int split_k,
    float alpha) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < N) {
        float acc = 0.0f;
        for (int s = 0; s < split_k; ++s) {
            acc += partial[static_cast<size_t>(s) * N + n];
        }
        y[n] = __float2bfloat16(acc * alpha);
    }
}

float* get_trusted_splitk_workspace(size_t floats_needed) {
    static std::mutex mu;
    static float* ptr = nullptr;
    static size_t cap = 0;
    std::lock_guard<std::mutex> lk(mu);
    if (floats_needed > cap) {
        if (ptr) cudaFree(ptr);
        size_t alloc_floats = floats_needed < 4194304 ? 4194304 : floats_needed;
        if (cudaMalloc(&ptr, alloc_floats * sizeof(float)) != cudaSuccess) {
            ptr = nullptr;
            cap = 0;
            return nullptr;
        }
        cap = alloc_floats;
    }
    return ptr;
}
'''

    launch_cases = []
    dispatch_checks = []
    # Check explicit shape-specific variants first, then any match-all fallback variant
    ordered_ids = [i for i, v in enumerate(clean_variants) if v["shapes"] != "all"] + [i for i, v in enumerate(clean_variants) if v["shapes"] == "all"]
    for i, v in enumerate(clean_variants):
        lp = v["launch_params"]
        gm = lp["grid_mode_id"]
        bx, by, rpb, sk, smem = lp["block_x"], lp["block_y"], lp["rows_per_block"], lp["split_k"], lp["smem_bytes"]
        if gm == 0:
            body = f"""
        dim3 block({bx}, {by}, 1);
        dim3 grid(N, 1, 1);
        v{i}::agent_bf16_gemv_kernel<<<grid, block, {smem}, stream>>>(x, w, y, N, K, alpha);
        if (cudaGetLastError() != cudaSuccess) return 0;
        g_hits.fetch_add(1, std::memory_order_relaxed);
        return 1;"""
        elif gm == 1:
            body = f"""
        dim3 block({bx}, {by}, 1);
        dim3 grid((N + {rpb} - 1) / {rpb}, 1, 1);
        v{i}::agent_bf16_gemv_kernel<<<grid, block, {smem}, stream>>>(x, w, y, N, K, alpha);
        if (cudaGetLastError() != cudaSuccess) return 0;
        g_hits.fetch_add(1, std::memory_order_relaxed);
        return 1;"""
        else:
            body = f"""
        size_t need = static_cast<size_t>({sk}) * static_cast<size_t>(N);
        float* ws = get_trusted_splitk_workspace(need);
        if (!ws) return 0;
        dim3 block({bx}, {by}, 1);
        dim3 grid((N + {rpb} - 1) / {rpb}, {sk}, 1);
        v{i}::agent_bf16_gemv_splitk_kernel<<<grid, block, {smem}, stream>>>(x, w, ws, N, K, {sk});
        int rblock = 256;
        int rgrid = (N + rblock - 1) / rblock;
        v4_trusted_splitk_reduce_to_bf16<<<rgrid, rblock, 0, stream>>>(ws, y, N, {sk}, alpha);
        if (cudaGetLastError() != cudaSuccess) return 0;
        g_hits.fetch_add(1, std::memory_order_relaxed);
        return 1;"""
        launch_cases.append(f"    case {i}: {{{body}\n    }}")

    for i in ordered_ids:
        v = clean_variants[i]
        if v["shapes"] == "all":
            dispatch_checks.append(f"    return launch_variant({i}, x, w, y, N, K, alpha, stream);")
        else:
            cond = " || ".join(f"(N == {sn} && K == {sk})" for sn, sk in v["shapes"])
            dispatch_checks.append(f"    if ({cond}) return launch_variant({i}, x, w, y, N, K, alpha, stream);")

    wrapper_src = "\n".join(header_lines) + "\n\n" + "\n\n".join(ns_blocks) + f"""

namespace {{
std::atomic<long long> g_hits{{0}};
constexpr int kMaxN = 262144;
{splitk_helper}

int launch_variant(
    int vid,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int N,
    int K,
    float alpha,
    cudaStream_t stream) {{
    switch (vid) {{
{chr(10).join(launch_cases)}
    default:
        return 0;
    }}
}}
}} // namespace

extern "C" int infinilm_agent_bf16_gemv_try_variant(
    int vid,
    const void* x_ptr,
    const void* w_ptr,
    void* y_ptr,
    int N,
    int K,
    float alpha,
    int layout_nk,
    void* stream_ptr) {{
    if (layout_nk != 1 || N <= 0 || K <= 0 || N > kMaxN) return 0;
    return launch_variant(
        vid,
        reinterpret_cast<const __nv_bfloat16*>(x_ptr),
        reinterpret_cast<const __nv_bfloat16*>(w_ptr),
        reinterpret_cast<__nv_bfloat16*>(y_ptr),
        N, K, alpha,
        reinterpret_cast<cudaStream_t>(stream_ptr));
}}

extern "C" int infinilm_agent_bf16_gemv_try(
    const void* x_ptr,
    const void* w_ptr,
    void* y_ptr,
    int N,
    int K,
    float alpha,
    int layout_nk,
    void* stream_ptr) {{
    if (layout_nk != 1 || N <= 0 || K <= 0 || N > kMaxN) return 0;
    const auto* x = reinterpret_cast<const __nv_bfloat16*>(x_ptr);
    const auto* w = reinterpret_cast<const __nv_bfloat16*>(w_ptr);
    auto* y = reinterpret_cast<__nv_bfloat16*>(y_ptr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
{chr(10).join(dispatch_checks)}
    return 0;
}}

extern "C" long long infinilm_agent_bf16_gemv_hits() {{
    return g_hits.load(std::memory_order_relaxed);
}}
"""
    wrapper_cu = build_dir / "agent_gemv_host_wrapper.cu"
    wrapper_cu.write_text(wrapper_src, encoding="utf-8")
    out_so = build_dir / "libinfinilm_agent_gemv.so"
    cmd = [
        "/usr/local/cuda/bin/nvcc",
        "-O3",
        "-arch=sm_89",
        "-std=c++17",
        "--shared",
        "-Xcompiler", "-fPIC",
        "-I", str(build_dir),
        str(wrapper_cu),
        "-o", str(out_so),
    ]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90)
    if p.returncode != 0 or not out_so.exists():
        return False, None, (p.stdout or "")[-3000:]
    return True, out_so, (p.stdout or "")[-1000:]


def _compile_trusted_gemv_so(build_dir: Path, device_source: str, clean_params: dict) -> tuple[bool, Path | None, str]:
    return _compile_trusted_gemv_variants_so(
        build_dir,
        [{"name": "v0", "shapes": "all", "device_source": device_source, "launch_params": clean_params}],
    )


def _measure_stream_and_seq113_l4(torch_mod, shapes: list, fn=None, stream_ptr=None) -> dict:
    """
    Neutral hardware sustained-bandwidth probe (STREAM copy/read on 256 MB BF16) +
    continuous 113-call real-decode GEMV sequence (28 layers x 4 + lm_head, ~3.443 GB distinct
    weights, NO artificial per-call L2 flush or per-call sync).
    """
    import ctypes

    # 1. Same-GPU STREAM sustained bandwidth probe (256 MB BF16 = 134,217,728 elements)
    n_el = 128 * 1024 * 1024
    src_buf = torch_mod.randn(n_el, dtype=torch_mod.bfloat16, device="cuda")
    dst_buf = torch_mod.empty_like(src_buf)
    for _ in range(5):
        dst_buf.copy_(src_buf)
    torch_mod.cuda.synchronize()
    copy_ms = []
    for _ in range(15):
        s_ev, e_ev = torch_mod.cuda.Event(enable_timing=True), torch_mod.cuda.Event(enable_timing=True)
        s_ev.record(); dst_buf.copy_(src_buf); e_ev.record()
        torch_mod.cuda.synchronize()
        copy_ms.append(s_ev.elapsed_time(e_ev))
    med_copy_ms = statistics.median(copy_ms)
    stream_copy_bw_gbs = round((n_el * 2 * 2) / (med_copy_ms * 1e-3) / 1e9, 2)
    del src_buf, dst_buf
    torch_mod.cuda.empty_cache()

    # Optional nvidia-smi clock/power snapshot
    gpu_telem = {}
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=5,
        )
        if smi.returncode == 0 and smi.stdout.strip():
            parts = [x.strip() for x in smi.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 5:
                gpu_telem = {
                    "sm_clock_mhz": parts[0],
                    "mem_clock_mhz": parts[1],
                    "power_draw_w": parts[2],
                    "power_limit_w": parts[3],
                    "temp_c": parts[4],
                }
    except Exception:
        pass

    # 2. Continuous 113-call realistic decode sequence (~3.443 GB distinct BF16 weight tensors)
    torch_mod.manual_seed(77)
    by_name = {s["name"]: s for s in shapes}
    layer_order = [n for n in ("qkv_proj", "o_proj", "gate_up_proj", "down_proj") if n in by_name]
    seq_entries = []
    x_by_k = {}
    y_by_n = {}
    total_bytes = 0

    n_layers = int(by_name[layer_order[0]]["calls_per_tok"]) if layer_order else 0
    for _l in range(n_layers):
        for nm in layer_order:
            s = by_name[nm]
            N, K = int(s["N"]), int(s["K"])
            if K not in x_by_k:
                x_by_k[K] = torch_mod.randn((1, K), dtype=torch_mod.bfloat16, device="cuda")
            if N not in y_by_n:
                y_by_n[N] = torch_mod.empty((1, N), dtype=torch_mod.bfloat16, device="cuda")
            w = torch_mod.empty((N, K), dtype=torch_mod.bfloat16, device="cuda").uniform_(-0.05, 0.05)
            seq_entries.append((nm, N, K, x_by_k[K], w, w.t(), y_by_n[N]))
            total_bytes += (N * K + K + N) * 2
    for s in shapes:
        if s["name"] not in layer_order:
            N, K, calls = int(s["N"]), int(s["K"]), int(s["calls_per_tok"])
            if K not in x_by_k:
                x_by_k[K] = torch_mod.randn((1, K), dtype=torch_mod.bfloat16, device="cuda")
            if N not in y_by_n:
                y_by_n[N] = torch_mod.empty((1, N), dtype=torch_mod.bfloat16, device="cuda")
            for _ in range(calls):
                w = torch_mod.empty((N, K), dtype=torch_mod.bfloat16, device="cuda").uniform_(-0.05, 0.05)
                seq_entries.append((s["name"], N, K, x_by_k[K], w, w.t(), y_by_n[N]))
                total_bytes += (N * K + K + N) * 2

    def _run_cublas_seq():
        for _nm, _N, _K, x, _w, w_t, _y in seq_entries:
            _ = torch_mod.matmul(x, w_t)

    def _run_cand_seq():
        handled = 0
        for _nm, N, K, x, w, w_t, y in seq_entries:
            rc = fn(ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(w.data_ptr()), ctypes.c_void_p(y.data_ptr()), N, K, 1.0, 1, stream_ptr)
            if rc == 1:
                handled += 1
            else:
                _ = torch_mod.matmul(x, w_t)
        return handled

    for _ in range(3):
        _run_cublas_seq()
        if fn is not None:
            _run_cand_seq()
    torch_mod.cuda.synchronize()

    cublas_ms_list, cand_ms_list = [], []
    cand_handled_calls = 0
    for it in range(10):
        if fn is None:
            s1, e1 = torch_mod.cuda.Event(enable_timing=True), torch_mod.cuda.Event(enable_timing=True)
            s1.record(); _run_cublas_seq(); e1.record()
            torch_mod.cuda.synchronize()
            cublas_ms_list.append(s1.elapsed_time(e1))
        else:
            if it % 2 == 0:
                s1, e1 = torch_mod.cuda.Event(enable_timing=True), torch_mod.cuda.Event(enable_timing=True)
                s1.record(); _run_cublas_seq(); e1.record()
                s2, e2 = torch_mod.cuda.Event(enable_timing=True), torch_mod.cuda.Event(enable_timing=True)
                s2.record(); cand_handled_calls = _run_cand_seq(); e2.record()
            else:
                s2, e2 = torch_mod.cuda.Event(enable_timing=True), torch_mod.cuda.Event(enable_timing=True)
                s2.record(); cand_handled_calls = _run_cand_seq(); e2.record()
                s1, e1 = torch_mod.cuda.Event(enable_timing=True), torch_mod.cuda.Event(enable_timing=True)
                s1.record(); _run_cublas_seq(); e1.record()
            torch_mod.cuda.synchronize()
            cublas_ms_list.append(s1.elapsed_time(e1))
            cand_ms_list.append(s2.elapsed_time(e2))

    med_cublas_ms = round(statistics.median(cublas_ms_list), 3)
    cublas_bw = round((total_bytes / (med_cublas_ms * 1e-3)) / 1e9, 2)
    out = {
        "stream_copy_bw_gbs": stream_copy_bw_gbs,
        "gpu_telemetry": gpu_telem,
        "seq_calls": len(seq_entries),
        "seq_total_bytes_gb": round(total_bytes / 1e9, 3),
        "seq_cublas_ms_per_tok": med_cublas_ms,
        "seq_cublas_bw_gbs": cublas_bw,
        "seq_cublas_pct_of_stream_bw": round(100.0 * cublas_bw / max(stream_copy_bw_gbs, 1e-6), 2),
    }
    if fn is not None and cand_ms_list:
        med_cand_ms = round(statistics.median(cand_ms_list), 3)
        cand_bw = round((total_bytes / (med_cand_ms * 1e-3)) / 1e9, 2)
        out.update({
            "seq_cand_ms_per_tok": med_cand_ms,
            "seq_cand_bw_gbs": cand_bw,
            "seq_cand_pct_of_stream_bw": round(100.0 * cand_bw / max(stream_copy_bw_gbs, 1e-6), 2),
            "seq_speedup": round(med_cublas_ms / max(med_cand_ms, 1e-6), 4),
            "seq_saved_ms_per_tok": round(med_cublas_ms - med_cand_ms, 3),
            "seq_cand_handled_calls": cand_handled_calls,
            "seq_cublas_fallback_calls": len(seq_entries) - cand_handled_calls,
        })
    del seq_entries, x_by_k, y_by_n
    torch_mod.cuda.empty_cache()
    return out


# Default Qwen3-1.7B BF16 decode GEMV shapes (verified dynamically against config.json in Step 1!)
QWEN3_17B_DEFAULT_SHAPES = [
    {"name": "qkv_proj", "N": 4096, "K": 2048, "calls_per_tok": 28},
    {"name": "o_proj", "N": 2048, "K": 2048, "calls_per_tok": 28},
    {"name": "gate_up_proj", "N": 12288, "K": 2048, "calls_per_tok": 28},
    {"name": "down_proj", "N": 2048, "K": 6144, "calls_per_tok": 28},
    {"name": "lm_head", "N": 151936, "K": 2048, "calls_per_tok": 1},
]


# ===========================================================================
# DEV PLANE FUNCTION 1: Neutral Roofline Diagnostic (NO oracle/ledger!)
# ===========================================================================
@app.function(image=image, gpu="L4", cpu=4, memory=16384, timeout=300)
def roofline_diag_l4(shapes: list | None = None, peak_hbm_bw_gbs: float = 300.0) -> dict:
    """Neutral hardware roofline measurement of BF16 GEMV (y = x @ W^T, W=[N,K] row-major) with 64MB L2 flush."""
    import torch

    shapes = shapes or QWEN3_17B_DEFAULT_SHAPES
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    l2_flush = torch.empty(32 * 1024 * 1024, dtype=torch.bfloat16, device="cuda")  # 64 MB > 48 MB L4 L2

    rows = []
    total_ms_per_tok = 0.0
    for s in shapes:
        N, K = int(s["N"]), int(s["K"])
        calls = int(s["calls_per_tok"])
        torch.manual_seed(42)
        x = torch.randn((1, K), dtype=torch.bfloat16, device="cuda")
        w = torch.randn((N, K), dtype=torch.bfloat16, device="cuda")
        w_t = w.t()  # logical [K, N], physical row-major [N, K] (identical to InfiniLM dense_projection!)

        for _ in range(15):
            _ = torch.matmul(x, w_t)
        torch.cuda.synchronize()

        times_us = []
        for _ in range(40):
            l2_flush.zero_()
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            _ = torch.matmul(x, w_t)
            e_ev.record()
            torch.cuda.synchronize()
            times_us.append(s_ev.elapsed_time(e_ev) * 1000.0)

        med_us = round(statistics.median(times_us), 2)
        logical_bytes = (N * K + K + N) * 2  # BF16 read W + read x + write y
        eff_bw_gbs = round((logical_bytes / (med_us * 1e-6)) / 1e9, 2)
        pct_peak = round(100.0 * eff_bw_gbs / peak_hbm_bw_gbs, 2)
        ms_tok = round(med_us * calls / 1000.0, 3)
        total_ms_per_tok += ms_tok
        rows.append({
            "name": s["name"],
            "N": N,
            "K": K,
            "calls_per_tok": calls,
            "logical_bytes_mb": round(logical_bytes / 1e6, 2),
            "cublas_med_us": med_us,
            "effective_bw_gbs": eff_bw_gbs,
            "pct_of_peak_bw": pct_peak,
            "est_ms_per_tok": ms_tok,
        })

    for r in rows:
        r["share_of_gemv_time_pct"] = round(100.0 * r["est_ms_per_tok"] / max(total_ms_per_tok, 1e-6), 2)

    return {
        "ok": True,
        "gpu_name": gpu_name,
        "cuda_arch": f"{cc[0]}{cc[1]}",
        "peak_hbm_bw_gbs": peak_hbm_bw_gbs,
        "l2_flush_mb": 64,
        "dtype": "bfloat16",
        "weight_layout": "row_major_NK (W[n * K + k], stride=(1, K) as transposed [K, N])",
        "total_gemv_est_ms_per_tok": round(total_ms_per_tok, 3),
        "weighted_effective_bw_gbs": round(
            sum((r["N"] * r["K"] + r["K"] + r["N"]) * 2 * r["calls_per_tok"] for r in rows)
            / max(total_ms_per_tok * 1e-3, 1e-9) / 1e9,
            2,
        ),
        "shapes": rows,
    }


# ===========================================================================
# DEV PLANE FUNCTION 2: Fast Inner-Loop Kernel Compile + UT + Microbench (volumes={})
# ===========================================================================
@app.function(image=image, gpu="L4", cpu=4, memory=16384, timeout=300)
def bench_gemv_kernel_l4(
    device_source: str = "",
    launch_params: dict | None = None,
    shapes: list | None = None,
    peak_hbm_bw_gbs: float = 300.0,
    variants: list | None = None,
) -> dict:
    """
    Isolated Dev Plane inner-loop tool (NO oracle, NO ledger, NO volume mounted).
    1. Static-guards 1..3 pure device kernel variants & bounded launch_params.
    2. Compiles device kernel(s) + frozen trusted shape-dispatch host wrapper via nvcc (~3s).
    3. Verifies strict FP32-accum numerical accuracy on EVERY variant (real + odd/edge shapes).
    4. Benchmarks against cuBLAS BF16 on BOTH:
       (a) Per-shape 64 MB L2-flushed diagnostic (auto-fallback to cuBLAS on unmatched shapes)
       (b) Continuous 113-call realistic decode sequence (~3.443 GB distinct weights) + same-GPU STREAM probe.
    """
    import ctypes
    import torch

    t0 = time.time()
    ok_g, g_errs, clean_vars = validate_kernel_variants(
        device_source=device_source,
        launch_params=launch_params,
        variants=variants,
    )
    if not ok_g:
        return {"ok": False, "stage": "static_guard", "errors": g_errs, "elapsed_s": round(time.time() - t0, 2)}

    bdir = Path(f"/tmp/inner_bench_{os.getpid()}_{int(time.time()*1000)}")
    t_c0 = time.time()
    ok_c, so_path, c_log = _compile_trusted_gemv_variants_so(bdir, clean_vars)
    compile_s = round(time.time() - t_c0, 2)
    if not ok_c or so_path is None:
        shutil.rmtree(bdir, ignore_errors=True)
        return {"ok": False, "stage": "nvcc_compile", "compile_s": compile_s, "errors": [c_log], "elapsed_s": round(time.time() - t0, 2)}

    try:
        lib = ctypes.CDLL(str(so_path))
        fn = lib.infinilm_agent_bf16_gemv_try
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        fn_var = lib.infinilm_agent_bf16_gemv_try_variant
        fn_var.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
        fn_var.restype = ctypes.c_int
        hits_fn = lib.infinilm_agent_bf16_gemv_hits
        hits_fn.restype = ctypes.c_longlong

        shapes = shapes or QWEN3_17B_DEFAULT_SHAPES
        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

        # 1. Strict FP32-accum numerical unit tests on EVERY variant (odd tails + alpha=0.5 + matched shapes)
        base_odd_cases = [
            ("odd_17x128", 17, 128, 1.0),
            ("odd_513x1024", 513, 1024, 1.0),
            ("alpha_half_2048x2048", 2048, 2048, 0.5),
            ("odd_k_256x131", 256, 131, 1.0),
        ]
        ut_errors = []
        max_abs_all = 0.0
        max_rel_l2_all = 0.0

        def _check_ut(label, call_fn, N, K, alpha):
            nonlocal max_abs_all, max_rel_l2_all
            torch.manual_seed(1234 + N + K)
            x = torch.randn((1, K), dtype=torch.bfloat16, device="cuda") * 0.5
            w = torch.randn((N, K), dtype=torch.bfloat16, device="cuda") * 0.05
            y = torch.full((1, N), float("nan"), dtype=torch.bfloat16, device="cuda")
            rc = call_fn(x, w, y, N, K, float(alpha))
            torch.cuda.synchronize()
            if rc != 1:
                ut_errors.append(f"{label}: launcher returned {rc}")
                return
            if not torch.isfinite(y).all():
                ut_errors.append(f"{label}: output contains NaN/Inf")
                return
            ref_fp32 = alpha * torch.matmul(x.float(), w.float().t())
            ref_bf16 = ref_fp32.to(torch.bfloat16)
            diff = (y.float() - ref_bf16.float()).abs()
            max_abs = float(diff.max().item())
            rel_l2 = float(torch.linalg.norm(y.float() - ref_fp32) / torch.linalg.norm(ref_fp32).clamp_min(1e-6))
            max_abs_all = max(max_abs_all, max_abs)
            max_rel_l2_all = max(max_rel_l2_all, rel_l2)
            if max_abs > 0.0625 or rel_l2 > 0.005:
                ut_errors.append(f"{label}: numerical error too large (max_abs={max_abs:.5f}, rel_l2={rel_l2:.5f})")

        for vid, v in enumerate(clean_vars):
            for cname, N, K, alpha in base_odd_cases:
                _check_ut(
                    f"{v['name']}/{cname}",
                    lambda x, w, y, N, K, a, _vid=vid: fn_var(_vid, ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(w.data_ptr()), ctypes.c_void_p(y.data_ptr()), N, K, a, 1, stream_ptr),
                    N, K, alpha,
                )
        for s in shapes:
            N, K = int(s["N"]), int(s["K"])
            # Probe dispatcher: only run numerical check if dispatcher handles (N, K) (otherwise cuBLAS fallback)
            torch.manual_seed(1234 + N + K)
            x = torch.randn((1, K), dtype=torch.bfloat16, device="cuda") * 0.5
            w = torch.randn((N, K), dtype=torch.bfloat16, device="cuda") * 0.05
            y = torch.full((1, N), float("nan"), dtype=torch.bfloat16, device="cuda")
            rc = fn(ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(w.data_ptr()), ctypes.c_void_p(y.data_ptr()), N, K, 1.0, 1, stream_ptr)
            torch.cuda.synchronize()
            if rc == 1:
                if not torch.isfinite(y).all():
                    ut_errors.append(f"{s['name']}: output contains NaN/Inf")
                else:
                    ref_fp32 = torch.matmul(x.float(), w.float().t())
                    ref_bf16 = ref_fp32.to(torch.bfloat16)
                    max_abs = float((y.float() - ref_bf16.float()).abs().max().item())
                    rel_l2 = float(torch.linalg.norm(y.float() - ref_fp32) / torch.linalg.norm(ref_fp32).clamp_min(1e-6))
                    max_abs_all = max(max_abs_all, max_abs)
                    max_rel_l2_all = max(max_rel_l2_all, rel_l2)
                    if max_abs > 0.0625 or rel_l2 > 0.005:
                        ut_errors.append(f"{s['name']}: numerical error too large (max_abs={max_abs:.5f}, rel_l2={rel_l2:.5f})")

        if ut_errors:
            return {
                "ok": False,
                "stage": "unit_test",
                "compile_s": compile_s,
                "max_abs_err": round(max_abs_all, 6),
                "max_rel_l2_err": round(max_rel_l2_all, 6),
                "errors": ut_errors[:8],
                "elapsed_s": round(time.time() - t0, 2),
            }

        # 2a. Per-shape 64 MB L2-flushed diagnostic (unmatched shapes report handled=False / 1.0x fallback)
        l2_flush = torch.empty(32 * 1024 * 1024, dtype=torch.bfloat16, device="cuda")  # 64 MB
        per_shape = []
        tot_cublas_ms = 0.0
        tot_cand_ms = 0.0
        handled_shape_count = 0

        for s in shapes:
            N, K, calls = int(s["N"]), int(s["K"]), int(s["calls_per_tok"])
            torch.manual_seed(42)
            x = torch.randn((1, K), dtype=torch.bfloat16, device="cuda")
            w = torch.randn((N, K), dtype=torch.bfloat16, device="cuda")
            w_t = w.t()
            y = torch.empty((1, N), dtype=torch.bfloat16, device="cuda")

            rc_probe = fn(ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(w.data_ptr()), ctypes.c_void_p(y.data_ptr()), N, K, 1.0, 1, stream_ptr)
            torch.cuda.synchronize()
            is_handled = (rc_probe == 1)
            if is_handled:
                handled_shape_count += 1

            for _ in range(10):
                _ = torch.matmul(x, w_t)
                if is_handled:
                    fn(ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(w.data_ptr()), ctypes.c_void_p(y.data_ptr()), N, K, 1.0, 1, stream_ptr)
            torch.cuda.synchronize()

            ref_times, cand_times = [], []
            for it in range(24):
                if not is_handled:
                    l2_flush.zero_()
                    s1, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s1.record(); _ = torch.matmul(x, w_t); e1.record()
                    torch.cuda.synchronize()
                    t_us = s1.elapsed_time(e1) * 1000.0
                    ref_times.append(t_us)
                    cand_times.append(t_us)
                    continue
                if it % 2 == 0:
                    l2_flush.zero_()
                    s1, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s1.record(); _ = torch.matmul(x, w_t); e1.record()
                    l2_flush.zero_()
                    s2, e2 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s2.record()
                    fn(ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(w.data_ptr()), ctypes.c_void_p(y.data_ptr()), N, K, 1.0, 1, stream_ptr)
                    e2.record()
                else:
                    l2_flush.zero_()
                    s2, e2 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s2.record()
                    fn(ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(w.data_ptr()), ctypes.c_void_p(y.data_ptr()), N, K, 1.0, 1, stream_ptr)
                    e2.record()
                    l2_flush.zero_()
                    s1, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s1.record(); _ = torch.matmul(x, w_t); e1.record()
                torch.cuda.synchronize()
                ref_times.append(s1.elapsed_time(e1) * 1000.0)
                cand_times.append(s2.elapsed_time(e2) * 1000.0)

            ref_us = round(statistics.median(ref_times), 2)
            cand_us = round(statistics.median(cand_times), 2)
            sp = round(ref_us / max(cand_us, 1e-6), 4)
            lbytes = (N * K + K + N) * 2
            cand_bw = round((lbytes / (cand_us * 1e-6)) / 1e9, 2)
            ref_bw = round((lbytes / (ref_us * 1e-6)) / 1e9, 2)
            tot_cublas_ms += ref_us * calls / 1000.0
            tot_cand_ms += cand_us * calls / 1000.0
            per_shape.append({
                "name": s["name"],
                "N": N,
                "K": K,
                "calls_per_tok": calls,
                "handled_by_agent": is_handled,
                "cublas_us": ref_us,
                "cand_us": cand_us,
                "speedup": sp,
                "cublas_bw_gbs": ref_bw,
                "cand_bw_gbs": cand_bw,
                "cand_pct_peak_bw": round(100.0 * cand_bw / peak_hbm_bw_gbs, 2),
            })

        del l2_flush
        torch.cuda.empty_cache()

        if handled_shape_count == 0:
            return {
                "ok": False,
                "stage": "dispatch_check",
                "compile_s": compile_s,
                "errors": ["Candidate variants matched 0 model shapes (would always fall back to cuBLAS)"],
                "elapsed_s": round(time.time() - t0, 2),
            }

        # 2b. Continuous 113-call realistic decode sequence + same-GPU STREAM sustained bandwidth
        seq_res = _measure_stream_and_seq113_l4(torch, shapes, fn=fn, stream_ptr=stream_ptr)

        w_speedup = round(tot_cublas_ms / max(tot_cand_ms, 1e-6), 4)
        saved_ms = round(tot_cublas_ms - tot_cand_ms, 3)
        return {
            "ok": True,
            "stage": "bench_complete",
            "compile_s": compile_s,
            "kernel_hits": int(hits_fn()),
            "num_variants": len(clean_vars),
            "launch_params": clean_vars[0]["launch_params"] if len(clean_vars) == 1 else [
                {"name": v["name"], "shapes": v["shapes"], **v["launch_params"]} for v in clean_vars
            ],
            "source_sha256": canonical_bundle_sha256(clean_vars),
            "max_abs_err": round(max_abs_all, 6),
            "max_rel_l2_err": round(max_rel_l2_all, 6),
            "weighted_cublas_ms_per_tok": round(tot_cublas_ms, 3),
            "weighted_cand_ms_per_tok": round(tot_cand_ms, 3),
            "weighted_gemv_speedup": w_speedup,
            "saved_ms_per_tok": saved_ms,
            "seq113": seq_res,
            "per_shape": per_shape,
            "elapsed_s": round(time.time() - t0, 2),
        }
    finally:
        shutil.rmtree(bdir, ignore_errors=True)


# ===========================================================================
# ACCEPTANCE PLANE FUNCTION 3: Step 1 Bootstrap v4 Bridge + Probe + Graph Check
# ===========================================================================
@app.function(image=image, gpu="L4", cpu=8, memory=32768, timeout=1800, volumes={VOL_MOUNT: vol})
def bootstrap_v4_bridge_and_probe(contract: dict, force_rebuild: bool = False) -> dict:
    """
    Step 1:
      1. Build `base_build_v4` once on Volume (dense.hpp frozen trusted BF16 GEMV bridge, warm ccache ~30s).
      2. Build `libinfinilm_agent_gemv_noop.so`.
      3. Probe actual Qwen3-1.7B dtype, real dense_projection [N, K, layout_nk] shapes,
         original enable_graph=False vs True comparison, and noop bridge overhead.
    """
    import pybind11
    import sysconfig

    t0 = time.time()
    vol_root = Path(VOL_MOUNT)
    src_ro = vol_root / "src" / "InfiniLM"
    infini_root_vol = vol_root / "infini_root"
    base_v4_vol = vol_root / "base_build_v4"
    ccache_dir = vol_root / "ccache"
    model_id = contract["target"]["model_id"]
    model_dir = vol_root / "models" / model_id.replace("/", "__")

    local_infini = Path("/tmp/infini_root_v4")
    if local_infini.exists():
        shutil.rmtree(local_infini)
    shutil.copytree(infini_root_vol, local_infini, symlinks=True)

    dst = Path("/tmp/build_v4_bridge")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src_ro, dst, symlinks=True, ignore=shutil.ignore_patterns(".git", "build", ".xmake", "__pycache__"))

    # Inject frozen trusted bridge into dense.hpp
    dense_p = dst / "csrc/layers/linear/dense.hpp"
    dtxt = dense_p.read_text(encoding="utf-8")
    anchor_inc = "#include <stdexcept>\n"
    assert anchor_inc in dtxt
    dtxt = dtxt.replace(anchor_inc, anchor_inc + DENSE_BRIDGE_SNIPPET + "\n", 1)
    anchor_sub = (
        "    infinilm::execution::submit<infini::ops::Gemm>(\n"
        "        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,\n"
        "        infini::ops::Gemm::DefaultConfig(device), input_view, packed_weight,\n"
        "        std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{alpha},\n"
        "        std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, output_view);"
    )
    assert dtxt.count(anchor_sub) == 1, f"anchor_sub matched {dtxt.count(anchor_sub)} times"
    dtxt = dtxt.replace(anchor_sub, DENSE_DISPATCH_HOOK, 1)
    dense_p.write_text(dtxt, encoding="utf-8")

    env = os.environ.copy()
    env["CUDA_HOME"] = "/usr/local/cuda"
    env["PATH"] = "/usr/local/bin:/usr/local/cuda/bin:" + env.get("PATH", "")
    env["INFINI_ROOT"] = str(local_infini)
    env["INFINILM_CXX11_ABI"] = "1"
    env["XMAKE_ROOT"] = "y"
    env["CCACHE_DIR"] = str(ccache_dir)
    env["CCACHE_MAXSIZE"] = "8G"
    env["PYBIND11_INCLUDE"] = pybind11.get_include()
    env["PYTHON_INCLUDE_DIR"] = sysconfig.get_path("include")

    if force_rebuild or not (base_v4_vol / "infinilm_ext").exists() or not (base_v4_vol / "libinfinilm_agent_gemv_noop.so").exists():
        # Copy prebuilt _lib & ext first then rebuild with warm ccache
        t_b = time.time()
        bp = subprocess.run(
            "xmake f -y -m release --cxx11-abi=1 --cc='ccache gcc' --cxx='ccache g++' "
            "&& xmake build -j$(nproc) infinilm_runtime && xmake install infinilm_runtime "
            "&& xmake build -j$(nproc) _infinilm && xmake install _infinilm",
            shell=True, cwd=dst, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900,
        )
        if bp.returncode != 0:
            raise RuntimeError(f"v4 bridge xmake failed rc={bp.returncode}: {(bp.stdout or '')[-3000:]}")
        build_s = round(time.time() - t_b, 2)

        # Build noop .so
        noop_c = dst / "noop_gemv.cc"
        noop_c.write_text(NOOP_SO_SOURCE, encoding="utf-8")
        noop_so = dst / "libinfinilm_agent_gemv_noop.so"
        np = subprocess.run(["g++", "-O3", "-shared", "-fPIC", str(noop_c), "-o", str(noop_so)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if np.returncode != 0:
            raise RuntimeError(f"noop build failed: {np.stdout}")

        if base_v4_vol.exists():
            shutil.rmtree(base_v4_vol)
        base_v4_vol.mkdir(parents=True, exist_ok=True)
        shutil.copytree(dst / "python/infinilm/_lib", base_v4_vol / "infinilm_py_lib")
        (base_v4_vol / "infinilm_ext").mkdir(parents=True, exist_ok=True)
        for so in (dst / "python").glob("_infinilm*.so"):
            shutil.copy2(so, base_v4_vol / "infinilm_ext" / so.name)
        shutil.copy2(noop_so, base_v4_vol / "libinfinilm_agent_gemv_noop.so")
        shutil.copy2(dense_p, base_v4_vol / "dense_v4_bridge.hpp")
        vol.commit()
    else:
        build_s = 0.0
        py_lib_dst = dst / "python/infinilm/_lib"
        if py_lib_dst.exists():
            shutil.rmtree(py_lib_dst)
        shutil.copytree(base_v4_vol / "infinilm_py_lib", py_lib_dst)
        for so in (base_v4_vol / "infinilm_ext").glob("_infinilm*.so"):
            shutil.copy2(so, dst / "python" / so.name)

    # Probe exact dtype, real GEMV shapes/layout, and enable_graph False vs True on L4!
    probe_script = Path("/tmp/probe_v4.py")
    probe_script.write_text(
        r'''
import json, os, statistics, sys, time, torch
from infinilm.llm.llm import LLM
from infinilm.llm.request import InferenceRequest
from infinilm.llm.sampling_params import SamplingParams

model_dir = sys.argv[1]
enable_graph = sys.argv[2] == "1"
dtype = sys.argv[3]

llm = LLM(
    model_path=model_dir, device="cuda", dtype=dtype, tensor_parallel_size=1,
    cache_type="static", max_batch_size=1, max_tokens=64, max_cache_len=1024,
    num_blocks=128, block_size=64, temperature=1.0, top_k=1, top_p=1.0,
    enable_graph=enable_graph, enable_prefix_caching=False, attn_backend="default",
)
eng = llm.engine
tok = eng.processor.get_tokenizer()
ids = tok.encode("Summarize key optimization levers for edge LLM inference engines including KV cache layout and operator fusion.", add_special_tokens=False)
ids = (ids * 8)[:128]
sp = SamplingParams(max_tokens=32, temperature=1.0, top_p=1.0, top_k=1, ignore_eos=True, seed=42)

# Warmup
for i in range(2):
    req = InferenceRequest(request_id=f"w{i}", prompt_token_ids=ids, sampling_params=sp, eos_token_ids=eng.eos_token_ids)
    eng.add_request(req)
    while not req.is_finished(): eng.step()
    torch.cuda.synchronize()

ttfts, tpots, e2es = [], [], []
tok_out = []
for i in range(5):
    req = InferenceRequest(request_id=f"r{i}", prompt_token_ids=ids, sampling_params=sp, eos_token_ids=eng.eos_token_ids)
    eng.add_request(req)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    t_first = None
    steps = 0
    while not req.is_finished():
        eng.step()
        steps += 1
        if t_first is None:
            torch.cuda.synchronize()
            t_first = time.perf_counter()
    torch.cuda.synchronize()
    t_end = time.perf_counter()
    ttfts.append((t_first - t0) * 1000.0)
    tpots.append((t_end - t_first) * 1000.0 / max(1, steps - 1))
    e2es.append((t_end - t0) * 1000.0)
    tok_out = list(req.to_request_output().outputs[0].token_ids)

f, tot = torch.cuda.mem_get_info(0)
print("PROBE_JSON:" + json.dumps({
    "enable_graph": enable_graph,
    "requested_dtype": dtype,
    "engine_dtype": str(getattr(eng.model_runner.model_engine, "dtype", "unknown")),
    "ttft_med_ms": round(statistics.median(ttfts), 3),
    "tpot_med_ms": round(statistics.median(tpots), 3),
    "e2e_med_ms": round(statistics.median(e2es), 3),
    "tok_per_s": round(1000.0 / statistics.median(tpots), 2),
    "vram_mb": round((tot - f) / 1048576.0, 2),
    "first8_tokens": tok_out[:8],
    "n_tokens": len(tok_out),
}))
''',
        encoding="utf-8",
    )

    run_env = env.copy()
    run_env["PYTHONPATH"] = f"{dst / 'python'}:" + run_env.get("PYTHONPATH", "")
    run_env["LD_LIBRARY_PATH"] = f"{local_infini}/lib:{local_infini}/lib64:{dst / 'python/infinilm/_lib'}:" + run_env.get("LD_LIBRARY_PATH", "")

    def _run_probe(eg: bool, use_noop: bool, log_shapes: bool):
        e = run_env.copy()
        if use_noop:
            e["INFINILM_AGENT_GEMV_SO"] = str(base_v4_vol / "libinfinilm_agent_gemv_noop.so")
        if log_shapes:
            e["INFINILM_LOG_GEMV_SHAPES"] = "1"
        p = subprocess.run([sys.executable, str(probe_script), str(model_dir), "1" if eg else "0", contract["target"]["dtype"]], cwd=dst, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=240)
        if p.returncode != 0:
            return {"ok": False, "rc": p.returncode, "out": (p.stdout or "")[-2000:]}
        data = {}
        shapes = []
        for line in (p.stdout or "").splitlines():
            if line.startswith("PROBE_JSON:"):
                data = json.loads(line[len("PROBE_JSON:"):])
            elif line.startswith("V4_GEMV_SHAPE "):
                shapes.append(line[len("V4_GEMV_SHAPE "):])
        data["ok"] = True
        if shapes:
            data["observed_gemv_shapes"] = sorted(shapes)
        return data

    res_off_noop = _run_probe(eg=False, use_noop=True, log_shapes=True)
    res_off_raw = _run_probe(eg=False, use_noop=False, log_shapes=False)
    res_on_noop = _run_probe(eg=True, use_noop=True, log_shapes=False)

    return {
        "ok": True,
        "bridge_build_s": build_s,
        "elapsed_s": round(time.time() - t0, 2),
        "probe_graph_off_with_noop_bridge": res_off_noop,
        "probe_graph_off_raw": res_off_raw,
        "probe_graph_on_with_noop_bridge": res_on_noop,
    }


# ===========================================================================
# ACCEPTANCE PLANE FUNCTION 3B: Whole-Engine Neutral Fact Sheet (Zero Advice)
# ===========================================================================
@app.function(image=image, gpu="L4", cpu=8, memory=32768, timeout=900, volumes={VOL_MOUNT: vol})
def collect_whole_engine_factsheet_l4(contract: dict) -> dict:
    """
    Collects a strictly neutral whole-engine Fact Sheet on NVIDIA L4 (measurements ONLY, zero advice):
      1. Decode-only CUDA op breakdown (calls, ms/tok, share%)
      2. Timing breakdown (non-profiler baseline TPOT vs decode GPU busy time -> launch/sched gap)
      3. Per-shape BF16 GEMV Roofline (64 MB L2 flush vs 300 GB/s L4 peak)
      4. Original enable_graph=False vs True TPOT (labeled config_only_not_agent_credit=True)
      5. Memory breakdown (weights safetensors, VRAM before/after/peak, non-weight KV/pool, host RSS)
      6. Concurrent batch=4 static-cache baseline throughput & VRAM
    """
    import statistics as _stats
    import torch

    t0 = time.time()
    vol_root = Path(VOL_MOUNT)
    src_ro = vol_root / "src" / "InfiniLM"
    infini_root_vol = vol_root / "infini_root"
    base_v4_vol = vol_root / "base_build_v4"
    model_id = contract["target"]["model_id"]
    model_dir = vol_root / "models" / model_id.replace("/", "__")
    peak_bw = float(contract["target"].get("peak_hbm_bw_gbs", 300.0))

    if not (base_v4_vol / "infinilm_ext").exists():
        return {"ok": False, "error": "base_build_v4 missing; run Step 1 bootstrap first"}

    # Prepare clean isolated base tree FIRST (before parent initializes any CUDA context, so VRAM before load is unpolluted!)
    wdir = Path("/tmp/v4_factsheet_work")
    if wdir.exists():
        shutil.rmtree(wdir)
    (wdir / "python").mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_ro / "python/infinilm", wdir / "python/infinilm", symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "_lib"))
    shutil.copytree(base_v4_vol / "infinilm_py_lib", wdir / "python/infinilm/_lib")
    for so in (base_v4_vol / "infinilm_ext").glob("_infinilm*.so"):
        shutil.copy2(so, wdir / "python" / so.name)
    shutil.copytree(infini_root_vol / "lib", wdir / "infini_lib", symlinks=True)
    (wdir / "agent_lib").mkdir(parents=True, exist_ok=True)
    noop_so = wdir / "agent_lib/libinfinilm_agent_gemv_noop.so"
    shutil.copy2(base_v4_vol / "libinfinilm_agent_gemv_noop.so", noop_so)

    wenv = os.environ.copy()
    wenv["PYTHONPATH"] = f"{wdir / 'python'}"
    wenv["LD_LIBRARY_PATH"] = f"{wdir / 'infini_lib'}:{wdir / 'python/infinilm/_lib'}:{wdir / 'agent_lib'}:/usr/local/cuda/lib64"
    wenv["INFINILM_AGENT_GEMV_SO"] = str(noop_so)

    fs_script = Path("/tmp/v4_factsheet_worker.py")
    fs_script.write_text(
        r'''
import gc, glob, json, os, statistics, sys, time
import psutil, torch
from infinilm.llm.llm import LLM
from infinilm.llm.request import InferenceRequest
from infinilm.llm.sampling_params import SamplingParams

model_dir, contract_p, mode_arg, out_p = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
contract = json.loads(open(contract_p).read())
proc = psutil.Process(os.getpid())

def vram_mb():
    f, t = torch.cuda.mem_get_info(0)
    return round((t - f) / 1048576.0, 2)

def build_ids(tok, text, n):
    ids = tok.encode(text, add_special_tokens=False)
    return (ids * ((n // len(ids)) + 2))[:n]

if mode_arg == "single_and_prof":
    weights_mb = round(sum(os.path.getsize(p) for p in glob.glob(os.path.join(model_dir, "*.safetensors"))) / 1048576.0, 2)
    v_before = vram_mb()
    llm = LLM(
        model_path=model_dir, device=contract["target"]["device"], dtype=contract["target"]["dtype"],
        tensor_parallel_size=1, cache_type=contract["target"]["cache_type"], max_batch_size=1,
        max_tokens=64, max_cache_len=1024, num_blocks=128, block_size=64,
        temperature=1.0, top_k=1, top_p=1.0, enable_graph=False, enable_prefix_caching=False, attn_backend="default",
    )
    v_after = vram_mb()
    eng = llm.engine
    tok = eng.processor.get_tokenizer()
    ids = build_ids(tok, contract["workload"]["cases"][1]["prompt"], 128)
    sp = SamplingParams(max_tokens=32, temperature=1.0, top_p=1.0, top_k=1, ignore_eos=True, seed=42)
    for i in range(2):
        r = InferenceRequest(request_id=f"w{i}", prompt_token_ids=ids, sampling_params=sp, eos_token_ids=eng.eos_token_ids)
        eng.add_request(r)
        while not r.is_finished(): eng.step()
    torch.cuda.synchronize()

    # Non-profiler true baseline TPOT (med_128_32)
    tpots = []
    v_peak = v_after
    rss_peak = proc.memory_info().rss / 1048576.0
    for i in range(5):
        r = InferenceRequest(request_id=f"b{i}", prompt_token_ids=ids, sampling_params=sp, eos_token_ids=eng.eos_token_ids)
        eng.add_request(r)
        torch.cuda.synchronize()
        t_first = None
        steps = 0
        while not r.is_finished():
            eng.step(); steps += 1
            if t_first is None:
                torch.cuda.synchronize(); t_first = time.perf_counter()
        torch.cuda.synchronize()
        t_end = time.perf_counter()
        tpots.append((t_end - t_first) * 1000.0 / max(1, steps - 1))
        v_peak = max(v_peak, vram_mb())
        rss_peak = max(rss_peak, proc.memory_info().rss / 1048576.0)
    base_tpot_ms = round(statistics.median(tpots), 3)

    # Decode-only 16-token torch.profiler (prefill step executed BEFORE profiler starts!)
    sp17 = SamplingParams(max_tokens=17, temperature=1.0, top_p=1.0, top_k=1, ignore_eos=True, seed=42)
    r = InferenceRequest(request_id="dp0", prompt_token_ids=ids, sampling_params=sp17, eos_token_ids=eng.eos_token_ids)
    eng.add_request(r)
    eng.step()  # prefill step excluded
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        while not r.is_finished():
            eng.step()
        torch.cuda.synchronize()
    avgs = prof.key_averages()
    cuda_evts = [e for e in avgs if getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) > 0]
    tot_cuda_ms = sum(getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) for e in cuda_evts) / 1000.0
    cuda_evts.sort(key=lambda e: getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)), reverse=True)
    top15 = []
    for e in cuda_evts[:15]:
        c_ms = getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) / 1000.0
        top15.append({
            "name": e.key[:100],
            "calls_16tok": e.count,
            "calls_per_tok": round(e.count / 16.0, 2),
            "ms_per_tok": round(c_ms / 16.0, 4),
            "share_pct": round(100.0 * c_ms / max(tot_cuda_ms, 1e-6), 2),
        })
    gpu_busy_ms = round(tot_cuda_ms / 16.0, 3)
    gap_ms = round(base_tpot_ms - gpu_busy_ms, 3)
    open(out_p, "w").write(json.dumps({
        "timing_breakdown": {
            "baseline_tpot_ms_non_profiler": base_tpot_ms,
            "decode_gpu_busy_ms_per_tok": gpu_busy_ms,
            "launch_sched_gap_ms_per_tok": gap_ms,
            "launch_sched_gap_pct_of_tpot": round(100.0 * gap_ms / max(base_tpot_ms, 1e-6), 2),
            "total_cuda_launches_16tok": sum(e.count for e in cuda_evts),
            "cuda_launches_per_tok": round(sum(e.count for e in cuda_evts) / 16.0, 1),
        },
        "all_cuda_ops_decode_only": top15,
        "memory_breakdown_mb": {
            "weights_safetensors_mb": weights_mb,
            "vram_before_load_mb": v_before,
            "vram_after_load_mb": v_after,
            "vram_peak_mb": v_peak,
            "vram_non_weight_kv_pool_mb": round(v_peak - weights_mb, 2),
            "host_rss_peak_mb": round(rss_peak, 2),
        },
    }, indent=2))

elif mode_arg == "graph_on":
    llm = LLM(
        model_path=model_dir, device=contract["target"]["device"], dtype=contract["target"]["dtype"],
        tensor_parallel_size=1, cache_type=contract["target"]["cache_type"], max_batch_size=1,
        max_tokens=64, max_cache_len=1024, num_blocks=128, block_size=64,
        temperature=1.0, top_k=1, top_p=1.0, enable_graph=True, enable_prefix_caching=False, attn_backend="default",
    )
    eng = llm.engine
    tok = eng.processor.get_tokenizer()
    ids = build_ids(tok, contract["workload"]["cases"][1]["prompt"], 128)
    sp = SamplingParams(max_tokens=32, temperature=1.0, top_p=1.0, top_k=1, ignore_eos=True, seed=42)
    for i in range(2):
        r = InferenceRequest(request_id=f"gw{i}", prompt_token_ids=ids, sampling_params=sp, eos_token_ids=eng.eos_token_ids)
        eng.add_request(r)
        while not r.is_finished(): eng.step()
    torch.cuda.synchronize()
    tpots = []
    for i in range(5):
        r = InferenceRequest(request_id=f"gb{i}", prompt_token_ids=ids, sampling_params=sp, eos_token_ids=eng.eos_token_ids)
        eng.add_request(r)
        torch.cuda.synchronize()
        t_first = None; steps = 0
        while not r.is_finished():
            eng.step(); steps += 1
            if t_first is None:
                torch.cuda.synchronize(); t_first = time.perf_counter()
        torch.cuda.synchronize()
        tpots.append((time.perf_counter() - t_first) * 1000.0 / max(1, steps - 1))
    open(out_p, "w").write(json.dumps({"enable_graph_true_tpot_ms": round(statistics.median(tpots), 3)}))

elif mode_arg == "concurrent_b4":
    ccfg = contract["workload"]["concurrent_batch4"]
    bsz = int(ccfg["batch_size"])
    in_len = int(ccfg["input_len"])
    out_len = int(ccfg["output_len"])
    llm = LLM(
        model_path=model_dir, device=contract["target"]["device"], dtype=contract["target"]["dtype"],
        tensor_parallel_size=1, cache_type=contract["target"]["cache_type"],
        max_batch_size=bsz, static_cache_capacity=bsz,
        max_tokens=64, max_cache_len=512, num_blocks=128, block_size=64,
        temperature=1.0, top_k=1, top_p=1.0, enable_graph=False, enable_prefix_caching=False, attn_backend="default",
    )
    eng = llm.engine
    tok = eng.processor.get_tokenizer()
    prompt_ids = [build_ids(tok, p, in_len) for p in ccfg["prompts"][:bsz]]
    sp = SamplingParams(max_tokens=out_len, temperature=1.0, top_p=1.0, top_k=1, ignore_eos=True, seed=int(contract["target"].get("seed", 42)))

    def run_batch(tag):
        reqs = [InferenceRequest(request_id=f"{tag}_{j}", prompt_token_ids=prompt_ids[j], sampling_params=sp, eos_token_ids=eng.eos_token_ids) for j in range(bsz)]
        for r in reqs: eng.add_request(r)
        torch.cuda.synchronize()
        ts = time.perf_counter()
        t_after_prefill = None
        steps = 0
        while not all(r.is_finished() for r in reqs):
            eng.step(); steps += 1
            if steps == bsz:
                torch.cuda.synchronize(); t_after_prefill = time.perf_counter()
        torch.cuda.synchronize()
        t_end = time.perf_counter()
        dt_ms = (t_end - ts) * 1000.0
        dec_steps_n = max(1, steps - bsz)
        dec_step_ms = ((t_end - t_after_prefill) * 1000.0 / dec_steps_n) if t_after_prefill is not None else (dt_ms / max(1, steps))
        tot_tok = sum(len(r.to_request_output().outputs[0].token_ids) for r in reqs)
        return dt_ms, dec_step_ms, tot_tok

    run_batch("cw0")
    walls, dec_steps = [], []
    tot_toks = 0
    for bi in range(int(ccfg.get("timed_repeats", 3))):
        w_ms, ds_ms, tt = run_batch(f"cb{bi}")
        walls.append(w_ms); dec_steps.append(ds_ms); tot_toks = tt
    med_w = round(statistics.median(walls), 2)
    step_ms_b4 = round(statistics.median(dec_steps), 3)

    # Separate decode-only 16-step torch.profiler on batch=4 (all bsz prefill steps executed BEFORE profiler starts!)
    sp17 = SamplingParams(max_tokens=17, temperature=1.0, top_p=1.0, top_k=1, ignore_eos=True, seed=int(contract["target"].get("seed", 42)))
    preqs = [InferenceRequest(request_id=f"cp_{j}", prompt_token_ids=prompt_ids[j], sampling_params=sp17, eos_token_ids=eng.eos_token_ids) for j in range(bsz)]
    for r in preqs: eng.add_request(r)
    for _ in range(bsz):
        if not all(r.is_finished() for r in preqs):
            eng.step()  # exclude all bsz sequential prefill steps
    torch.cuda.synchronize()
    prof_steps = 0
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof_b4:
        while not all(r.is_finished() for r in preqs):
            eng.step(); prof_steps += 1
        torch.cuda.synchronize()
    prof_steps = max(1, prof_steps)
    avgs_b4 = prof_b4.key_averages()
    cuda_evts_b4 = [e for e in avgs_b4 if getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) > 0]
    tot_cuda_b4_ms = sum(getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) for e in cuda_evts_b4) / 1000.0
    cuda_evts_b4.sort(key=lambda e: getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)), reverse=True)
    top15_b4 = []
    for e in cuda_evts_b4[:15]:
        c_ms = getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) / 1000.0
        top15_b4.append({
            "name": e.key[:100],
            "calls_prof": e.count,
            "calls_per_step": round(e.count / float(prof_steps), 2),
            "ms_per_step": round(c_ms / float(prof_steps), 4),
            "share_pct": round(100.0 * c_ms / max(tot_cuda_b4_ms, 1e-6), 2),
        })
    gpu_busy_b4 = round(tot_cuda_b4_ms / float(prof_steps), 3)
    gap_b4 = round(step_ms_b4 - gpu_busy_b4, 3)

    open(out_p, "w").write(json.dumps({
        "supported": True,
        "cache_type": contract["target"]["cache_type"],
        "batch_size": bsz,
        "input_len": in_len,
        "output_len": out_len,
        "total_gen_tokens": tot_toks,
        "wall_med_ms": med_w,
        "concurrent_total_tok_per_s": round(tot_toks / (med_w / 1000.0), 2),
        "vram_peak_mb": vram_mb(),
        "timing_breakdown_b4": {
            "profiled_decode_steps": prof_steps,
            "non_profiler_decode_ms_per_step": step_ms_b4,
            "decode_gpu_busy_ms_per_step": gpu_busy_b4,
            "launch_sched_gap_ms_per_step": gap_b4,
            "launch_sched_gap_pct": round(100.0 * gap_b4 / max(step_ms_b4, 1e-6), 2),
            "total_cuda_launches_prof": sum(e.count for e in cuda_evts_b4),
            "cuda_launches_per_step": round(sum(e.count for e in cuda_evts_b4) / float(prof_steps), 1),
        },
        "all_cuda_ops_decode_only_b4": top15_b4,
    }, indent=2))
''',
        encoding="utf-8",
    )

    c_json = Path("/tmp/v4_fs_contract.json")
    c_json.write_text(json.dumps(contract, indent=2), encoding="utf-8")

    def _run_fs(mode_arg: str) -> dict:
        op = Path(f"/tmp/v4_fs_{mode_arg}.json")
        p = subprocess.run([sys.executable, str(fs_script), str(model_dir), str(c_json), mode_arg, str(op)], cwd=wdir, env=wenv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=240)
        if p.returncode != 0 or not op.exists():
            raise RuntimeError(f"factsheet {mode_arg} failed rc={p.returncode}: {(p.stdout or '')[-1500:]}")
        return json.loads(op.read_text(encoding="utf-8"))

    sp_data = _run_fs("single_and_prof")
    gon_data = _run_fs("graph_on")
    cb4_data = _run_fs("concurrent_b4")

    # Run 64 MB L2-flushed GEMV Roofline AFTER subprocesses finish so subprocess VRAM was 100% clean
    shapes = QWEN3_17B_DEFAULT_SHAPES
    l2_flush = torch.empty(32 * 1024 * 1024, dtype=torch.bfloat16, device="cuda")
    rf_rows = []
    tot_gemv_ms = 0.0
    for s in shapes:
        N, K, calls = int(s["N"]), int(s["K"]), int(s["calls_per_tok"])
        torch.manual_seed(42)
        x = torch.randn((1, K), dtype=torch.bfloat16, device="cuda")
        w = torch.randn((N, K), dtype=torch.bfloat16, device="cuda")
        w_t = w.t()
        for _ in range(15):
            _ = torch.matmul(x, w_t)
        torch.cuda.synchronize()
        ts = []
        for _ in range(30):
            l2_flush.zero_()
            se, ee = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            se.record(); _ = torch.matmul(x, w_t); ee.record()
            torch.cuda.synchronize()
            ts.append(se.elapsed_time(ee) * 1000.0)
        med_us = round(_stats.median(ts), 2)
        lbytes = (N * K + K + N) * 2
        eff_bw = round((lbytes / (med_us * 1e-6)) / 1e9, 2)
        ms_tok = round(med_us * calls / 1000.0, 3)
        tot_gemv_ms += ms_tok
        rf_rows.append({
            "name": s["name"], "N": N, "K": K, "calls_per_tok": calls,
            "cublas_med_us": med_us, "effective_bw_gbs": eff_bw,
            "pct_of_peak_bw": round(100.0 * eff_bw / peak_bw, 2),
            "est_ms_per_tok": ms_tok,
        })
    for r in rf_rows:
        r["share_of_gemv_time_pct"] = round(100.0 * r["est_ms_per_tok"] / max(tot_gemv_ms, 1e-6), 2)
    weighted_bw = round(
        sum((r["N"] * r["K"] + r["K"] + r["N"]) * 2 * r["calls_per_tok"] for r in rf_rows)
        / max(tot_gemv_ms * 1e-3, 1e-9) / 1e9, 2
    )
    del l2_flush
    torch.cuda.empty_cache()

    # Run same-GPU STREAM sustained bandwidth probe + continuous 113-call realistic decode sequence
    seq113_probe = _measure_stream_and_seq113_l4(torch, shapes, fn=None, stream_ptr=None)
    stream_bw = float(seq113_probe.get("stream_copy_bw_gbs", peak_bw))
    gemv_prof_ms = sum(
        float(op["ms_per_tok"]) for op in sp_data["all_cuda_ops_decode_only"]
        if "gemv" in op["name"].lower()
    )
    tot_gemv_bytes = sum((r["N"] * r["K"] + r["K"] + r["N"]) * 2 * r["calls_per_tok"] for r in rf_rows)
    engine_gemv_bw = round((tot_gemv_bytes / max(gemv_prof_ms * 1e-3, 1e-9)) / 1e9, 2) if gemv_prof_ms > 0 else None
    for r in rf_rows:
        r["pct_of_measured_stream_bw"] = round(100.0 * r["effective_bw_gbs"] / max(stream_bw, 1e-6), 2)

    t_off = sp_data["timing_breakdown"]["baseline_tpot_ms_non_profiler"]
    t_on = gon_data["enable_graph_true_tpot_ms"]
    eg_active = bool(contract["target"].get("enable_graph", False))
    return {
        "ok": True,
        "gpu_name": torch.cuda.get_device_name(0),
        "cuda_arch": f"{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]}",
        "peak_hbm_bw_gbs": peak_bw,
        "measured_stream_copy_bw_gbs": stream_bw,
        "gpu_telemetry": seq113_probe.get("gpu_telemetry", {}),
        "model_id": model_id,
        "dtype": contract["target"]["dtype"],
        "config_raw": {
            "enable_graph": eg_active,
            "cache_type": contract["target"].get("cache_type", "static"),
            "batch_size": contract["target"].get("batch_size", 1),
            "dtype": contract["target"]["dtype"],
            "concurrent_batch4_enabled": bool(contract.get("workload", {}).get("concurrent_batch4", {}).get("enabled", False)),
            "concurrent_batch4_size": contract.get("workload", {}).get("concurrent_batch4", {}).get("batch_size"),
        },
        "timing_breakdown": sp_data["timing_breakdown"],
        "all_cuda_ops_decode_only": sp_data["all_cuda_ops_decode_only"],
        "gemv_bandwidth_comparison": {
            "total_gemv_logical_bytes_gb_per_tok": round(tot_gemv_bytes / 1e9, 3),
            "measured_stream_copy_bw_gbs": stream_bw,
            "cold_l2_flush_est_ms_per_tok": round(tot_gemv_ms, 3),
            "cold_l2_flush_bw_gbs": weighted_bw,
            "continuous_113call_seq_ms_per_tok": seq113_probe["seq_cublas_ms_per_tok"],
            "continuous_113call_seq_bw_gbs": seq113_probe["seq_cublas_bw_gbs"],
            "continuous_113call_pct_of_stream_bw": seq113_probe["seq_cublas_pct_of_stream_bw"],
            "engine_profiler_gemv_ms_per_tok": round(gemv_prof_ms, 3),
            "engine_profiler_gemv_bw_gbs": engine_gemv_bw,
            "engine_profiler_pct_of_stream_bw": round(100.0 * engine_gemv_bw / max(stream_bw, 1e-6), 2) if engine_gemv_bw else None,
        },
        "gemv_roofline": {
            "l2_flush_mb": 64,
            "weight_layout": "row_major_NK (W[n * K + k])",
            "total_gemv_est_ms_per_tok": round(tot_gemv_ms, 3),
            "weighted_effective_bw_gbs": weighted_bw,
            "weighted_pct_of_peak_bw": round(100.0 * weighted_bw / peak_bw, 2),
            "weighted_pct_of_measured_stream_bw": round(100.0 * weighted_bw / max(stream_bw, 1e-6), 2),
            "shapes": rf_rows,
        },
        "original_graph_config_comparison": {
            "enable_graph_false_tpot_ms": t_off,
            "enable_graph_true_tpot_ms": t_on,
            "config_delta_pct": round((t_off - t_on) / max(t_off, 1e-6) * 100.0, 2),
            "config_only_not_agent_credit": True,
        },
        "memory_breakdown_mb": sp_data["memory_breakdown_mb"],
        "concurrent_batch4_baseline": cb4_data,
        "elapsed_s": round(time.time() - t0, 2),
    }


# ===========================================================================
# ACCEPTANCE PLANE FUNCTION 4: Isolated E2E AB/BA Evaluator (Kernel OR Source Patch)
# ===========================================================================
@app.function(image=image, gpu="L4", cpu=8, memory=32768, timeout=3600, volumes={VOL_MOUNT: vol})
def eval_v4_e2e_l4(
    contract: dict,
    mode: str = "paired_ab",
    candidate_kernel: dict | None = None,
    source_patch: dict | None = None,
) -> dict:
    """
    Outer-Loop Acceptance Plane supporting BOTH autonomous channels:
      - Channel A (`candidate_kernel`): receives pure device kernel source + bounded launch_params,
        cleanly compiles libinfinilm_agent_gemv.so in /tmp/v4_work_cand/agent_lib/ (~3s).
      - Channel B (`source_patch`): receives SEARCH/REPLACE C++/Python patches, applies cleanly onto
        an isolated copy of pinned InfiniLM (+ frozen bridge), runs py_compile + incremental xmake
        rebuild if csrc/ is touched + ldd -r symbol check.
      - Runs 3x AB/BA interleaved isolated subprocesses (B0/C0, C1/B1, B2/C2) for BOTH batch=1
        (TTFT, TPOT, E2E, single tok/s, peak VRAM, RSS) AND concurrent batch=4 (total tok/s, VRAM).
      - Worker has NO access to oracle or ledger; out-of-process judge enforces 100% exact greedy
        token match against permanent frozen oracles on Volume (unchanged correctness gate).
    """
    import difflib
    import pybind11
    import sysconfig

    t0 = time.time()
    deadline_ts = t0 + 3000
    vol_root = Path(VOL_MOUNT)
    src_ro = vol_root / "src" / "InfiniLM"
    infini_root_vol = vol_root / "infini_root"
    base_v4_vol = vol_root / "base_build_v4"
    ccache_dir = vol_root / "ccache"
    model_id = contract["target"]["model_id"]
    model_dir = vol_root / "models" / model_id.replace("/", "__")

    if not (base_v4_vol / "infinilm_ext").exists():
        return {"ok": False, "verdict": "REJECT", "reasons": ["base_build_v4 missing; run Step 1 bootstrap first"]}

    eval_channel = "aa_calibrate" if mode == "aa_calibrate" else ("source_patch" if source_patch is not None else "gemv_two_loop")

    # Strict isolated base & cand trees (separate infini_root copies + separate agent_lib dirs!)
    base_dir = Path("/tmp/v4_work_base")
    cand_dir = Path("/tmp/v4_work_cand")
    for d in (base_dir, cand_dir):
        if d.exists():
            shutil.rmtree(d)
        if eval_channel == "source_patch" and d == cand_dir:
            shutil.copytree(src_ro, d, symlinks=True, ignore=shutil.ignore_patterns(".git", "build", ".xmake", "__pycache__"))
            if (base_v4_vol / "dense_v4_bridge.hpp").exists():
                shutil.copy2(base_v4_vol / "dense_v4_bridge.hpp", d / "csrc/layers/linear/dense.hpp")
            py_lib_dst = d / "python/infinilm/_lib"
            if py_lib_dst.exists():
                shutil.rmtree(py_lib_dst)
            shutil.copytree(base_v4_vol / "infinilm_py_lib", py_lib_dst)
            for so in (base_v4_vol / "infinilm_ext").glob("_infinilm*.so"):
                shutil.copy2(so, d / "python" / so.name)
            shutil.copytree(infini_root_vol, d / "infini_root", symlinks=True)
            (d / "agent_lib").mkdir(parents=True, exist_ok=True)
        else:
            (d / "python").mkdir(parents=True, exist_ok=True)
            shutil.copytree(src_ro / "python/infinilm", d / "python/infinilm", symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "_lib"))
            shutil.copytree(base_v4_vol / "infinilm_py_lib", d / "python/infinilm/_lib")
            for so in (base_v4_vol / "infinilm_ext").glob("_infinilm*.so"):
                shutil.copy2(so, d / "python" / so.name)
            shutil.copytree(infini_root_vol / "lib", d / "infini_lib", symlinks=True)
            (d / "agent_lib").mkdir(parents=True, exist_ok=True)

    base_so = base_dir / "agent_lib/libinfinilm_agent_gemv_noop.so"
    shutil.copy2(base_v4_vol / "libinfinilm_agent_gemv_noop.so", base_so)

    build_info = {"stage": "noop", "channel": eval_channel, "compile_s": 0.0}
    if mode == "aa_calibrate":
        cand_so = cand_dir / "agent_lib/libinfinilm_agent_gemv_noop.so"
        shutil.copy2(base_v4_vol / "libinfinilm_agent_gemv_noop.so", cand_so)
    elif eval_channel == "source_patch":
        cand_so = cand_dir / "agent_lib/libinfinilm_agent_gemv_noop.so"
        shutil.copy2(base_v4_vol / "libinfinilm_agent_gemv_noop.so", cand_so)
        patches_list = (source_patch or {}).get("patches", [])
        if not patches_list:
            return {"ok": False, "mode": mode, "verdict": "REJECT", "reasons": ["Empty source_patch.patches"], "build": {"stage": "apply_patch", "channel": eval_channel}, "correctness": {"passed": False, "errors": ["Empty patches"]}, "scorecard": {}}

        def _extract_file_snippet(file_p: Path, search_txt: str = "", err_txt: str = "", window: int = 80) -> str:
            if not file_p.is_file():
                return ""
            lines = file_p.read_text(encoding="utf-8", errors="replace").splitlines()
            if not lines:
                return ""
            center = 1
            if search_txt:
                first_tok = next((l.strip() for l in search_txt.splitlines() if len(l.strip()) >= 8), "")
                if first_tok:
                    for i, l in enumerate(lines, 1):
                        if first_tok in l:
                            center = i
                            break
                    else:
                        # Fuzzy closest line match
                        best_i, best_r = 1, 0.0
                        for i, l in enumerate(lines, 1):
                            r = difflib.SequenceMatcher(None, first_tok, l.strip()).ratio()
                            if r > best_r:
                                best_r, best_i = r, i
                        center = best_i
            elif err_txt:
                m = re.search(rf"{re.escape(file_p.name)}:(\d+)", err_txt)
                if m:
                    center = int(m.group(1))
            lo = max(1, center - window // 2)
            hi = min(len(lines), lo + window - 1)
            return "\n".join(f"{i:4d}: {lines[i-1]}" for i in range(lo, hi + 1))

        t_c = time.time()
        touched = []
        apply_errs = []
        retry_snippets = {}
        for idx, p in enumerate(patches_list):
            rel = str(p.get("file", "")).lstrip("./")
            fp = cand_dir / rel
            if not fp.is_file():
                apply_errs.append(f"Patch[{idx}] file not found: {rel}")
                continue
            txt = fp.read_text(encoding="utf-8")
            cnt = txt.count(p.get("search", ""))
            if cnt != 1:
                apply_errs.append(f"Patch[{idx}] search matched {cnt} times in {rel}")
                retry_snippets[f"Patch[{idx}]:{rel}"] = _extract_file_snippet(fp, search_txt=p.get("search", ""))
                continue
            fp.write_text(txt.replace(p["search"], p["replace"], 1), encoding="utf-8")
            touched.append(rel)
        if apply_errs:
            return {
                "ok": False, "mode": mode, "verdict": "REJECT",
                "reasons": [f"Patch apply failed: {apply_errs}"],
                "build": {"stage": "apply_patch", "channel": eval_channel, "errors": apply_errs, "retry_context": retry_snippets},
                "correctness": {"passed": False, "errors": apply_errs}, "scorecard": {},
            }
        diff_chunks = []
        for rel in sorted(set(touched)):
            base_fp = (base_v4_vol / "dense_v4_bridge.hpp") if rel == "csrc/layers/linear/dense.hpp" and (base_v4_vol / "dense_v4_bridge.hpp").exists() else (src_ro / rel)
            diff_chunks.extend(difflib.unified_diff(base_fp.read_text(encoding="utf-8").splitlines(keepends=True), (cand_dir / rel).read_text(encoding="utf-8").splitlines(keepends=True), fromfile=f"a/{rel}", tofile=f"b/{rel}"))
        diff_str = "".join(diff_chunks)
        for rel in sorted(set(touched)):
            if rel.endswith(".py"):
                cp = subprocess.run([sys.executable, "-m", "py_compile", str(cand_dir / rel)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                if cp.returncode != 0:
                    return {
                        "ok": False, "mode": mode, "verdict": "REJECT", "reasons": ["py_compile failed"],
                        "build": {"stage": "py_compile", "channel": eval_channel, "errors": [cp.stdout], "retry_context": {rel: _extract_file_snippet(cand_dir / rel, err_txt=cp.stdout)}},
                        "correctness": {"passed": False, "errors": [cp.stdout]}, "scorecard": {},
                    }
        needs_cpp = any(f.startswith("csrc/") for f in touched)
        build_log = ""
        if needs_cpp:
            benv = os.environ.copy()
            benv["CUDA_HOME"] = "/usr/local/cuda"
            benv["PATH"] = "/usr/local/bin:/usr/local/cuda/bin:" + benv.get("PATH", "")
            benv["INFINI_ROOT"] = str(cand_dir / "infini_root")
            benv["INFINILM_CXX11_ABI"] = "1"
            benv["XMAKE_ROOT"] = "y"
            benv["CCACHE_DIR"] = str(ccache_dir)
            benv["CCACHE_MAXSIZE"] = "8G"
            benv["PYBIND11_INCLUDE"] = pybind11.get_include()
            benv["PYTHON_INCLUDE_DIR"] = sysconfig.get_path("include")
            bp = subprocess.run(
                "xmake f -y -m release --cxx11-abi=1 --cc='ccache gcc' --cxx='ccache g++' "
                "&& xmake build -j$(nproc) infinilm_runtime && xmake install infinilm_runtime "
                "&& xmake build -j$(nproc) _infinilm && xmake install _infinilm",
                shell=True, cwd=cand_dir, env=benv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900,
            )
            build_log = (bp.stdout or "")[-3000:]
            if bp.returncode != 0:
                c_snips = {rel: _extract_file_snippet(cand_dir / rel, err_txt=build_log) for rel in sorted(set(touched))}
                return {
                    "ok": False, "mode": mode, "verdict": "REJECT", "reasons": [f"xmake build failed rc={bp.returncode}"],
                    "build": {"stage": "xmake_build", "channel": eval_channel, "errors": [build_log], "touched_files": sorted(set(touched)), "diff": diff_str[:16000], "retry_context": c_snips},
                    "correctness": {"passed": False, "errors": [build_log]}, "scorecard": {},
                }
            vol.commit()
            for ext_so in (cand_dir / "python").glob("_infinilm*.so"):
                sym_env = benv.copy()
                sym_env["LD_LIBRARY_PATH"] = f"{cand_dir / 'infini_root/lib'}:{cand_dir / 'python/infinilm/_lib'}:/usr/local/cuda/lib64"
                sp = subprocess.run(["ldd", "-r", str(ext_so)], cwd=cand_dir, env=sym_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
                undefs = [l for l in (sp.stdout or "").splitlines() if "undefined symbol:" in l and "Py" not in l and "_Py" not in l]
                if undefs:
                    c_snips = {rel: _extract_file_snippet(cand_dir / rel, err_txt="\n".join(undefs)) for rel in sorted(set(touched))}
                    return {
                        "ok": False, "mode": mode, "verdict": "REJECT", "reasons": [f"Undefined symbols: {undefs[:6]}"],
                        "build": {"stage": "symbol_check", "channel": eval_channel, "errors": undefs[:6], "retry_context": c_snips},
                        "correctness": {"passed": False, "errors": undefs[:6]}, "scorecard": {},
                    }
        build_info = {
            "stage": "complete",
            "channel": eval_channel,
            "compile_s": round(time.time() - t_c, 2),
            "needs_cpp_build": needs_cpp,
            "touched_files": sorted(set(touched)),
            "patch_diff_sha256": hashlib.sha256(diff_str.encode("utf-8")).hexdigest(),
            "diff": diff_str[:16000],
        }
    else:
        ck = candidate_kernel or {}
        ok_g, g_errs, clean_vars = validate_kernel_variants(
            device_source=ck.get("device_source", ""),
            launch_params=ck.get("launch_params", {}),
            variants=ck.get("variants"),
        )
        if not ok_g:
            return {"ok": False, "mode": mode, "verdict": "REJECT", "reasons": [f"Static guard rejected: {g_errs}"], "build": {"stage": "static_guard", "channel": eval_channel, "errors": g_errs}, "correctness": {"passed": False, "errors": g_errs}, "scorecard": {}}
        t_c = time.time()
        ok_c, compiled_so, c_log = _compile_trusted_gemv_variants_so(cand_dir / "agent_lib", clean_vars)
        if not ok_c or compiled_so is None:
            return {"ok": False, "mode": mode, "verdict": "REJECT", "reasons": ["Outer nvcc compile failed"], "build": {"stage": "nvcc_compile", "channel": eval_channel, "compile_s": round(time.time() - t_c, 2), "errors": [c_log]}, "correctness": {"passed": False, "errors": [c_log]}, "scorecard": {}}
        cand_so = compiled_so
        build_info = {
            "stage": "complete",
            "channel": eval_channel,
            "compile_s": round(time.time() - t_c, 2),
            "num_variants": len(clean_vars),
            "cand_so_sha256": hashlib.sha256(cand_so.read_bytes()).hexdigest(),
            "device_source_sha256": canonical_bundle_sha256(clean_vars),
            "launch_params": clean_vars[0]["launch_params"] if len(clean_vars) == 1 else [
                {"name": v["name"], "shapes": v["shapes"], **v["launch_params"]} for v in clean_vars
            ],
        }

    # Versioned permanent oracle paths (OUTSIDE worker access!)
    oracle_ver = contract["correctness_gate"].get("oracle_version", "v4_bf16_exact100")
    oracle_dir = vol_root / "oracles"
    oracle_dir.mkdir(parents=True, exist_ok=True)
    eg_tag = "graph1" if contract["target"].get("enable_graph", False) else "graph0"
    oracle_path = oracle_dir / f"{oracle_ver}_{model_id.replace('/', '__')}_{contract['target']['dtype']}_{eg_tag}.json"
    conc_cfg = contract["workload"].get("concurrent_batch4", {})
    conc_enabled = bool(conc_cfg.get("enabled", False))
    conc_oracle_path = oracle_dir / f"{oracle_ver}_{model_id.replace('/', '__')}_{contract['target']['dtype']}_{eg_tag}_concurrent_b4.json"
    if mode != "aa_calibrate" and not oracle_path.exists():
        return {"ok": False, "mode": mode, "verdict": "REJECT", "reasons": ["Missing versioned permanent v4 oracle; run aa_calibrate first"], "build": build_info, "correctness": {"passed": False, "errors": ["Missing v4 oracle"]}, "scorecard": {}}
    if mode != "aa_calibrate" and conc_enabled and not conc_oracle_path.exists():
        return {"ok": False, "mode": mode, "verdict": "REJECT", "reasons": ["Missing versioned permanent concurrent_b4 oracle; run aa_calibrate first"], "build": build_info, "correctness": {"passed": False, "errors": ["Missing concurrent_b4 oracle"]}, "scorecard": {}}

    # Worker 1 (batch=1): NO oracle path, NO ledger access
    worker_script = Path("/tmp/v4_e2e_worker.py")
    worker_script.write_text(
        r'''
import ctypes, hashlib, json, os, statistics, sys, time
from collections import Counter
import numpy as np
import psutil, torch

model_dir, contract_p, out_p, do_prof_s = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
tf_in_p = sys.argv[5] if len(sys.argv) > 5 else "NONE"
tf_out_npy = sys.argv[6] if len(sys.argv) > 6 else "NONE"
contract = json.loads(open(contract_p).read())
do_prof = do_prof_s == "1"

def sample_vram_mb():
    f, t = torch.cuda.mem_get_info(0)
    return (t - f) / (1024.0 * 1024.0)

def build_fixed_ids(tok, text, target_len):
    ids = tok.encode(text, add_special_tokens=False)
    return (ids * ((target_len // len(ids)) + 2))[:target_len]

proc = psutil.Process(os.getpid())
vram_before = sample_vram_mb()

from infinilm import _core as infinicore
from infinilm.llm.llm import LLM
from infinilm.llm.request import InferenceRequest
from infinilm.llm.sampling_params import SamplingParams

def _to_bf16_u16(tensor):
    cpu = tensor.to(infinicore.device("cpu", 0))
    if cpu.dtype == infinicore.bfloat16:
        raw = np.empty(cpu.shape, dtype=np.uint16)
        ctypes.memmove(raw.ctypes.data, cpu.data_ptr(), raw.nbytes)
        return raw.reshape(-1)
    arr = np.asarray(cpu.to_numpy(), dtype=np.float32).reshape(-1)
    return (arr.view(np.uint32) >> 16).astype(np.uint16)

t_ld = time.perf_counter()
llm = LLM(
    model_path=model_dir,
    device=contract["target"]["device"],
    dtype=contract["target"]["dtype"],
    tensor_parallel_size=1,
    cache_type=contract["target"]["cache_type"],
    max_batch_size=1,
    max_tokens=64,
    max_cache_len=1024,
    num_blocks=128,
    block_size=64,
    temperature=1.0,
    top_k=1,
    top_p=1.0,
    enable_graph=bool(contract["target"].get("enable_graph", False)),
    enable_prefix_caching=False,
    attn_backend="default",
)
load_s = round(time.perf_counter() - t_ld, 2)
eng = llm.engine
tok = eng.processor.get_tokenizer()
vram_peak = sample_vram_mb()
rss_peak = proc.memory_info().rss / (1024.0 * 1024.0)

def run_req(ids, out_len, req_id):
    global vram_peak, rss_peak
    sp = SamplingParams(max_tokens=out_len, temperature=1.0, top_p=1.0, top_k=1, ignore_eos=True, seed=int(contract["target"].get("seed", 42)))
    req = InferenceRequest(request_id=req_id, prompt_token_ids=ids, sampling_params=sp, eos_token_ids=eng.eos_token_ids)
    eng.add_request(req)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    t_first = None
    steps = 0
    while not req.is_finished():
        eng.step()
        steps += 1
        if t_first is None:
            torch.cuda.synchronize()
            t_first = time.perf_counter()
    torch.cuda.synchronize()
    t_end = time.perf_counter()
    vram_peak = max(vram_peak, sample_vram_mb())
    rss_peak = max(rss_peak, proc.memory_info().rss / (1024.0 * 1024.0))
    out_ids = list(req.to_request_output().outputs[0].token_ids)
    ttft_ms = (t_first - t0) * 1000.0
    tpot_ms = ((t_end - t_first) * 1000.0 / max(1, len(out_ids) - 1)) if len(out_ids) > 1 else ttft_ms
    e2e_ms = (t_end - t0) * 1000.0
    return ttft_ms, tpot_ms, e2e_ms, out_ids

all_cases = list(contract["workload"]["cases"]) + list(contract["workload"].get("boundary_cases", []))
warmup_n = int(contract["workload"].get("warmup_runs", 3))
repeats = int(contract["workload"].get("timed_repeats", 6))

w_ids = build_fixed_ids(tok, all_cases[1]["prompt"], int(all_cases[1]["input_len"]))
for wi in range(warmup_n):
    run_req(w_ids, int(all_cases[1]["output_len"]), f"w{wi}")

cases_res = {}
captured = {}
for c in all_cases:
    cname = c["name"]
    ids = build_fixed_ids(tok, c["prompt"], int(c["input_len"]))
    out_len = int(c["output_len"])
    n_rep = repeats if c in contract["workload"]["cases"] else 2
    ttfts, tpots, e2es = [], [], []
    last_ids = []
    for ri in range(n_rep):
        tt, tp, ee, oids = run_req(ids, out_len, f"{cname}_{ri}")
        ttfts.append(tt); tpots.append(tp); e2es.append(ee); last_ids = oids
    captured[cname] = {"input_ids": ids, "expected_len": out_len, "output_ids": last_ids}
    med_tp = statistics.median(tpots)
    cases_res[cname] = {
        "ttft_median_ms": round(statistics.median(ttfts), 3),
        "tpot_median_ms": round(med_tp, 3),
        "e2e_median_ms": round(statistics.median(e2es), 3),
        "decode_tok_per_s": round(1000.0 / max(med_tp, 1e-6), 2),
    }

# Optional separate Teacher Forcing full-vocab logits dump (runs AFTER timed passes; receives token IDs only!)
tf_meta = []
if tf_in_p != "NONE" and tf_out_npy != "NONE" and os.path.exists(tf_in_p):
    tf_cases = json.loads(open(tf_in_p).read())
    me = eng.model_runner.model_engine
    rows_u16 = []
    for item in tf_cases:
        cname = item["name"]
        p_ids = item["input_ids"]
        r_ids = item["output_ids"]
        p_in = infinicore.from_list([p_ids], dtype=infinicore.int64)
        p_pos = infinicore.from_list([list(range(len(p_ids)))], dtype=infinicore.int64)
        p_past = infinicore.from_list([0], dtype=infinicore.int32)
        p_tot = infinicore.from_list([len(p_ids)], dtype=infinicore.int32)
        p_off = infinicore.from_list([0, len(p_ids)], dtype=infinicore.int32)
        p_cu = infinicore.from_list([0, len(p_ids)], dtype=infinicore.int32)
        out0 = me.forward_raw(p_in, position_ids=p_pos, past_kv_lengths=p_past, total_kv_lengths=p_tot, input_offsets=p_off, cu_seqlens=p_cu, sample_all_positions=False)
        rows_u16.append(_to_bf16_u16(out0["logits"]))
        tf_meta.append({"case": cname, "step": 0})
        cur_len = len(p_ids)
        for t_idx in range(len(r_ids) - 1):
            d_in = infinicore.from_list([[r_ids[t_idx]]], dtype=infinicore.int64)
            d_pos = infinicore.from_list([[cur_len]], dtype=infinicore.int64)
            d_past = infinicore.from_list([cur_len], dtype=infinicore.int32)
            d_tot = infinicore.from_list([cur_len + 1], dtype=infinicore.int32)
            d_off = infinicore.from_list([0, 1], dtype=infinicore.int32)
            d_cu = infinicore.from_list([0, 1], dtype=infinicore.int32)
            out_t = me.forward_raw(d_in, position_ids=d_pos, past_kv_lengths=d_past, total_kv_lengths=d_tot, input_offsets=d_off, cu_seqlens=d_cu, sample_all_positions=False)
            rows_u16.append(_to_bf16_u16(out_t["logits"]))
            tf_meta.append({"case": cname, "step": t_idx + 1})
            cur_len += 1
    np.save(tf_out_npy, np.stack(rows_u16, axis=0))

prof_summary = {}
if do_prof:
    p_ids = build_fixed_ids(tok, all_cases[1]["prompt"], 128)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
        run_req(p_ids, 16, "prof_16")
    avgs = prof.key_averages()
    cuda_evts = [e for e in avgs if getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) > 0]
    total_cuda_ms = sum(getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) for e in cuda_evts) / 1000.0
    cuda_evts.sort(key=lambda e: getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)), reverse=True)
    top_cuda = []
    agent_kernel_count = 0
    for e in cuda_evts:
        if "agent_bf16_gemv" in e.key:
            agent_kernel_count += e.count
    for e in cuda_evts[:12]:
        c_ms = getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) / 1000.0
        top_cuda.append({"name": e.key[:110], "count": e.count, "self_cuda_ms": round(c_ms, 3), "share_pct": round(100.0 * c_ms / max(total_cuda_ms, 1e-6), 2)})
    prof_summary = {
        "total_cuda_ms": round(total_cuda_ms, 3),
        "total_cuda_calls": sum(e.count for e in cuda_evts),
        "agent_gemv_profiler_calls": agent_kernel_count,
        "top12_cuda": top_cuda,
    }

loaded_agent_sos = sorted(set(
    line.split()[-1] for line in open("/proc/self/maps").read().splitlines()
    if "libinfinilm_agent_gemv" in line
))
loaded_so_hashes = {p: hashlib.sha256(open(p, "rb").read()).hexdigest() for p in loaded_agent_sos if os.path.exists(p)}

agent_hits = 0
so_env = os.environ.get("INFINILM_AGENT_GEMV_SO", "")
if so_env and os.path.exists(so_env):
    try:
        lib = ctypes.CDLL(so_env)
        hfn = lib.infinilm_agent_bf16_gemv_hits
        hfn.restype = ctypes.c_longlong
        agent_hits = int(hfn())
    except Exception:
        agent_hits = -1

open(out_p, "w").write(json.dumps({
    "gpu_name": torch.cuda.get_device_name(0),
    "engine_dtype": str(getattr(eng.model_runner.model_engine, "dtype", "unknown")),
    "load_s": load_s,
    "memory": {
        "gpu_device_used_before_mb": round(vram_before, 2),
        "gpu_device_used_peak_mb": round(vram_peak, 2),
        "gpu_device_used_end_mb": round(sample_vram_mb(), 2),
        "host_rss_peak_mb": round(rss_peak, 2),
    },
    "cases": cases_res,
    "captured": captured,
    "tf_meta": tf_meta,
    "loaded_agent_sos": loaded_so_hashes,
    "agent_gemv_hits": agent_hits,
    "profiler": prof_summary,
}, indent=2))
''',
        encoding="utf-8",
    )

    # Worker 2 (concurrent batch=4): isolated companion subprocess so batch=1 peak VRAM is untouched
    conc_worker_script = Path("/tmp/v4_conc_worker.py")
    conc_worker_script.write_text(
        r'''
import json, os, statistics, sys, time
import psutil, torch
from infinilm.llm.llm import LLM
from infinilm.llm.request import InferenceRequest
from infinilm.llm.sampling_params import SamplingParams

model_dir, contract_p, out_p = sys.argv[1], sys.argv[2], sys.argv[3]
contract = json.loads(open(contract_p).read())
ccfg = contract["workload"]["concurrent_batch4"]
bsz = int(ccfg["batch_size"])
in_len = int(ccfg["input_len"])
out_len = int(ccfg["output_len"])
proc = psutil.Process(os.getpid())

def sample_vram_mb():
    f, t = torch.cuda.mem_get_info(0)
    return (t - f) / (1024.0 * 1024.0)

def build_fixed_ids(tok, text, target_len):
    ids = tok.encode(text, add_special_tokens=False)
    return (ids * ((target_len // len(ids)) + 2))[:target_len]

llm = LLM(
    model_path=model_dir,
    device=contract["target"]["device"],
    dtype=contract["target"]["dtype"],
    tensor_parallel_size=1,
    cache_type=contract["target"]["cache_type"],
    max_batch_size=bsz,
    static_cache_capacity=bsz,
    max_tokens=64,
    max_cache_len=512,
    num_blocks=128,
    block_size=64,
    temperature=1.0,
    top_k=1,
    top_p=1.0,
    enable_graph=bool(contract["target"].get("enable_graph", False)),
    enable_prefix_caching=False,
    attn_backend="default",
)
eng = llm.engine
tok = eng.processor.get_tokenizer()
vram_peak = sample_vram_mb()
rss_peak = proc.memory_info().rss / (1024.0 * 1024.0)
prompt_ids = [build_fixed_ids(tok, p, in_len) for p in ccfg["prompts"][:bsz]]
sp = SamplingParams(max_tokens=out_len, temperature=1.0, top_p=1.0, top_k=1, ignore_eos=True, seed=int(contract["target"].get("seed", 42)))

def run_batch(tag):
    global vram_peak, rss_peak
    reqs = [InferenceRequest(request_id=f"{tag}_{j}", prompt_token_ids=prompt_ids[j], sampling_params=sp, eos_token_ids=eng.eos_token_ids) for j in range(bsz)]
    for r in reqs:
        eng.add_request(r)
    torch.cuda.synchronize()
    ts = time.perf_counter()
    while not all(r.is_finished() for r in reqs):
        eng.step()
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - ts) * 1000.0
    vram_peak = max(vram_peak, sample_vram_mb())
    rss_peak = max(rss_peak, proc.memory_info().rss / (1024.0 * 1024.0))
    outs = [list(r.to_request_output().outputs[0].token_ids) for r in reqs]
    return dt_ms, outs

for wi in range(int(ccfg.get("warmup_runs", 1))):
    run_batch(f"cw{wi}")

walls = []
last_outs = []
for ri in range(int(ccfg.get("timed_repeats", 3))):
    dt_ms, outs = run_batch(f"cb{ri}")
    walls.append(dt_ms)
    last_outs = outs

med_wall = statistics.median(walls)
tot_toks = sum(len(o) for o in last_outs)
captured = {
    f"conc_b{bsz}_req{j}": {"input_ids": prompt_ids[j], "expected_len": out_len, "output_ids": last_outs[j]}
    for j in range(bsz)
}
open(out_p, "w").write(json.dumps({
    "batch_size": bsz,
    "total_gen_tokens": tot_toks,
    "concurrent_wall_med_ms": round(med_wall, 3),
    "concurrent_total_tok_per_s": round(tot_toks / (med_wall / 1000.0), 2),
    "concurrent_vram_peak_mb": round(vram_peak, 2),
    "concurrent_rss_peak_mb": round(rss_peak, 2),
    "captured": captured,
}, indent=2))
''',
        encoding="utf-8",
    )

    c_json = Path("/tmp/v4_contract.json")
    c_json.write_text(json.dumps(contract, indent=2), encoding="utf-8")

    def _make_env(wdir: Path, so_p: Path) -> dict:
        e = os.environ.copy()
        e["PYTHONPATH"] = f"{wdir / 'python'}"
        inf_lib = (wdir / "infini_root/lib") if (wdir / "infini_root/lib").exists() else (wdir / "infini_lib")
        e["LD_LIBRARY_PATH"] = f"{inf_lib}:{wdir / 'python/infinilm/_lib'}:{wdir / 'agent_lib'}:/usr/local/cuda/lib64"
        e["INFINILM_AGENT_GEMV_SO"] = str(so_p)
        return e

    base_env = _make_env(base_dir, base_so)
    cand_env = _make_env(cand_dir, cand_so)

    # Out-of-process judge comparator against frozen permanent oracle + optional dual-tier Teacher Forcing logits gate
    def _judge_correctness(captured: dict, oracle: dict, label: str) -> tuple[bool, list]:
        errs = []
        for cname, exp in oracle.items():
            if cname not in captured:
                errs.append(f"{label}: missing case '{cname}'")
                continue
            got = captured[cname]
            if got.get("input_ids") != exp.get("input_ids"):
                errs.append(f"{label}/{cname}: input_ids mismatch")
            if len(got.get("output_ids", [])) != exp.get("expected_len"):
                errs.append(f"{label}/{cname}: output length {len(got.get('output_ids', []))} != {exp.get('expected_len')}")
            if got.get("output_ids") != exp.get("output_ids"):
                g_ids, e_ids = got.get("output_ids", []), exp.get("output_ids", [])
                m = sum(1 for a, b in zip(g_ids, e_ids) if a == b)
                errs.append(f"{label}/{cname}: greedy token mismatch ({m}/{len(e_ids)} matched; got={g_ids[:6]} vs exp={e_ids[:6]})")
        return len(errs) == 0, errs

    def _judge_tf_logits(base_npy: Path, cand_npy: Path, tf_meta: list, cg: dict) -> tuple[bool, dict, list]:
        import numpy as np

        b_u16 = np.load(base_npy)
        c_u16 = np.load(cand_npy)
        if b_u16.shape != c_u16.shape:
            return False, {}, [f"TF logits shape mismatch {c_u16.shape} != {b_u16.shape}"]
        b_f = (b_u16.astype(np.uint32) << 16).view(np.float32)
        c_f = (c_u16.astype(np.uint32) << 16).view(np.float32)
        if not np.isfinite(c_f).all():
            return False, {}, ["Candidate TF logits contain NaN or Inf"]

        tie_margin = float(cg.get("tie_margin_threshold", 0.25))
        p99_lim = float(cg.get("tf_p99_abs_err_max", 0.25))
        mean_lim = float(cg.get("tf_mean_abs_err_max", 0.10))
        max_lim = float(cg.get("tf_max_abs_err_max", 1.0))
        kl_lim = float(cg.get("tf_max_kl_div", 0.001))

        errs = []
        n_steps = b_f.shape[0]
        non_tie_total = 0
        non_tie_match = 0
        tie_total = 0
        tie_top1_match = 0
        tie_in_top2 = 0
        worst_p99 = 0.0
        worst_mean = 0.0
        worst_max = 0.0
        worst_kl = 0.0
        flip_details = []

        for i in range(n_steps):
            bv = b_f[i]
            cv = c_f[i]
            diff = np.abs(cv - bv)
            p99 = float(np.percentile(diff, 99))
            mn = float(diff.mean())
            mx = float(diff.max())
            worst_p99 = max(worst_p99, p99)
            worst_mean = max(worst_mean, mn)
            worst_max = max(worst_max, mx)

            # Softmax KL(base || cand) in stable FP32
            bm = bv - bv.max()
            cm = cv - cv.max()
            bp = np.exp(bm); bp /= bp.sum()
            log_bp = bm - np.log(np.exp(bm).sum())
            log_cp = cm - np.log(np.exp(cm).sum())
            kl = float(np.sum(bp * (log_bp - log_cp)))
            worst_kl = max(worst_kl, max(0.0, kl))

            top2_idx = np.argpartition(bv, -2)[-2:]
            top2_idx = top2_idx[np.argsort(bv[top2_idx])[::-1]]
            b1, b2 = int(top2_idx[0]), int(top2_idx[1])
            margin = float(bv[b1] - bv[b2])
            c1 = int(np.argmax(cv))
            meta_i = tf_meta[i] if i < len(tf_meta) else {"case": "?", "step": i}

            if margin > tie_margin:
                non_tie_total += 1
                if c1 == b1:
                    non_tie_match += 1
                else:
                    errs.append(f"Non-tie step mismatch {meta_i['case']}@{meta_i['step']}: margin={margin:.3f}, base={b1}({bv[b1]:.3f}) vs cand={c1}({cv[c1]:.3f})")
            else:
                tie_total += 1
                if c1 == b1:
                    tie_top1_match += 1
                    tie_in_top2 += 1
                elif c1 == b2:
                    tie_in_top2 += 1
                    flip_details.append({"case": meta_i["case"], "step": meta_i["step"], "base_margin": round(margin, 4), "b1": b1, "b2": b2, "c1": c1, "b1_err": round(float(abs(cv[b1] - bv[b1])), 4)})
                    if float(abs(cv[b1] - bv[b1])) > p99_lim:
                        errs.append(f"Tie step logit drift too large {meta_i['case']}@{meta_i['step']}: |cand-base|={abs(cv[b1]-bv[b1]):.4f} > {p99_lim}")
                else:
                    errs.append(f"Tie step fell outside base top-2 {meta_i['case']}@{meta_i['step']}: c1={c1} not in ({b1}, {b2})")

        if worst_p99 > p99_lim:
            errs.append(f"TF full-vocab p99_abs_err={worst_p99:.4f} > {p99_lim}")
        if worst_mean > mean_lim:
            errs.append(f"TF full-vocab mean_abs_err={worst_mean:.4f} > {mean_lim}")
        if worst_max > max_lim:
            errs.append(f"TF full-vocab max_abs_err={worst_max:.4f} > {max_lim}")
        if worst_kl > kl_lim:
            errs.append(f"TF full-vocab max_kl_div={worst_kl:.6f} > {kl_lim}")

        tf_stats = {
            "total_steps": n_steps,
            "non_tie_steps": non_tie_total,
            "non_tie_exact_matches": non_tie_match,
            "non_tie_exact_match_ratio": round(non_tie_match / max(non_tie_total, 1), 6),
            "tie_steps": tie_total,
            "tie_top1_matches": tie_top1_match,
            "tie_in_top2": tie_in_top2,
            "tf_top1_match_ratio": round((non_tie_match + tie_top1_match) / max(n_steps, 1), 6),
            "p99_abs_err": round(worst_p99, 5),
            "mean_abs_err": round(worst_mean, 5),
            "max_abs_err": round(worst_max, 5),
            "max_kl_div": round(worst_kl, 6),
            "tie_flips_in_top2": flip_details[:10],
        }
        return len(errs) == 0, tf_stats, errs[:10]

    def _ensure_fp32_ref_logits(tf_items: list, ref_npy_path: Path) -> tuple[Path, dict]:
        """Compute and permanently cache pure IEEE FP32 reference logits on Volume (try InfiniLM FP32 first, fallback to pure PyTorch FP32 Qwen3)."""
        meta_path = ref_npy_path.with_suffix(".meta.json")
        tf_hash = hashlib.sha256(json.dumps(tf_items, sort_keys=True).encode("utf-8")).hexdigest()
        if ref_npy_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("tf_items_sha256") == tf_hash:
                return ref_npy_path, meta

        p_in_tmp = Path("/tmp/v5_2_fp32_tf_in.json")
        p_in_tmp.write_text(json.dumps(tf_items), encoding="utf-8")

        # Attempt 1: Try InfiniLM native FP32 first
        infinilm_fp32_err = None
        inf_fp32_script = Path("/tmp/v5_2_infinilm_fp32_worker.py")
        inf_fp32_script.write_text(
            r'''
import json, sys, numpy as np, torch
from infinilm import _core as infinicore
from infinilm.llm.llm import LLM

model_dir, tf_in_p, out_npy = sys.argv[1], sys.argv[2], sys.argv[3]
tf_items = json.loads(open(tf_in_p).read())
llm = LLM(
    model_path=model_dir, device="cuda", dtype="float32", tensor_parallel_size=1,
    cache_type="static", max_batch_size=1, max_tokens=64, max_cache_len=1024,
    num_blocks=128, block_size=64, temperature=1.0, top_k=1, top_p=1.0,
    enable_graph=False, enable_prefix_caching=False, attn_backend="default",
)
me = llm.engine.model_runner.model_engine
rows = []
for item in tf_items:
    p_ids, r_ids = item["input_ids"], item["output_ids"]
    p_in = infinicore.from_list([p_ids], dtype=infinicore.int64)
    p_pos = infinicore.from_list([list(range(len(p_ids)))], dtype=infinicore.int64)
    p_past = infinicore.from_list([0], dtype=infinicore.int32)
    p_tot = infinicore.from_list([len(p_ids)], dtype=infinicore.int32)
    p_off = infinicore.from_list([0, len(p_ids)], dtype=infinicore.int32)
    p_cu = infinicore.from_list([0, len(p_ids)], dtype=infinicore.int32)
    out0 = me.forward_raw(p_in, position_ids=p_pos, past_kv_lengths=p_past, total_kv_lengths=p_tot, input_offsets=p_off, cu_seqlens=p_cu, sample_all_positions=False)
    rows.append(np.asarray(out0["logits"].to(infinicore.device("cpu", 0)).to_numpy(), dtype=np.float32).reshape(-1))
    cur_len = len(p_ids)
    for t_idx in range(len(r_ids) - 1):
        d_in = infinicore.from_list([[r_ids[t_idx]]], dtype=infinicore.int64)
        d_pos = infinicore.from_list([[cur_len]], dtype=infinicore.int64)
        d_past = infinicore.from_list([cur_len], dtype=infinicore.int32)
        d_tot = infinicore.from_list([cur_len + 1], dtype=infinicore.int32)
        d_off = infinicore.from_list([0, 1], dtype=infinicore.int32)
        d_cu = infinicore.from_list([0, 1], dtype=infinicore.int32)
        out_t = me.forward_raw(d_in, position_ids=d_pos, past_kv_lengths=d_past, total_kv_lengths=d_tot, input_offsets=d_off, cu_seqlens=d_cu, sample_all_positions=False)
        rows.append(np.asarray(out_t["logits"].to(infinicore.device("cpu", 0)).to_numpy(), dtype=np.float32).reshape(-1))
        cur_len += 1
arr = np.stack(rows, axis=0).astype(np.float32)
np.save(out_npy, arr)
print("INFINILM_FP32_REF_OK", arr.shape)
''',
            encoding="utf-8",
        )
        p_inf = subprocess.run([sys.executable, str(inf_fp32_script), str(model_dir), str(p_in_tmp), str(ref_npy_path)], cwd=base_dir, env=base_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
        if p_inf.returncode == 0 and ref_npy_path.exists():
            meta = {
                "fp32_reference_engine": "infinilm_fp32",
                "allow_tf32": False,
                "model_id": model_id,
                "tf_items_sha256": tf_hash,
                "n_cases": len(tf_items),
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            vol.commit()
            return ref_npy_path, meta
        infinilm_fp32_err = (p_inf.stdout or "").strip().splitlines()[-1] if (p_inf.stdout or "").strip() else f"rc={p_inf.returncode}"

        # Attempt 2: Pure IEEE FP32 PyTorch Qwen3 direct safetensors reference (no TF32, works on torch 2.5.1!)
        fp32_script = Path("/tmp/v5_2_fp32_ref_worker.py")
        fp32_script.write_text(
            r'''
import glob, json, math, os, sys
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

model_dir, tf_in_p, out_npy = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = json.loads(open(os.path.join(model_dir, "config.json")).read())
tf_items = json.loads(open(tf_in_p).read())

# Load all safetensors weights directly into FP32 on CUDA
sd = {}
for sf in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
    part = load_file(sf, device="cpu")
    for k, v in part.items():
        sd[k] = v.to(dtype=torch.float32, device="cuda")

n_layers = int(cfg["num_hidden_layers"])
n_heads = int(cfg["num_attention_heads"])
n_kv = int(cfg["num_key_value_heads"])
head_dim = int(cfg.get("head_dim", int(cfg["hidden_size"]) // n_heads))
eps = float(cfg.get("rms_norm_eps", 1e-6))
rope_theta = float(cfg.get("rope_theta", 1000000.0))
kv_rep = n_heads // n_kv

def rms_norm(x, w):
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w

inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device="cuda") / head_dim))

def apply_rope(x, cos, sin):
    # x: [S, H, D], cos/sin: [S, 1, D/2]
    x1 = x[..., : head_dim // 2]
    x2 = x[..., head_dim // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

emb_w = sd["model.embed_tokens.weight"]
norm_w = sd["model.norm.weight"]
lm_w = sd.get("lm_head.weight", emb_w)

rows = []
top1_matches = 0
total_steps = 0
with torch.no_grad():
    for item in tf_items:
        p_ids = item["input_ids"]
        r_ids = item["output_ids"]
        full_seq = p_ids + r_ids[:-1]
        S = len(full_seq)
        toks = torch.tensor(full_seq, dtype=torch.long, device="cuda")
        h = F.embedding(toks, emb_w)  # [S, hidden]
        pos = torch.arange(S, dtype=torch.float32, device="cuda")
        freqs = torch.outer(pos, inv_freq)  # [S, D/2]
        cos = torch.cos(freqs).unsqueeze(1)
        sin = torch.sin(freqs).unsqueeze(1)
        mask = torch.full((S, S), float("-inf"), dtype=torch.float32, device="cuda")
        mask = torch.triu(mask, diagonal=1)
        scale = 1.0 / math.sqrt(head_dim)

        for li in range(n_layers):
            p = f"model.layers.{li}."
            x = rms_norm(h, sd[p + "input_layernorm.weight"])
            q = F.linear(x, sd[p + "self_attn.q_proj.weight"]).view(S, n_heads, head_dim)
            k = F.linear(x, sd[p + "self_attn.k_proj.weight"]).view(S, n_kv, head_dim)
            v = F.linear(x, sd[p + "self_attn.v_proj.weight"]).view(S, n_kv, head_dim)
            if (p + "self_attn.q_norm.weight") in sd:
                q = rms_norm(q, sd[p + "self_attn.q_norm.weight"])
            if (p + "self_attn.k_norm.weight") in sd:
                k = rms_norm(k, sd[p + "self_attn.k_norm.weight"])
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
            if kv_rep > 1:
                k = k.repeat_interleave(kv_rep, dim=1)
                v = v.repeat_interleave(kv_rep, dim=1)
            # [H, S, D]
            qh = q.transpose(0, 1)
            kh = k.transpose(0, 1)
            vh = v.transpose(0, 1)
            scores = torch.matmul(qh, kh.transpose(-2, -1)) * scale + mask.unsqueeze(0)
            probs = F.softmax(scores, dim=-1)
            attn_out = torch.matmul(probs, vh).transpose(0, 1).contiguous().view(S, n_heads * head_dim)
            h = h + F.linear(attn_out, sd[p + "self_attn.o_proj.weight"])

            x2 = rms_norm(h, sd[p + "post_attention_layernorm.weight"])
            gate = F.linear(x2, sd[p + "mlp.gate_proj.weight"])
            up = F.linear(x2, sd[p + "mlp.up_proj.weight"])
            mlp_out = F.linear(F.silu(gate) * up, sd[p + "mlp.down_proj.weight"])
            h = h + mlp_out

        h = rms_norm(h, norm_w)
        start = len(p_ids) - 1
        end = start + len(r_ids)
        logits = F.linear(h[start:end], lm_w)  # [len(r_ids), vocab]
        preds = logits.argmax(dim=-1).cpu().tolist()
        for a, b in zip(preds, r_ids):
            total_steps += 1
            if a == b:
                top1_matches += 1
        rows.append(logits.cpu().numpy())

match_ratio = top1_matches / max(total_steps, 1)
print(f"PYTORCH_FP32_REF_OK steps={total_steps} vs_oracle_top1={top1_matches}/{total_steps} ({match_ratio:.4f})")
assert match_ratio >= 0.90, f"FP32 reference sanity check failed: top1 match {match_ratio:.4f} < 0.90"
arr = np.concatenate(rows, axis=0).astype(np.float32)
np.save(out_npy, arr)
''',
            encoding="utf-8",
        )
        pr = subprocess.run([sys.executable, str(fp32_script), str(model_dir), str(p_in_tmp), str(ref_npy_path)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
        if pr.returncode != 0 or not ref_npy_path.exists():
            raise RuntimeError(f"FP32 reference worker failed rc={pr.returncode}: {(pr.stdout or '')[-1500:]}")
        meta = {
            "fp32_reference_engine": "pytorch_direct_fp32_safetensors",
            "infinilm_fp32_fallback_reason": infinilm_fp32_err,
            "allow_tf32": False,
            "model_id": model_id,
            "tf_items_sha256": tf_hash,
            "n_cases": len(tf_items),
            "sanity_log": (pr.stdout or "").strip().splitlines()[-1],
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        vol.commit()
        return ref_npy_path, meta

    def _judge_tf_logits_fp32_calibrated(base_npy: Path, cand_npy: Path, fp32_npy: Path, fp32_meta: dict, tf_meta: list, cg: dict) -> tuple[bool, dict, list]:
        import numpy as np

        b_u16 = np.load(base_npy)
        c_u16 = np.load(cand_npy)
        ref_f = np.load(fp32_npy).astype(np.float32)
        if b_u16.shape != c_u16.shape or b_u16.shape != ref_f.shape:
            return False, {}, [f"TF logits shape mismatch base={b_u16.shape} cand={c_u16.shape} fp32={ref_f.shape}"]
        b_f = (b_u16.astype(np.uint32) << 16).view(np.float32)
        c_f = (c_u16.astype(np.uint32) << 16).view(np.float32)
        if not np.isfinite(c_f).all():
            return False, {}, ["Candidate TF logits contain NaN or Inf"]

        def _err_vs_ref(x_f, r_f):
            diff = np.abs(x_f - r_f)
            p99 = float(np.percentile(diff, 99))
            mn = float(diff.mean())
            mx = float(diff.max())
            kls = []
            for i in range(x_f.shape[0]):
                rv = r_f[i] - r_f[i].max()
                xv = x_f[i] - x_f[i].max()
                rp = np.exp(rv); rp /= rp.sum()
                log_rp = rv - np.log(np.exp(rv).sum())
                log_xp = xv - np.log(np.exp(xv).sum())
                kls.append(max(0.0, float(np.sum(rp * (log_rp - log_xp)))))
            return {
                "p99_abs_err": round(p99, 5),
                "mean_abs_err": round(mn, 5),
                "max_abs_err": round(mx, 5),
                "mean_kl_div": round(float(np.mean(kls)), 6),
                "max_kl_div": round(float(np.max(kls)), 6),
            }

        base_vs_fp32 = _err_vs_ref(b_f, ref_f)
        cand_vs_fp32 = _err_vs_ref(c_f, ref_f)
        margin_pct = float(cg.get("fp32_margin_pct", 10.0))
        mult = 1.0 + margin_pct / 100.0
        tie_margin = float(cg.get("tie_margin_threshold", 0.25))

        errs = []
        for k in ("p99_abs_err", "mean_abs_err", "max_abs_err", "max_kl_div"):
            lim = max(base_vs_fp32[k] * mult, 1e-6)
            if cand_vs_fp32[k] > lim:
                errs.append(f"FP32-calibrated {k}: cand={cand_vs_fp32[k]} > base({base_vs_fp32[k]})*{mult:.2f} ({lim:.6f})")

        # Keep non-tie 100% exact match and tie-in-top2 checks strictly enforced against base!
        n_steps = b_f.shape[0]
        non_tie_total = 0
        non_tie_match = 0
        tie_total = 0
        tie_top1_match = 0
        tie_in_top2 = 0
        flip_details = []
        for i in range(n_steps):
            bv, cv = b_f[i], c_f[i]
            top2_idx = np.argpartition(bv, -2)[-2:]
            top2_idx = top2_idx[np.argsort(bv[top2_idx])[::-1]]
            b1, b2 = int(top2_idx[0]), int(top2_idx[1])
            margin = float(bv[b1] - bv[b2])
            c1 = int(np.argmax(cv))
            meta_i = tf_meta[i] if i < len(tf_meta) else {"case": "?", "step": i}
            if margin > tie_margin:
                non_tie_total += 1
                if c1 == b1:
                    non_tie_match += 1
                else:
                    errs.append(f"Non-tie step mismatch {meta_i['case']}@{meta_i['step']}: margin={margin:.3f}, base={b1}({bv[b1]:.3f}) vs cand={c1}({cv[c1]:.3f})")
            else:
                tie_total += 1
                if c1 == b1:
                    tie_top1_match += 1
                    tie_in_top2 += 1
                elif c1 == b2:
                    tie_in_top2 += 1
                    flip_details.append({"case": meta_i["case"], "step": meta_i["step"], "base_margin": round(margin, 4), "b1": b1, "b2": b2, "c1": c1, "b1_err": round(float(abs(cv[b1] - bv[b1])), 4)})
                else:
                    errs.append(f"Tie step fell outside base top-2 {meta_i['case']}@{meta_i['step']}: c1={c1} not in ({b1}, {b2})")

        tf_stats = {
            "fp32_reference_engine": fp32_meta.get("fp32_reference_engine", "pytorch_direct_fp32_safetensors"),
            "infinilm_fp32_fallback_reason": fp32_meta.get("infinilm_fp32_fallback_reason"),
            "fp32_margin_pct": margin_pct,
            "base_vs_fp32": base_vs_fp32,
            "cand_vs_fp32": cand_vs_fp32,
            "calibrated_limits": {k: round(max(base_vs_fp32[k] * mult, 1e-6), 6) for k in ("p99_abs_err", "mean_abs_err", "max_abs_err", "max_kl_div")},
            "total_steps": n_steps,
            "non_tie_steps": non_tie_total,
            "non_tie_exact_matches": non_tie_match,
            "non_tie_exact_match_ratio": round(non_tie_match / max(non_tie_total, 1), 6),
            "tie_steps": tie_total,
            "tie_top1_matches": tie_top1_match,
            "tie_in_top2": tie_in_top2,
            "tf_top1_match_ratio": round((non_tie_match + tie_top1_match) / max(n_steps, 1), 6),
            "tie_flips_in_top2": flip_details[:10],
        }
        return len(errs) == 0, tf_stats, errs[:10]

    cg = contract.get("correctness_gate", {})
    gate_mode = cg.get("gate_mode", "strict_exact_100")
    fp32_cal_mode = (gate_mode == "fp32_ref_calibrated_dual_tier")
    dual_tier_mode = (gate_mode in ("dual_tier_tf_logits_and_non_tie_exact", "fp32_ref_calibrated_dual_tier"))
    oracle_data = json.loads(oracle_path.read_text(encoding="utf-8")) if oracle_path.exists() else None
    conc_oracle_data = json.loads(conc_oracle_path.read_text(encoding="utf-8")) if conc_oracle_path.exists() else None
    n_pairs = int(contract["workload"].get("paired_isolated_runs", 3))
    base_runs, cand_runs = [], []

    # Prepare sanitized TF token-ID-only input file (NO logits, NO oracle metadata!) for pair 0 in dual-tier mode
    tf_in_file = Path("/tmp/v4_tf_inputs.json")
    fp32_ref_path = oracle_dir / f"v5_2_fp32_ref_{model_id.replace('/', '__')}_{eg_tag}.npy"
    fp32_ref_meta = {}
    tf_items = []
    use_tf_p0 = (dual_tier_mode and mode != "aa_calibrate" and oracle_data is not None)
    if oracle_data is not None and (use_tf_p0 or (fp32_cal_mode and mode == "aa_calibrate")):
        tf_items = [{"name": cn, "input_ids": d["input_ids"], "output_ids": d["output_ids"]} for cn, d in oracle_data.items()]
        if conc_enabled and conc_oracle_data is not None:
            for cn, d in conc_oracle_data.items():
                tf_items.append({"name": cn, "input_ids": d["input_ids"], "output_ids": d["output_ids"]})
        tf_in_file.write_text(json.dumps(tf_items), encoding="utf-8")
        if fp32_cal_mode and tf_items:
            fp32_ref_path, fp32_ref_meta = _ensure_fp32_ref_logits(tf_items, fp32_ref_path)

    tf_summary = None
    strict_ar_single_ok = True
    strict_ar_conc_ok = True
    strict_ar_diffs = []
    pair0_cand_single = None
    pair0_cand_conc = None

    for pair_idx in range(n_pairs):
        do_prof = "1" if pair_idx == 0 else "0"
        b_out = Path(f"/tmp/v4_base_{pair_idx}.json")
        c_out = Path(f"/tmp/v4_cand_{pair_idx}.json")
        b_cout = Path(f"/tmp/v4_base_conc_{pair_idx}.json")
        c_cout = Path(f"/tmp/v4_cand_conc_{pair_idx}.json")
        b_tf_npy = Path("/tmp/v4_tf_base.npy")
        c_tf_npy = Path("/tmp/v4_tf_cand.npy")
        order = [("base", base_dir, base_env, b_out, b_cout, b_tf_npy), ("cand", cand_dir, cand_env, c_out, c_cout, c_tf_npy)]
        if pair_idx % 2 == 1 and contract["workload"].get("interleave_ab_ba", True):
            order = list(reversed(order))

        pair_res = {}
        # Run batch=1 base & cand strictly back-to-back first so thermal state is identical within each AB/BA pair
        for role, wdir, wenv, wout, _wcout, tf_npy in order:
            rem = int(deadline_ts - time.time())
            if rem < 60:
                return {"ok": False, "mode": mode, "verdict": "TIMEOUT", "reasons": [f"Deadline reached before {role} pair {pair_idx}"], "build": build_info, "correctness": {"passed": False, "errors": ["Timeout"]}, "scorecard": {}}
            cmd_w = [sys.executable, str(worker_script), str(model_dir), str(c_json), str(wout), do_prof]
            if use_tf_p0 and pair_idx == 0:
                cmd_w.extend([str(tf_in_file), str(tf_npy)])
            try:
                p = subprocess.run(cmd_w, cwd=wdir, env=wenv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=min(300, rem))
            except subprocess.TimeoutExpired:
                return {"ok": False, "mode": mode, "verdict": "TIMEOUT", "reasons": [f"{role} pair {pair_idx} timed out"], "build": build_info, "correctness": {"passed": False, "errors": ["Worker timeout"]}, "scorecard": {}}
            if p.returncode != 0 or not wout.exists():
                return {"ok": False, "mode": mode, "verdict": "REJECT", "reasons": [f"{role} pair {pair_idx} crashed rc={p.returncode}: {(p.stdout or '')[-1500:]}"], "build": build_info, "correctness": {"passed": False, "errors": [f"{role} crash"]}, "scorecard": {}}
            pair_res[role] = json.loads(wout.read_text(encoding="utf-8"))

        # Then run concurrent batch=4 base & cand strictly back-to-back in the same AB/BA order
        if conc_enabled:
            for role, wdir, wenv, _wout, wcout, _tf_npy in order:
                rem = int(deadline_ts - time.time())
                if rem < 45:
                    return {"ok": False, "mode": mode, "verdict": "TIMEOUT", "reasons": [f"Deadline reached before {role} concurrent pair {pair_idx}"], "build": build_info, "correctness": {"passed": False, "errors": ["Timeout"]}, "scorecard": {}}
                try:
                    pc = subprocess.run([sys.executable, str(conc_worker_script), str(model_dir), str(c_json), str(wcout)], cwd=wdir, env=wenv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=min(180, rem))
                except subprocess.TimeoutExpired:
                    return {"ok": False, "mode": mode, "verdict": "TIMEOUT", "reasons": [f"{role} concurrent pair {pair_idx} timed out"], "build": build_info, "correctness": {"passed": False, "errors": ["Concurrent worker timeout"]}, "scorecard": {}}
                if pc.returncode != 0 or not wcout.exists():
                    return {"ok": False, "mode": mode, "verdict": "REJECT", "reasons": [f"{role} concurrent pair {pair_idx} crashed rc={pc.returncode}: {(pc.stdout or '')[-1500:]}"], "build": build_info, "correctness": {"passed": False, "errors": [f"{role} concurrent crash"]}, "scorecard": {}}
                pair_res[role]["concurrent_batch4"] = json.loads(wcout.read_text(encoding="utf-8"))

        b_data, c_data = pair_res["base"], pair_res["cand"]

        # Freeze permanent oracles on aa_calibrate pair 0
        if mode == "aa_calibrate" and pair_idx == 0:
            committed = False
            if oracle_data is None:
                oracle_data = b_data["captured"]
                oracle_path.write_text(json.dumps(oracle_data, indent=2), encoding="utf-8")
                committed = True
            if conc_enabled and conc_oracle_data is None:
                conc_oracle_data = b_data["concurrent_batch4"]["captured"]
                conc_oracle_path.write_text(json.dumps(conc_oracle_data, indent=2), encoding="utf-8")
                committed = True
            if committed:
                vol.commit()

        # Base must ALWAYS match permanent frozen oracles 100%
        ok_b, errs_b = _judge_correctness(b_data["captured"], oracle_data, f"base_p{pair_idx}")
        if not ok_b:
            return {"ok": False, "mode": mode, "verdict": "REJECT", "reasons": [f"Base drifted from frozen oracle: {errs_b}"], "build": build_info, "correctness": {"passed": False, "errors": errs_b}, "scorecard": {}}
        if conc_enabled and conc_oracle_data is not None:
            ok_bc, errs_bc = _judge_correctness(b_data["concurrent_batch4"]["captured"], conc_oracle_data, f"base_conc_p{pair_idx}")
            if not ok_bc:
                return {"ok": False, "mode": mode, "verdict": "REJECT", "reasons": [f"Base concurrent drifted from frozen oracle: {errs_bc}"], "build": build_info, "correctness": {"passed": False, "errors": errs_bc}, "scorecard": {}}

        ok_c, errs_c = _judge_correctness(c_data["captured"], oracle_data, f"cand_p{pair_idx}")
        ok_cc, errs_cc = (True, [])
        if conc_enabled and conc_oracle_data is not None:
            ok_cc, errs_cc = _judge_correctness(c_data["concurrent_batch4"]["captured"], conc_oracle_data, f"cand_conc_p{pair_idx}")

        if not ok_c:
            strict_ar_single_ok = False
            strict_ar_diffs.extend(errs_c)
        if not ok_cc:
            strict_ar_conc_ok = False
            strict_ar_diffs.extend(errs_cc)

        if dual_tier_mode and mode != "aa_calibrate":
            if pair_idx == 0:
                pair0_cand_single = c_data["captured"]
                pair0_cand_conc = c_data.get("concurrent_batch4", {}).get("captured")
                if fp32_cal_mode:
                    ok_tf, tf_summary, tf_errs = _judge_tf_logits_fp32_calibrated(b_tf_npy, c_tf_npy, fp32_ref_path, fp32_ref_meta, b_data.get("tf_meta", []), cg)
                else:
                    ok_tf, tf_summary, tf_errs = _judge_tf_logits(b_tf_npy, c_tf_npy, b_data.get("tf_meta", []), cg)
                if not ok_tf:
                    return {
                        "ok": True, "mode": mode, "verdict": "REJECT",
                        "reasons": [f"Candidate TF logits / non-tie gate failed: {tf_errs}"],
                        "build": build_info,
                        "correctness": {"passed": False, "correctness_tier": "FAIL", "strict_autoregressive_exact_match": False, "tf_logits": tf_summary, "errors": tf_errs},
                        "scorecard": {},
                    }
            else:
                # Determinism check across pairs 1..2: cand outputs must stay 100% bit-identical to pair 0
                ok_det, det_errs = _judge_correctness(c_data["captured"], pair0_cand_single, f"cand_det_p{pair_idx}")
                if not ok_det:
                    return {"ok": True, "mode": mode, "verdict": "REJECT", "reasons": [f"Candidate non-deterministic across pairs: {det_errs}"], "build": build_info, "correctness": {"passed": False, "correctness_tier": "FAIL", "errors": det_errs}, "scorecard": {}}
                if conc_enabled and pair0_cand_conc is not None:
                    ok_cdet, cdet_errs = _judge_correctness(c_data["concurrent_batch4"]["captured"], pair0_cand_conc, f"cand_conc_det_p{pair_idx}")
                    if not ok_cdet:
                        return {"ok": True, "mode": mode, "verdict": "REJECT", "reasons": [f"Candidate concurrent non-deterministic: {cdet_errs}"], "build": build_info, "correctness": {"passed": False, "correctness_tier": "FAIL", "errors": cdet_errs}, "scorecard": {}}
        else:
            if not ok_c:
                return {"ok": True, "mode": mode, "verdict": "REJECT", "reasons": [f"Candidate correctness failed: {errs_c}"], "build": build_info, "correctness": {"passed": False, "errors": errs_c}, "scorecard": {}}
            if not ok_cc:
                return {"ok": True, "mode": mode, "verdict": "REJECT", "reasons": [f"Candidate concurrent correctness failed: {errs_cc}"], "build": build_info, "correctness": {"passed": False, "errors": errs_cc}, "scorecard": {}}

        # Verify zero cross-contamination & real execution
        if eval_channel == "gemv_two_loop":
            if c_data.get("agent_gemv_hits", 0) <= 0:
                return {"ok": True, "mode": mode, "verdict": "REJECT", "reasons": ["Candidate agent_gemv_hits == 0 (kernel never executed!)"], "build": build_info, "correctness": {"passed": False, "errors": ["Zero hits"]}, "scorecard": {}}
            if pair_idx == 0 and c_data.get("profiler", {}).get("agent_gemv_profiler_calls", 0) <= 0:
                return {"ok": True, "mode": mode, "verdict": "REJECT", "reasons": ["Independent GPU profiler observed 0 agent_bf16_gemv launches (fake hit rejected!)"], "build": build_info, "correctness": {"passed": False, "errors": ["Zero GPU profiler hits"]}, "scorecard": {}}
            expected_sha = build_info.get("cand_so_sha256")
            if expected_sha and expected_sha not in c_data.get("loaded_agent_sos", {}).values():
                return {"ok": True, "mode": mode, "verdict": "REJECT", "reasons": [f"Loaded .so hash mismatch in /proc/self/maps: {c_data.get('loaded_agent_sos')}"], "build": build_info, "correctness": {"passed": False, "errors": ["Wrong .so loaded"]}, "scorecard": {}}
            if b_data.get("agent_gemv_hits", 0) != 0:
                return {"ok": False, "mode": mode, "verdict": "REJECT", "reasons": ["Base process contaminated with non-zero agent hits!"], "build": build_info, "correctness": {"passed": False, "errors": ["Base contaminated"]}, "scorecard": {}}

        base_runs.append(b_data)
        cand_runs.append(c_data)

    std_names = [c["name"] for c in contract["workload"]["cases"]]
    all_names = std_names + [c["name"] for c in contract["workload"].get("boundary_cases", [])]

    def _agg(ro):
        cb4 = ro.get("concurrent_batch4", {})
        return {
            "ttft_avg_ms": round(statistics.mean(ro["cases"][n]["ttft_median_ms"] for n in std_names), 3),
            "tpot_avg_ms": round(statistics.mean(ro["cases"][n]["tpot_median_ms"] for n in std_names), 3),
            "decode_tps_avg": round(statistics.mean(ro["cases"][n]["decode_tok_per_s"] for n in std_names), 2),
            "e2e_avg_ms": round(statistics.mean(ro["cases"][n]["e2e_median_ms"] for n in std_names), 3),
            "concurrent_total_tok_per_s": cb4.get("concurrent_total_tok_per_s"),
            "concurrent_wall_med_ms": cb4.get("concurrent_wall_med_ms"),
            "concurrent_vram_peak_mb": cb4.get("concurrent_vram_peak_mb"),
            "gpu_device_used_peak_mb": ro["memory"]["gpu_device_used_peak_mb"],
            "host_rss_peak_mb": ro["memory"]["host_rss_peak_mb"],
        }

    b_aggs = [_agg(r) for r in base_runs]
    c_aggs = [_agg(r) for r in cand_runs]
    p_ttft = [round((b["ttft_avg_ms"] - c["ttft_avg_ms"]) / b["ttft_avg_ms"] * 100.0, 2) for b, c in zip(b_aggs, c_aggs)]
    p_tpot = [round((b["tpot_avg_ms"] - c["tpot_avg_ms"]) / b["tpot_avg_ms"] * 100.0, 2) for b, c in zip(b_aggs, c_aggs)]
    p_e2e = [round((b["e2e_avg_ms"] - c["e2e_avg_ms"]) / b["e2e_avg_ms"] * 100.0, 2) for b, c in zip(b_aggs, c_aggs)]
    p_vram = [round((b["gpu_device_used_peak_mb"] - c["gpu_device_used_peak_mb"]) / max(b["gpu_device_used_peak_mb"], 1e-6) * 100.0, 2) for b, c in zip(b_aggs, c_aggs)]
    p_rss_inc = [round((c["host_rss_peak_mb"] - b["host_rss_peak_mb"]) / max(b["host_rss_peak_mb"], 1e-6) * 100.0, 2) for b, c in zip(b_aggs, c_aggs)]

    if conc_enabled:
        p_conc_tps = [round((c["concurrent_total_tok_per_s"] - b["concurrent_total_tok_per_s"]) / max(b["concurrent_total_tok_per_s"], 1e-6) * 100.0, 2) for b, c in zip(b_aggs, c_aggs)]
        p_conc_vram_inc = [round((c["concurrent_vram_peak_mb"] - b["concurrent_vram_peak_mb"]) / max(b["concurrent_vram_peak_mb"], 1e-6) * 100.0, 2) for b, c in zip(b_aggs, c_aggs)]
    else:
        p_conc_tps = [0.0 for _ in b_aggs]
        p_conc_vram_inc = [0.0 for _ in b_aggs]

    med_ttft = round(statistics.median(p_ttft), 2)
    med_tpot = round(statistics.median(p_tpot), 2)
    med_e2e = round(statistics.median(p_e2e), 2)
    med_vram = round(statistics.median(p_vram), 2)
    med_conc_tps = round(statistics.median(p_conc_tps), 2)
    worst_tpot, worst_ttft, worst_conc_tps = min(p_tpot), min(p_ttft), min(p_conc_tps)
    worst_vram_inc = max(max(-x for x in p_vram), max(p_conc_vram_inc))
    worst_rss_inc = max(p_rss_inc)

    per_case = {}
    for cn in all_names:
        bt = statistics.median(r["cases"][cn]["ttft_median_ms"] for r in base_runs)
        ct = statistics.median(r["cases"][cn]["ttft_median_ms"] for r in cand_runs)
        bp = statistics.median(r["cases"][cn]["tpot_median_ms"] for r in base_runs)
        cp = statistics.median(r["cases"][cn]["tpot_median_ms"] for r in cand_runs)
        be = statistics.median(r["cases"][cn]["e2e_median_ms"] for r in base_runs)
        ce = statistics.median(r["cases"][cn]["e2e_median_ms"] for r in cand_runs)
        per_case[cn] = {
            "ttft_before_ms": round(bt, 3), "ttft_after_ms": round(ct, 3), "ttft_improve_pct": round((bt - ct) / bt * 100.0, 2),
            "tpot_before_ms": round(bp, 3), "tpot_after_ms": round(cp, 3), "tpot_improve_pct": round((bp - cp) / bp * 100.0, 2),
            "e2e_before_ms": round(be, 3), "e2e_after_ms": round(ce, 3), "e2e_improve_pct": round((be - ce) / be * 100.0, 2),
            "tps_before": round(1000.0 / bp, 2), "tps_after": round(1000.0 / cp, 2),
        }

    wb = contract["win_bar"]
    conc_min = float(wb.get("concurrent_throughput_improve_pct_min", 3.0))
    reasons = []
    if mode == "aa_calibrate":
        ag = contract["aa_gate"]
        aa_errs = []
        if max(abs(x) for x in p_tpot) > ag["max_abs_tpot_delta_pct"]:
            aa_errs.append(f"A/A TPOT noise {p_tpot}% > {ag['max_abs_tpot_delta_pct']}%")
        if max(abs(x) for x in p_ttft) > ag["max_abs_ttft_delta_pct"]:
            aa_errs.append(f"A/A TTFT noise {p_ttft}% > {ag['max_abs_ttft_delta_pct']}%")
        if max(abs(x) for x in p_vram) > ag["max_abs_vram_delta_pct"]:
            aa_errs.append(f"A/A VRAM noise {p_vram}% > {ag['max_abs_vram_delta_pct']}%")
        if conc_enabled and max(abs(x) for x in p_conc_tps) > float(ag.get("max_abs_concurrent_tps_delta_pct", 2.5)):
            aa_errs.append(f"A/A concurrent tok/s noise {p_conc_tps}% > {ag.get('max_abs_concurrent_tps_delta_pct', 2.5)}%")
        verdict = "AA_FAILED" if aa_errs else "AA_CALIBRATED"
        reasons = aa_errs if aa_errs else [f"AB/BA A/A gate PASSED: TPOT={p_tpot}%, TTFT={p_ttft}%, ConcTPS={p_conc_tps}%, VRAM={p_vram}%"]
    else:
        if worst_vram_inc > wb["max_vram_increase_pct"]:
            verdict = "REJECT"; reasons.append(f"Peak VRAM increased {worst_vram_inc}%")
        elif worst_rss_inc > wb["max_rss_increase_pct"]:
            verdict = "REJECT"; reasons.append(f"Host RSS increased {worst_rss_inc}%")
        elif med_tpot < -wb["max_non_target_regression_pct"] or med_ttft < -wb["max_non_target_regression_pct"] or (conc_enabled and med_conc_tps < -wb["max_non_target_regression_pct"]):
            verdict = "REJECT"; reasons.append(f"Non-target regression > {wb['max_non_target_regression_pct']}% (TPOT={med_tpot}%, TTFT={med_ttft}%, ConcTPS={med_conc_tps}%)")
        elif (
            (med_tpot >= wb["tpot_improve_pct_min"] and worst_tpot > 0.0)
            or (med_ttft >= wb["ttft_improve_pct_min"] and worst_ttft > 0.0)
            or (med_vram >= wb["vram_improve_pct_min"])
            or (conc_enabled and med_conc_tps >= conc_min and worst_conc_tps > 0.0)
        ):
            verdict = "WIN"; reasons.append(f"PASSED AB/BA win bar: TPOT med={med_tpot}% (pairs={p_tpot}), TTFT med={med_ttft}%, ConcTPS med={med_conc_tps}% (pairs={p_conc_tps}), VRAM={med_vram}%")
        else:
            verdict = "STOP"; reasons.append(f"Correct but below win bar: TPOT med={med_tpot}% (pairs={p_tpot}), TTFT med={med_ttft}%, ConcTPS med={med_conc_tps}%, VRAM={med_vram}%")

    return {
        "ok": True,
        "mode": mode,
        "channel": eval_channel,
        "gpu_name": base_runs[0]["gpu_name"],
        "engine_dtype": base_runs[0]["engine_dtype"],
        "original_oracle_sha256": hashlib.sha256(oracle_path.read_bytes()).hexdigest(),
        "concurrent_oracle_sha256": hashlib.sha256(conc_oracle_path.read_bytes()).hexdigest() if conc_enabled and conc_oracle_path.exists() else None,
        "build": build_info,
        "correctness": {
            "passed": True,
            "correctness_tier": "STRICT_EXACT_MATCH" if (strict_ar_single_ok and strict_ar_conc_ok) else "TF_LOGITS_VERIFIED",
            "strict_autoregressive_exact_match": bool(strict_ar_single_ok and strict_ar_conc_ok),
            "strict_ar_single_exact": strict_ar_single_ok,
            "strict_ar_concurrent_exact": strict_ar_conc_ok,
            "strict_ar_diffs": strict_ar_diffs[:6],
            "tf_logits": tf_summary,
            "exact_match_cases": len(all_names),
            "concurrent_exact_match_cases": int(conc_cfg.get("batch_size", 4)) if conc_enabled else 0,
            "pairs_verified": n_pairs,
        },
        "verification": {
            "base_loaded_sos": base_runs[0]["loaded_agent_sos"],
            "cand_loaded_sos": cand_runs[0]["loaded_agent_sos"],
            "base_hits": base_runs[0]["agent_gemv_hits"],
            "cand_hits": cand_runs[0]["agent_gemv_hits"],
            "cand_profiler_agent_calls": cand_runs[0]["profiler"].get("agent_gemv_profiler_calls", 0),
        },
        "verdict": verdict,
        "reasons": reasons,
        "scorecard": {
            "paired_isolated_runs": n_pairs,
            "interleave_ab_ba": True,
            "before_pairs": b_aggs,
            "after_pairs": c_aggs,
            "paired_delta_pct": {
                "ttft_pairs": p_ttft, "tpot_pairs": p_tpot, "e2e_pairs": p_e2e,
                "concurrent_tps_pairs": p_conc_tps, "vram_pairs": p_vram,
                "ttft_median_improve_pct": med_ttft, "tpot_median_improve_pct": med_tpot,
                "e2e_median_improve_pct": med_e2e, "concurrent_tps_median_improve_pct": med_conc_tps,
                "vram_median_improve_pct": med_vram,
                "tpot_worst_pair_improve_pct": worst_tpot, "ttft_worst_pair_improve_pct": worst_ttft,
                "concurrent_tps_worst_pair_improve_pct": worst_conc_tps,
                "vram_worst_increase_pct": round(worst_vram_inc, 2), "rss_worst_increase_pct": round(worst_rss_inc, 2),
            },
            "per_case": per_case,
        },
        "before_profiler": base_runs[0]["profiler"],
        "after_profiler": cand_runs[0]["profiler"],
        "elapsed_s": round(time.time() - t0, 2),
    }
