#!/usr/bin/env python3
"""
modal_v6_probes.py: General-purpose, model-agnostic & hardware-agnostic runtime probes
on Modal NVIDIA L4 for InfiniEvo v6.0 autonomous diagnosis closed loop.

Zero model-specific shortcuts, zero auto-duplicate heuristics, zero config-inferred traces.
ALWAYS invoke with MODAL_PROFILE=modal2.
"""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import modal

APP_NAME = "infinievo-v6-probes-l4"
VOLUME_NAME = "infinievo-v3-cache"
VOL_MOUNT = "/vol"

# Reuse EXACT same image definition as modal_v4_backend.py so Modal hits 100% image cache!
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


def _prepare_clean_engine_env(contract: dict) -> tuple[Path, dict, Path, dict]:
    """Prepare isolated read-only engine tree (no agent patches) and collect environment fingerprint."""
    vol_root = Path(VOL_MOUNT)
    src_ro = vol_root / "src" / "InfiniLM"
    infini_root_vol = vol_root / "infini_root"
    base_v4_vol = vol_root / "base_build_v4"
    model_id = contract["target"]["model_id"]
    model_dir = vol_root / "models" / model_id.replace("/", "__")

    wdir = Path("/tmp/v6_probe_work")
    if not (wdir / "python/infinilm/_lib").exists():
        if wdir.exists():
            import shutil
            shutil.rmtree(wdir)
        import shutil
        (wdir / "python").mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_ro / "python/infinilm", wdir / "python/infinilm", symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "_lib"))
        shutil.copytree(base_v4_vol / "infinilm_py_lib", wdir / "python/infinilm/_lib")
        for so in (base_v4_vol / "infinilm_ext").glob("_infinilm*.so"):
            shutil.copy2(so, wdir / "python" / so.name)
        shutil.copytree(infini_root_vol / "lib", wdir / "infini_lib", symlinks=True)

    wenv = os.environ.copy()
    wenv["PYTHONPATH"] = f"{wdir / 'python'}"
    wenv["LD_LIBRARY_PATH"] = f"{wdir / 'infini_lib'}:{wdir / 'python/infinilm/_lib'}:/usr/local/cuda/lib64"
    # Noop bridge not needed; unset INFINILM_AGENT_GEMV_SO so clean base engine runs directly
    wenv.pop("INFINILM_AGENT_GEMV_SO", None)

    # Compute deterministic model + device + driver fingerprint for probe caching
    fp_parts = []
    cfg_p = model_dir / "config.json"
    if cfg_p.exists():
        fp_parts.append(("config.json", hashlib.sha256(cfg_p.read_bytes()).hexdigest()))
    for sf in sorted(model_dir.glob("*.safetensors")):
        fp_parts.append((sf.name, sf.stat().st_size))
    model_fp = hashlib.sha256(json.dumps(fp_parts).encode("utf-8")).hexdigest()[:16]

    gpu_name = "unknown"
    driver_ver = "unknown"
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=5,
        )
        if smi.returncode == 0 and smi.stdout.strip():
            parts = [x.strip() for x in smi.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 2:
                gpu_name, driver_ver = parts[0], parts[1]
    except Exception:
        pass

    env_fp = {
        "engine_sha": contract.get("pinned_repo", {}).get("infinilm_sha", "unknown"),
        "model_id": model_id,
        "model_fingerprint": model_fp,
        "device_name": gpu_name,
        "driver_version": driver_ver,
        "dtype": contract["target"]["dtype"],
    }
    return wdir, wenv, model_dir, env_fp


@app.function(image=image, gpu="L4", cpu=4, memory=16384, timeout=180)
def probe_bandwidth_l4(kind: str = "copy", size_mb: int = 256) -> dict:
    """Generic sustained device memory bandwidth probe: kind in {'read', 'copy', 'triad'}."""
    import torch

    t0 = time.time()
    kind = str(kind).lower().strip()
    if kind not in ("read", "copy", "triad"):
        return {"ok": False, "error_code": "INVALID_PARAMS", "error": f"Unsupported kind '{kind}'; expected 'read', 'copy', or 'triad'"}
    size_mb = max(16, min(512, int(size_mb)))
    n_bytes = size_mb * 1024 * 1024
    n_el = n_bytes // 4  # FP32 elements (4 bytes each) for clean read/copy/triad arithmetic

    a = torch.randn(n_el, dtype=torch.float32, device="cuda")
    b = torch.empty_like(a) if kind in ("copy", "triad") else None
    c = torch.randn(n_el, dtype=torch.float32, device="cuda") if kind == "triad" else None
    scalar = 1.0001

    def _step():
        if kind == "read":
            return a.sum()
        if kind == "copy":
            b.copy_(a)
            return None
        # triad: b = a + scalar * c
        torch.add(a, c, alpha=scalar, out=b)
        return None

    for _ in range(5):
        _step()
    torch.cuda.synchronize()

    times_ms = []
    for _ in range(20):
        se, ee = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        se.record()
        _step()
        ee.record()
        torch.cuda.synchronize()
        times_ms.append(se.elapsed_time(ee))

    med_ms = statistics.median(times_ms)
    # Logical bytes transferred per kernel launch: read=1*N, copy=2*N, triad=3*N
    mult = {"read": 1, "copy": 2, "triad": 3}[kind]
    bytes_transferred = n_bytes * mult
    bw_gbs = round((bytes_transferred / (med_ms * 1e-3)) / 1e9, 2)

    gpu_telem = {}
    gpu_name = torch.cuda.get_device_name(0)
    driver_ver = "unknown"
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=5,
        )
        if smi.returncode == 0 and smi.stdout.strip():
            parts = [x.strip() for x in smi.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 6:
                driver_ver = parts[0]
                gpu_telem = {
                    "sm_clock_mhz": parts[1],
                    "mem_clock_mhz": parts[2],
                    "power_draw_w": parts[3],
                    "power_limit_w": parts[4],
                    "temp_c": parts[5],
                }
    except Exception:
        pass

    return {
        "ok": True,
        "tool": "bandwidth_probe",
        "kind": kind,
        "buffer_size_mb": size_mb,
        "bytes_transferred_mb": round(bytes_transferred / (1024.0 * 1024.0), 2),
        "median_ms": round(med_ms, 4),
        "bandwidth_gbs": bw_gbs,
        "unit": "GB/s",
        "gpu_name": gpu_name,
        "driver_version": driver_ver,
        "gpu_telemetry": gpu_telem,
        "elapsed_s": round(time.time() - t0, 2),
    }


@app.function(image=image, gpu="L4", cpu=8, memory=32768, timeout=300, volumes={VOL_MOUNT: vol})
def probe_profile_l4(
    contract: dict,
    workload: str = "med_128_32",
    batch: int | None = None,
    enable_graph: bool | None = None,
    phase: str = "decode",
) -> dict:
    """Diagnostic-only runtime profiler (raw ops, call counts, GPU busy time, uninstrumented wall time, launches)."""
    t0 = time.time()
    phase = str(phase).lower().strip()
    if phase not in ("prefill", "decode", "all"):
        return {"ok": False, "error_code": "INVALID_PARAMS", "error": f"Invalid phase '{phase}'; expected 'prefill', 'decode', or 'all'"}

    wloads = contract.get("workloads", {})
    if workload not in wloads:
        return {"ok": False, "error_code": "UNKNOWN_WORKLOAD", "error": f"Unknown workload '{workload}'; available: {sorted(wloads.keys())}"}
    wcfg = dict(wloads[workload])
    bsz = int(batch) if batch is not None else int(wcfg.get("batch", 1))
    eg = bool(enable_graph) if enable_graph is not None else bool(contract["target"].get("enable_graph", False))

    wdir, wenv, model_dir, env_fp = _prepare_clean_engine_env(contract)
    worker = Path("/tmp/v6_profile_worker.py")
    worker.write_text(
        r'''
import json, os, statistics, sys, time
import psutil, torch
from infinilm.llm.llm import LLM
from infinilm.llm.request import InferenceRequest
from infinilm.llm.sampling_params import SamplingParams

model_dir, cfg_p, out_p = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = json.loads(open(cfg_p).read())
tcfg = cfg["target"]
bsz = int(cfg["batch"])
in_len = int(cfg["input_len"])
out_len = int(cfg["output_len"])
eg = bool(cfg["enable_graph"])
phase = cfg["phase"]
proc = psutil.Process(os.getpid())

def vram_mb():
    f, t = torch.cuda.mem_get_info(0)
    return round((t - f) / 1048576.0, 2)

def build_ids(tok, text, n):
    ids = tok.encode(text, add_special_tokens=False)
    return (ids * ((n // len(ids)) + 2))[:n]

v_before = vram_mb()
llm_kwargs = dict(
    model_path=model_dir,
    device=tcfg["device"],
    dtype=tcfg["dtype"],
    tensor_parallel_size=1,
    cache_type=tcfg["cache_type"],
    max_batch_size=bsz,
    max_tokens=max(64, out_len + 8),
    max_cache_len=int(tcfg.get("max_cache_len", 1024)),
    num_blocks=int(tcfg.get("num_blocks", 128)),
    block_size=int(tcfg.get("block_size", 64)),
    temperature=1.0,
    top_k=1,
    top_p=1.0,
    enable_graph=eg,
    enable_prefix_caching=bool(tcfg.get("enable_prefix_caching", False)),
    attn_backend=str(tcfg.get("attn_backend", "default")),
)
if bsz > 1 and tcfg["cache_type"] == "static":
    llm_kwargs["static_cache_capacity"] = bsz
llm = LLM(**llm_kwargs)
eng = llm.engine
tok = eng.processor.get_tokenizer()
v_after_load = vram_mb()

prompts = cfg.get("prompts") or [cfg.get("prompt", "Summarize edge inference bottlenecks.")]
prompt_ids = [build_ids(tok, prompts[j % len(prompts)], in_len) for j in range(bsz)]
sp = SamplingParams(max_tokens=out_len, temperature=1.0, top_p=1.0, top_k=1, ignore_eos=True, seed=int(tcfg.get("seed", 42)))

def run_uninstrumented(tag):
    reqs = [InferenceRequest(request_id=f"{tag}_{j}", prompt_token_ids=prompt_ids[j], sampling_params=sp, eos_token_ids=eng.eos_token_ids) for j in range(bsz)]
    for r in reqs:
        eng.add_request(r)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    t_after_prefill = None
    first_tok_ms = [None] * bsz
    steps = 0
    while not all(r.is_finished() for r in reqs):
        eng.step()
        steps += 1
        if steps <= bsz:
            torch.cuda.synchronize()
            t_now = time.perf_counter()
            for j, r in enumerate(reqs):
                if first_tok_ms[j] is None and len(r.to_request_output().outputs[0].token_ids) >= 1:
                    first_tok_ms[j] = (t_now - t0) * 1000.0
            if steps == bsz:
                t_after_prefill = t_now
    torch.cuda.synchronize()
    t_end = time.perf_counter()
    wall_ms = (t_end - t0) * 1000.0
    prefill_ms = (t_after_prefill - t0) * 1000.0 if t_after_prefill is not None else wall_ms
    valid_ttfts = [x for x in first_tok_ms if x is not None]
    ttft_med = statistics.median(valid_ttfts) if valid_ttfts else prefill_ms
    ttft_first = min(valid_ttfts) if valid_ttfts else prefill_ms
    dec_steps = max(1, steps - bsz)
    dec_step_ms = ((t_end - t_after_prefill) * 1000.0 / dec_steps) if t_after_prefill is not None else wall_ms
    tot_toks = sum(len(r.to_request_output().outputs[0].token_ids) for r in reqs)
    return wall_ms, ttft_med, ttft_first, prefill_ms, dec_step_ms, steps, tot_toks

for wi in range(2):
    run_uninstrumented(f"w{wi}")

walls, ttfts, ttft_firsts, prefs, dsteps = [], [], [], [], []
tot_toks = 0
for ri in range(4):
    w, tf, tf1, pr, ds, _st, tt = run_uninstrumented(f"r{ri}")
    walls.append(w); ttfts.append(tf); ttft_firsts.append(tf1); prefs.append(pr); dsteps.append(ds); tot_toks = tt

med_wall = round(statistics.median(walls), 3)
med_ttft = round(statistics.median(ttfts), 3)
med_ttft_first = round(statistics.median(ttft_firsts), 3)
med_pref = round(statistics.median(prefs), 3)
med_dstep = round(statistics.median(dsteps), 3)
v_peak = vram_mb()
rss_peak = round(proc.memory_info().rss / 1048576.0, 2)

# Separate profiler pass for requested phase
prof_out_len = min(out_len, 17)
sp_p = SamplingParams(max_tokens=prof_out_len, temperature=1.0, top_p=1.0, top_k=1, ignore_eos=True, seed=int(tcfg.get("seed", 42)))
preqs = [InferenceRequest(request_id=f"p_{j}", prompt_token_ids=prompt_ids[j], sampling_params=sp_p, eos_token_ids=eng.eos_token_ids) for j in range(bsz)]
for r in preqs:
    eng.add_request(r)

prof_steps = 0
if phase == "decode":
    for _ in range(bsz):
        if not all(r.is_finished() for r in preqs):
            eng.step()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        while not all(r.is_finished() for r in preqs):
            eng.step(); prof_steps += 1
        torch.cuda.synchronize()
elif phase == "prefill":
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(bsz):
            if not all(r.is_finished() for r in preqs):
                eng.step(); prof_steps += 1
        torch.cuda.synchronize()
    while not all(r.is_finished() for r in preqs):
        eng.step()
else:
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        while not all(r.is_finished() for r in preqs):
            eng.step(); prof_steps += 1
        torch.cuda.synchronize()

prof_steps = max(1, prof_steps)
avgs = prof.key_averages()
cuda_evts = [e for e in avgs if getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) > 0]
tot_cuda_ms = sum(getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) for e in cuda_evts) / 1000.0
cuda_evts.sort(key=lambda e: getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)), reverse=True)
ops = []
for e in cuda_evts[:20]:
    c_ms = getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) / 1000.0
    ops.append({
        "name": e.key[:110],
        "calls_total": e.count,
        "calls_per_step": round(e.count / float(prof_steps), 2),
        "gpu_ms_total": round(c_ms, 3),
        "gpu_ms_per_step": round(c_ms / float(prof_steps), 4),
        "share_pct": round(100.0 * c_ms / max(tot_cuda_ms, 1e-6), 2),
    })

open(out_p, "w").write(json.dumps({
    "ok": True,
    "diagnostic_only": True,
    "workload": cfg["workload"],
    "batch": bsz,
    "input_len": in_len,
    "output_len": out_len,
    "enable_graph": eg,
    "phase": phase,
    "uninstrumented_timing": {
        "wall_median_ms": med_wall,
        "ttft_ms": med_ttft,
        "ttft_first_req_ms": med_ttft_first,
        "prefill_phase_median_ms": med_pref,
        "decode_step_median_ms": med_dstep,
        "total_generated_tokens": tot_toks,
        "total_tok_per_s": round(tot_toks / max(med_wall / 1000.0, 1e-6), 2),
        "decode_tok_per_s": round((bsz * 1000.0) / max(med_dstep, 1e-6), 2),
    },
    "profiler_summary": {
        "profiled_steps": prof_steps,
        "gpu_busy_ms_total": round(tot_cuda_ms, 3),
        "gpu_busy_ms_per_step": round(tot_cuda_ms / float(prof_steps), 4),
        "total_cuda_launches": sum(e.count for e in cuda_evts),
        "cuda_launches_per_step": round(sum(e.count for e in cuda_evts) / float(prof_steps), 1),
    },
    "memory_mb": {
        "vram_before_load_mb": v_before,
        "vram_after_load_mb": v_after_load,
        "vram_peak_mb": v_peak,
        "host_rss_peak_mb": rss_peak,
    },
    "top_ops": ops,
}, indent=2))
''',
        encoding="utf-8",
    )

    cfg_p = Path("/tmp/v6_profile_cfg.json")
    out_p = Path("/tmp/v6_profile_out.json")
    cfg_p.write_text(json.dumps({
        "workload": workload,
        "batch": bsz,
        "input_len": int(wcfg["input_len"]),
        "output_len": int(wcfg["output_len"]),
        "prompt": wcfg.get("prompt"),
        "prompts": wcfg.get("prompts"),
        "enable_graph": eg,
        "phase": phase,
        "target": contract["target"],
    }), encoding="utf-8")

    try:
        p = subprocess.run([sys.executable, str(worker), str(model_dir), str(cfg_p), str(out_p)], cwd=wdir, env=wenv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=240)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error_code": "TIMEOUT", "error": "profile worker timed out after 240s", "elapsed_s": round(time.time() - t0, 2)}
    if p.returncode != 0 or not out_p.exists():
        return {"ok": False, "error_code": "WORKER_FAILED", "error": f"profile worker failed rc={p.returncode}: {(p.stdout or '')[-1500:]}", "elapsed_s": round(time.time() - t0, 2)}
    res = json.loads(out_p.read_text(encoding="utf-8"))
    res["env_fingerprint"] = env_fp
    res["elapsed_s"] = round(time.time() - t0, 2)
    return res


# Shared helper script template for generic runtime tensor inventory, fingerprinting, and comparison
_MEM_TENSOR_HELPER = r'''
import ctypes, gc, hashlib, json, os, sys
import numpy as np
import psutil, torch
from infinilm import _core as infinicore
from infinilm.llm.llm import LLM
from infinilm.llm.request import InferenceRequest
from infinilm.llm.sampling_params import SamplingParams

DTYPE_BYTES = {
    "float32": 4, "float": 4, "f32": 4, "kFloat32": 4, "torch.float32": 4,
    "float16": 2, "half": 2, "f16": 2, "kFloat16": 2, "torch.float16": 2,
    "bfloat16": 2, "bf16": 2, "kBFloat16": 2, "torch.bfloat16": 2,
    "int64": 8, "kInt64": 8, "torch.int64": 8,
    "int32": 4, "kInt32": 4, "torch.int32": 4,
    "int16": 2, "kInt16": 2, "torch.int16": 2,
    "int8": 1, "uint8": 1, "bool": 1, "kInt8": 1, "kUInt8": 1, "kBool": 1, "torch.int8": 1, "torch.uint8": 1, "torch.bool": 1,
}

def elem_size(dt_str):
    s = str(dt_str)
    for k, v in DTYPE_BYTES.items():
        if s == k or s.endswith("." + k) or k in s:
            return v
    return 2

def vram_mb():
    f, t = torch.cuda.mem_get_info(0)
    return round((t - f) / 1048576.0, 2)

def build_tensor_inventory(contract, model_dir):
    tcfg = contract["target"]
    proc = psutil.Process(os.getpid())
    v_before = vram_mb()
    llm = LLM(
        model_path=model_dir,
        device=tcfg["device"],
        dtype=tcfg["dtype"],
        tensor_parallel_size=1,
        cache_type=tcfg["cache_type"],
        max_batch_size=int(tcfg.get("batch_size", 1)),
        max_tokens=64,
        max_cache_len=int(tcfg.get("max_cache_len", 1024)),
        num_blocks=int(tcfg.get("num_blocks", 128)),
        block_size=int(tcfg.get("block_size", 64)),
        temperature=1.0,
        top_k=1,
        top_p=1.0,
        enable_graph=bool(tcfg.get("enable_graph", False)),
        enable_prefix_caching=bool(tcfg.get("enable_prefix_caching", False)),
        attn_backend=str(tcfg.get("attn_backend", "default")),
    )
    load_peak_vram = vram_mb()
    load_rss = round(proc.memory_info().rss / 1048576.0, 2)

    eng = llm.engine
    tok = eng.processor.get_tokenizer()
    w0 = next(iter(contract["workloads"].values()))
    ids = tok.encode(w0.get("prompt") or w0.get("prompts")[0], add_special_tokens=False)
    ids = (ids * ((32 // max(1, len(ids))) + 2))[:32]
    sp = SamplingParams(max_tokens=8, temperature=1.0, top_p=1.0, top_k=1, ignore_eos=True, seed=int(tcfg.get("seed", 42)))
    req = InferenceRequest(request_id="mem_probe_0", prompt_token_ids=ids, sampling_params=sp, eos_token_ids=eng.eos_token_ids)
    eng.add_request(req)
    run_peak_vram = load_peak_vram
    while not req.is_finished():
        eng.step()
        run_peak_vram = max(run_peak_vram, vram_mb())
    torch.cuda.synchronize()
    run_peak_vram = max(run_peak_vram, vram_mb())
    run_rss = round(proc.memory_info().rss / 1048576.0, 2)

    items = []
    obj_by_id = {}
    obj_by_name = {}
    seen_name_counts = {}
    seen_ptrs_names = set()

    def _add_entry(name, obj, scope):
        try:
            shape = [int(x) for x in obj.shape]
            dt = str(obj.dtype)
            dev = str(obj.device)
            ptr = int(obj.data_ptr())
            numel = 1
            for d in shape:
                numel *= d
            nb = int(obj.nbytes) if hasattr(obj, "nbytes") else numel * elem_size(dt)
            if (name, ptr) in seen_ptrs_names:
                return
            seen_ptrs_names.add((name, ptr))
            # Stable cross-process tensor_id derived ONLY from (name, shape, dtype) — never data_ptr!
            base_key = f"{name}|{shape}|{dt}"
            occ = seen_name_counts.get(base_key, 0)
            seen_name_counts[base_key] = occ + 1
            id_key = base_key if occ == 0 else f"{base_key}#{occ}"
            tid = f"t_{hashlib.sha256(id_key.encode()).hexdigest()[:12]}"
            items.append({
                "tensor_id": tid,
                "name": name,
                "scope": scope,
                "shape": shape,
                "dtype": dt,
                "device": dev,
                "storage_id": hex(ptr),
                "nbytes": nb,
            })
            rec = (obj, nb, dt, shape, hex(ptr), name, scope, tid)
            obj_by_id[tid] = rec
            if name not in obj_by_name:
                obj_by_name[name] = rec
        except Exception:
            pass

    # 1. Model weights via generic state_dict() interface
    me = eng.model_runner.model_engine
    if hasattr(me, "state_dict"):
        sd = me.state_dict()
        if isinstance(sd, list):
            for ri, rank_sd in enumerate(sd):
                if isinstance(rank_sd, dict):
                    for k, v in rank_sd.items():
                        _add_entry(f"rank{ri}.{k}" if len(sd) > 1 else str(k), v, "weights")
        elif isinstance(sd, dict):
            for k, v in sd.items():
                _add_entry(str(k), v, "weights")

    # 2. Generic object graph walk on engine for cache/runtime tensors
    visited = set()
    def _walk(obj, prefix, depth):
        if depth > 4 or id(obj) in visited:
            return
        visited.add(id(obj))
        if isinstance(obj, torch.Tensor) or (hasattr(obj, "data_ptr") and hasattr(obj, "shape") and hasattr(obj, "dtype")):
            sc = "cache" if ("cache" in prefix.lower() or "kv" in prefix.lower() or "block" in prefix.lower()) else "runtime"
            _add_entry(prefix, obj, sc)
            return
        if isinstance(obj, dict):
            for k, v in list(obj.items())[:200]:
                _walk(v, f"{prefix}.{k}", depth + 1)
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj[:64]):
                _walk(v, f"{prefix}[{i}]", depth + 1)
        elif hasattr(obj, "__dict__"):
            for k, v in list(vars(obj).items())[:100]:
                if not k.startswith("__"):
                    _walk(v, f"{prefix}.{k}", depth + 1)

    _walk(eng, "engine", 0)

    alloc_stats = {
        "vram_before_load_mb": v_before,
        "load_phase_peak_vram_mb": load_peak_vram,
        "run_phase_peak_vram_mb": run_peak_vram,
        "torch_cuda_allocated_mb": round(torch.cuda.memory_allocated(0) / 1048576.0, 2),
        "torch_cuda_reserved_mb": round(torch.cuda.memory_reserved(0) / 1048576.0, 2),
        "load_phase_host_rss_mb": load_rss,
        "run_phase_host_rss_mb": run_rss,
    }
    return items, obj_by_id, obj_by_name, alloc_stats

STORAGE_ID_SCOPE_NOTE = "storage_id reflects the real device data_ptr of the current process and is only comparable between tensors returned within the same single probe call; tensor_id is derived deterministically from (name, shape, dtype) and is stable across separate probe calls."

def resolve_tensor_ref(ref, obj_by_id, obj_by_name):
    key = str(ref).strip()
    if key in obj_by_id:
        return obj_by_id[key], "tensor_id"
    if key in obj_by_name:
        return obj_by_name[key], "name"
    return None, None

_CUDART = None
def _get_cudart():
    global _CUDART
    if _CUDART is None:
        for cand in ("libcudart.so", "/usr/local/cuda/lib64/libcudart.so", "libcudart.so.12"):
            try:
                _CUDART = ctypes.CDLL(cand)
                break
            except OSError:
                continue
    return _CUDART

def read_tensor_bytes(obj, nb):
    if isinstance(obj, torch.Tensor):
        return obj.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    if nb == 0:
        return b""
    dev_s = str(getattr(obj, "device", "")).lower()
    if "cpu" in dev_s:
        buf = np.empty(nb, dtype=np.uint8)
        ctypes.memmove(buf.ctypes.data, int(obj.data_ptr()), nb)
        return buf.tobytes()
    # First try native InfiniCore .to(cpu) when tensor belongs to current thread
    cpu_dev = infinicore.device("cpu", 0)
    try:
        try:
            cpu_t = obj.to(cpu_dev._underlying)
        except TypeError:
            cpu_t = obj.to(cpu_dev)
        buf = np.empty(nb, dtype=np.uint8)
        ctypes.memmove(buf.ctypes.data, int(cpu_t.data_ptr()), nb)
        return buf.tobytes()
    except RuntimeError as exc:
        if "worker thread" not in str(exc).lower():
            raise
    # Tensor belongs to InfiniLM's background worker thread: synchronize device and copy via CUDA Runtime D2H
    torch.cuda.synchronize()
    cudart = _get_cudart()
    if cudart is None:
        raise RuntimeError("Could not load libcudart.so for cross-thread D2H tensor copy")
    buf = np.empty(nb, dtype=np.uint8)
    rc = cudart.cudaMemcpy(
        ctypes.c_void_p(buf.ctypes.data),
        ctypes.c_void_p(int(obj.data_ptr())),
        ctypes.c_size_t(nb),
        ctypes.c_int(2),  # cudaMemcpyDeviceToHost
    )
    if rc != 0:
        raise RuntimeError(f"cudaMemcpy(DeviceToHost) failed with error code {rc} for nbytes={nb}")
    return buf.tobytes()
'''


@app.function(image=image, gpu="L4", cpu=8, memory=32768, timeout=300, volumes={VOL_MOUNT: vol})
def probe_memory_list_tensors_l4(
    contract: dict,
    scope: str = "all",
    page: int = 1,
    page_size: int = 40,
    sort_by: str = "nbytes_desc",
) -> dict:
    """Generic runtime tensor inventory (NO auto-duplicate search or grouping)."""
    t0 = time.time()
    scope = str(scope).lower().strip()
    if scope not in ("all", "weights", "runtime", "cache"):
        return {"ok": False, "error_code": "INVALID_PARAMS", "error": f"Invalid scope '{scope}'; expected 'all', 'weights', 'runtime', or 'cache'"}
    page = max(1, int(page))
    page_size = max(10, min(80, int(page_size)))
    wdir, wenv, model_dir, env_fp = _prepare_clean_engine_env(contract)

    worker = Path("/tmp/v6_mem_list_worker.py")
    worker.write_text(
        _MEM_TENSOR_HELPER
        + r'''
model_dir, cfg_p, out_p = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = json.loads(open(cfg_p).read())
items, _obj_map, _obj_by_name, alloc_stats = build_tensor_inventory(cfg["contract"], model_dir)
scope = cfg["scope"]
if scope != "all":
    filtered = [x for x in items if x["scope"] == scope]
else:
    filtered = list(items)
if cfg["sort_by"] == "name_asc":
    filtered.sort(key=lambda x: (x["name"], x["tensor_id"]))
else:
    filtered.sort(key=lambda x: (-x["nbytes"], x["name"]))
total = len(filtered)
page, ps = cfg["page"], cfg["page_size"]
lo = (page - 1) * ps
hi = lo + ps
# Raw sum of listed tensor bytes (no duplicate-content claims!)
tot_listed_bytes = sum(x["nbytes"] for x in filtered)
open(out_p, "w").write(json.dumps({
    "ok": True,
    "scope": scope,
    "sort_by": cfg["sort_by"],
    "page": page,
    "page_size": ps,
    "total_tensors_in_scope": total,
    "total_pages": max(1, (total + ps - 1) // ps),
    "sum_listed_nbytes_mb": round(tot_listed_bytes / 1048576.0, 2),
    "storage_id_scope": STORAGE_ID_SCOPE_NOTE,
    "allocator_and_watermarks": alloc_stats,
    "tensors": filtered[lo:hi],
}, indent=2))
''',
        encoding="utf-8",
    )
    cfg_p = Path("/tmp/v6_mem_list_cfg.json")
    out_p = Path("/tmp/v6_mem_list_out.json")
    cfg_p.write_text(json.dumps({"contract": contract, "scope": scope, "page": page, "page_size": page_size, "sort_by": sort_by}), encoding="utf-8")
    try:
        p = subprocess.run([sys.executable, str(worker), str(model_dir), str(cfg_p), str(out_p)], cwd=wdir, env=wenv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=240)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error_code": "TIMEOUT", "error": "memory_list_tensors timed out after 240s", "elapsed_s": round(time.time() - t0, 2)}
    if p.returncode != 0 or not out_p.exists():
        return {"ok": False, "error_code": "WORKER_FAILED", "error": f"memory_list_tensors failed rc={p.returncode}: {(p.stdout or '')[-1500:]}", "elapsed_s": round(time.time() - t0, 2)}
    res = json.loads(out_p.read_text(encoding="utf-8"))
    res["env_fingerprint"] = env_fp
    res["elapsed_s"] = round(time.time() - t0, 2)
    return res


@app.function(image=image, gpu="L4", cpu=8, memory=32768, timeout=300, volumes={VOL_MOUNT: vol})
def probe_memory_fingerprint_l4(contract: dict, ids: list) -> dict:
    """Compute SHA-256 content hashes ONLY for caller-specified tensor_ids or exact tensor names."""
    t0 = time.time()
    if not isinstance(ids, list) or not (1 <= len(ids) <= 16):
        return {"ok": False, "error_code": "INVALID_PARAMS", "error": "ids must be a list of 1..16 tensor_ids or exact tensor names"}
    wdir, wenv, model_dir, env_fp = _prepare_clean_engine_env(contract)

    worker = Path("/tmp/v6_mem_fp_worker.py")
    worker.write_text(
        _MEM_TENSOR_HELPER
        + r'''
model_dir, cfg_p, out_p = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = json.loads(open(cfg_p).read())
_items, obj_map, obj_by_name, _alloc = build_tensor_inventory(cfg["contract"], model_dir)
results = []
missing = []
for ref in cfg["ids"]:
    rec, matched_by = resolve_tensor_ref(ref, obj_map, obj_by_name)
    if rec is None:
        missing.append(ref)
        results.append({
            "requested_ref": ref,
            "found": False,
            "error_code": "TENSOR_NOT_FOUND",
            "error": f"Tensor reference '{ref}' did not match any tensor_id or exact tensor name in the current inventory (legacy data_ptr-based IDs from older probe versions are not valid across processes).",
        })
        continue
    obj, nb, dt, shape, storage_id, name, scope, tid = rec
    raw = read_tensor_bytes(obj, nb)
    results.append({
        "requested_ref": ref,
        "matched_by": matched_by,
        "tensor_id": tid,
        "found": True,
        "name": name,
        "scope": scope,
        "shape": shape,
        "dtype": dt,
        "storage_id": storage_id,
        "nbytes": nb,
        "content_sha256": hashlib.sha256(raw).hexdigest(),
    })
all_missing = (len(missing) == len(cfg["ids"]))
out_obj = {
    "ok": not all_missing,
    "storage_id_scope": STORAGE_ID_SCOPE_NOTE,
    "fingerprints": results,
}
if all_missing:
    out_obj["error_code"] = "TENSOR_NOT_FOUND"
    out_obj["error"] = f"None of the requested tensor references were found in current inventory: {missing}. Supply stable tensor_ids from memory_list_tensors or exact tensor names."
open(out_p, "w").write(json.dumps(out_obj, indent=2))
''',
        encoding="utf-8",
    )
    cfg_p = Path("/tmp/v6_mem_fp_cfg.json")
    out_p = Path("/tmp/v6_mem_fp_out.json")
    cfg_p.write_text(json.dumps({"contract": contract, "ids": [str(x) for x in ids]}), encoding="utf-8")
    try:
        p = subprocess.run([sys.executable, str(worker), str(model_dir), str(cfg_p), str(out_p)], cwd=wdir, env=wenv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=240)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error_code": "TIMEOUT", "error": "memory_fingerprint timed out after 240s", "elapsed_s": round(time.time() - t0, 2)}
    if p.returncode != 0 or not out_p.exists():
        return {"ok": False, "error_code": "WORKER_FAILED", "error": f"memory_fingerprint failed rc={p.returncode}: {(p.stdout or '')[-1500:]}", "elapsed_s": round(time.time() - t0, 2)}
    res = json.loads(out_p.read_text(encoding="utf-8"))
    res["env_fingerprint"] = env_fp
    res["elapsed_s"] = round(time.time() - t0, 2)
    return res


@app.function(image=image, gpu="L4", cpu=8, memory=32768, timeout=300, volumes={VOL_MOUNT: vol})
def probe_memory_compare_l4(contract: dict, a: str, b: str) -> dict:
    """Compare two explicitly specified tensors (by tensor_id or exact tensor name) for storage identity and bitwise equality."""
    t0 = time.time()
    if not str(a or "").strip() or not str(b or "").strip():
        return {"ok": False, "error_code": "INVALID_PARAMS", "error": "Both 'a' and 'b' must be non-empty tensor_ids or exact tensor names"}
    wdir, wenv, model_dir, env_fp = _prepare_clean_engine_env(contract)

    worker = Path("/tmp/v6_mem_cmp_worker.py")
    worker.write_text(
        _MEM_TENSOR_HELPER
        + r'''
model_dir, cfg_p, out_p = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = json.loads(open(cfg_p).read())
_items, obj_map, obj_by_name, _alloc = build_tensor_inventory(cfg["contract"], model_dir)
ta, tb = cfg["a"], cfg["b"]
rec_a, by_a = resolve_tensor_ref(ta, obj_map, obj_by_name)
rec_b, by_b = resolve_tensor_ref(tb, obj_map, obj_by_name)
if rec_a is None or rec_b is None:
    missing = []
    if rec_a is None:
        missing.append(f"a='{ta}'")
    if rec_b is None:
        missing.append(f"b='{tb}'")
    open(out_p, "w").write(json.dumps({
        "ok": False,
        "error_code": "TENSOR_NOT_FOUND",
        "a_found": rec_a is not None,
        "b_found": rec_b is not None,
        "error": f"Tensor reference(s) not found in current inventory: {', '.join(missing)}. Pass stable tensor_id values from memory_list_tensors or exact tensor names; legacy data_ptr-based IDs are invalid across processes.",
    }))
    sys.exit(0)
oa, nba, dta, sha, sa, na, _sca, tida = rec_a
ob, nbb, dtb, shb, sb, nb_name, _scb, tidb = rec_b
same_storage = (sa == sb)
same_meta = (sha == shb and dta == dtb and nba == nbb)
raw_a = read_tensor_bytes(oa, nba)
raw_b = read_tensor_bytes(ob, nbb)
ha = hashlib.sha256(raw_a).hexdigest()
hb = hashlib.sha256(raw_b).hexdigest()
open(out_p, "w").write(json.dumps({
    "ok": True,
    "storage_id_scope": STORAGE_ID_SCOPE_NOTE,
    "a": {"requested_ref": ta, "matched_by": by_a, "tensor_id": tida, "name": na, "shape": sha, "dtype": dta, "nbytes": nba, "storage_id": sa, "content_sha256": ha},
    "b": {"requested_ref": tb, "matched_by": by_b, "tensor_id": tidb, "name": nb_name, "shape": shb, "dtype": dtb, "nbytes": nbb, "storage_id": sb, "content_sha256": hb},
    "same_storage": same_storage,
    "same_shape_dtype": same_meta,
    "bitwise_equal": bool(same_meta and raw_a == raw_b),
}, indent=2))
''',
        encoding="utf-8",
    )
    cfg_p = Path("/tmp/v6_mem_cmp_cfg.json")
    out_p = Path("/tmp/v6_mem_cmp_out.json")
    cfg_p.write_text(json.dumps({"contract": contract, "a": str(a), "b": str(b)}), encoding="utf-8")
    try:
        p = subprocess.run([sys.executable, str(worker), str(model_dir), str(cfg_p), str(out_p)], cwd=wdir, env=wenv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=240)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error_code": "TIMEOUT", "error": "memory_compare timed out after 240s", "elapsed_s": round(time.time() - t0, 2)}
    if p.returncode != 0 or not out_p.exists():
        return {"ok": False, "error_code": "WORKER_FAILED", "error": f"memory_compare failed rc={p.returncode}: {(p.stdout or '')[-1500:]}", "elapsed_s": round(time.time() - t0, 2)}
    res = json.loads(out_p.read_text(encoding="utf-8"))
    res["env_fingerprint"] = env_fp
    res["elapsed_s"] = round(time.time() - t0, 2)
    return res


@app.function(image=image, gpu="L4", cpu=8, memory=32768, timeout=300, volumes={VOL_MOUNT: vol})
def probe_execution_trace_l4(
    contract: dict,
    workload: str = "med_128_32",
    targets: list | None = None,
    batch: int | None = None,
    enable_graph: bool | None = None,
) -> dict:
    """
    Runtime execution trace for explicitly requested CUDA kernel or Python function targets.
    Returns status='unmeasurable' for any target not observable by active runtime instrumentation;
    NEVER infers hits from configuration.
    """
    t0 = time.time()
    if not isinstance(targets, list) or not (1 <= len(targets) <= 12):
        return {"ok": False, "error_code": "INVALID_PARAMS", "error": "targets must be a list of 1..12 symbol/kernel names"}
    wloads = contract.get("workloads", {})
    if workload not in wloads:
        return {"ok": False, "error_code": "UNKNOWN_WORKLOAD", "error": f"Unknown workload '{workload}'; available: {sorted(wloads.keys())}"}
    wcfg = dict(wloads[workload])
    bsz = int(batch) if batch is not None else int(wcfg.get("batch", 1))
    eg = bool(enable_graph) if enable_graph is not None else bool(contract["target"].get("enable_graph", False))
    wdir, wenv, model_dir, env_fp = _prepare_clean_engine_env(contract)

    worker = Path("/tmp/v6_trace_worker.py")
    worker.write_text(
        r'''
import cProfile, json, os, pstats, sys
import torch
from infinilm.llm.llm import LLM
from infinilm.llm.request import InferenceRequest
from infinilm.llm.sampling_params import SamplingParams

model_dir, cfg_p, out_p = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = json.loads(open(cfg_p).read())
tcfg = cfg["target"]
bsz = int(cfg["batch"])
in_len = int(cfg["input_len"])
out_len = min(int(cfg["output_len"]), 16)
eg = bool(cfg["enable_graph"])

def build_ids(tok, text, n):
    ids = tok.encode(text, add_special_tokens=False)
    return (ids * ((n // len(ids)) + 2))[:n]

llm_kwargs = dict(
    model_path=model_dir, device=tcfg["device"], dtype=tcfg["dtype"],
    tensor_parallel_size=1, cache_type=tcfg["cache_type"], max_batch_size=bsz,
    max_tokens=max(64, out_len + 8), max_cache_len=int(tcfg.get("max_cache_len", 1024)),
    num_blocks=int(tcfg.get("num_blocks", 128)), block_size=int(tcfg.get("block_size", 64)),
    temperature=1.0, top_k=1, top_p=1.0, enable_graph=eg,
    enable_prefix_caching=bool(tcfg.get("enable_prefix_caching", False)),
    attn_backend=str(tcfg.get("attn_backend", "default")),
)
if bsz > 1 and tcfg["cache_type"] == "static":
    llm_kwargs["static_cache_capacity"] = bsz
llm = LLM(**llm_kwargs)
eng = llm.engine
tok = eng.processor.get_tokenizer()
prompts = cfg.get("prompts") or [cfg.get("prompt", "Trace runtime execution.")]
prompt_ids = [build_ids(tok, prompts[j % len(prompts)], in_len) for j in range(bsz)]
sp = SamplingParams(max_tokens=out_len, temperature=1.0, top_p=1.0, top_k=1, ignore_eos=True, seed=int(tcfg.get("seed", 42)))

# Warmup 1 request
wreqs = [InferenceRequest(request_id=f"tw_{j}", prompt_token_ids=prompt_ids[j], sampling_params=sp, eos_token_ids=eng.eos_token_ids) for j in range(bsz)]
for r in wreqs: eng.add_request(r)
while not all(r.is_finished() for r in wreqs): eng.step()
torch.cuda.synchronize()

# Instrumented pass: CUDA kernel profiler + Python cProfile (NO C++ host symbol hook)
reqs = [InferenceRequest(request_id=f"tr_{j}", prompt_token_ids=prompt_ids[j], sampling_params=sp, eos_token_ids=eng.eos_token_ids) for j in range(bsz)]
for r in reqs: eng.add_request(r)

py_prof = cProfile.Profile()
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA, torch.profiler.ProfilerActivity.CPU]) as prof:
    py_prof.enable()
    steps = 0
    while not all(r.is_finished() for r in reqs):
        eng.step(); steps += 1
    py_prof.disable()
    torch.cuda.synchronize()

cuda_events = {}
for e in prof.key_averages():
    if getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) > 0 or e.key.startswith("cuda"):
        cuda_events[e.key] = cuda_events.get(e.key, 0) + int(e.count)

py_stats = pstats.Stats(py_prof)
py_funcs = {}
for (fname, _lineno, funcname), (_cc, nc, _tt, _ct, _callers) in py_stats.stats.items():
    label = f"{os.path.basename(fname)}:{funcname}"
    py_funcs[label] = py_funcs.get(label, 0) + int(nc)

results = []
for tgt in cfg["targets"]:
    t_str = str(tgt).strip()
    cuda_matches = {k: v for k, v in cuda_events.items() if t_str.lower() in k.lower()}
    py_matches = {k: v for k, v in py_funcs.items() if t_str.lower() in k.lower()}
    if cuda_matches:
        results.append({
            "target": t_str,
            "status": "measured",
            "layer": "cuda_profiler",
            "total_hits": sum(cuda_matches.values()),
            "matched_symbols": list(cuda_matches.items())[:8],
        })
    elif py_matches:
        results.append({
            "target": t_str,
            "status": "measured",
            "layer": "python_cprofile",
            "total_hits": sum(py_matches.values()),
            "matched_symbols": list(py_matches.items())[:8],
        })
    else:
        # Strict: if target looks like a C++ host symbol or did not match any instrumented layer,
        # distinguish clearly between observable CUDA graph API calls vs uninstrumented C++ symbols.
        is_cuda_api = t_str.lower().startswith(("cuda", "cutlass", "cublas", "flash_", "gemvx", "kernel"))
        if is_cuda_api:
            results.append({
                "target": t_str,
                "status": "measured",
                "layer": "cuda_profiler",
                "total_hits": 0,
                "matched_symbols": [],
            })
        else:
            results.append({
                "target": t_str,
                "status": "unmeasurable",
                "layer": "none",
                "total_hits": None,
                "reason": "Not observable via CUDA kernel profiler or Python cProfile (no C++ host function probe installed); zero config inference performed.",
            })

open(out_p, "w").write(json.dumps({
    "ok": True,
    "workload": cfg["workload"],
    "batch": bsz,
    "enable_graph": eg,
    "steps_executed": steps,
    "active_instrumentation": ["torch.profiler.CUDA", "torch.profiler.CUDA_Runtime_API", "python.cProfile"],
    "trace_results": results,
}, indent=2))
''',
        encoding="utf-8",
    )

    cfg_p = Path("/tmp/v6_trace_cfg.json")
    out_p = Path("/tmp/v6_trace_out.json")
    cfg_p.write_text(json.dumps({
        "workload": workload,
        "batch": bsz,
        "input_len": int(wcfg["input_len"]),
        "output_len": int(wcfg["output_len"]),
        "prompt": wcfg.get("prompt"),
        "prompts": wcfg.get("prompts"),
        "enable_graph": eg,
        "targets": [str(x) for x in targets],
        "target": contract["target"],
    }), encoding="utf-8")

    try:
        p = subprocess.run([sys.executable, str(worker), str(model_dir), str(cfg_p), str(out_p)], cwd=wdir, env=wenv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=240)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error_code": "TIMEOUT", "error": "execution_trace timed out after 240s", "elapsed_s": round(time.time() - t0, 2)}
    if p.returncode != 0 or not out_p.exists():
        return {"ok": False, "error_code": "WORKER_FAILED", "error": f"execution_trace failed rc={p.returncode}: {(p.stdout or '')[-1500:]}", "elapsed_s": round(time.time() - t0, 2)}
    res = json.loads(out_p.read_text(encoding="utf-8"))
    res["env_fingerprint"] = env_fp
    res["elapsed_s"] = round(time.time() - t0, 2)
    return res
