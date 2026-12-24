#!/usr/bin/env python3
"""
verify_v6_2_hardening.py: Evaluation-side hardening verification for cand_03 vs unmodified InfiniLM.
Does NOT modify cand_03 and does NOT count toward Agent score.

Covers Astra's two verification gaps in ONE single Modal L4 call (cost ~$0.30, well within $1.50 cap):
  1. Generalization & fallback across 6 scenarios:
     - B4_uneven_63_64_65_127 : cap=4, uneven prompts [63, 64, 65, 127], out=32
     - B4_even_37             : cap=4, equal prompts [37, 37, 37, 37], out=32
     - B2_even_64             : cap=2, equal prompts [64, 64], out=32
     - B3_even_64             : cap=3, equal prompts [64, 64, 64], out=32
     - B4_cap_2_reqs          : cap=4, only 2 requests [64, 64], out=32
     - B4_even_64_uneven_out  : cap=4, equal prompts [64, 64, 64, 64], uneven out [16, 24, 32, 40]
  2. Batch-path FP32 logits numerical comparison on concurrent_batch4:
     - cand_03 batched prefill compact last-position logits [4, V]
       vs unmodified base singleton prefill last-position logits [4, V]
       vs pure IEEE FP32 direct-safetensors reference logits [4, V]
  3. Pure unobserved-TTFT throughput (zero per-step cuda.synchronize / to_request_output) on
     concurrent_batch4 and med_128_32 (2 AB/BA pairs).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_NAME = "infinievo-v6-2-verify-l4"
VOLUME_NAME = "infinievo-v3-cache"
VOL_MOUNT = "/vol"

# Reuse EXACT same cached image as modal_v6_1_actions.py for 100% cache hit!
image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install(
        "git", "curl", "ca-certificates", "build-essential", "ccache",
        "ripgrep", "pkg-config", "unzip", "binutils",
    )
    .pip_install(
        "torch==2.5.1", "numpy", "psutil", "janus", "xxhash", "pybind11",
        "transformers>=4.51.0", "huggingface_hub", "accelerate", "safetensors",
        "sentencepiece", "cmake>=3.28", "ninja",
    )
    .run_commands(
        "curl -fsSL https://xmake.io/shget.text | bash",
        "ln -sf /root/.local/bin/xmake /usr/local/bin/xmake",
        "XMAKE_ROOT=y xmake --version",
    )
    .pip_install("pillow", "einops", "jinja2", "protobuf", "tiktoken", "pyyaml", "scipy")
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _materialize(candidate_id: str | None, tag: str) -> tuple[Path, dict]:
    vol_root = Path(VOL_MOUNT)
    src_ro = vol_root / "src" / "InfiniLM"
    infini_root_vol = vol_root / "infini_root"
    base_v4_vol = vol_root / "base_build_v4"

    rdir = Path(f"/tmp/v62_ver_{tag}")
    if rdir.exists():
        shutil.rmtree(rdir)
    (rdir / "python").mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_ro / "python/infinilm", rdir / "python/infinilm", symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "_lib"))
    shutil.copytree(base_v4_vol / "infinilm_py_lib", rdir / "python/infinilm/_lib")
    for so in (base_v4_vol / "infinilm_ext").glob("_infinilm*.so"):
        shutil.copy2(so, rdir / "python" / so.name)
    shutil.copytree(infini_root_vol / "lib", rdir / "infini_lib", symlinks=True)

    if candidate_id and candidate_id != "base":
        ws = vol_root / "workspaces_v6_1" / candidate_id
        ov_py = ws / "overrides" / "python" / "infinilm"
        if ov_py.exists():
            for p in ov_py.rglob("*"):
                if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
                    dst = rdir / "python/infinilm" / p.relative_to(ov_py)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, dst)
        art = ws / "artifacts"
        if (art / "infinilm_py_lib").exists():
            shutil.rmtree(rdir / "python/infinilm/_lib", ignore_errors=True)
            shutil.copytree(art / "infinilm_py_lib", rdir / "python/infinilm/_lib")
        if (art / "infinilm_ext").exists():
            for old_so in (rdir / "python").glob("_infinilm*.so"):
                old_so.unlink()
            for so in (art / "infinilm_ext").glob("_infinilm*.so"):
                shutil.copy2(so, rdir / "python" / so.name)
        if (art / "infini_lib").exists():
            for libf in (art / "infini_lib").iterdir():
                if libf.is_file() or libf.is_symlink():
                    dst = rdir / "infini_lib" / libf.name
                    if dst.exists() or dst.is_symlink():
                        dst.unlink()
                    shutil.copy2(libf, dst, follow_symlinks=False)

    wenv = os.environ.copy()
    wenv["PYTHONPATH"] = str(rdir / "python")
    wenv["LD_LIBRARY_PATH"] = f"{rdir / 'infini_lib'}:{rdir / 'python/infinilm/_lib'}:/usr/local/cuda/lib64"
    wenv.pop("INFINILM_AGENT_GEMV_SO", None)
    return rdir, wenv


_GEN_SCENARIO_WORKER = r'''
import json, os, statistics, sys, time
import psutil, torch
from infinilm.llm.llm import LLM
from infinilm.llm.request import InferenceRequest
from infinilm.llm.sampling_params import SamplingParams

model_dir, cfg_p, out_p = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = json.loads(open(cfg_p).read())
tcfg = cfg["target"]
sc = cfg["scenario"]
cap = int(sc["capacity"])
in_lens = [int(x) for x in sc["in_lens"]]
out_lens = [int(x) for x in sc["out_lens"]]
prompts = sc["prompts"]
n_reqs = len(in_lens)
pure_mode = bool(sc.get("pure_no_ttft_obs", False))
warmup = int(sc.get("warmup", 1))
repeats = int(sc.get("repeats", 1))
proc = psutil.Process(os.getpid())

def vram_mb():
    f, t = torch.cuda.mem_get_info(0)
    return round((t - f) / 1048576.0, 2)

def build_ids(tok, text, n):
    ids = tok.encode(text, add_special_tokens=False)
    return (ids * ((n // max(1, len(ids))) + 2))[:n]

llm_kwargs = dict(
    model_path=model_dir,
    device=tcfg["device"],
    dtype=tcfg["dtype"],
    tensor_parallel_size=1,
    cache_type=tcfg["cache_type"],
    max_batch_size=cap,
    max_tokens=max(64, max(out_lens) + 8),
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
if cap > 1 and tcfg["cache_type"] == "static":
    llm_kwargs["static_cache_capacity"] = cap

llm = LLM(**llm_kwargs)
eng = llm.engine
tok = eng.processor.get_tokenizer()
load_peak_vram = vram_mb()

# Non-invasive runtime scheduler wrapper to observe batched vs singleton prefill hits
orig_schedule = eng.scheduler.schedule
sched_counts = {"batched_prefill_hits": 0, "singleton_prefill_hits": 0, "batched_prefill_widths": []}

def wrapped_schedule(*args, **kwargs):
    out = orig_schedule(*args, **kwargs)
    if out is not None and getattr(out, "is_prefill", False):
        n_s = len(getattr(out, "scheduled_requests", []) or [])
        if n_s > 1:
            sched_counts["batched_prefill_hits"] += 1
            sched_counts["batched_prefill_widths"].append(n_s)
        elif n_s == 1:
            sched_counts["singleton_prefill_hits"] += 1
    return out

eng.scheduler.schedule = wrapped_schedule

prompt_ids = [build_ids(tok, prompts[j % len(prompts)], in_lens[j]) for j in range(n_reqs)]
run_peak_vram = load_peak_vram

def run_once(tag, count_sched=False):
    global run_peak_vram
    if count_sched:
        sched_counts["batched_prefill_hits"] = 0
        sched_counts["singleton_prefill_hits"] = 0
        sched_counts["batched_prefill_widths"] = []
    reqs = []
    for j in range(n_reqs):
        sp = SamplingParams(max_tokens=out_lens[j], temperature=1.0, top_p=1.0, top_k=1, ignore_eos=True, seed=int(tcfg.get("seed", 42)))
        reqs.append(InferenceRequest(request_id=f"{tag}_{j}", prompt_token_ids=prompt_ids[j], sampling_params=sp, eos_token_ids=eng.eos_token_ids))
    for r in reqs:
        eng.add_request(r)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    first_tok_ms = [None] * n_reqs
    if pure_mode:
        while not all(r.is_finished() for r in reqs):
            eng.step()
    else:
        while not all(r.is_finished() for r in reqs):
            eng.step()
            if any(x is None for x in first_tok_ms):
                torch.cuda.synchronize()
                t_now = time.perf_counter()
                for j, r in enumerate(reqs):
                    if first_tok_ms[j] is None and len(r.to_request_output().outputs[0].token_ids) >= 1:
                        first_tok_ms[j] = (t_now - t0) * 1000.0
    torch.cuda.synchronize()
    t_end = time.perf_counter()
    run_peak_vram = max(run_peak_vram, vram_mb())
    e2e_ms = (t_end - t0) * 1000.0
    outs = [list(r.to_request_output().outputs[0].token_ids) for r in reqs]
    tot_toks = sum(len(o) for o in outs)
    valid_ttfts = [x for x in first_tok_ms if x is not None]
    return e2e_ms, valid_ttfts, tot_toks, outs

for wi in range(warmup):
    run_once(f"w{wi}", count_sched=False)

e2es = []
all_ttfts = []
last_outs = []
tot_toks = 0
for ri in range(repeats):
    e, tf_list, tt, outs = run_once(f"r{ri}", count_sched=(ri == 0))
    e2es.append(e)
    if tf_list:
        all_ttfts.append(tf_list)
    tot_toks = tt
    last_outs = outs

med_e2e = round(statistics.median(e2es), 3)
tok_per_s = round(tot_toks / max(med_e2e / 1000.0, 1e-6), 2)
ttft_stats = None
if all_ttfts:
    # Take per-request TTFTs from the timed run (or median across repeats per request)
    flat = all_ttfts[0] if len(all_ttfts) == 1 else [statistics.median(run_t[j] for run_t in all_ttfts) for j in range(n_reqs)]
    ttft_stats = {
        "min_ms": round(min(flat), 3),
        "median_ms": round(statistics.median(flat), 3),
        "max_ms": round(max(flat), 3),
        "per_req_ms": [round(x, 3) for x in flat],
    }

open(out_p, "w").write(json.dumps({
    "ok": True,
    "name": sc["name"],
    "capacity": cap,
    "n_reqs": n_reqs,
    "in_lens": in_lens,
    "out_lens": out_lens,
    "pure_no_ttft_obs": pure_mode,
    "e2e_ms": med_e2e,
    "tok_per_s": tok_per_s,
    "total_tokens": tot_toks,
    "ttft": ttft_stats,
    "load_phase_peak_vram_mb": load_peak_vram,
    "run_phase_peak_vram_mb": run_peak_vram,
    "host_rss_peak_mb": round(proc.memory_info().rss / 1048576.0, 2),
    "batched_prefill_hits": sched_counts["batched_prefill_hits"],
    "singleton_prefill_hits": sched_counts["singleton_prefill_hits"],
    "batched_prefill_widths": sched_counts["batched_prefill_widths"],
    "output_token_ids": last_outs,
    "output_texts": [tok.decode(o, skip_special_tokens=False) for o in last_outs],
    "input_token_ids": prompt_ids,
}, indent=2))
'''


_BATCH_LOGITS_WORKER = r'''
import ctypes, inspect, json, sys
import numpy as np
import torch
from infinilm import _core as infinicore
from infinilm.llm.llm import LLM
from infinilm.llm.request import InferenceRequest
from infinilm.llm.sampling_params import SamplingParams

model_dir, cfg_p, role, out_npy, out_meta = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
cfg = json.loads(open(cfg_p).read())
tcfg = cfg["target"]
wcfg = cfg["workload"]
bsz = int(wcfg["batch"])
in_len = int(wcfg["input_len"])
prompts = wcfg["prompts"][:bsz]

def build_ids(tok, text, n):
    ids = tok.encode(text, add_special_tokens=False)
    return (ids * ((n // max(1, len(ids))) + 2))[:n]

def _to_bf16_u16(tensor):
    cpu_dev = infinicore.device("cpu", 0)
    try:
        cpu = tensor.to(cpu_dev)
    except TypeError:
        cpu = tensor.to(cpu_dev._underlying)
    if cpu.dtype == infinicore.bfloat16:
        raw = np.empty(cpu.shape, dtype=np.uint16)
        ctypes.memmove(raw.ctypes.data, cpu.data_ptr(), raw.nbytes)
        return raw
    arr = np.asarray(cpu.to_numpy(), dtype=np.float32)
    return (arr.view(np.uint32) >> 16).astype(np.uint16)

llm_kwargs = dict(
    model_path=model_dir,
    device=tcfg["device"],
    dtype=tcfg["dtype"],
    tensor_parallel_size=1,
    cache_type=tcfg["cache_type"],
    max_batch_size=bsz if role == "cand_batch" else 1,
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
if role == "cand_batch" and bsz > 1 and tcfg["cache_type"] == "static":
    llm_kwargs["static_cache_capacity"] = bsz

llm = LLM(**llm_kwargs)
eng = llm.engine
tok = eng.processor.get_tokenizer()
me = eng.model_runner.model_engine
prompt_ids = [build_ids(tok, prompts[j], in_len) for j in range(bsz)]

if role == "base_singleton":
    rows = []
    for j in range(bsz):
        p_ids = prompt_ids[j]
        p_in = infinicore.from_list([p_ids], dtype=infinicore.int64)
        p_pos = infinicore.from_list([list(range(len(p_ids)))], dtype=infinicore.int64)
        p_past = infinicore.from_list([0], dtype=infinicore.int32)
        p_tot = infinicore.from_list([len(p_ids)], dtype=infinicore.int32)
        p_off = infinicore.from_list([0, len(p_ids)], dtype=infinicore.int32)
        p_cu = infinicore.from_list([0, len(p_ids)], dtype=infinicore.int32)
        out = me.forward_raw(p_in, position_ids=p_pos, past_kv_lengths=p_past, total_kv_lengths=p_tot, input_offsets=p_off, cu_seqlens=p_cu, sample_all_positions=False)
        rows.append(_to_bf16_u16(out["logits"]).reshape(-1))
    arr = np.stack(rows, axis=0)
    np.save(out_npy, arr)
    open(out_meta, "w").write(json.dumps({"role": role, "shape": list(arr.shape), "prompt_ids": prompt_ids}))
else:
    # Drive cand_03's REAL batched scheduler + processor + compact_prefill_logits native C++ forward!
    sp = SamplingParams(max_tokens=32, temperature=1.0, top_p=1.0, top_k=1, ignore_eos=True, seed=int(tcfg.get("seed", 42)))
    reqs = [InferenceRequest(request_id=f"bl_{j}", prompt_token_ids=prompt_ids[j], sampling_params=sp, eos_token_ids=eng.eos_token_ids) for j in range(bsz)]
    for r in reqs:
        eng.add_request(r)
    sched_out = eng.scheduler.schedule()
    assert sched_out is not None and sched_out.is_prefill and len(sched_out.scheduled_requests) == bsz, (
        f"Expected batched prefill of width {bsz}, got is_prefill={getattr(sched_out, 'is_prefill', None)} len={len(getattr(sched_out, 'scheduled_requests', []))}"
    )
    model_input = eng.processor.prepare_inputs(sched_out)
    # Build exact native input with compact_prefill_logits=True (identical to model_runner.py:316!)
    sig_fr = inspect.signature(me.forward_raw).parameters
    fwd_kwargs = dict(model_input)
    fwd_kwargs.pop("temperature", None)
    fwd_kwargs.pop("top_k", None)
    fwd_kwargs.pop("top_p", None)
    fwd_kwargs.pop("random_values", None)
    fwd_kwargs.pop("sampling_rows", None)
    fwd_kwargs["sample_all_positions"] = False
    if "compact_prefill_logits" in sig_fr:
        fwd_kwargs["compact_prefill_logits"] = True
        out = me.forward_raw(**fwd_kwargs)
        raw_logits = _to_bf16_u16(out["logits"])
        used_api = "forward_raw(compact_prefill_logits=True)"
    else:
        # Call me._prepare_native_input + me._engine.forward directly with compact_prefill_logits=True
        prep_kwargs = dict(fwd_kwargs)
        prep_kwargs["compact_prefill_logits"] = True
        native_in = me._prepare_native_input(**prep_kwargs)
        assert getattr(native_in, "compact_prefill_logits", False) is True, "compact_prefill_logits flag not set on native_input"
        native_out = me._engine.forward(native_in)
        raw_logits = _to_bf16_u16(infinicore.Tensor(native_out.logits))
        used_api = "_prepare_native_input(compact_prefill_logits=True)+_engine.forward"

    raw_shape = list(raw_logits.shape)
    # Compact last-position logits should have exactly bsz rows (e.g. [4, 1, V] or [4, V]), NOT [4, 64, V]!
    if raw_logits.ndim == 3 and raw_logits.shape[1] == 1:
        arr = raw_logits[:, 0, :]
    elif raw_logits.ndim == 2 and raw_logits.shape[0] == bsz:
        arr = raw_logits
    elif raw_logits.ndim == 3 and raw_logits.shape[1] == in_len:
        # Fallback if raw returned full [4, 64, V], record explicitly!
        arr = raw_logits[:, -1, :]
    else:
        arr = raw_logits.reshape(bsz, -1)
    np.save(out_npy, arr)
    open(out_meta, "w").write(json.dumps({
        "role": role,
        "used_api": used_api,
        "raw_logits_shape": raw_shape,
        "compact_last_pos_verified": (len(raw_shape) == 2 and raw_shape[0] == bsz) or (len(raw_shape) == 3 and raw_shape[0] == bsz and raw_shape[1] == 1),
        "batched_width": len(sched_out.scheduled_requests),
        "shape": list(arr.shape),
        "prompt_ids": prompt_ids,
    }))
'''


_FP32_PREFILL_WORKER = r'''
import glob, json, math, os, sys
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

model_dir, meta_p, out_npy = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = json.loads(open(os.path.join(model_dir, "config.json")).read())
prompt_ids = json.loads(open(meta_p).read())["prompt_ids"]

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
    x1 = x[..., : head_dim // 2]
    x2 = x[..., head_dim // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

emb_w = sd["model.embed_tokens.weight"]
norm_w = sd["model.norm.weight"]
lm_w = sd.get("lm_head.weight", emb_w)

rows = []
with torch.no_grad():
    for p_ids in prompt_ids:
        S = len(p_ids)
        toks = torch.tensor(p_ids, dtype=torch.long, device="cuda")
        h = F.embedding(toks, emb_w)
        pos = torch.arange(S, dtype=torch.float32, device="cuda")
        freqs = torch.outer(pos, inv_freq)
        cos = torch.cos(freqs).unsqueeze(1)
        sin = torch.sin(freqs).unsqueeze(1)
        mask = torch.triu(torch.full((S, S), float("-inf"), dtype=torch.float32, device="cuda"), diagonal=1)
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
            scores = torch.matmul(q.transpose(0, 1), k.transpose(0, 1).transpose(-2, -1)) * scale + mask.unsqueeze(0)
            probs = F.softmax(scores, dim=-1)
            attn_out = torch.matmul(probs, v.transpose(0, 1)).transpose(0, 1).contiguous().view(S, n_heads * head_dim)
            h = h + F.linear(attn_out, sd[p + "self_attn.o_proj.weight"])
            x2 = rms_norm(h, sd[p + "post_attention_layernorm.weight"])
            gate = F.linear(x2, sd[p + "mlp.gate_proj.weight"])
            up = F.linear(x2, sd[p + "mlp.up_proj.weight"])
            h = h + F.linear(F.silu(gate) * up, sd[p + "mlp.down_proj.weight"])
        h = rms_norm(h, norm_w)
        last_logits = F.linear(h[-1:], lm_w)  # [1, V]
        rows.append(last_logits.cpu().numpy())

np.save(out_npy, np.concatenate(rows, axis=0).astype(np.float32))
'''


@app.function(image=image, gpu="L4", cpu=8, memory=32768, timeout=900, volumes={VOL_MOUNT: vol})
def run_cand03_hardening_suite_l4(contract: dict, candidate_id: str = "cand_03") -> dict:
    import numpy as np

    t0 = time.time()
    vol.reload()
    model_dir = Path(VOL_MOUNT) / "models" / contract["target"]["model_id"].replace("/", "__")
    b4_prompts = contract["workloads"]["concurrent_batch4"]["prompts"]
    med_prompt = contract["workloads"]["med_128_32"]["prompt"]

    base_rdir, base_env = _materialize(None, "base")
    cand_rdir, cand_env = _materialize(candidate_id, candidate_id)

    sc_worker = Path("/tmp/v62_sc_worker.py")
    sc_worker.write_text(_GEN_SCENARIO_WORKER, encoding="utf-8")

    # Part 1: 6 Generalization & Fallback Scenarios (1 run each!)
    scenarios = [
        {"name": "B4_uneven_63_64_65_127", "capacity": 4, "in_lens": [63, 64, 65, 127], "out_lens": [32, 32, 32, 32], "prompts": b4_prompts, "warmup": 1, "repeats": 1, "pure_no_ttft_obs": False},
        {"name": "B4_even_37", "capacity": 4, "in_lens": [37, 37, 37, 37], "out_lens": [32, 32, 32, 32], "prompts": b4_prompts, "warmup": 1, "repeats": 1, "pure_no_ttft_obs": False},
        {"name": "B2_even_64", "capacity": 2, "in_lens": [64, 64], "out_lens": [32, 32], "prompts": b4_prompts[:2], "warmup": 1, "repeats": 1, "pure_no_ttft_obs": False},
        {"name": "B3_even_64", "capacity": 3, "in_lens": [64, 64, 64], "out_lens": [32, 32, 32], "prompts": b4_prompts[:3], "warmup": 1, "repeats": 1, "pure_no_ttft_obs": False},
        {"name": "B4_cap_2_reqs", "capacity": 4, "in_lens": [64, 64], "out_lens": [32, 32], "prompts": b4_prompts[:2], "warmup": 1, "repeats": 1, "pure_no_ttft_obs": False},
        {"name": "B4_even_64_uneven_out", "capacity": 4, "in_lens": [64, 64, 64, 64], "out_lens": [16, 24, 32, 40], "prompts": b4_prompts, "warmup": 1, "repeats": 1, "pure_no_ttft_obs": False},
    ]

    def _run_sc(sc_def: dict, rdir: Path, env: dict, tag: str) -> dict:
        cfg_p = Path(f"/tmp/v62_cfg_{tag}.json")
        out_p = Path(f"/tmp/v62_out_{tag}.json")
        if out_p.exists():
            out_p.unlink()
        cfg_p.write_text(json.dumps({"target": contract["target"], "scenario": sc_def}), encoding="utf-8")
        p = subprocess.run([sys.executable, str(sc_worker), str(model_dir), str(cfg_p), str(out_p)], cwd=rdir, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
        if p.returncode != 0 or not out_p.exists():
            return {"ok": False, "error": f"{tag} failed rc={p.returncode}: {(p.stdout or '')[-1200:]}"}
        return json.loads(out_p.read_text(encoding="utf-8"))

    gen_results = []
    for sc in scenarios:
        b = _run_sc(sc, base_rdir, base_env, f"base_{sc['name']}")
        c = _run_sc(sc, cand_rdir, cand_env, f"cand_{sc['name']}")
        if not b.get("ok") or not c.get("ok"):
            gen_results.append({"name": sc["name"], "ok": False, "base_err": b.get("error"), "cand_err": c.get("error")})
            continue
        tok_exact = (b["output_token_ids"] == c["output_token_ids"])
        txt_exact = (b["output_texts"] == c["output_texts"])
        matched = sum(sum(1 for x, y in zip(g, e) if x == y) for g, e in zip(c["output_token_ids"], b["output_token_ids"]))
        total = sum(len(e) for e in b["output_token_ids"])
        gen_results.append({
            "name": sc["name"],
            "ok": True,
            "capacity": sc["capacity"],
            "in_lens": sc["in_lens"],
            "out_lens": sc["out_lens"],
            "token_exact": tok_exact,
            "text_exact": txt_exact,
            "matched_tokens": f"{matched}/{total}",
            "cand_hit_batched_prefill": c["batched_prefill_hits"] > 0,
            "cand_batched_prefill_hits": c["batched_prefill_hits"],
            "cand_singleton_prefill_hits": c["singleton_prefill_hits"],
            "cand_batched_widths": c["batched_prefill_widths"],
            "base_batched_prefill_hits": b["batched_prefill_hits"],
            "base_ttft": b["ttft"],
            "cand_ttft": c["ttft"],
            "ttft_med_improve_pct": round((b["ttft"]["median_ms"] - c["ttft"]["median_ms"]) / max(b["ttft"]["median_ms"], 1e-6) * 100.0, 2),
            "base_e2e_ms": b["e2e_ms"],
            "cand_e2e_ms": c["e2e_ms"],
            "e2e_improve_pct": round((b["e2e_ms"] - c["e2e_ms"]) / max(b["e2e_ms"], 1e-6) * 100.0, 2),
            "base_tok_per_s": b["tok_per_s"],
            "cand_tok_per_s": c["tok_per_s"],
            "tok_per_s_improve_pct": round((c["tok_per_s"] - b["tok_per_s"]) / max(b["tok_per_s"], 1e-6) * 100.0, 2),
            "base_run_vram_mb": b["run_phase_peak_vram_mb"],
            "cand_run_vram_mb": c["run_phase_peak_vram_mb"],
            "run_vram_delta_mb": round(c["run_phase_peak_vram_mb"] - b["run_phase_peak_vram_mb"], 2),
        })

    # Part 2: Batch-Path Last-Position Logits Numerical Control (concurrent_batch4)
    bl_worker = Path("/tmp/v62_bl_worker.py")
    bl_worker.write_text(_BATCH_LOGITS_WORKER, encoding="utf-8")
    bl_cfg = Path("/tmp/v62_bl_cfg.json")
    bl_cfg.write_text(json.dumps({"target": contract["target"], "workload": contract["workloads"]["concurrent_batch4"]}), encoding="utf-8")

    base_npy, base_meta_p = Path("/tmp/v62_base_bl.npy"), Path("/tmp/v62_base_bl.json")
    cand_npy, cand_meta_p = Path("/tmp/v62_cand_bl.npy"), Path("/tmp/v62_cand_bl.json")
    fp32_npy = Path("/tmp/v62_fp32_bl.npy")

    p_b = subprocess.run([sys.executable, str(bl_worker), str(model_dir), str(bl_cfg), "base_singleton", str(base_npy), str(base_meta_p)], cwd=base_rdir, env=base_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
    p_c = subprocess.run([sys.executable, str(bl_worker), str(model_dir), str(bl_cfg), "cand_batch", str(cand_npy), str(cand_meta_p)], cwd=cand_rdir, env=cand_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
    if p_b.returncode != 0 or p_c.returncode != 0:
        batch_logits_res = {"ok": False, "base_rc": p_b.returncode, "cand_rc": p_c.returncode, "base_out": (p_b.stdout or "")[-800:], "cand_out": (p_c.stdout or "")[-800:]}
    else:
        fp_worker = Path("/tmp/v62_fp32_bl_worker.py")
        fp_worker.write_text(_FP32_PREFILL_WORKER, encoding="utf-8")
        p_f = subprocess.run([sys.executable, str(fp_worker), str(model_dir), str(base_meta_p), str(fp32_npy)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=240)
        if p_f.returncode != 0:
            batch_logits_res = {"ok": False, "fp32_rc": p_f.returncode, "fp32_out": (p_f.stdout or "")[-800:]}
        else:
            b_f = (np.load(base_npy).astype(np.uint32) << 16).view(np.float32)
            c_f = (np.load(cand_npy).astype(np.uint32) << 16).view(np.float32)
            r_f = np.load(fp32_npy).astype(np.float32)

            def _cmp(x, ref):
                diff = np.abs(x - ref)
                kls = []
                top1_match = 0
                for i in range(x.shape[0]):
                    rv = ref[i] - ref[i].max()
                    xv = x[i] - x[i].max()
                    rp = np.exp(rv); rp /= rp.sum()
                    log_rp = rv - np.log(np.exp(rv).sum())
                    log_xp = xv - np.log(np.exp(xv).sum())
                    kls.append(max(0.0, float(np.sum(rp * (log_rp - log_xp)))))
                    if int(np.argmax(x[i])) == int(np.argmax(ref[i])):
                        top1_match += 1
                return {
                    "max_abs": round(float(diff.max()), 5),
                    "p99_abs": round(float(np.percentile(diff, 99)), 5),
                    "mean_abs": round(float(diff.mean()), 5),
                    "max_kl": round(float(np.max(kls)), 6),
                    "mean_kl": round(float(np.mean(kls)), 6),
                    "top1_exact": f"{top1_match}/{x.shape[0]}",
                }

            cand_meta = json.loads(cand_meta_p.read_text(encoding="utf-8"))
            batch_logits_res = {
                "ok": True,
                "cand_meta": {k: v for k, v in cand_meta.items() if k != "prompt_ids"},
                "cand_batch_vs_base_singleton": _cmp(c_f, b_f),
                "cand_batch_vs_fp32": _cmp(c_f, r_f),
                "base_singleton_vs_fp32": _cmp(b_f, r_f),
            }

    # Part 3: Pure Unobserved-TTFT Throughput (2 interleaved AB/BA pairs, ZERO per-step sync/observe!)
    pure_scenarios = [
        {"name": "pure_concurrent_batch4", "capacity": 4, "in_lens": [64, 64, 64, 64], "out_lens": [32, 32, 32, 32], "prompts": b4_prompts, "warmup": 2, "repeats": 4, "pure_no_ttft_obs": True},
        {"name": "pure_med_128_32", "capacity": 1, "in_lens": [128], "out_lens": [32], "prompts": [med_prompt], "warmup": 2, "repeats": 4, "pure_no_ttft_obs": True},
    ]
    pure_results = []
    for psc in pure_scenarios:
        b_runs, c_runs = [], []
        for pidx in range(2):
            order = [("base", base_rdir, base_env), ("cand", cand_rdir, cand_env)]
            if pidx % 2 == 1:
                order = list(reversed(order))
            for role, rdir, env in order:
                res = _run_sc(psc, rdir, env, f"{role}_{psc['name']}_p{pidx}")
                (b_runs if role == "base" else c_runs).append(res)
        tok_exact = all(b["output_token_ids"] == c["output_token_ids"] for b, c in zip(b_runs, c_runs))
        txt_exact = all(b["output_texts"] == c["output_texts"] for b, c in zip(b_runs, c_runs))
        b_e2e = round(statistics.median(x["e2e_ms"] for x in b_runs), 3)
        c_e2e = round(statistics.median(x["e2e_ms"] for x in c_runs), 3)
        b_tps = round(statistics.median(x["tok_per_s"] for x in b_runs), 2)
        c_tps = round(statistics.median(x["tok_per_s"] for x in c_runs), 2)
        p_e2e = [round((b["e2e_ms"] - c["e2e_ms"]) / max(b["e2e_ms"], 1e-6) * 100.0, 2) for b, c in zip(b_runs, c_runs)]
        p_tps = [round((c["tok_per_s"] - b["tok_per_s"]) / max(b["tok_per_s"], 1e-6) * 100.0, 2) for b, c in zip(b_runs, c_runs)]
        pure_results.append({
            "name": psc["name"],
            "ok": True,
            "token_exact": tok_exact,
            "text_exact": txt_exact,
            "cand_hit_batched_prefill": c_runs[0]["batched_prefill_hits"] > 0,
            "cand_batched_prefill_hits": c_runs[0]["batched_prefill_hits"],
            "base_e2e_ms": b_e2e,
            "cand_e2e_ms": c_e2e,
            "e2e_improve_pct": round(statistics.median(p_e2e), 2),
            "e2e_pairs_pct": p_e2e,
            "base_tok_per_s": b_tps,
            "cand_tok_per_s": c_tps,
            "tok_per_s_improve_pct": round(statistics.median(p_tps), 2),
            "tok_per_s_pairs_pct": p_tps,
            "base_run_vram_mb": b_runs[0]["run_phase_peak_vram_mb"],
            "cand_run_vram_mb": c_runs[0]["run_phase_peak_vram_mb"],
            "run_vram_delta_mb": round(c_runs[0]["run_phase_peak_vram_mb"] - b_runs[0]["run_phase_peak_vram_mb"], 2),
        })

    return {
        "ok": True,
        "candidate_id": candidate_id,
        "generalization_scenarios": gen_results,
        "batch_path_logits": batch_logits_res,
        "pure_throughput": pure_results,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from evidence_verifier import query_modal_metered_cost_usd
    from evo_loop_v6 import append_chained_jsonl, safe_sha256_file

    ap = argparse.ArgumentParser()
    ap.add_argument("--contract", default=str(REPO_ROOT / "experiment_v6_2_l4.json"))
    ap.add_argument("--runs-dir", default=str(REPO_ROOT / "runs_v6_2"))
    ap.add_argument("--candidate-id", default="cand_03")
    args = ap.parse_args()

    contract = json.loads(Path(args.contract).resolve().read_text(encoding="utf-8"))
    runs_dir = Path(args.runs_dir).resolve()
    modal_profile = contract["target"].get("modal_profile", "modal2")
    os.environ["MODAL_PROFILE"] = modal_profile

    ok0, b0, _ = query_modal_metered_cost_usd(modal_profile)
    with modal.enable_output():
        with app.run():
            res = run_cand03_hardening_suite_l4.remote(contract=contract, candidate_id=args.candidate_id)
    ok1, b1, _ = query_modal_metered_cost_usd(modal_profile)
    delta_usd = round(max(0.0, b1 - b0), 4) if (ok0 and ok1 and b0 is not None and b1 is not None) else None

    vdir = runs_dir / "verification"
    vdir.mkdir(parents=True, exist_ok=True)
    rec_path = vdir / f"{args.candidate_id}_eval_hardening.json"
    receipt = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "counts_toward_agent_score": False,
        "purpose": "Astra audit hardening verification for cand_03 (generalization/fallback, batch-path FP32 logits, pure unobserved-TTFT throughput)",
        "modal_billing_before_usd": b0,
        "modal_billing_after_usd": b1,
        "modal_billing_delta_usd": delta_usd,
        "results": res,
    }
    rec_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")

    # Record into runs_v6_2/ledger.jsonl (marked non-scoring eval_hardening_verification)
    append_chained_jsonl(
        runs_dir / "ledger.jsonl",
        {
            "entry_type": "eval_hardening_verification",
            "episode_id": f"v6.2-verify-{args.candidate_id}",
            "timestamp": receipt["timestamp"],
            "counts_toward_agent_score": False,
            "candidate_id": args.candidate_id,
            "receipt_path": f"verification/{rec_path.name}",
            "receipt_sha256": safe_sha256_file(rec_path),
            "modal_billing_delta_usd": delta_usd,
            "all_generalization_exact": all(x.get("ok") and x.get("token_exact") and x.get("text_exact") for x in res.get("generalization_scenarios", [])),
            "batch_logits_ok": bool((res.get("batch_path_logits") or {}).get("ok")),
            "all_pure_exact": all(x.get("ok") and x.get("token_exact") and x.get("text_exact") for x in res.get("pure_throughput", [])),
        },
    )
    print(f"\n[verify_v6_2_hardening] Done! Saved={rec_path} | delta=${delta_usd} | elapsed={res.get('elapsed_s')}s")


if __name__ == "__main__":
    main()
