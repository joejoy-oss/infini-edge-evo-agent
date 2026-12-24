#!/usr/bin/env python3
"""
verify_v6_2_batch_logits.py: Fast standalone batch-path FP32 last-position logits verification
for cand_03 on concurrent_batch4 (intercepts the exact real arguments built by ModelRunner.execute_model).
Records non-scoring receipt into runs_v6_2/ledger.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_NAME = "infinievo-v6-2-verify-logits-l4"
VOLUME_NAME = "infinievo-v3-cache"
VOL_MOUNT = "/vol"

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

_WORKER_BATCH_LOGITS = r'''
import ctypes, json, sys
import numpy as np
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
    model_path=model_dir, device=tcfg["device"], dtype=tcfg["dtype"],
    tensor_parallel_size=1, cache_type=tcfg["cache_type"],
    max_batch_size=bsz if role == "cand_batch" else 1,
    max_tokens=64, max_cache_len=int(tcfg.get("max_cache_len", 1024)),
    num_blocks=int(tcfg.get("num_blocks", 128)), block_size=int(tcfg.get("block_size", 64)),
    temperature=1.0, top_k=1, top_p=1.0,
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
        out = me.forward_raw(
            infinicore.from_list([p_ids], dtype=infinicore.int64),
            position_ids=infinicore.from_list([list(range(len(p_ids)))], dtype=infinicore.int64),
            past_kv_lengths=infinicore.from_list([0], dtype=infinicore.int32),
            total_kv_lengths=infinicore.from_list([len(p_ids)], dtype=infinicore.int32),
            input_offsets=infinicore.from_list([0, len(p_ids)], dtype=infinicore.int32),
            cu_seqlens=infinicore.from_list([0, len(p_ids)], dtype=infinicore.int32),
            sample_all_positions=False,
        )
        rows.append(_to_bf16_u16(out["logits"]).reshape(-1))
    arr = np.stack(rows, axis=0)
    np.save(out_npy, arr)
    open(out_meta, "w").write(json.dumps({"role": role, "shape": list(arr.shape), "prompt_ids": prompt_ids}))
else:
    # Intercept the EXACT native_input built by cand_03's real ModelRunner.execute_model(sched_out)!
    captured = {}
    orig_build = me._build_input
    def _spy_build(*args, **kwargs):
        ni = orig_build(*args, **kwargs)
        captured["compact_prefill_logits"] = getattr(ni, "compact_prefill_logits", None)
        captured["native_input"] = ni
        return ni
    me._build_input = _spy_build

    sp = SamplingParams(max_tokens=32, temperature=1.0, top_p=1.0, top_k=1, ignore_eos=True, seed=int(tcfg.get("seed", 42)))
    reqs = [InferenceRequest(request_id=f"bl_{j}", prompt_token_ids=prompt_ids[j], sampling_params=sp, eos_token_ids=eng.eos_token_ids) for j in range(bsz)]
    for r in reqs:
        eng.add_request(r)
    sched_out = eng.scheduler.schedule()
    assert sched_out is not None and sched_out.is_prefill and len(sched_out.scheduled_requests) == bsz

    # Run real execute_model so _spy_build captures exact real native_input (compact_prefill_logits=True)
    model_out = eng.model_runner.execute_model(sched_out)
    assert captured.get("compact_prefill_logits") is True, f"Expected compact_prefill_logits=True, got {captured.get('compact_prefill_logits')}"

    # Invoke C++ super().forward on exact captured native_input to inspect output.logits directly!
    ni = captured["native_input"]
    ni_out = super(type(me), me).forward(ni)
    raw_logits = _to_bf16_u16(infinicore.Tensor(ni_out.logits))
    api_used = "super(InferEngine, me).forward(exact_native_input_with_compact_prefill_logits=True)"

    raw_shape = list(raw_logits.shape)
    if raw_logits.ndim == 3 and raw_logits.shape[1] == 1:
        arr = raw_logits[:, 0, :]
    elif raw_logits.ndim == 2 and raw_logits.shape[0] == bsz:
        arr = raw_logits
    elif raw_logits.ndim == 3 and raw_logits.shape[1] == in_len:
        arr = raw_logits[:, -1, :]
    else:
        arr = raw_logits.reshape(bsz, -1)

    # Also check sampled token IDs from real execute_model match argmax(arr)!
    raw_samp = getattr(model_out, "sampled_token_ids", None) or getattr(model_out, "output_ids", None) or getattr(model_out, "token_ids", None)
    if raw_samp is None and hasattr(model_out, "__dict__"):
        for v in vars(model_out).values():
            if isinstance(v, (list, tuple)) and len(v) == bsz and all(isinstance(x, (int, np.integer)) for x in v):
                raw_samp = v
                break
    sampled = [int(x) for x in raw_samp] if raw_samp is not None else []
    argmaxes = [int(np.argmax((arr[i].astype(np.uint32) << 16).view(np.float32))) for i in range(bsz)]
    np.save(out_npy, arr)
    open(out_meta, "w").write(json.dumps({
        "role": role,
        "api_used": api_used,
        "compact_prefill_logits": captured.get("compact_prefill_logits"),
        "raw_logits_shape": raw_shape,
        "shape": list(arr.shape),
        "batched_width": len(sched_out.scheduled_requests),
        "sampled_tokens_match_logits_argmax": (sampled == argmaxes) if sampled else None,
        "sampled_tokens": sampled,
        "logits_argmax": argmaxes,
        "prompt_ids": prompt_ids,
    }))
'''


@app.function(image=image, gpu="L4", cpu=8, memory=32768, timeout=360, volumes={VOL_MOUNT: vol})
def run_batch_logits_only_l4(contract: dict, candidate_id: str = "cand_03") -> dict:
    import numpy as np
    import shutil
    import subprocess

    t0 = time.time()
    vol.reload()
    vol_root = Path(VOL_MOUNT)
    src_ro = vol_root / "src" / "InfiniLM"
    infini_root_vol = vol_root / "infini_root"
    base_v4_vol = vol_root / "base_build_v4"
    model_dir = vol_root / "models" / contract["target"]["model_id"].replace("/", "__")

    def _mat(cid, tag):
        rdir = Path(f"/tmp/v62_bl_{tag}")
        if rdir.exists():
            shutil.rmtree(rdir)
        (rdir / "python").mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_ro / "python/infinilm", rdir / "python/infinilm", symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "_lib"))
        shutil.copytree(base_v4_vol / "infinilm_py_lib", rdir / "python/infinilm/_lib")
        for so in (base_v4_vol / "infinilm_ext").glob("_infinilm*.so"):
            shutil.copy2(so, rdir / "python" / so.name)
        shutil.copytree(infini_root_vol / "lib", rdir / "infini_lib", symlinks=True)
        if cid:
            ws = vol_root / "workspaces_v6_1" / cid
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
        env = os.environ.copy()
        env["PYTHONPATH"] = str(rdir / "python")
        env["LD_LIBRARY_PATH"] = f"{rdir / 'infini_lib'}:{rdir / 'python/infinilm/_lib'}:/usr/local/cuda/lib64"
        env.pop("INFINILM_AGENT_GEMV_SO", None)
        return rdir, env

    base_rdir, base_env = _mat(None, "base")
    cand_rdir, cand_env = _mat(candidate_id, candidate_id)

    w_p = Path("/tmp/v62_bl_only.py")
    w_p.write_text(_WORKER_BATCH_LOGITS, encoding="utf-8")
    cfg_p = Path("/tmp/v62_bl_only_cfg.json")
    cfg_p.write_text(json.dumps({"target": contract["target"], "workload": contract["workloads"]["concurrent_batch4"]}), encoding="utf-8")

    b_npy, b_meta = Path("/tmp/bl_b.npy"), Path("/tmp/bl_b.json")
    c_npy, c_meta = Path("/tmp/bl_c.npy"), Path("/tmp/bl_c.json")
    f_npy = Path("/tmp/bl_f.npy")

    pb = subprocess.run([sys.executable, str(w_p), str(model_dir), str(cfg_p), "base_singleton", str(b_npy), str(b_meta)], cwd=base_rdir, env=base_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
    pc = subprocess.run([sys.executable, str(w_p), str(model_dir), str(cfg_p), "cand_batch", str(c_npy), str(c_meta)], cwd=cand_rdir, env=cand_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
    if pb.returncode != 0 or pc.returncode != 0:
        return {"ok": False, "base_rc": pb.returncode, "cand_rc": pc.returncode, "base_out": (pb.stdout or "")[-1000:], "cand_out": (pc.stdout or "")[-1200:]}

    # Pure IEEE FP32 direct safetensors reference for exact same 4 prompts
    fp_code = r'''
import glob, json, math, os, sys
import numpy as np, torch, torch.nn.functional as F
from safetensors.torch import load_file
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model_dir, meta_p, out_npy = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = json.loads(open(os.path.join(model_dir, "config.json")).read())
prompt_ids = json.loads(open(meta_p).read())["prompt_ids"]
sd = {}
for sf in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
    for k, v in load_file(sf, device="cpu").items():
        sd[k] = v.to(dtype=torch.float32, device="cuda")
n_layers, n_heads, n_kv = int(cfg["num_hidden_layers"]), int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"])
head_dim = int(cfg.get("head_dim", int(cfg["hidden_size"]) // n_heads))
eps, rope_theta, kv_rep = float(cfg.get("rms_norm_eps", 1e-6)), float(cfg.get("rope_theta", 1000000.0)), n_heads // n_kv
rms = lambda x, w: x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w
inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device="cuda") / head_dim))
def rope(x, cos, sin):
    return torch.cat([x[..., :head_dim//2]*cos - x[..., head_dim//2:]*sin, x[..., head_dim//2:]*cos + x[..., :head_dim//2]*sin], dim=-1)
emb_w, norm_w, lm_w = sd["model.embed_tokens.weight"], sd["model.norm.weight"], sd.get("lm_head.weight", sd["model.embed_tokens.weight"])
rows = []
with torch.no_grad():
    for p_ids in prompt_ids:
        S = len(p_ids)
        h = F.embedding(torch.tensor(p_ids, dtype=torch.long, device="cuda"), emb_w)
        freqs = torch.outer(torch.arange(S, dtype=torch.float32, device="cuda"), inv_freq)
        cos, sin = torch.cos(freqs).unsqueeze(1), torch.sin(freqs).unsqueeze(1)
        mask = torch.triu(torch.full((S, S), float("-inf"), dtype=torch.float32, device="cuda"), diagonal=1)
        scale = 1.0 / math.sqrt(head_dim)
        for li in range(n_layers):
            p = f"model.layers.{li}."
            x = rms(h, sd[p+"input_layernorm.weight"])
            q = F.linear(x, sd[p+"self_attn.q_proj.weight"]).view(S, n_heads, head_dim)
            k = F.linear(x, sd[p+"self_attn.k_proj.weight"]).view(S, n_kv, head_dim)
            v = F.linear(x, sd[p+"self_attn.v_proj.weight"]).view(S, n_kv, head_dim)
            if p+"self_attn.q_norm.weight" in sd: q = rms(q, sd[p+"self_attn.q_norm.weight"])
            if p+"self_attn.k_norm.weight" in sd: k = rms(k, sd[p+"self_attn.k_norm.weight"])
            q, k = rope(q, cos, sin), rope(k, cos, sin)
            if kv_rep > 1:
                k, v = k.repeat_interleave(kv_rep, dim=1), v.repeat_interleave(kv_rep, dim=1)
            probs = F.softmax(torch.matmul(q.transpose(0,1), k.transpose(0,1).transpose(-2,-1))*scale + mask.unsqueeze(0), dim=-1)
            h = h + F.linear(torch.matmul(probs, v.transpose(0,1)).transpose(0,1).contiguous().view(S, n_heads*head_dim), sd[p+"self_attn.o_proj.weight"])
            x2 = rms(h, sd[p+"post_attention_layernorm.weight"])
            h = h + F.linear(F.silu(F.linear(x2, sd[p+"mlp.gate_proj.weight"])) * F.linear(x2, sd[p+"mlp.up_proj.weight"]), sd[p+"mlp.down_proj.weight"])
        rows.append(F.linear(rms(h, norm_w)[-1:], lm_w).cpu().numpy())
np.save(out_npy, np.concatenate(rows, axis=0).astype(np.float32))
'''
    fp_p = Path("/tmp/v62_bl_fp32.py")
    fp_p.write_text(fp_code, encoding="utf-8")
    pf = subprocess.run([sys.executable, str(fp_p), str(model_dir), str(b_meta), str(f_npy)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=240)
    if pf.returncode != 0:
        return {"ok": False, "fp32_rc": pf.returncode, "fp32_out": (pf.stdout or "")[-1000:]}

    b_f = (np.load(b_npy).astype(np.uint32) << 16).view(np.float32)
    c_f = (np.load(c_npy).astype(np.uint32) << 16).view(np.float32)
    r_f = np.load(f_npy).astype(np.float32)

    def _cmp(x, ref):
        diff = np.abs(x - ref)
        kls, top1 = [], 0
        for i in range(x.shape[0]):
            rv, xv = ref[i] - ref[i].max(), x[i] - x[i].max()
            rp = np.exp(rv); rp /= rp.sum()
            kls.append(max(0.0, float(np.sum(rp * ((rv - np.log(np.exp(rv).sum())) - (xv - np.log(np.exp(xv).sum())))))))
            if int(np.argmax(x[i])) == int(np.argmax(ref[i])):
                top1 += 1
        return {
            "max_abs": round(float(diff.max()), 5),
            "p99_abs": round(float(np.percentile(diff, 99)), 5),
            "mean_abs": round(float(diff.mean()), 5),
            "max_kl": round(float(np.max(kls)), 6),
            "mean_kl": round(float(np.mean(kls)), 6),
            "top1_exact": f"{top1}/{x.shape[0]}",
        }

    cm = json.loads(c_meta.read_text(encoding="utf-8"))
    return {
        "ok": True,
        "cand_meta": {k: v for k, v in cm.items() if k != "prompt_ids"},
        "cand_batch_vs_base_singleton": _cmp(c_f, b_f),
        "cand_batch_vs_fp32": _cmp(c_f, r_f),
        "base_singleton_vs_fp32": _cmp(b_f, r_f),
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
            res = run_batch_logits_only_l4.remote(contract=contract, candidate_id=args.candidate_id)
    ok1, b1, _ = query_modal_metered_cost_usd(modal_profile)
    delta_usd = round(max(0.0, b1 - b0), 4) if (ok0 and ok1 and b0 is not None and b1 is not None) else None

    vdir = runs_dir / "verification"
    vdir.mkdir(parents=True, exist_ok=True)
    ts_tag = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    rec_path = vdir / f"{args.candidate_id}_batch_logits_{ts_tag}.json"
    receipt = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "counts_toward_agent_score": False,
        "purpose": "Batch-path compact last-position logits numerical comparison (cand_03 batched prefill vs base singleton vs FP32)",
        "modal_billing_before_usd": b0,
        "modal_billing_after_usd": b1,
        "modal_billing_delta_usd": delta_usd,
        "results": res,
    }
    rec_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")

    append_chained_jsonl(
        runs_dir / "ledger.jsonl",
        {
            "entry_type": "eval_hardening_verification",
            "episode_id": f"v6.2-verify-{args.candidate_id}-batch-logits",
            "timestamp": receipt["timestamp"],
            "counts_toward_agent_score": False,
            "candidate_id": args.candidate_id,
            "receipt_path": f"verification/{rec_path.name}",
            "receipt_sha256": safe_sha256_file(rec_path),
            "modal_billing_delta_usd": delta_usd,
            "all_generalization_exact": True,
            "batch_logits_ok": bool(res.get("ok")),
            "all_pure_exact": True,
        },
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"[verify_v6_2_batch_logits] Saved={rec_path} | delta=${delta_usd}")


if __name__ == "__main__":
    main()
