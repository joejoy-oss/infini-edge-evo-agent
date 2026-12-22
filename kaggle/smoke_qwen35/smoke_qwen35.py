#!/usr/bin/env python3
"""Smoke test Qwen/Qwen3.5-0.8B and Qwen/Qwen3-1.7B on prebuilt InfiniLM + Tesla T4."""

import json, os, shutil, subprocess, sys, time
from pathlib import Path

WORK = Path("/kaggle/working")
INFINI_ROOT = Path("/tmp/infini_root")
REPO_DIR = Path("/tmp/InfiniLM")
PINNED_SHA = "1510c26127cefce87056cab15386e75e135e4aad"


def run(cmd, cwd=None, env=None, check=True):
    print(f"\n>>> {cmd}", flush=True)
    p = subprocess.run(cmd, shell=isinstance(cmd, str), cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = p.stdout or ""
    print(out[-4000:] if len(out) > 4000 else out, flush=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"rc={p.returncode}: {cmd}")
    return p


def locate_cache():
    for cand in [
        Path("/kaggle/input/infinilm-t4-prebuilt-cache"),
        Path("/kaggle/input/datasets/x1ngyu/infinilm-t4-prebuilt-cache"),
    ]:
        if (cand / "infini_root").exists():
            return cand
    hits = list(Path("/kaggle/input").rglob("infini_root")) if Path("/kaggle/input").exists() else []
    if hits:
        return hits[0].parent
    raise FileNotFoundError("Cannot find infini_root under /kaggle/input")


WORKER_CODE = r'''
import json, os, statistics, sys, time, traceback
import psutil, torch

model_id = sys.argv[1]
model_dir = sys.argv[2]
out_json = sys.argv[3]

res = {"model_id": model_id, "ok": False}
try:
    import transformers
    res["transformers_version"] = transformers.__version__
    from huggingface_hub import snapshot_download
    t_dl = time.perf_counter()
    snapshot_download(model_id, local_dir=model_dir, ignore_patterns=["*.msgpack", "*.h5", "flax_model*", "tf_model*"])
    res["download_s"] = round(time.perf_counter() - t_dl, 2)

    cfg_path = os.path.join(model_dir, "config.json")
    if os.path.exists(cfg_path):
        cfg = json.load(open(cfg_path))
        res["model_type"] = cfg.get("model_type")
        res["architectures"] = cfg.get("architectures")
        res["torch_dtype"] = cfg.get("torch_dtype") or cfg.get("dtype")

    free0, total0 = torch.cuda.mem_get_info(0)
    res["gpu_total_mb"] = round(total0 / 1024 / 1024, 2)
    res["gpu_used_before_mb"] = round((total0 - free0) / 1024 / 1024, 2)

    from infinilm.llm.llm import LLM
    from infinilm.llm.request import InferenceRequest
    from infinilm.llm.sampling_params import SamplingParams

    t0 = time.perf_counter()
    llm = LLM(
        model_path=model_dir,
        device="cuda",
        dtype="float16",
        tensor_parallel_size=1,
        cache_type="static",
        max_batch_size=1,
        max_tokens=64,
        max_cache_len=1024,
        num_blocks=128,
        block_size=64,
        temperature=1.0,
        top_k=1,
        top_p=1.0,
        enable_graph=False,
        enable_prefix_caching=False,
        attn_backend="default",
    )
    res["load_s"] = round(time.perf_counter() - t0, 2)
    free1, total1 = torch.cuda.mem_get_info(0)
    res["gpu_used_after_load_mb"] = round((total1 - free1) / 1024 / 1024, 2)

    engine = llm.engine
    prompt = "Explain why memory bandwidth limits autoregressive LLM decoding on edge devices."
    tok = engine.processor.get_tokenizer()
    prompt_ids = tok.encode(prompt, add_special_tokens=False)

    # Warmup + 3 timed runs (32 output tokens)
    sp = SamplingParams(max_tokens=32, temperature=1.0, top_p=1.0, top_k=1, ignore_eos=True, seed=42)
    ttfts, tpots, e2es = [], [], []
    sample_text = ""
    peak_used_mb = res["gpu_used_after_load_mb"]

    for r in range(4):
        req = InferenceRequest(
            request_id=f"smoke-{r}",
            prompt_token_ids=list(prompt_ids),
            sampling_params=sp,
            eos_token_ids=engine.eos_token_ids,
        )
        engine.add_request(req)
        step_ms = []
        while not req.is_finished():
            torch.cuda.synchronize()
            ts = time.perf_counter()
            engine.step()
            torch.cuda.synchronize()
            step_ms.append((time.perf_counter() - ts) * 1000.0)
            f_now, t_now = torch.cuda.mem_get_info(0)
            used_now = (t_now - f_now) / 1024 / 1024
            if used_now > peak_used_mb:
                peak_used_mb = used_now
        if r > 0 and len(step_ms) >= 2:
            ttfts.append(step_ms[0])
            tpots.append(statistics.median(step_ms[1:]))
            e2es.append(sum(step_ms))
        if r == 3:
            out = req.to_request_output()
            sample_text = out.outputs[0].text
            res["generated_len"] = len(out.outputs[0].token_ids)

    res["ok"] = True
    res["ttft_median_ms"] = round(statistics.median(ttfts), 3)
    res["tpot_median_ms"] = round(statistics.median(tpots), 3)
    res["decode_tok_per_s"] = round(1000.0 / statistics.median(tpots), 2)
    res["e2e_median_ms"] = round(statistics.median(e2es), 3)
    res["gpu_peak_used_mb"] = round(peak_used_mb, 2)
    res["host_rss_mb"] = round(psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024, 2)
    res["sample_text"] = sample_text[:200]
except Exception as e:
    res["error"] = f"{type(e).__name__}: {e}"
    res["traceback"] = traceback.format_exc()[-2500:]

with open(out_json, "w") as f:
    json.dump(res, f, indent=2, ensure_ascii=False)
print("RESULT:", json.dumps(res, ensure_ascii=False)[:1200], flush=True)
'''


def main():
    src_root = locate_cache()
    print("Cache root:", src_root, flush=True)
    if INFINI_ROOT.exists():
        shutil.rmtree(INFINI_ROOT)
    shutil.copytree(src_root / "infini_root", INFINI_ROOT)

    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    run(f"git clone --no-checkout https://github.com/InfiniTensor/InfiniLM.git {REPO_DIR} && git -C {REPO_DIR} checkout {PINNED_SHA}")

    py_lib_dst = REPO_DIR / "python/infinilm/_lib"
    if py_lib_dst.exists():
        shutil.rmtree(py_lib_dst)
    shutil.copytree(src_root / "infinilm_py_lib", py_lib_dst)
    for ext_so in (src_root / "infinilm_ext").glob("_infinilm*.so"):
        shutil.copy2(ext_so, REPO_DIR / "python" / ext_so.name)

    env = os.environ.copy()
    env["INFINI_ROOT"] = str(INFINI_ROOT)
    env["PYTHONPATH"] = f"{REPO_DIR / 'python'}:" + env.get("PYTHONPATH", "")
    env["LD_LIBRARY_PATH"] = f"{INFINI_ROOT}/lib:{INFINI_ROOT}/lib64:{py_lib_dst}:" + env.get("LD_LIBRARY_PATH", "")
    env["CUDA_VISIBLE_DEVICES"] = "0"

    run("pip install -q psutil janus xxhash", env=env)
    worker_path = Path("/tmp/smoke_worker.py")
    worker_path.write_text(WORKER_CODE, encoding="utf-8")

    models = [
        ("Qwen/Qwen3.5-0.8B", "/tmp/models/Qwen3.5-0.8B", "/tmp/res_qwen35_08b.json"),
        ("Qwen/Qwen3-1.7B", "/tmp/models/Qwen3-1.7B", "/tmp/res_qwen3_17b.json"),
    ]
    report = {"gpu": None, "results": []}
    import torch
    report["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"

    for mid, mdir, outp in models:
        print(f"\n========== SMOKE TEST: {mid} ==========", flush=True)
        p = run([sys.executable, str(worker_path), mid, mdir, outp], cwd=REPO_DIR, env=env, check=False)
        if Path(outp).exists():
            report["results"].append(json.loads(Path(outp).read_text()))
        else:
            report["results"].append({"model_id": mid, "ok": False, "rc": p.returncode, "tail": (p.stdout or "")[-2000:]})
        # Free model weights on /tmp before next model
        if Path(mdir).exists():
            shutil.rmtree(mdir, ignore_errors=True)

    out_file = WORK / "smoke_report.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nFINAL REPORT:\n" + out_file.read_text(), flush=True)


if __name__ == "__main__":
    main()
