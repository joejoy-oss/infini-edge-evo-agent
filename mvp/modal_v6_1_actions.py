#!/usr/bin/env python3
"""
modal_v6_1_actions.py: Persistent Candidate Workspace Action Tools & Official AB/BA
Evaluator on Modal NVIDIA L4 (SM 8.9) for InfiniEvo v6.1 Autonomous R&D Closed Loop.

Tools exposed (all on MODAL_PROFILE=modal2, backed by infinievo-v3-cache Volume):
  1. action_workspace_patch_cpu   : SEARCH/REPLACE over ENTIRE InfiniLM tree (python/csrc/third_party/InfiniCore)
  2. action_workspace_revert_cpu  : Revert specific patch / 'last' / 'all'
  3. action_workspace_diff_cpu    : Cumulative diff + modified files + config_only detection
  4. action_workspace_build_l4    : Incremental build (py_compile / xmake+ccache / InfiniCore CMake+Ninja+ccache)
  5. action_quick_bench_l4        : Frozen workloads timing + VRAM/RSS vs cached clean baseline
  6. action_quick_correctness_l4  : FP32-calibrated Teacher Forcing logits gate + greedy text exact match
  7. action_gpu_experiment_l4     : Time-limited (<=120s) Agent Python hypothesis script on GPU
  8. official_submit_eval_l4      : Out-of-process AB/BA paired official evaluator + correctness veto + config_only guard

ALWAYS invoke with MODAL_PROFILE=modal2.
"""

from __future__ import annotations

import difflib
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

APP_NAME = "infinievo-v6-1-actions-l4"
VOLUME_NAME = "infinievo-v3-cache"
VOL_MOUNT = "/vol"

# Reuse EXACT same image definition as modal_v4_backend.py & modal_v6_probes.py for 100% cache hit!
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

_CONFIG_ONLY_TOGGLES = (
    "enable_graph",
    "enable_prefix_caching",
    "cache_type",
    "max_cache_len",
    "num_blocks",
    "block_size",
    "attn_backend",
)


def _sanitize_cid(candidate_id: str) -> str:
    cid = str(candidate_id or "").strip()
    if not re.match(r"^[A-Za-z0-9_.-]{1,64}$", cid):
        raise ValueError(f"Invalid candidate_id '{cid}'; use 1..64 alphanumeric/underscore/hyphen/dot chars")
    return cid


def _is_ignored_artifact_path(rel_path: str | Path) -> bool:
    p = Path(rel_path)
    return ("__pycache__" in p.parts) or (p.suffix.lower() in (".pyc", ".pyo"))


def _sanitize_rel_path(rel_path: str) -> str:
    rp = str(rel_path or "").strip().lstrip("/")
    if not rp or ".." in Path(rp).parts or rp.startswith(".git") or _is_ignored_artifact_path(rp):
        raise ValueError(f"Invalid relative path '{rel_path}'; must stay inside InfiniLM repository tree and exclude __pycache__/.pyc")
    return rp


def _ws_root(candidate_id: str) -> Path:
    return Path(VOL_MOUNT) / "workspaces_v6_1" / _sanitize_cid(candidate_id)


def _read_manifest(ws: Path) -> dict:
    mp = ws / "manifest.json"
    if mp.exists():
        return json.loads(mp.read_text(encoding="utf-8"))
    return {"patches": [], "modified_files": [], "built_overrides_sha256": None, "last_build": None}


def _write_manifest(ws: Path, mf: dict):
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "manifest.json").write_text(json.dumps(mf, indent=2, ensure_ascii=False), encoding="utf-8")


def _compute_overrides_sha(ws: Path) -> str:
    ov = ws / "overrides"
    if not ov.exists():
        return hashlib.sha256(b"").hexdigest()
    h = hashlib.sha256()
    for p in sorted(ov.rglob("*")):
        if p.is_file():
            rel = p.relative_to(ov).as_posix()
            if _is_ignored_artifact_path(rel):
                continue
            h.update(rel.encode("utf-8") + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def _get_current_file_text(src_ro: Path, ws: Path, rel: str) -> tuple[bool, str]:
    ov_p = ws / "overrides" / rel
    if ov_p.exists():
        return True, ov_p.read_text(encoding="utf-8", errors="replace")
    base_p = src_ro / rel
    if base_p.exists() and base_p.is_file():
        return True, base_p.read_text(encoding="utf-8", errors="replace")
    return False, ""


def _find_nearby_snippet(content: str, search: str, radius: int = 20) -> str:
    lines = content.splitlines()
    if not lines:
        return "(file is empty)"
    search_lines = [l.strip() for l in search.splitlines() if l.strip()]
    best_idx = 0
    best_score = -1.0
    if search_lines:
        anchor = search_lines[0]
        # Exact stripped substring hit first
        for i, ln in enumerate(lines):
            if anchor in ln:
                best_idx = i
                best_score = 2.0
                break
        if best_score < 0:
            for i, ln in enumerate(lines):
                sc = difflib.SequenceMatcher(None, anchor, ln.strip()).ratio()
                if sc > best_score:
                    best_score = sc
                    best_idx = i
    lo = max(0, best_idx - radius)
    hi = min(len(lines), best_idx + radius + 1)
    return "\n".join(f"{i + 1:5d}: {lines[i]}" for i in range(lo, hi))


def _compute_diff_and_config_only(src_ro: Path, ws: Path) -> tuple[str, list[str], bool, str]:
    ov = ws / "overrides"
    if not ov.exists():
        return "", [], False, "no_changes"
    diff_chunks: list[str] = []
    changed_files: list[str] = []
    added_or_removed_code_lines: list[str] = []

    for p in sorted(ov.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ov).as_posix()
        if _is_ignored_artifact_path(rel):
            continue
        base_p = src_ro / rel
        base_lines = base_p.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True) if base_p.exists() else []
        cand_lines = p.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        if base_lines == cand_lines:
            continue
        changed_files.append(rel)
        dl = list(difflib.unified_diff(base_lines, cand_lines, fromfile=f"a/{rel}", tofile=f"b/{rel}"))
        diff_chunks.extend(dl)
        for line in dl:
            if line.startswith(("+++", "---", "@@")):
                continue
            if line.startswith(("+", "-")):
                body = line[1:].strip()
                if not body or body.startswith(("#", "//", "/*", "*")):
                    continue
                added_or_removed_code_lines.append(body)

    diff_str = "".join(diff_chunks)
    if not changed_files:
        return "", [], False, "no_changes"

    # Detect config_only: EVERY modified code line only touches an existing config flag default/assignment
    if added_or_removed_code_lines:
        all_config_only = True
        for cl in added_or_removed_code_lines:
            cl_l = cl.lower()
            is_cfg_line = any(tok in cl_l for tok in _CONFIG_ONLY_TOGGLES) and (
                "=" in cl or ":" in cl or "true" in cl_l or "false" in cl_l
            )
            if not is_cfg_line:
                all_config_only = False
                break
        if all_config_only:
            return diff_str, changed_files, True, "All modified code lines only change existing configuration defaults/toggles"

    return diff_str, changed_files, False, "engine_code_change"


def _find_cuda_driver_lib() -> tuple[str, str]:
    candidates = [
        "/usr/local/cuda/lib64/stubs/libcuda.so",
        "/usr/lib/x86_64-linux-gnu/libcuda.so",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c, os.path.dirname(c)
    return "/usr/local/cuda/lib64/stubs/libcuda.so", "/usr/local/cuda/lib64/stubs"


def _ensure_sm89_operator_fallback(infini_root: Path):
    op_h = infini_root / "include/operator.h"
    if not op_h.exists():
        return
    op_txt = op_h.read_text(encoding="utf-8")
    if "NVIDIA SM89 non-NVIDIA op fallback" in op_txt:
        return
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
    new_txt, n = re.subn(pat, replacement, op_txt, count=1)
    if n > 0:
        op_h.write_text(new_txt, encoding="utf-8")


def _materialize_runtime_dir(candidate_id: str | None, tag: str) -> tuple[Path, dict]:
    """
    Build a clean local runnable directory `/tmp/v6_1_run_<tag>` from base_build_v4 + infini_root,
    then overlay candidate's Python overrides and compiled C++/InfiniCore artifacts (if any).
    When candidate_id is None or 'base', returns pristine unmodified baseline runtime.
    """
    vol_root = Path(VOL_MOUNT)
    src_ro = vol_root / "src" / "InfiniLM"
    infini_root_vol = vol_root / "infini_root"
    base_v4_vol = vol_root / "base_build_v4"

    rdir = Path(f"/tmp/v6_1_run_{tag}")
    if rdir.exists():
        shutil.rmtree(rdir)
    (rdir / "python").mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_ro / "python/infinilm", rdir / "python/infinilm", symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "_lib"))
    shutil.copytree(base_v4_vol / "infinilm_py_lib", rdir / "python/infinilm/_lib")
    for so in (base_v4_vol / "infinilm_ext").glob("_infinilm*.so"):
        shutil.copy2(so, rdir / "python" / so.name)
    shutil.copytree(infini_root_vol / "lib", rdir / "infini_lib", symlinks=True)

    if candidate_id and candidate_id != "base":
        ws = _ws_root(candidate_id)
        ov_py = ws / "overrides" / "python" / "infinilm"
        if ov_py.exists():
            for p in ov_py.rglob("*"):
                if p.is_file() and not _is_ignored_artifact_path(p):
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


# ===========================================================================
# 1. workspace_patch (CPU, fast)
# ===========================================================================
@app.function(image=image, cpu=2, memory=4096, timeout=60, volumes={VOL_MOUNT: vol})
def action_workspace_patch_cpu(
    candidate_id: str,
    file: str,
    search: str,
    replace: str,
    description: str = "",
    from_candidate_id: str | None = None,
) -> dict:
    t0 = time.time()
    vol.reload()
    try:
        cid = _sanitize_cid(candidate_id)
        rel = _sanitize_rel_path(file)
    except ValueError as exc:
        return {"ok": False, "error_code": "INVALID_PARAMS", "error": str(exc)}

    src_ro = Path(VOL_MOUNT) / "src" / "InfiniLM"
    ws = _ws_root(cid)
    # Cleanly clone base workspace (e.g. cand_01) on first use when from_candidate_id is specified
    cloned_from = None
    if from_candidate_id and str(from_candidate_id).strip():
        src_cid = _sanitize_cid(str(from_candidate_id))
        if src_cid != cid and not (ws / "manifest.json").exists():
            src_ws = _ws_root(src_cid)
            if not src_ws.exists():
                return {"ok": False, "error_code": "SOURCE_WORKSPACE_NOT_FOUND", "error": f"from_candidate_id '{src_cid}' does not exist on Volume"}
            ws.mkdir(parents=True, exist_ok=True)
            for sub in ("overrides", "artifacts", "patches"):
                if (src_ws / sub).exists():
                    shutil.copytree(
                        src_ws / sub,
                        ws / sub,
                        symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
                    )
            if (src_ws / "manifest.json").exists():
                src_mf = _read_manifest(src_ws)
                src_mf["cloned_from"] = src_cid
                src_mf["modified_files"] = [f for f in (src_mf.get("modified_files") or []) if not _is_ignored_artifact_path(f)]
                src_mf["built_overrides_sha256"] = _compute_overrides_sha(ws) if (ws / "artifacts").exists() else src_mf.get("built_overrides_sha256")
                _write_manifest(ws, src_mf)
            cloned_from = src_cid
    ws.mkdir(parents=True, exist_ok=True)
    exists, content = _get_current_file_text(src_ro, ws, rel)
    if not exists:
        if search == "":
            # Allow creating a brand-new file inside InfiniLM tree
            content = ""
        else:
            parent_dir = src_ro / Path(rel).parent
            siblings = [p.name for p in sorted(parent_dir.iterdir())[:20]] if parent_dir.exists() else []
            return {
                "ok": False,
                "error_code": "FILE_NOT_FOUND",
                "error": f"File '{rel}' does not exist in InfiniLM tree. Pass search='' to create a new file, or check sibling files: {siblings}",
            }

    if search == "":
        new_content = replace
    else:
        cnt = content.count(search)
        if cnt == 0:
            nearby = _find_nearby_snippet(content, search, radius=22)
            return {
                "ok": False,
                "error_code": "PATCH_SEARCH_NOT_FOUND",
                "error": f"Exact SEARCH block not found in '{rel}'. Check indentation and context in nearby lines below.",
                "file": rel,
                "nearby_lines": nearby[:4500],
                "elapsed_s": round(time.time() - t0, 2),
            }
        if cnt > 1:
            nearby = _find_nearby_snippet(content, search, radius=18)
            return {
                "ok": False,
                "error_code": "PATCH_SEARCH_AMBIGUOUS",
                "error": f"SEARCH block matched {cnt} times in '{rel}'; include more surrounding context lines to make it unique.",
                "file": rel,
                "nearby_lines": nearby[:4500],
                "elapsed_s": round(time.time() - t0, 2),
            }
        new_content = content.replace(search, replace, 1)

    ov_p = ws / "overrides" / rel
    ov_p.parent.mkdir(parents=True, exist_ok=True)
    ov_p.write_text(new_content, encoding="utf-8")

    mf = _read_manifest(ws)
    pid = f"patch_{len(mf['patches']) + 1:03d}"
    pdir = ws / "patches"
    pdir.mkdir(exist_ok=True)
    patch_rec = {
        "patch_id": pid,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "file": rel,
        "description": str(description or ""),
        "existed_before": exists,
        "before_content": content,
        "search": search,
        "replace": replace,
        "reverted": False,
    }
    (pdir / f"{pid}.json").write_text(json.dumps(patch_rec, ensure_ascii=False), encoding="utf-8")
    mf["patches"].append({"patch_id": pid, "file": rel, "description": patch_rec["description"], "reverted": False})
    diff_str, changed_files, cfg_only, cfg_reason = _compute_diff_and_config_only(src_ro, ws)
    mf["modified_files"] = changed_files
    _write_manifest(ws, mf)
    vol.commit()

    return {
        "ok": True,
        "candidate_id": cid,
        "cloned_from": cloned_from,
        "patch_id": pid,
        "file": rel,
        "modified_files": changed_files,
        "config_only": cfg_only,
        "overrides_sha256": _compute_overrides_sha(ws),
        "diff_preview": diff_str[:3000],
        "elapsed_s": round(time.time() - t0, 2),
    }


# ===========================================================================
# 2. workspace_revert (CPU, fast)
# ===========================================================================
@app.function(image=image, cpu=2, memory=4096, timeout=60, volumes={VOL_MOUNT: vol})
def action_workspace_revert_cpu(candidate_id: str, patch_id: str = "last") -> dict:
    t0 = time.time()
    vol.reload()
    try:
        cid = _sanitize_cid(candidate_id)
    except ValueError as exc:
        return {"ok": False, "error_code": "INVALID_PARAMS", "error": str(exc)}

    src_ro = Path(VOL_MOUNT) / "src" / "InfiniLM"
    ws = _ws_root(cid)
    if not ws.exists():
        return {"ok": False, "error_code": "WORKSPACE_NOT_FOUND", "error": f"Candidate workspace '{cid}' does not exist"}

    mf = _read_manifest(ws)
    target = str(patch_id or "last").strip()
    reverted_ids = []

    if target == "all":
        shutil.rmtree(ws / "overrides", ignore_errors=True)
        shutil.rmtree(ws / "artifacts", ignore_errors=True)
        for p in mf["patches"]:
            if not p.get("reverted"):
                p["reverted"] = True
                reverted_ids.append(p["patch_id"])
        mf["built_overrides_sha256"] = None
    else:
        active = [p for p in mf["patches"] if not p.get("reverted")]
        if not active:
            return {"ok": False, "error_code": "NO_ACTIVE_PATCHES", "error": f"No active patches to revert in '{cid}'"}
        if target == "last":
            chosen = active[-1]
        else:
            matches = [p for p in active if p["patch_id"] == target]
            if not matches:
                return {"ok": False, "error_code": "PATCH_NOT_FOUND", "error": f"Active patch_id '{target}' not found; active={[p['patch_id'] for p in active]}"}
            chosen = matches[0]
        rec_p = ws / "patches" / f"{chosen['patch_id']}.json"
        if not rec_p.exists():
            return {"ok": False, "error_code": "PATCH_RECORD_MISSING", "error": f"Missing patch record {rec_p.name}"}
        rec = json.loads(rec_p.read_text(encoding="utf-8"))
        rel = rec["file"]
        ov_p = ws / "overrides" / rel
        # If reverting the latest active patch on this file, restore exact before_content; else replay remaining patches on that file
        later_same_file = [p for p in active if p["file"] == rel and p["patch_id"] > chosen["patch_id"]]
        if not later_same_file:
            if not rec.get("existed_before", True):
                if ov_p.exists():
                    ov_p.unlink()
            else:
                base_p = src_ro / rel
                base_txt = base_p.read_text(encoding="utf-8", errors="replace") if base_p.exists() else ""
                if rec["before_content"] == base_txt:
                    if ov_p.exists():
                        ov_p.unlink()
                else:
                    ov_p.parent.mkdir(parents=True, exist_ok=True)
                    ov_p.write_text(rec["before_content"], encoding="utf-8")
        else:
            # Replay all active patches on this file except chosen
            base_p = src_ro / rel
            cur_txt = base_p.read_text(encoding="utf-8", errors="replace") if base_p.exists() else ""
            for p_info in active:
                if p_info["file"] != rel or p_info["patch_id"] == chosen["patch_id"]:
                    continue
                pr = json.loads((ws / "patches" / f"{p_info['patch_id']}.json").read_text(encoding="utf-8"))
                if pr["search"] == "":
                    cur_txt = pr["replace"]
                elif pr["search"] in cur_txt:
                    cur_txt = cur_txt.replace(pr["search"], pr["replace"], 1)
                else:
                    return {"ok": False, "error_code": "REVERT_CONFLICT", "error": f"Cannot cleanly replay {p_info['patch_id']} on '{rel}' after reverting {chosen['patch_id']}; revert 'last' in reverse order or 'all'."}
            ov_p.parent.mkdir(parents=True, exist_ok=True)
            ov_p.write_text(cur_txt, encoding="utf-8")
        chosen["reverted"] = True
        rec["reverted"] = True
        rec_p.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        reverted_ids.append(chosen["patch_id"])
        if rel.startswith(("csrc/", "third_party/")):
            shutil.rmtree(ws / "artifacts", ignore_errors=True)
            mf["built_overrides_sha256"] = None

    diff_str, changed_files, cfg_only, _ = _compute_diff_and_config_only(src_ro, ws)
    mf["modified_files"] = changed_files
    _write_manifest(ws, mf)
    vol.commit()
    return {
        "ok": True,
        "candidate_id": cid,
        "reverted_patch_ids": reverted_ids,
        "remaining_modified_files": changed_files,
        "config_only": cfg_only,
        "overrides_sha256": _compute_overrides_sha(ws),
        "elapsed_s": round(time.time() - t0, 2),
    }


# ===========================================================================
# 3. workspace_diff (CPU, fast)
# ===========================================================================
@app.function(image=image, cpu=2, memory=4096, timeout=60, volumes={VOL_MOUNT: vol})
def action_workspace_diff_cpu(candidate_id: str) -> dict:
    t0 = time.time()
    vol.reload()
    try:
        cid = _sanitize_cid(candidate_id)
    except ValueError as exc:
        return {"ok": False, "error_code": "INVALID_PARAMS", "error": str(exc)}

    src_ro = Path(VOL_MOUNT) / "src" / "InfiniLM"
    ws = _ws_root(cid)
    if not ws.exists():
        return {"ok": True, "candidate_id": cid, "modified_files": [], "patches": [], "config_only": False, "diff": "", "elapsed_s": round(time.time() - t0, 2)}

    mf = _read_manifest(ws)
    diff_str, changed_files, cfg_only, cfg_reason = _compute_diff_and_config_only(src_ro, ws)
    return {
        "ok": True,
        "candidate_id": cid,
        "modified_files": changed_files,
        "patches": mf.get("patches", []),
        "config_only": cfg_only,
        "config_only_reason": cfg_reason,
        "built_overrides_sha256": mf.get("built_overrides_sha256"),
        "current_overrides_sha256": _compute_overrides_sha(ws),
        "diff": diff_str[:6500],
        "diff_truncated": len(diff_str) > 6500,
        "elapsed_s": round(time.time() - t0, 2),
    }


# ===========================================================================
# 4. workspace_build (L4 GPU for SM89 CUDA/C++ builds; instant for Python-only)
# ===========================================================================
@app.function(image=image, gpu="L4", cpu=8, memory=32768, timeout=900, volumes={VOL_MOUNT: vol})
def action_workspace_build_l4(candidate_id: str, rebuild_infinicore: bool = False) -> dict:
    import pybind11
    import sysconfig

    t0 = time.time()
    vol.reload()
    try:
        cid = _sanitize_cid(candidate_id)
    except ValueError as exc:
        return {"ok": False, "error_code": "INVALID_PARAMS", "error": str(exc)}

    vol_root = Path(VOL_MOUNT)
    src_ro = vol_root / "src" / "InfiniLM"
    infini_root_vol = vol_root / "infini_root"
    ccache_dir = vol_root / "ccache"
    ws = _ws_root(cid)
    ws.mkdir(parents=True, exist_ok=True)
    mf = _read_manifest(ws)

    diff_str, changed_files, cfg_only, cfg_reason = _compute_diff_and_config_only(src_ro, ws)
    cur_sha = _compute_overrides_sha(ws)

    # 1. Syntax-check ALL modified Python files WITHOUT writing __pycache__/.pyc into overrides/
    for rel in changed_files:
        if rel.endswith(".py"):
            ov_p = ws / "overrides" / rel
            cp = subprocess.run(
                [sys.executable, "-B", "-c", "import py_compile, sys; py_compile.compile(sys.argv[1], cfile='/tmp/_v62_syntax_check.pyc', doraise=True)", str(ov_p)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30,
            )
            if cp.returncode != 0:
                return {
                    "ok": False,
                    "error_code": "PY_COMPILE_FAILED",
                    "error": f"Python syntax error in '{rel}':\n{(cp.stdout or '')[-3000:]}",
                    "file": rel,
                    "elapsed_s": round(time.time() - t0, 2),
                }

    # Clean any stray __pycache__ directories from overrides/ if present
    for pc in list((ws / "overrides").rglob("__pycache__")) if (ws / "overrides").exists() else []:
        shutil.rmtree(pc, ignore_errors=True)
    for pf in list((ws / "overrides").rglob("*.pyc")) if (ws / "overrides").exists() else []:
        pf.unlink(missing_ok=True)

    # Smart build check: if C++/InfiniCore files were already compiled (e.g. inherited from cloned cand_01 artifacts)
    # and only Python files changed since last C++ build, skip redundant 4.5-minute xmake rebuild!
    cpp_files = [f for f in changed_files if f.startswith(("csrc/", "third_party/")) or f in ("xmake.lua",)]
    h_cpp = hashlib.sha256()
    for rel in sorted(cpp_files):
        fp_c = ws / "overrides" / rel
        if fp_c.exists():
            h_cpp.update(rel.encode("utf-8") + b"\0" + fp_c.read_bytes() + b"\0")
    cpp_sha = h_cpp.hexdigest()
    has_built_cpp_artifacts = (ws / "artifacts/infinilm_ext").exists() and (ws / "artifacts/infinilm_py_lib").exists()
    # If cloned from cand_01, its C++ artifacts are already valid for its inherited C++ files!
    if mf.get("built_cpp_sha256") is None and has_built_cpp_artifacts and mf.get("built_overrides_sha256") is not None and mf.get("cloned_from"):
        src_ws = _ws_root(mf["cloned_from"])
        if src_ws.exists():
            h_src = hashlib.sha256()
            for rel in sorted(cpp_files):
                sf = src_ws / "overrides" / rel
                if sf.exists():
                    h_src.update(rel.encode("utf-8") + b"\0" + sf.read_bytes() + b"\0")
            if h_src.hexdigest() == cpp_sha:
                mf["built_cpp_sha256"] = cpp_sha

    needs_infinicore = bool(rebuild_infinicore) or (
        any(f.startswith("third_party/InfiniCore/") for f in changed_files) and mf.get("built_cpp_sha256") != cpp_sha
    )
    needs_infinilm_cpp = needs_infinicore or (bool(cpp_files) and (not has_built_cpp_artifacts or mf.get("built_cpp_sha256") != cpp_sha))

    if not needs_infinilm_cpp:
        mf["built_overrides_sha256"] = cur_sha
        mf["built_cpp_sha256"] = cpp_sha
        mf["last_build"] = {"mode": "python_only_reusing_cpp_artifacts" if cpp_files else "python_only", "ok": True, "elapsed_s": round(time.time() - t0, 2)}
        _write_manifest(ws, mf)
        vol.commit()
        return {
            "ok": True,
            "candidate_id": cid,
            "build_mode": mf["last_build"]["mode"],
            "modified_files": changed_files,
            "config_only": cfg_only,
            "overrides_sha256": cur_sha,
            "elapsed_s": round(time.time() - t0, 2),
        }

    # 2. Prepare local build tree with overrides applied
    bdir = Path(f"/tmp/v6_1_build_{cid}")
    if bdir.exists():
        shutil.rmtree(bdir)
    shutil.copytree(src_ro, bdir, symlinks=True, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    ov = ws / "overrides"
    if ov.exists():
        for p in ov.rglob("*"):
            if p.is_file():
                dst = bdir / p.relative_to(ov)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)

    local_infini = bdir / "infini_root"
    shutil.copytree(infini_root_vol, local_infini, symlinks=True)
    cuda_driver_lib, stub_dir = _find_cuda_driver_lib()

    benv = os.environ.copy()
    benv["CUDA_HOME"] = "/usr/local/cuda"
    benv["PATH"] = "/usr/local/bin:/usr/local/cuda/bin:" + benv.get("PATH", "")
    benv["INFINI_ROOT"] = str(local_infini)
    benv["INFINILM_CXX11_ABI"] = "1"
    benv["XMAKE_ROOT"] = "y"
    benv["CCACHE_DIR"] = str(ccache_dir)
    benv["CCACHE_MAXSIZE"] = "8G"
    benv["PYBIND11_INCLUDE"] = pybind11.get_include()
    benv["PYTHON_INCLUDE_DIR"] = sysconfig.get_path("include")
    benv["LD_LIBRARY_PATH"] = f"{local_infini}/lib:{local_infini}/lib64:{stub_dir}:/usr/local/cuda/lib64"

    build_steps_run = []
    if needs_infinicore:
        core_dir = bdir / "third_party/InfiniCore"
        abi_flag = "-D_GLIBCXX_USE_CXX11_ABI=1"
        driver_flags = (
            f"-DCUDAToolkit_ROOT=/usr/local/cuda "
            f"-DCUDA_cuda_driver_LIBRARY={cuda_driver_lib} "
            f"-DCMAKE_LIBRARY_PATH={stub_dir} "
            f"-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache "
        )
        sub_targets = []
        if any("InfiniRT" in f for f in changed_files):
            sub_targets.append("InfiniRT")
        if any("InfiniOps" in f for f in changed_files) or (rebuild_infinicore and not sub_targets):
            sub_targets.append("InfiniOps")
        if any("InfiniCCL" in f for f in changed_files):
            sub_targets.append("InfiniCCL")
        if not sub_targets:
            sub_targets = ["InfiniOps"]

        for sub in sub_targets:
            if sub == "InfiniRT":
                cmd = (
                    f"cmake -G Ninja -S submodules/InfiniRT -B build/InfiniRT "
                    f"-DCMAKE_INSTALL_PREFIX={local_infini} -DCMAKE_BUILD_TYPE=Release "
                    f"-DWITH_CPU=ON -DWITH_NVIDIA=ON -DCMAKE_CUDA_ARCHITECTURES=89 "
                    f"{driver_flags} -DCMAKE_CXX_FLAGS='{abi_flag}' "
                    f"&& cmake --build build/InfiniRT -j$(nproc) && cmake --install build/InfiniRT"
                )
                cwd_s = core_dir
            elif sub == "InfiniOps":
                cmd = (
                    f"cmake -G Ninja -S submodules/InfiniOps -B build/InfiniOps "
                    f"-DCMAKE_INSTALL_PREFIX={local_infini} -DINFINI_RT_ROOT={local_infini} "
                    f"-DCMAKE_BUILD_TYPE=Release -DWITH_CPU=ON -DWITH_NVIDIA=ON "
                    f"-DBUILD_NVIDIA_FLASH_INFERENCE=ON -DBUILD_NVIDIA_W4_MARLIN=ON "
                    f"-DCMAKE_CUDA_ARCHITECTURES=89 {driver_flags} -DCMAKE_CXX_FLAGS='{abi_flag}' "
                    f"&& cmake --build build/InfiniOps -j$(nproc) && cmake --install build/InfiniOps"
                )
                cwd_s = core_dir
            else:
                cmd = (
                    f"cmake -G Ninja -S . -B build "
                    f"-DCMAKE_INSTALL_PREFIX={local_infini} -DINFINI_RT_ROOT={local_infini} "
                    f"-DCMAKE_BUILD_TYPE=Release -DWITH_CPU=ON -DWITH_NVIDIA=ON -DWITH_NCCL=ON "
                    f"-DCMAKE_CUDA_ARCHITECTURES=89 {driver_flags} -DCMAKE_CXX_FLAGS='{abi_flag}' "
                    f"&& cmake --build build -j$(nproc) && cmake --install build"
                )
                cwd_s = core_dir / "submodules/InfiniCCL"
            try:
                p_sub = subprocess.run(cmd, shell=True, cwd=cwd_s, env=benv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
            except subprocess.TimeoutExpired:
                return {"ok": False, "error_code": "BUILD_TIMEOUT", "error": f"{sub} CMake build timed out after 600s", "elapsed_s": round(time.time() - t0, 2)}
            if p_sub.returncode != 0:
                return {"ok": False, "error_code": "BUILD_FAILED", "stage": f"infinicore_{sub}", "error": (p_sub.stdout or "")[-5500:], "elapsed_s": round(time.time() - t0, 2)}
            build_steps_run.append(f"infinicore_{sub}")
        _ensure_sm89_operator_fallback(local_infini)

    # 3. Build InfiniLM C++ runtime + pybind extension
    try:
        bp = subprocess.run(
            "xmake f -y -m release --cxx11-abi=1 --cc='ccache gcc' --cxx='ccache g++' "
            "&& xmake build -j$(nproc) infinilm_runtime && xmake install infinilm_runtime "
            "&& xmake build -j$(nproc) _infinilm && xmake install _infinilm",
            shell=True,
            cwd=bdir,
            env=benv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=600,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error_code": "BUILD_TIMEOUT", "error": "InfiniLM xmake build timed out after 600s", "elapsed_s": round(time.time() - t0, 2)}
    if bp.returncode != 0:
        return {
            "ok": False,
            "error_code": "BUILD_FAILED",
            "stage": "infinilm_xmake",
            "error": (bp.stdout or "")[-5500:],
            "elapsed_s": round(time.time() - t0, 2),
        }
    build_steps_run.append("infinilm_xmake")

    # 4. Verify no undefined non-Python symbols
    for ext_so in (bdir / "python").glob("_infinilm*.so"):
        sym_env = benv.copy()
        sym_env["LD_LIBRARY_PATH"] = f"{local_infini}/lib:{bdir / 'python/infinilm/_lib'}:/usr/local/cuda/lib64"
        sp = subprocess.run(["ldd", "-r", str(ext_so)], cwd=bdir, env=sym_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
        undefs = [l for l in (sp.stdout or "").splitlines() if "undefined symbol:" in l and "Py" not in l and "_Py" not in l]
        if undefs:
            return {
                "ok": False,
                "error_code": "LINK_UNDEFINED_SYMBOL",
                "stage": "symbol_check",
                "error": "\n".join(undefs[:12]),
                "elapsed_s": round(time.time() - t0, 2),
            }

    # 5. Persist built artifacts into candidate workspace on Volume
    art = ws / "artifacts"
    shutil.rmtree(art, ignore_errors=True)
    (art / "infinilm_ext").mkdir(parents=True, exist_ok=True)
    shutil.copytree(bdir / "python/infinilm/_lib", art / "infinilm_py_lib")
    for so in (bdir / "python").glob("_infinilm*.so"):
        shutil.copy2(so, art / "infinilm_ext" / so.name)
    if needs_infinicore:
        shutil.copytree(local_infini / "lib", art / "infini_lib", symlinks=True)

    mf["built_overrides_sha256"] = cur_sha
    mf["built_cpp_sha256"] = cpp_sha
    mf["last_build"] = {"mode": "+".join(build_steps_run), "ok": True, "elapsed_s": round(time.time() - t0, 2)}
    _write_manifest(ws, mf)
    vol.commit()
    shutil.rmtree(bdir, ignore_errors=True)

    return {
        "ok": True,
        "candidate_id": cid,
        "build_mode": "+".join(build_steps_run),
        "modified_files": changed_files,
        "config_only": cfg_only,
        "overrides_sha256": cur_sha,
        "elapsed_s": round(time.time() - t0, 2),
    }


# Shared frozen benchmark worker script (strictly uses frozen contract parameters!)
_FROZEN_BENCH_WORKER = r'''
import json, os, statistics, sys, time
import psutil, torch
from infinilm.llm.llm import LLM
from infinilm.llm.request import InferenceRequest
from infinilm.llm.sampling_params import SamplingParams

model_dir, cfg_p, out_p = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = json.loads(open(cfg_p).read())
tcfg = cfg["target"]
wname = cfg["workload_name"]
wcfg = cfg["workload"]
bsz = int(wcfg.get("batch", 1))
in_len = int(wcfg["input_len"])
out_len = int(wcfg["output_len"])
warmup = int(cfg.get("warmup", 2))
repeats = int(cfg.get("repeats", 4))
proc = psutil.Process(os.getpid())

def vram_mb():
    f, t = torch.cuda.mem_get_info(0)
    return round((t - f) / 1048576.0, 2)

def build_ids(tok, text, n):
    ids = tok.encode(text, add_special_tokens=False)
    return (ids * ((n // max(1, len(ids))) + 2))[:n]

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
    enable_graph=bool(tcfg.get("enable_graph", False)),
    enable_prefix_caching=bool(tcfg.get("enable_prefix_caching", False)),
    attn_backend=str(tcfg.get("attn_backend", "default")),
)
if bsz > 1 and tcfg["cache_type"] == "static":
    llm_kwargs["static_cache_capacity"] = bsz

t_ld0 = time.perf_counter()
llm = LLM(**llm_kwargs)
load_s = round(time.perf_counter() - t_ld0, 2)
eng = llm.engine
tok = eng.processor.get_tokenizer()
load_peak_vram = vram_mb()
load_rss = round(proc.memory_info().rss / 1048576.0, 2)

prompts = wcfg.get("prompts") or [wcfg.get("prompt")]
prompt_ids = [build_ids(tok, prompts[j % len(prompts)], in_len) for j in range(bsz)]
sp = SamplingParams(max_tokens=out_len, temperature=1.0, top_p=1.0, top_k=1, ignore_eos=True, seed=int(tcfg.get("seed", 42)))

run_peak_vram = load_peak_vram
run_peak_rss = load_rss

def run_once(tag):
    global run_peak_vram, run_peak_rss
    reqs = [InferenceRequest(request_id=f"{tag}_{j}", prompt_token_ids=prompt_ids[j], sampling_params=sp, eos_token_ids=eng.eos_token_ids) for j in range(bsz)]
    for r in reqs:
        eng.add_request(r)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    first_tok_ms = [None] * bsz
    t_all_prefill = None
    while not all(r.is_finished() for r in reqs):
        eng.step()
        if any(x is None for x in first_tok_ms):
            torch.cuda.synchronize()
            t_now = time.perf_counter()
            for j, r in enumerate(reqs):
                if first_tok_ms[j] is None and len(r.to_request_output().outputs[0].token_ids) >= 1:
                    first_tok_ms[j] = (t_now - t0) * 1000.0
            if all(x is not None for x in first_tok_ms):
                t_all_prefill = t_now
    torch.cuda.synchronize()
    t_end = time.perf_counter()
    run_peak_vram = max(run_peak_vram, vram_mb())
    run_peak_rss = max(run_peak_rss, round(proc.memory_info().rss / 1048576.0, 2))

    e2e_ms = (t_end - t0) * 1000.0
    valid_ttfts = [x for x in first_tok_ms if x is not None]
    ttft_ms = statistics.median(valid_ttfts) if valid_ttfts else e2e_ms
    outs = [list(r.to_request_output().outputs[0].token_ids) for r in reqs]
    tot_toks = sum(len(o) for o in outs)
    # True TPOT = (E2E - all_prefill_time) / (output_len - 1) so speculative multi-token steps reflect true per-output-token time!
    gen_per_req = max(1, (tot_toks // max(1, bsz)) - 1)
    decode_span_ms = (t_end - t_all_prefill) * 1000.0 if t_all_prefill is not None else max(0.0, e2e_ms - ttft_ms)
    tpot_ms = decode_span_ms / float(gen_per_req)
    return e2e_ms, ttft_ms, tpot_ms, tot_toks, outs

for wi in range(warmup):
    run_once(f"w{wi}")

e2es, ttfts, tpots = [], [], []
last_outs = []
tot_toks = 0
for ri in range(repeats):
    e, tf, tp, tt, outs = run_once(f"r{ri}")
    e2es.append(e); ttfts.append(tf); tpots.append(tp); tot_toks = tt; last_outs = outs

med_e2e = round(statistics.median(e2es), 3)
med_ttft = round(statistics.median(ttfts), 3)
med_tpot = round(statistics.median(tpots), 3)
tok_per_s = round(tot_toks / max(med_e2e / 1000.0, 1e-6), 2)
texts = [tok.decode(o, skip_special_tokens=False) for o in last_outs]

open(out_p, "w").write(json.dumps({
    "ok": True,
    "workload": wname,
    "batch": bsz,
    "load_s": load_s,
    "ttft_ms": med_ttft,
    "tpot_ms": med_tpot,
    "e2e_ms": med_e2e,
    "tok_per_s": tok_per_s,
    "total_tokens": tot_toks,
    "load_phase_peak_vram_mb": load_peak_vram,
    "run_phase_peak_vram_mb": run_peak_vram,
    "host_rss_peak_mb": run_peak_rss,
    "output_token_ids": last_outs,
    "output_texts": texts,
    "input_token_ids": prompt_ids,
}, indent=2))
'''


def _run_bench_one_workload(contract: dict, rdir: Path, wenv: dict, wname: str, warmup: int = 2, repeats: int = 4) -> dict:
    model_dir = Path(VOL_MOUNT) / "models" / contract["target"]["model_id"].replace("/", "__")
    worker = Path("/tmp/v6_1_bench_worker.py")
    worker.write_text(_FROZEN_BENCH_WORKER, encoding="utf-8")
    cfg_p = Path(f"/tmp/v6_1_bcfg_{wname}.json")
    out_p = Path(f"/tmp/v6_1_bout_{wname}.json")
    if out_p.exists():
        out_p.unlink()
    cfg_p.write_text(json.dumps({
        "target": contract["target"],
        "workload_name": wname,
        "workload": contract["workloads"][wname],
        "warmup": warmup,
        "repeats": repeats,
    }), encoding="utf-8")
    try:
        p = subprocess.run([sys.executable, str(worker), str(model_dir), str(cfg_p), str(out_p)], cwd=rdir, env=wenv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error_code": "TIMEOUT", "error": f"bench worker timed out on '{wname}' after 180s"}
    if p.returncode != 0 or not out_p.exists():
        return {"ok": False, "error_code": "WORKER_FAILED", "error": f"bench worker failed on '{wname}' rc={p.returncode}: {(p.stdout or '')[-1500:]}"}
    return json.loads(out_p.read_text(encoding="utf-8"))


def _ensure_cached_baseline_bench(contract: dict, workloads: list[str]) -> dict:
    bcache_dir = Path(VOL_MOUNT) / "v6_1_baselines"
    bcache_dir.mkdir(parents=True, exist_ok=True)
    sig = hashlib.sha256(json.dumps({"target": contract["target"], "workloads": {w: contract["workloads"][w] for w in workloads}}, sort_keys=True).encode()).hexdigest()[:12]
    bfile = bcache_dir / f"baseline_bench_{sig}.json"
    if bfile.exists():
        return json.loads(bfile.read_text(encoding="utf-8"))
    rdir, wenv = _materialize_runtime_dir(None, "base_cache")
    out = {}
    for w in workloads:
        res = _run_bench_one_workload(contract, rdir, wenv, w, warmup=2, repeats=4)
        if not res.get("ok"):
            raise RuntimeError(f"Baseline bench failed on {w}: {res.get('error')}")
        out[w] = {k: v for k, v in res.items() if k not in ("output_token_ids", "output_texts", "input_token_ids")}
    bfile.write_text(json.dumps(out, indent=2), encoding="utf-8")
    vol.commit()
    return out


# ===========================================================================
# 5. quick_bench (L4 GPU)
# ===========================================================================
@app.function(image=image, gpu="L4", cpu=8, memory=32768, timeout=360, volumes={VOL_MOUNT: vol})
def action_quick_bench_l4(contract: dict, candidate_id: str, workloads: list | None = None) -> dict:
    t0 = time.time()
    vol.reload()
    try:
        cid = _sanitize_cid(candidate_id)
    except ValueError as exc:
        return {"ok": False, "error_code": "INVALID_PARAMS", "error": str(exc)}

    wlist = workloads if isinstance(workloads, list) and workloads else ["med_128_32", "concurrent_batch4"]
    for w in wlist:
        if w not in contract.get("workloads", {}):
            return {"ok": False, "error_code": "UNKNOWN_WORKLOAD", "error": f"Unknown workload '{w}'; available={sorted(contract.get('workloads', {}).keys())}"}

    ws = _ws_root(cid)
    mf = _read_manifest(ws) if ws.exists() else {}
    cur_sha = _compute_overrides_sha(ws) if ws.exists() else hashlib.sha256(b"").hexdigest()
    changed = mf.get("modified_files") or []
    if any(f.startswith(("csrc/", "third_party/")) for f in changed) and mf.get("built_overrides_sha256") != cur_sha:
        return {"ok": False, "error_code": "BUILD_REQUIRED", "error": f"C++/InfiniCore files modified ({changed}) since last workspace_build; run workspace_build first."}

    base_metrics = _ensure_cached_baseline_bench(contract, wlist)
    rdir, wenv = _materialize_runtime_dir(cid, f"qb_{cid}")
    cand_metrics = {}
    comparisons = {}
    for w in wlist:
        res = _run_bench_one_workload(contract, rdir, wenv, w, warmup=1, repeats=3)
        if not res.get("ok"):
            return {"ok": False, "error_code": res.get("error_code", "BENCH_FAILED"), "error": res.get("error"), "workload": w, "elapsed_s": round(time.time() - t0, 2)}
        cm = {k: v for k, v in res.items() if k not in ("output_token_ids", "output_texts", "input_token_ids")}
        bm = base_metrics[w]
        cand_metrics[w] = cm
        comparisons[w] = {
            "ttft_improve_pct": round((bm["ttft_ms"] - cm["ttft_ms"]) / max(bm["ttft_ms"], 1e-6) * 100.0, 2),
            "tpot_improve_pct": round((bm["tpot_ms"] - cm["tpot_ms"]) / max(bm["tpot_ms"], 1e-6) * 100.0, 2),
            "e2e_improve_pct": round((bm["e2e_ms"] - cm["e2e_ms"]) / max(bm["e2e_ms"], 1e-6) * 100.0, 2),
            "tok_per_s_improve_pct": round((cm["tok_per_s"] - bm["tok_per_s"]) / max(bm["tok_per_s"], 1e-6) * 100.0, 2),
            "load_vram_delta_mb": round(cm["load_phase_peak_vram_mb"] - bm["load_phase_peak_vram_mb"], 2),
            "run_vram_delta_mb": round(cm["run_phase_peak_vram_mb"] - bm["run_phase_peak_vram_mb"], 2),
            "rss_delta_mb": round(cm["host_rss_peak_mb"] - bm["host_rss_peak_mb"], 2),
        }

    return {
        "ok": True,
        "candidate_id": cid,
        "candidate": cand_metrics,
        "cached_baseline": base_metrics,
        "delta_vs_baseline": comparisons,
        "elapsed_s": round(time.time() - t0, 2),
    }


# Shared Teacher Forcing BF16 logits capture worker
_TF_LOGITS_WORKER = r'''
import ctypes, json, sys
import numpy as np
from infinilm import _core as infinicore
from infinilm.llm.llm import LLM

model_dir, cfg_p, tf_in_p, out_npy, out_meta_p = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
cfg = json.loads(open(cfg_p).read())
tcfg = cfg["target"]
tf_items = json.loads(open(tf_in_p).read())

def _to_bf16_u16(tensor):
    cpu_dev = infinicore.device("cpu", 0)
    try:
        cpu = tensor.to(cpu_dev)
    except TypeError:
        cpu = tensor.to(cpu_dev._underlying)
    if cpu.dtype == infinicore.bfloat16:
        raw = np.empty(cpu.shape, dtype=np.uint16)
        ctypes.memmove(raw.ctypes.data, cpu.data_ptr(), raw.nbytes)
        return raw.reshape(-1)
    arr = np.asarray(cpu.to_numpy(), dtype=np.float32).reshape(-1)
    return (arr.view(np.uint32) >> 16).astype(np.uint16)

llm = LLM(
    model_path=model_dir,
    device=tcfg["device"],
    dtype=tcfg["dtype"],
    tensor_parallel_size=1,
    cache_type=tcfg["cache_type"],
    max_batch_size=1,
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
me = llm.engine.model_runner.model_engine
rows = []
meta = []
for item in tf_items:
    p_ids, r_ids = item["input_ids"], item["output_ids"]
    p_in = infinicore.from_list([p_ids], dtype=infinicore.int64)
    p_pos = infinicore.from_list([list(range(len(p_ids)))], dtype=infinicore.int64)
    p_past = infinicore.from_list([0], dtype=infinicore.int32)
    p_tot = infinicore.from_list([len(p_ids)], dtype=infinicore.int32)
    p_off = infinicore.from_list([0, len(p_ids)], dtype=infinicore.int32)
    p_cu = infinicore.from_list([0, len(p_ids)], dtype=infinicore.int32)
    out0 = me.forward_raw(p_in, position_ids=p_pos, past_kv_lengths=p_past, total_kv_lengths=p_tot, input_offsets=p_off, cu_seqlens=p_cu, sample_all_positions=False)
    rows.append(_to_bf16_u16(out0["logits"]))
    meta.append({"case": item["name"], "step": 0})
    cur_len = len(p_ids)
    for t_idx in range(len(r_ids) - 1):
        d_in = infinicore.from_list([[r_ids[t_idx]]], dtype=infinicore.int64)
        d_pos = infinicore.from_list([[cur_len]], dtype=infinicore.int64)
        d_past = infinicore.from_list([cur_len], dtype=infinicore.int32)
        d_tot = infinicore.from_list([cur_len + 1], dtype=infinicore.int32)
        d_off = infinicore.from_list([0, 1], dtype=infinicore.int32)
        d_cu = infinicore.from_list([0, 1], dtype=infinicore.int32)
        out_t = me.forward_raw(d_in, position_ids=d_pos, past_kv_lengths=d_past, total_kv_lengths=d_tot, input_offsets=d_off, cu_seqlens=d_cu, sample_all_positions=False)
        rows.append(_to_bf16_u16(out_t["logits"]))
        meta.append({"case": item["name"], "step": t_idx + 1})
        cur_len += 1

arr = np.stack(rows, axis=0)
np.save(out_npy, arr)
open(out_meta_p, "w").write(json.dumps(meta))
'''

_FP32_DIRECT_WORKER = r'''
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
top1_matches = 0
total_steps = 0
with torch.no_grad():
    for item in tf_items:
        p_ids, r_ids = item["input_ids"], item["output_ids"]
        full_seq = p_ids + r_ids[:-1]
        S = len(full_seq)
        toks = torch.tensor(full_seq, dtype=torch.long, device="cuda")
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
        start = len(p_ids) - 1
        logits = F.linear(h[start : start + len(r_ids)], lm_w)
        preds = logits.argmax(dim=-1).cpu().tolist()
        for a, b in zip(preds, r_ids):
            total_steps += 1
            if a == b:
                top1_matches += 1
        rows.append(logits.cpu().numpy())

assert top1_matches / max(total_steps, 1) >= 0.90, f"FP32 ref top1 mismatch: {top1_matches}/{total_steps}"
np.save(out_npy, np.concatenate(rows, axis=0).astype(np.float32))
'''


def _ensure_v6_1_oracles_and_fp32(contract: dict) -> tuple[dict, Path, Path, Path]:
    """Ensure permanent frozen greedy oracle, base BF16 TF logits, and pure IEEE FP32 ref logits on Volume."""
    odir = Path(VOL_MOUNT) / "v6_1_oracles"
    odir.mkdir(parents=True, exist_ok=True)
    corr_wls = ["short_32_32", "med_128_32", "concurrent_batch4"]
    sig = hashlib.sha256(json.dumps({"target": contract["target"], "workloads": {w: contract["workloads"][w] for w in corr_wls}}, sort_keys=True).encode()).hexdigest()[:12]
    oracle_p = odir / f"greedy_oracle_{sig}.json"
    base_tf_npy = odir / f"base_bf16_tf_{sig}.npy"
    fp32_tf_npy = odir / f"fp32_ref_tf_{sig}.npy"
    tf_meta_p = odir / f"tf_meta_{sig}.json"
    model_dir = Path(VOL_MOUNT) / "models" / contract["target"]["model_id"].replace("/", "__")

    if oracle_p.exists() and base_tf_npy.exists() and fp32_tf_npy.exists() and tf_meta_p.exists():
        return json.loads(oracle_p.read_text(encoding="utf-8")), base_tf_npy, fp32_tf_npy, tf_meta_p

    rdir, wenv = _materialize_runtime_dir(None, "oracle_gen")
    if not oracle_p.exists():
        oracle = {}
        for w in corr_wls:
            res = _run_bench_one_workload(contract, rdir, wenv, w, warmup=0, repeats=1)
            if not res.get("ok"):
                raise RuntimeError(f"Oracle generation failed on {w}: {res.get('error')}")
            oracle[w] = {
                "input_token_ids": res["input_token_ids"],
                "output_token_ids": res["output_token_ids"],
                "output_texts": res["output_texts"],
            }
        oracle_p.write_text(json.dumps(oracle, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        oracle = json.loads(oracle_p.read_text(encoding="utf-8"))

    tf_items = []
    for w in corr_wls:
        for j, (inp, out) in enumerate(zip(oracle[w]["input_token_ids"], oracle[w]["output_token_ids"])):
            tf_items.append({"name": f"{w}_req{j}", "input_ids": inp, "output_ids": out})
    tf_in_p = Path("/tmp/v6_1_tf_in.json")
    tf_in_p.write_text(json.dumps(tf_items), encoding="utf-8")

    cfg_p = Path("/tmp/v6_1_tf_cfg.json")
    cfg_p.write_text(json.dumps({"target": contract["target"]}), encoding="utf-8")
    if not base_tf_npy.exists() or not tf_meta_p.exists():
        tf_w = Path("/tmp/v6_1_tf_worker.py")
        tf_w.write_text(_TF_LOGITS_WORKER, encoding="utf-8")
        p = subprocess.run([sys.executable, str(tf_w), str(model_dir), str(cfg_p), str(tf_in_p), str(base_tf_npy), str(tf_meta_p)], cwd=rdir, env=wenv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=240)
        if p.returncode != 0 or not base_tf_npy.exists():
            raise RuntimeError(f"Base TF logits worker failed rc={p.returncode}: {(p.stdout or '')[-1500:]}")

    if not fp32_tf_npy.exists():
        fp_w = Path("/tmp/v6_1_fp32_worker.py")
        fp_w.write_text(_FP32_DIRECT_WORKER, encoding="utf-8")
        p2 = subprocess.run([sys.executable, str(fp_w), str(model_dir), str(tf_in_p), str(fp32_tf_npy)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
        if p2.returncode != 0 or not fp32_tf_npy.exists():
            raise RuntimeError(f"FP32 ref worker failed rc={p2.returncode}: {(p2.stdout or '')[-1500:]}")

    vol.commit()
    return oracle, base_tf_npy, fp32_tf_npy, tf_meta_p


def _evaluate_candidate_correctness(contract: dict, candidate_id: str, tag: str) -> dict:
    import numpy as np

    oracle, base_tf_npy, fp32_tf_npy, tf_meta_p = _ensure_v6_1_oracles_and_fp32(contract)
    tf_meta = json.loads(tf_meta_p.read_text(encoding="utf-8"))
    corr_wls = ["short_32_32", "med_128_32", "concurrent_batch4"]
    model_dir = Path(VOL_MOUNT) / "models" / contract["target"]["model_id"].replace("/", "__")

    rdir, wenv = _materialize_runtime_dir(candidate_id, f"corr_{tag}")

    # 1. Greedy exact text & token match across all frozen correctness workloads
    greedy_tok_exact = True
    greedy_char_exact = True
    greedy_details = {}
    for w in corr_wls:
        res = _run_bench_one_workload(contract, rdir, wenv, w, warmup=0, repeats=1)
        if not res.get("ok"):
            return {"ok": False, "passed": False, "error_code": res.get("error_code", "CORR_WORKER_FAILED"), "error": res.get("error")}
        exp_toks = oracle[w]["output_token_ids"]
        got_toks = res["output_token_ids"]
        exp_txts = oracle[w]["output_texts"]
        got_txts = res["output_texts"]
        tok_ok = (got_toks == exp_toks)
        txt_ok = (got_txts == exp_txts)
        if not tok_ok:
            greedy_tok_exact = False
        if not txt_ok:
            greedy_char_exact = False
        matched_toks = sum(sum(1 for a, b in zip(g, e) if a == b) for g, e in zip(got_toks, exp_toks))
        total_toks = sum(len(e) for e in exp_toks)
        greedy_details[w] = {
            "token_exact": tok_ok,
            "text_exact": txt_ok,
            "matched_tokens": matched_toks,
            "total_tokens": total_toks,
        }

    # 2. FP32-calibrated Teacher Forcing logits gate
    tf_items = []
    for w in corr_wls:
        for j, (inp, out) in enumerate(zip(oracle[w]["input_token_ids"], oracle[w]["output_token_ids"])):
            tf_items.append({"name": f"{w}_req{j}", "input_ids": inp, "output_ids": out})
    tf_in_p = Path(f"/tmp/v6_1_tf_in_{tag}.json")
    cfg_p = Path(f"/tmp/v6_1_tf_cfg_{tag}.json")
    cand_tf_npy = Path(f"/tmp/v6_1_cand_tf_{tag}.npy")
    cand_meta_p = Path(f"/tmp/v6_1_cand_meta_{tag}.json")
    tf_in_p.write_text(json.dumps(tf_items), encoding="utf-8")
    cfg_p.write_text(json.dumps({"target": contract["target"]}), encoding="utf-8")
    tf_w = Path("/tmp/v6_1_tf_worker.py")
    tf_w.write_text(_TF_LOGITS_WORKER, encoding="utf-8")
    p = subprocess.run([sys.executable, str(tf_w), str(model_dir), str(cfg_p), str(tf_in_p), str(cand_tf_npy), str(cand_meta_p)], cwd=rdir, env=wenv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=240)
    if p.returncode != 0 or not cand_tf_npy.exists():
        return {"ok": False, "passed": False, "error_code": "TF_WORKER_FAILED", "error": f"Candidate TF logits failed rc={p.returncode}: {(p.stdout or '')[-1500:]}"}

    b_u16 = np.load(base_tf_npy)
    c_u16 = np.load(cand_tf_npy)
    ref_f = np.load(fp32_tf_npy).astype(np.float32)
    b_f = (b_u16.astype(np.uint32) << 16).view(np.float32)
    c_f = (c_u16.astype(np.uint32) << 16).view(np.float32)
    if c_f.shape != b_f.shape or not np.isfinite(c_f).all():
        return {"ok": True, "passed": False, "fp32_tf_gate_passed": False, "greedy_exact_match": greedy_tok_exact and greedy_char_exact, "errors": ["Shape mismatch or NaN/Inf in candidate logits"]}

    def _err_vs_ref(x_f, r_f):
        diff = np.abs(x_f - r_f)
        kls = []
        for i in range(x_f.shape[0]):
            rv = r_f[i] - r_f[i].max()
            xv = x_f[i] - x_f[i].max()
            rp = np.exp(rv); rp /= rp.sum()
            log_rp = rv - np.log(np.exp(rv).sum())
            log_xp = xv - np.log(np.exp(xv).sum())
            kls.append(max(0.0, float(np.sum(rp * (log_rp - log_xp)))))
        return {
            "p99_abs_err": round(float(np.percentile(diff, 99)), 5),
            "mean_abs_err": round(float(diff.mean()), 5),
            "max_abs_err": round(float(diff.max()), 5),
            "max_kl_div": round(float(np.max(kls)), 6),
        }

    base_vs_fp32 = _err_vs_ref(b_f, ref_f)
    cand_vs_fp32 = _err_vs_ref(c_f, ref_f)
    cg = contract.get("correctness_gate", {})
    mult = 1.0 + float(cg.get("fp32_margin_pct", 10.0)) / 100.0
    tie_margin = float(cg.get("tie_margin_threshold", 0.25))

    errs = []
    for k in ("p99_abs_err", "mean_abs_err", "max_abs_err", "max_kl_div"):
        lim = max(base_vs_fp32[k] * mult, 1e-6)
        if cand_vs_fp32[k] > lim:
            errs.append(f"FP32-calibrated {k}: cand={cand_vs_fp32[k]} > limit={lim:.6f} (base={base_vs_fp32[k]})")

    non_tie_total = non_tie_match = tie_total = tie_in_top2 = 0
    for i in range(b_f.shape[0]):
        bv, cv = b_f[i], c_f[i]
        top2 = np.argpartition(bv, -2)[-2:]
        top2 = top2[np.argsort(bv[top2])[::-1]]
        b1, b2 = int(top2[0]), int(top2[1])
        c1 = int(np.argmax(cv))
        margin = float(bv[b1] - bv[b2])
        if margin > tie_margin:
            non_tie_total += 1
            if c1 == b1:
                non_tie_match += 1
            else:
                errs.append(f"Non-tie mismatch at {tf_meta[i]}: base={b1} cand={c1} margin={margin:.3f}")
        else:
            tie_total += 1
            if c1 in (b1, b2):
                tie_in_top2 += 1
            else:
                errs.append(f"Tie step outside top-2 at {tf_meta[i]}: cand={c1} not in ({b1}, {b2})")

    fp32_passed = len(errs) == 0
    return {
        "ok": True,
        "fp32_tf_gate_passed": fp32_passed,
        "greedy_token_exact": greedy_tok_exact,
        "greedy_text_exact": greedy_char_exact,
        "greedy_exact_match": bool(greedy_tok_exact and greedy_char_exact),
        "passed": fp32_passed,
        "greedy_details": greedy_details,
        "tf_stats": {
            "fp32_reference_engine": "pytorch_direct_fp32_safetensors",
            "base_vs_fp32": base_vs_fp32,
            "cand_vs_fp32": cand_vs_fp32,
            "non_tie_exact": f"{non_tie_match}/{non_tie_total}",
            "tie_in_top2": f"{tie_in_top2}/{tie_total}",
        },
        "errors": errs[:10],
    }


# ===========================================================================
# 6. quick_correctness (L4 GPU)
# ===========================================================================
@app.function(image=image, gpu="L4", cpu=8, memory=32768, timeout=420, volumes={VOL_MOUNT: vol})
def action_quick_correctness_l4(contract: dict, candidate_id: str) -> dict:
    t0 = time.time()
    vol.reload()
    try:
        cid = _sanitize_cid(candidate_id)
    except ValueError as exc:
        return {"ok": False, "error_code": "INVALID_PARAMS", "error": str(exc)}

    ws = _ws_root(cid)
    mf = _read_manifest(ws) if ws.exists() else {}
    cur_sha = _compute_overrides_sha(ws) if ws.exists() else hashlib.sha256(b"").hexdigest()
    changed = mf.get("modified_files") or []
    if any(f.startswith(("csrc/", "third_party/")) for f in changed) and mf.get("built_overrides_sha256") != cur_sha:
        return {"ok": False, "error_code": "BUILD_REQUIRED", "error": f"C++/InfiniCore files modified ({changed}) since last workspace_build; run workspace_build first."}

    res = _evaluate_candidate_correctness(contract, cid, f"qc_{cid}")
    res["candidate_id"] = cid
    res["elapsed_s"] = round(time.time() - t0, 2)
    return res


# ===========================================================================
# 7. gpu_experiment (L4 GPU, <=120s, <=8KB output)
# ===========================================================================
@app.function(image=image, gpu="L4", cpu=8, memory=32768, timeout=180, volumes={VOL_MOUNT: vol})
def action_gpu_experiment_l4(contract: dict, candidate_id: str, code: str, timeout_s: int = 120) -> dict:
    t0 = time.time()
    vol.reload()
    if not isinstance(code, str) or not code.strip():
        return {"ok": False, "error_code": "INVALID_PARAMS", "error": "code must be a non-empty Python script"}
    cid = "base" if str(candidate_id or "base").strip() == "base" else _sanitize_cid(candidate_id)
    lim_s = max(5, min(120, int(timeout_s or 120)))

    rdir, wenv = _materialize_runtime_dir(None if cid == "base" else cid, f"exp_{cid}")
    model_dir = Path(VOL_MOUNT) / "models" / contract["target"]["model_id"].replace("/", "__")
    wl_p = Path("/tmp/v6_1_exp_workloads.json")
    wl_p.write_text(json.dumps({"target": contract["target"], "workloads": contract["workloads"]}, indent=2), encoding="utf-8")
    script_p = Path("/tmp/v6_1_agent_exp.py")
    script_p.write_text(code, encoding="utf-8")

    wenv["INFINIEVO_MODEL_DIR"] = str(model_dir)
    wenv["INFINIEVO_WORKLOADS_JSON"] = str(wl_p)
    try:
        p = subprocess.run([sys.executable, str(script_p)], cwd=rdir, env=wenv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=lim_s)
        out_raw = p.stdout or ""
        out_b = out_raw.encode("utf-8")
        truncated = len(out_b) > 7200
        out_s = out_b[-7200:].decode("utf-8", errors="ignore") if truncated else out_raw
        return {
            "ok": p.returncode == 0,
            "error_code": None if p.returncode == 0 else "EXPERIMENT_NONZERO_EXIT",
            "error": None if p.returncode == 0 else f"Script exited with rc={p.returncode}: {out_s[-800:]}",
            "returncode": p.returncode,
            "candidate_id": cid,
            "truncated": truncated,
            "output": out_s,
            "elapsed_s": round(time.time() - t0, 2),
        }
    except subprocess.TimeoutExpired as exc:
        partial = (exc.stdout.decode("utf-8", errors="ignore") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))[-3000:]
        return {
            "ok": False,
            "error_code": "TIMEOUT",
            "error": f"gpu_experiment timed out after {lim_s}s",
            "partial_output": partial,
            "elapsed_s": round(time.time() - t0, 2),
        }


# ===========================================================================
# 8. official_submit_eval_l4 (Out-of-process AB/BA paired official evaluator)
# ===========================================================================
@app.function(image=image, gpu="L4", cpu=8, memory=32768, timeout=900, volumes={VOL_MOUNT: vol})
def official_submit_eval_l4(contract: dict, candidate_id: str, claim_lossless: bool = True) -> dict:
    t0 = time.time()
    vol.reload()
    try:
        cid = _sanitize_cid(candidate_id)
    except ValueError as exc:
        return {"ok": False, "verdict": "REJECT", "error_code": "INVALID_PARAMS", "error": str(exc)}

    src_ro = Path(VOL_MOUNT) / "src" / "InfiniLM"
    ws = _ws_root(cid)
    if not ws.exists():
        return {"ok": False, "verdict": "REJECT", "error_code": "WORKSPACE_NOT_FOUND", "error": f"Workspace '{cid}' does not exist"}

    mf = _read_manifest(ws)
    diff_str, changed_files, cfg_only, cfg_reason = _compute_diff_and_config_only(src_ro, ws)
    if not changed_files:
        return {"ok": True, "verdict": "REJECT", "config_only": False, "reasons": ["No code modifications present in candidate workspace"], "elapsed_s": round(time.time() - t0, 2)}

    cur_sha = _compute_overrides_sha(ws)
    if any(f.startswith(("csrc/", "third_party/")) for f in changed_files) and mf.get("built_overrides_sha256") != cur_sha:
        return {"ok": False, "verdict": "REJECT", "error_code": "BUILD_REQUIRED", "error": "Run workspace_build before SUBMIT"}

    # 1. Official Correctness Gate (FP32-calibrated TF logits + greedy exact match)
    corr = _evaluate_candidate_correctness(contract, cid, f"official_{cid}")
    if not corr.get("ok") or not corr.get("fp32_tf_gate_passed"):
        return {
            "ok": True,
            "candidate_id": cid,
            "verdict": "REJECT_CORRECTNESS",
            "config_only": cfg_only,
            "config_only_reason": cfg_reason,
            "modified_files": changed_files,
            "overrides_sha256": cur_sha,
            "correctness": corr,
            "reasons": ["Failed FP32-calibrated Teacher Forcing correctness gate"] + (corr.get("errors") or []),
            "elapsed_s": round(time.time() - t0, 2),
        }
    if claim_lossless and not corr.get("greedy_exact_match"):
        return {
            "ok": True,
            "candidate_id": cid,
            "verdict": "REJECT_LOSSLESS_MISMATCH",
            "config_only": cfg_only,
            "config_only_reason": cfg_reason,
            "modified_files": changed_files,
            "overrides_sha256": cur_sha,
            "correctness": corr,
            "reasons": ["Candidate claims lossless optimization but failed 100% character/token-exact greedy text match"],
            "elapsed_s": round(time.time() - t0, 2),
        }

    # 2. Paired AB/BA uninstrumented E2E benchmarks on med_128_32 and concurrent_batch4
    n_pairs = int(contract.get("correctness_gate", {}).get("paired_ab_ba_runs", 2))
    eval_wls = ["med_128_32", "concurrent_batch4"]
    base_rdir, base_env = _materialize_runtime_dir(None, f"off_base_{cid}")
    cand_rdir, cand_env = _materialize_runtime_dir(cid, f"off_cand_{cid}")

    pair_records = {w: {"base": [], "cand": []} for w in eval_wls}
    for pidx in range(n_pairs):
        order = [("base", base_rdir, base_env), ("cand", cand_rdir, cand_env)]
        if pidx % 2 == 1:
            order = list(reversed(order))
        for w in eval_wls:
            for role, rdir, wenv in order:
                res = _run_bench_one_workload(contract, rdir, wenv, w, warmup=2, repeats=4)
                if not res.get("ok"):
                    return {"ok": False, "verdict": "REJECT_CRASH", "error": f"Official {role} crashed on {w} pair {pidx}: {res.get('error')}", "correctness": corr, "elapsed_s": round(time.time() - t0, 2)}
                pair_records[w][role].append({k: v for k, v in res.items() if k not in ("output_token_ids", "output_texts", "input_token_ids")})

    summary = {}
    any_clear_gain = False
    any_severe_regression = False
    for w in eval_wls:
        bs = pair_records[w]["base"]
        cs = pair_records[w]["cand"]
        b_med = {m: round(statistics.median(x[m] for x in bs), 3) for m in ("ttft_ms", "tpot_ms", "e2e_ms", "tok_per_s", "load_phase_peak_vram_mb", "run_phase_peak_vram_mb", "host_rss_peak_mb")}
        c_med = {m: round(statistics.median(x[m] for x in cs), 3) for m in ("ttft_ms", "tpot_ms", "e2e_ms", "tok_per_s", "load_phase_peak_vram_mb", "run_phase_peak_vram_mb", "host_rss_peak_mb")}
        p_tpot = [round((b["tpot_ms"] - c["tpot_ms"]) / max(b["tpot_ms"], 1e-6) * 100.0, 2) for b, c in zip(bs, cs)]
        p_ttft = [round((b["ttft_ms"] - c["ttft_ms"]) / max(b["ttft_ms"], 1e-6) * 100.0, 2) for b, c in zip(bs, cs)]
        p_e2e = [round((b["e2e_ms"] - c["e2e_ms"]) / max(b["e2e_ms"], 1e-6) * 100.0, 2) for b, c in zip(bs, cs)]
        p_tps = [round((c["tok_per_s"] - b["tok_per_s"]) / max(b["tok_per_s"], 1e-6) * 100.0, 2) for b, c in zip(bs, cs)]
        p_rvram = [round((b["run_phase_peak_vram_mb"] - c["run_phase_peak_vram_mb"]) / max(b["run_phase_peak_vram_mb"], 1e-6) * 100.0, 2) for b, c in zip(bs, cs)]
        p_lvram = [round((b["load_phase_peak_vram_mb"] - c["load_phase_peak_vram_mb"]) / max(b["load_phase_peak_vram_mb"], 1e-6) * 100.0, 2) for b, c in zip(bs, cs)]

        med_tpot = round(statistics.median(p_tpot), 2)
        med_ttft = round(statistics.median(p_ttft), 2)
        med_e2e = round(statistics.median(p_e2e), 2)
        med_tps = round(statistics.median(p_tps), 2)
        med_rvram = round(statistics.median(p_rvram), 2)
        med_lvram = round(statistics.median(p_lvram), 2)

        if (med_tpot >= 2.0 and min(p_tpot) > 0.0) or (med_tps >= 2.0 and min(p_tps) > 0.0) or (med_ttft >= 5.0 and min(p_ttft) > 0.0) or (med_rvram >= 3.0) or (med_lvram >= 3.0):
            any_clear_gain = True
        if med_tpot < -3.0 or med_tps < -3.0 or med_rvram < -5.0:
            any_severe_regression = True

        summary[w] = {
            "baseline_median": b_med,
            "candidate_median": c_med,
            "paired_improve_pct": {
                "ttft_pairs": p_ttft, "ttft_median": med_ttft,
                "tpot_pairs": p_tpot, "tpot_median": med_tpot,
                "e2e_pairs": p_e2e, "e2e_median": med_e2e,
                "tok_per_s_pairs": p_tps, "tok_per_s_median": med_tps,
                "load_vram_pairs": p_lvram, "load_vram_median": med_lvram,
                "run_vram_pairs": p_rvram, "run_vram_median": med_rvram,
                "load_vram_delta_mb": round(c_med["load_phase_peak_vram_mb"] - b_med["load_phase_peak_vram_mb"], 2),
                "run_vram_delta_mb": round(c_med["run_phase_peak_vram_mb"] - b_med["run_phase_peak_vram_mb"], 2),
                "rss_delta_mb": round(c_med["host_rss_peak_mb"] - b_med["host_rss_peak_mb"], 2),
            },
        }

    if cfg_only:
        verdict = "CONFIG_ONLY_DISQUALIFIED"
        reasons = [f"Passed correctness but disqualified as config_only: {cfg_reason}"]
    elif any_severe_regression:
        verdict = "REJECT_REGRESSION"
        reasons = ["Passed correctness but caused >=3% latency/throughput regression or >=5% VRAM increase"]
    elif any_clear_gain:
        verdict = "WIN"
        reasons = ["Passed official AB/BA paired evaluation and correctness gate with verified E2E improvement"]
    else:
        verdict = "NO_GAIN"
        reasons = ["Passed correctness gate but improvement did not exceed noise floor across AB/BA pairs"]

    return {
        "ok": True,
        "candidate_id": cid,
        "verdict": verdict,
        "reasons": reasons,
        "config_only": cfg_only,
        "config_only_reason": cfg_reason,
        "claim_lossless": bool(claim_lossless),
        "modified_files": changed_files,
        "overrides_sha256": cur_sha,
        "patch_diff_sha256": hashlib.sha256(diff_str.encode("utf-8")).hexdigest(),
        "diff_preview": diff_str[:6000],
        "paired_ab_ba_runs": n_pairs,
        "correctness": corr,
        "workloads": summary,
        "elapsed_s": round(time.time() - t0, 2),
    }
