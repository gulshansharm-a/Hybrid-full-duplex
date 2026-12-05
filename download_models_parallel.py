#!/usr/bin/env python3
"""
Parallel fast downloader for all models used by this Hybrid-full-duplex project.
Downloads everything at once (no waiting/buffering between models).

Usage:
  HF_TOKEN=... python3 download_models_parallel.py
  python3 download_models_parallel.py --token hf_xxx --base /root/Hybrid-full-duplex
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Enable accelerated transfer before importing hub
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")


def ensure_deps() -> None:
    try:
        import huggingface_hub  # noqa: F401
        import hf_transfer  # noqa: F401
        return
    except Exception:
        pass
    import subprocess
    cmd = [sys.executable, "-m", "pip", "install", "-U", "huggingface_hub[hf_transfer]"]
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def dl_snapshot(repo_id: str, local_dir: Path, token: str | None, revision: str | None = None,
                allow_patterns=None, ignore_patterns=None, label: str | None = None) -> dict:
    from huggingface_hub import snapshot_download
    name = label or repo_id
    t0 = time.time()
    print(f"[start] {name}", flush=True)
    path = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(local_dir),
        token=token,
        allow_patterns=allow_patterns,
        ignore_patterns=ignore_patterns,
        resume_download=True,
        local_dir_use_symlinks=False,
    )
    dt = time.time() - t0
    size = 0
    for p in Path(path).rglob("*"):
        if p.is_file():
            try:
                size += p.stat().st_size
            except OSError:
                pass
    return {"name": name, "repo": repo_id, "path": path, "seconds": dt, "bytes": size}


def human_bytes(n: int) -> str:
    for u in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024 or u == "TB":
            return f"{n:.2f}{u}" if u != "B" else f"{n}B"
        n /= 1024
    return f"{n:.2f}TB"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("VANI_BASE", str(Path(__file__).resolve().parent)))
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    ap.add_argument("--workers", type=int, default=0, help="Parallel workers (default: number of tasks)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ensure_deps()
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

    base = Path(args.base).resolve()
    models = base / "models"
    models.mkdir(parents=True, exist_ok=True)
    token = args.token

    # All models required by this project (from bootstrap.sh/start scripts)
    tasks = [
        dict(
            label="gemma-4-12b-qat",
            repo_id="google/gemma-4-12B-it-qat-w4a16-ct",
            local_dir=models / "gemma-4-12b-qat-w4a16-ct",
        ),
        dict(
            label="maya2-native",
            repo_id="maya-research/maya2-native",
            local_dir=models / "maya2-native",
        ),
        dict(
            label="mimi-codec",
            repo_id="kyutai/mimi",
            local_dir=models / "mimi",
            allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"],
        ),
        dict(
            label="spkrec-ecapa-voxceleb",
            repo_id="speechbrain/spkrec-ecapa-voxceleb",
            local_dir=models / "speaker-encoder",
            allow_patterns=["*.ckpt", "*.yaml", "*.txt", "hyperparams.yaml", "embedding_model.ckpt"],
        ),
        dict(
            label="indicconformer-600m",
            repo_id="ai4bharat/indic-conformer-600m-multilingual",
            local_dir=models / "indicconformer",
            revision="e9b71b369c048e2c6b634d4c131061c34e441179",
        ),
    ]

    print(f"[config] base={base}", flush=True)
    print(f"[config] models_dir={models}", flush=True)
    print(f"[config] hf_transfer={os.environ.get('HF_HUB_ENABLE_HF_TRANSFER')}", flush=True)
    print(f"[config] token={'set' if token else 'NOT SET'}", flush=True)
    print(f"[plan] {len(tasks)} model download tasks (ALL PARALLEL):", flush=True)
    for t in tasks:
        extra = []
        if t.get("revision"):
            extra.append(f"rev={t['revision'][:12]}")
        if t.get("allow_patterns"):
            extra.append(f"allow={t['allow_patterns']}")
        suffix = f" ({', '.join(extra)})" if extra else ""
        print(f"  - {t['label']}: {t['repo_id']} -> {t['local_dir']}{suffix}", flush=True)

    if args.dry_run:
        return 0
    if not token:
        print("[warn] HF_TOKEN not set; gated/private models may fail.", flush=True)

    workers = args.workers or len(tasks)
    print(f"[run] starting {len(tasks)} downloads with workers={workers} ...", flush=True)
    t0 = time.time()
    failures = []
    results = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {}
        for t in tasks:
            fut = ex.submit(
                dl_snapshot,
                t["repo_id"],
                t["local_dir"],
                token,
                t.get("revision"),
                t.get("allow_patterns"),
                t.get("ignore_patterns"),
                t.get("label"),
            )
            futs[fut] = t["label"]
        for fut in as_completed(futs):
            label = futs[fut]
            try:
                r = fut.result()
                results.append(r)
                print(f"[ok] {r['name']} ({human_bytes(r['bytes'])}) in {r['seconds']:.1f}s -> {r['path']}", flush=True)
            except Exception as e:
                failures.append((label, str(e)))
                print(f"[fail] {label}: {e}", flush=True)

    total_dt = time.time() - t0
    total_bytes = sum(r["bytes"] for r in results)
    print(f"[summary] {len(results)}/{len(tasks)} succeeded, {len(failures)} failed, total={human_bytes(total_bytes)}, wall={total_dt:.1f}s", flush=True)
    if failures:
        for name, err in failures:
            print(f"  - {name}: {err}", flush=True)
        return 1
    print("[done] All project models downloaded.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
