#!/usr/bin/env python3
"""Restore the private VPS bundle without pip, git, or model downloads."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = "amaclestudio/hybrid-full-duplex-private"
BASE = Path("/root/Hybrid-full-duplex")
MAX_CHUNK = 128 * 1024 * 1024


def fetch(path, token, revision, limit):
    url = f"https://huggingface.co/{REPO}/resolve/{revision}/{path}"
    for attempt in range(4):
        request = urllib.request.Request(url)
        request.add_unredirected_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                data = response.read(limit + 1)
                if len(data) > limit:
                    raise ValueError(f"Oversized response: {path}")
                return data
        except urllib.error.HTTPError as exc:
            if exc.code < 500 and exc.code != 429:
                raise SystemExit(f"Hugging Face HTTP {exc.code}: {path}. Check token access and bundle availability.") from None
            if attempt == 3:
                raise
        except (OSError, TimeoutError):
            if attempt == 3:
                raise
        time.sleep(3 * (attempt + 1))


def validate_manifest(manifest):
    parts = manifest["parts"]
    if manifest["version"] != 1 or not parts or len(parts) > 1024:
        raise ValueError("Unsupported or empty runtime manifest")
    for index, part in enumerate(parts):
        sha = part["sha256"]
        if (not re.fullmatch(r"[a-f0-9]{64}", sha)
                or part["path"] != f"runtime/parts/{index:04d}-{sha}.part"
                or not 0 < part["size"] <= MAX_CHUNK):
            raise ValueError(f"Invalid manifest part {index}")
    if sum(part["size"] for part in parts) != manifest["bytes"]:
        raise ValueError("Invalid manifest byte count")
    return parts


def main():
    token = os.environ.get("HF_TOKEN", "").strip()
    revision = os.environ.get("VANI_RUNTIME_REVISION", "main")
    if not token or not re.fullmatch(r"main|[0-9a-f]{40}", revision):
        raise SystemExit("Set HF_TOKEN; VANI_RUNTIME_REVISION must be main or a commit SHA.")
    if os.geteuid() != 0 or BASE.exists() or BASE.is_symlink():
        raise SystemExit("Run as root on a new VPS without /root/Hybrid-full-duplex.")
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], text=True)
    if max(map(int, gpu.split())) < 23000:
        raise SystemExit("The restored runtime needs a compatible 24 GB NVIDIA GPU.")
    for tool in ("tar", "curl", "setsid", "gcc", "g++", "ldconfig"):
        if not shutil.which(tool):
            raise SystemExit(f"Host image is missing {tool}; use the compatible VPS image in MIGRATION.md.")
    libs = subprocess.check_output(["ldconfig", "-p"], text=True)
    if "libabsl_base.so.20210324" not in libs or not Path("/usr/include/stdlib.h").is_file():
        raise SystemExit("Use the compatible VPS image with Abseil and C development headers.")
    manifest = json.loads(fetch("runtime/manifest.json", token, revision, 1024 * 1024))
    parts = validate_manifest(manifest)
    if shutil.disk_usage("/root").free < manifest["bytes"] + 2**30:
        raise SystemExit("Insufficient free disk space for the runtime and startup headroom.")
    # Keep an interrupted restore from becoming a partially installed runtime.
    with tempfile.TemporaryDirectory(prefix=".vani-restore-", dir="/root") as temp:
        stage = Path(temp)
        with subprocess.Popen(["tar", "-xpf", "-", "-C", str(stage)], stdin=subprocess.PIPE) as tar:
            try:
                for index, part in enumerate(parts, 1):
                    data = fetch(part["path"], token, revision, part["size"])
                    if len(data) != part["size"] or hashlib.sha256(data).hexdigest() != part["sha256"]:
                        raise ValueError(f"Runtime part {index} failed integrity check")
                    tar.stdin.write(data)
                    print(f"Restored part {index}/{len(parts)}", flush=True)
                tar.stdin.close()
                if tar.wait():
                    raise RuntimeError("Runtime extraction failed")
            finally:
                if tar.poll() is None:
                    tar.terminate()
        python_home = Path("/root/.local/share/uv/python")
        python_home.mkdir(parents=True, exist_ok=True)
        for source in (stage / python_home.relative_to("/")).iterdir():
            dest = python_home / source.name
            if not dest.exists() and not dest.is_symlink():
                source.rename(dest)
        cloudflared = Path("/usr/local/bin/cloudflared")
        if not cloudflared.exists():
            shutil.move(stage / cloudflared.relative_to("/"), cloudflared)
        (stage / BASE.relative_to("/")).rename(BASE)
    env = dict(os.environ)
    env.pop("HF_TOKEN", None)
    subprocess.run(["bash", str(BASE / "start_restored.sh")], env=env, check=True)


if __name__ == "__main__":
    main()
