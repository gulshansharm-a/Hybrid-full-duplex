#!/usr/bin/env python3
"""Upload the running VPS snapshot to the private Hugging Face repo."""
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

REPO = "amaclestudio/hybrid-full-duplex-private"
CHUNK_BYTES = 128 * 1024 * 1024
BASE = Path(__file__).resolve().parent


def main():
    token = os.environ.get("HF_TOKEN") or (BASE / ".secrets/hf_token").read_text().strip()
    api = HfApi(token=token)
    if not api.repo_info(REPO).private:
        raise SystemExit("Refusing to upload runtime to a non-private repo")

    def publish(path, data, message):
        return api.create_commit(repo_id=REPO,
                                 operations=[CommitOperationAdd(path, data)], commit_message=message)

    existing = set(api.list_repo_files(REPO))
    parts = []
    uploaded = 0
    with tempfile.TemporaryDirectory(prefix="vani-upload-") as temp:
        chunk = Path(temp) / "runtime.tar.part"
        with subprocess.Popen(["bash", str(BASE / "export_runtime.sh")], stdout=subprocess.PIPE) as process:
            try:
                while data := process.stdout.read(CHUNK_BYTES):
                    sha = hashlib.sha256(data).hexdigest()
                    path = f"runtime/parts/{len(parts):04d}-{sha}.part"
                    if path not in existing:
                        chunk.write_bytes(data)
                        for attempt in range(4):
                            try:
                                publish(path, chunk, f"Upload runtime part {len(parts) + 1}")
                                if not api.file_exists(REPO, path):
                                    raise RuntimeError(f"Upload did not publish {path}")
                                break
                            except Exception:
                                if attempt == 3:
                                    raise
                                time.sleep(5 * (attempt + 1))
                        chunk.unlink()
                    parts.append({"path": path, "sha256": sha, "size": len(data)})
                    uploaded += len(data)
                    print(f"[runtime] {len(parts)} parts verified on Hub, {uploaded / 2**30:.2f} GiB", flush=True)
                if process.wait() or not parts:
                    raise RuntimeError("Runtime export failed or returned no data")
            finally:
                if process.poll() is None:
                    process.terminate()
    manifest = json.dumps({"version": 1, "bytes": uploaded, "parts": parts}, indent=2).encode()
    commit = publish("runtime/manifest.json", manifest, "Publish complete plug-and-play runtime manifest")
    assert api.repo_info(REPO, revision=commit.oid).private
    assert {p["path"] for p in parts} <= set(api.list_repo_files(REPO, revision=commit.oid))
    print(f"[complete] {uploaded / 2**30:.2f} GiB at {commit.oid}", flush=True)


if __name__ == "__main__":
    main()
