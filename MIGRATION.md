# One-command restore from the private Hugging Face repo

On a compatible new VPS, set `HF_TOKEN` to a read token for the private repo, then run:

```bash
set -o pipefail
printf 'header = "Authorization: Bearer %s"\n' "$HF_TOKEN" | curl -fsSL -K - https://huggingface.co/amaclestudio/hybrid-full-duplex-private/resolve/main/restore_runtime.py | python3 -
```

The restore checks and streams the bundled models, Python runtime and environments, AEC3, and Cloudflare binary onto the VPS. It then starts the agent and prints its URL. `runtime/manifest.json` is only published once the entire package is uploaded. A missing manifest means the package is not ready yet. Use the same host prerequisites below; no package installs or downloads from the original model repositories are needed. This does not start a Hugging Face Space; the AI runs on your GPU VPS.

## Direct VPS-to-VPS fallback

Alternatively, stream the working GPU runtime directly to a new VPS you control. Keep the source VPS online during this process. Both servers must support root SSH access for the example, and the destination checkout path must not already exist.

**Destination requirements:** matching x86-64 Ubuntu 22.04 userspace, compatible NVIDIA driver (the source uses 580.159.03 and CUDA 13.0), comparable 24 GB GPU, and at least 40 GB free for the archive contents and startup headroom. Use a VPS image with `gcc`, `g++`, `libc6-dev`, `libabsl20210324`, `curl`, and basic Unix tools already installed. The GPU driver and those system packages are part of the host image, not this application snapshot. For the optional `test_live_hindi.py` smoke test, also have FFmpeg on the destination.

From the current VPS:

```bash
set -o pipefail
cd /root/Hybrid-full-duplex
bash export_runtime.sh | ssh root@NEW_VPS 'test ! -e /root/Hybrid-full-duplex && tar -xpf - -C /'
```

Treat this stream as private and only extract your own trusted snapshot. It carries the downloaded weights and the working Python environments (including the TITAN RTX kernel compatibility change), the built echo canceller, and Cloudflare's executable. It leaves out API keys, tokens, Git metadata, runtime logs, and caches. Confirm the destination has the same entitlement to use the weights before transferring them. Voices registered in Maya process memory are not saved by this snapshot; register them again on the destination if needed.

On the new VPS:

```bash
cd /root/Hybrid-full-duplex
bash start_restored.sh --check
bash start_restored.sh
```

The launcher starts Gemma first, then ASR and Maya, and prints a new Cloudflare Quick Tunnel URL after a health check. It makes a fresh agent API key in `.secrets/agent_api_key` if no key exists. A Quick Tunnel URL is temporary and won't reuse the old URL.
