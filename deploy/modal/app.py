"""The public clipagent studio on Modal (https://modal.com).

    pip install modal && modal setup        # once, logs you in
    modal deploy deploy/modal/app.py        # prints the public URL

Or let GitHub do it: add MODAL_TOKEN_ID and MODAL_TOKEN_SECRET as repository
secrets and .github/workflows/deploy-modal.yml deploys on every push to main.

One CPU container serves everyone, works on two projects at once and scales to
zero when idle. No GPU is used unless you set CLIPAGENT_GPU=T4 (or another Modal
GPU), which moves speech-to-text to a separate container billed while it runs.
Projects live on a Modal Volume and expire after 24 hours (public mode).
Optional: put GEMINI_API_KEY or ANTHROPIC_API_KEY in a Modal Secret and set
CLIPAGENT_MODAL_SECRETS=<secret name> when deploying.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import modal

# The repo root, only needed on your computer where the image is built. Inside the
# container this file lives at /root/app.py, which has no grandparent folder.
ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/")

# Modal Secrets to attach, e.g. "clipagent-env" (set by the GitHub deploy workflow).
SECRET_NAMES = os.environ.get("CLIPAGENT_MODAL_SECRETS", "")

# Modal GPU for speech-to-text, e.g. "T4". Off unless set: the CPU handles 30 minutes in 1-4.
GPU = os.environ.get("CLIPAGENT_GPU", "").strip() or "off"
GPU_WHISPER_MODEL = "large-v3-turbo"  # near the accuracy of large-v3, several times faster
GPU_TIMEOUT = 600  # seconds to wait (queue + run) before transcribing on the CPU instead

base_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "fonts-noto-color-emoji", "fonts-inter", "fontconfig")
    .add_local_file(ROOT / "pyproject.toml", "/src/pyproject.toml", copy=True)
    .add_local_file(ROOT / "README.md", "/src/README.md", copy=True)
    .add_local_dir(ROOT / "clipagent", "/src/clipagent", copy=True,
                   ignore=["**/__pycache__", "**/*.pyc"])
    .run_commands("pip install '/src[web,youtube]'")
    # The container re-imports this file and must see the same options as the deploy did.
    .env({"CLIPAGENT_GPU": GPU, "CLIPAGENT_MODAL_SECRETS": SECRET_NAMES, "PYTHONUNBUFFERED": "1"})
)

image = (
    base_image
    .run_commands(
        # Bake the models into the image so the first visitor doesn't wait.
        "clipagent setup --whisper-model base",
        "clipagent setup --whisper-model small",
    )
    .env({
        "CLIPAGENT_PUBLIC": "1",
        "CLIPAGENT_PUBLIC_URL": os.environ.get("CLIPAGENT_PUBLIC_URL", "https://clipagent-ten.vercel.app"),
        "CLIPAGENT_WORKERS": "2",
    })
)

NVIDIA = "/usr/local/lib/python3.12/site-packages/nvidia"
gpu_image = (
    base_image
    # The CUDA 12 libraries faster-whisper needs; Modal's machines provide the driver.
    .pip_install("nvidia-cublas-cu12", "nvidia-cudnn-cu12==9.*")
    .env({"LD_LIBRARY_PATH": f"{NVIDIA}/cublas/lib:{NVIDIA}/cudnn/lib"})
    .run_commands(f"clipagent setup --whisper-model {GPU_WHISPER_MODEL}")
)

data = modal.Volume.from_name("clipagent-data", create_if_missing=True)
secrets = [modal.Secret.from_name(name.strip()) for name in SECRET_NAMES.split(",") if name.strip()]

app = modal.App("clipagent")

if GPU.lower() != "off":
    @app.function(image=gpu_image, gpu=GPU, cpu=2.0, memory=4096, timeout=GPU_TIMEOUT,
                  max_containers=2, scaledown_window=60)
    def transcribe_on_gpu(audio: bytes, language: str | None) -> dict:
        import tempfile

        from clipagent.config import Settings
        from clipagent.transcribe import transcribe_local

        with tempfile.NamedTemporaryFile(suffix=".wav") as wav:
            wav.write(audio)
            wav.flush()
            # Explicitly CUDA: if the GPU isn't usable, fail so the studio falls back.
            settings = Settings(whisper_model=GPU_WHISPER_MODEL, whisper_device="cuda", language=language)
            return transcribe_local(Path(wav.name), settings).to_dict()

    def transcribe_remotely(audio: bytes, language: str | None) -> dict:
        call = transcribe_on_gpu.spawn(audio, language)
        try:
            return call.get(timeout=GPU_TIMEOUT)
        except (TimeoutError, modal.exception.TimeoutError):  # Modal has its own TimeoutError
            call.cancel()
            raise TimeoutError("no GPU was free in time")


@app.function(
    image=image,
    volumes={"/data": data},
    secrets=secrets,
    cpu=(2.0, 4.0),         # reserve 2 cores, use up to 4 when two projects render
    memory=(4096, 8192),
    max_containers=1,       # one shared queue and job store
    scaledown_window=600,   # stay up 10 min after the last request (jobs run in the background)
    timeout=3600,
)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def web():
    from clipagent.transcribe import use_remote
    from clipagent.web.server import create_app

    if GPU.lower() != "off":
        use_remote(transcribe_remotely)

    def keep_volume_in_sync() -> None:
        while True:
            time.sleep(30)
            try:
                data.commit()
            except Exception as exc:  # never let syncing kill the server
                print(f"volume commit failed: {exc}")

    threading.Thread(target=keep_volume_in_sync, daemon=True).start()
    return create_app("/data")
