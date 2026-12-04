"""Download required local ONNX models for DeepFilterNet v3 and Prosodia (AudioJev)."""
from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"


def main() -> None:
    os.environ.setdefault("HF_HOME", str(ROOT / ".hf-cache"))
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/2] Downloading DeepFilterNet v3 ONNX graphs (~8 MB)...")
    df_dir = snapshot_download(
        "Alice-Sabrina-Ivy/deepfilternet3-onnx",
        local_dir=str(MODELS_DIR / "deepfilternet3-onnx"),
    )
    print(f"      Ready: {df_dir}")

    print("[2/2] Downloading Qwen-Audio-3.1-Jev-Tiny ONNX INT8 (~898 MB)...")
    jev_dir = snapshot_download(
        "ahmadw/Qwen-Audio-3.1-Jev-Tiny-ONNX-INT8",
        local_dir=str(MODELS_DIR / "qwen-audio-jev-tiny-onnx-int8"),
    )
    print(f"      Ready: {jev_dir}")
    print("\nAll local ONNX models downloaded successfully.")


if __name__ == "__main__":
    main()
