"""The pinned BiRefNet in PyTorch. The build's model export uses this, and so
does the test data, which needs the model's real output to compare with."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

MODEL_LOCK = Path(__file__).resolve().parent / "MODEL.lock"
MODEL_SIZE = 1024  # the model's input is always MODEL_SIZE x MODEL_SIZE


def read_lock(path: Path = MODEL_LOCK) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            key, _, value = line.partition("=")
            out[key.strip()] = value.strip()
    return out


def file_sha256(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model():
    """BiRefNet at the pinned revision, on the CPU.

    The weights at that revision are stored in FP16. They're upcast to FP32
    because the app runs the model in FP32, and the export and the test data
    should match what it runs.
    """
    import torch
    from transformers import AutoModelForImageSegmentation

    lock = read_lock()
    # trust_remote_code: BiRefNet's model code lives in its Hugging Face repo,
    # pinned by the same revision as the weights.
    model = AutoModelForImageSegmentation.from_pretrained(
        lock["hf_repo"], trust_remote_code=True, revision=lock["hf_revision"])
    return model.to(torch.float32).eval()


def run_model(model, x) -> np.ndarray:
    """The model's alpha for a 1x3x1024x1024 input, as a 1024x1024 float32 array.

    BiRefNet returns one output per decoder stage; the last is the finest.
    """
    import torch

    with torch.inference_mode():
        out = model(x)[-1].sigmoid()
    return out[0, 0].float().numpy()
