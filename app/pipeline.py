"""Live and replay inference pipeline for the SafeDerm demo (implementation.md §2, §3 A1-A4).

`analyze(image) -> dict` returns the §2 contract. Two modes:

live    SAFEDERM_CKPT points at the V1 best.pt. The backbone runs once, the
        head Dropout(0.3) is sampled 5 passes at a time, and after every
        5-pass checkpoint the locked WB2 `RiskAware` controller decides
        whether to stop (cap 50). Grad-CAM runs on the predicted class with
        dropout off.
replay  No checkpoint. The image must be a known test image: either
        `image_id` is passed or the pixels match a bundled example in
        app/assets/examples/. Its saved 50 MC logits from the WB2 bank are
        fed through the SAME adaptive loop. There is no heatmap. Any other
        image raises `ReplayUnavailable`: the pipeline never shows a result
        that belongs to a different lesion.

The controller is reused unchanged: `prefix_stats` and `RiskAware.decide`
with the locked `configs/wb2_controller.yaml` parameters and the WB2
temperature, at the WB2 checkpoints 5, 10, ..., 50 (`features.CHECKPOINTS`).
`prefix_stats` is causal, so deciding after each 5-pass batch gives the same
decision as replaying the full 50-pass bank. tests/app/test_pipeline.py
checks this on the whole test bank.

    python -m app.pipeline --bench 20   # CPU/GPU latency over the bundled examples
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

from src.data.eda import CLASS_ORDER
from src.model.dataset import build_eval_transform
from src.model.gradcam import GradCAM, upsample_normalize
from src.wb2.controller.features import CHECKPOINTS, MAX_PASSES, STEP, PrefixStats, prefix_stats
from src.wb2.controller.policies import STOP_BUDGET, TIERS, RiskAware
from src.wb2.sampling.mc import backbone_features, enable_head_dropout, load_v1

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "results" / "wb2" / "inputs" / "wb2-mc-v1b0-s42"
CALIBRATION = BANK / "calibration.json"
CONFIG = ROOT / "configs" / "wb2_controller.yaml"
EXAMPLES_DIR = ROOT / "app" / "assets" / "examples"
SUSPICIOUS = ("mel", "bcc")
SEED = 42  # fixed per call so the same image always gives the same live result
REPLAY_SHA = "REPLAY-saved-logits"


class ReplayUnavailable(RuntimeError):
    """No checkpoint is loaded and the image is not a known test image."""


# --------------------------------------------------------------------------- locked inputs

@lru_cache(maxsize=1)
def temperature() -> float:
    return float(json.loads(CALIBRATION.read_text(encoding="utf-8"))["temperature"])


@lru_cache(maxsize=1)
def controller() -> RiskAware:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    return RiskAware(**config["risk_aware_adaptive"])


# --------------------------------------------------------------------------- adaptive loop

def adaptive_decide(draw: Callable[[int], np.ndarray]) -> tuple[PrefixStats, pd.Series]:
    """Draw 5 passes at a time and stop at the first checkpoint where the locked policy stops.

    `draw(n)` returns the next n passes for one image as a 1 x n x 7 logit array.
    Returns the stats up to the stop checkpoint and the controller's decision row.
    """
    chunks: list[np.ndarray] = []
    for j, passes in enumerate(CHECKPOINTS):
        chunks.append(draw(STEP))
        stats = prefix_stats(np.concatenate(chunks, axis=1), tau=temperature(), checkpoints=CHECKPOINTS[: j + 1])
        decision = controller().decide(stats).iloc[0]
        # Before the cap, "budget_exhausted" only means "not stopped yet": draw 5 more.
        if decision["stop_reason"] != STOP_BUDGET or passes == MAX_PASSES:
            return stats, decision
    raise AssertionError("unreachable: the loop always returns at the cap")


def build_result(stats: PrefixStats, decision: pd.Series, *, heatmap: np.ndarray | None,
                 latency_ms: dict, checkpoint_sha256: str, mode: str) -> dict:
    """Turn the controller output for one image into the §2 contract dict."""
    passes = int(decision["passes"])
    j = stats.checkpoints.index(passes)
    probs = stats.mean_probs[0, j]
    pred = CLASS_ORDER[int(decision["pred"])]
    reasons = decision["review_reasons"]
    tiers = controller().tiers(stats)
    trajectory = [
        {
            "passes": int(k),
            "top_prob": float(stats.mean_probs[0, i].max()),
            "entropy": float(stats.entropy[0, i]),  # normalised by ln 7, in [0, 1]
            "pred_class": CLASS_ORDER[int(stats.pred[0, i])],
            "tier": TIERS[int(tiers[0, i])],
        }
        for i, k in enumerate(stats.checkpoints[: j + 1])
    ]
    return {
        "pred_class": pred,
        "probs": {code: float(probs[i]) for i, code in enumerate(CLASS_ORDER)},
        "suspicious_score": float(decision["suspicious_score"]),
        "tier": str(decision["tier"]),
        "decision": "NEEDS_REVIEW" if bool(decision["review"]) else "TRUSTED",
        "reasons": reasons.split("|") if reasons else [],
        "clinical_attention": pred in SUSPICIOUS,
        "passes_used": passes,
        "trajectory": trajectory,
        "heatmap": heatmap,
        "latency_ms": latency_ms,
        "checkpoint_sha256": checkpoint_sha256,
        "mode": mode,
    }


# --------------------------------------------------------------------------- replay mode

def _fingerprint(image: Image.Image) -> str:
    rgb = image.convert("RGB")
    return hashlib.sha256(f"{rgb.size}".encode() + np.asarray(rgb).tobytes()).hexdigest()


@lru_cache(maxsize=1)
def _bank() -> tuple[np.ndarray, dict[str, int]]:
    logits = np.load(BANK / "test_mc_logits.npz")["logits"]
    ids = pd.read_csv(BANK / "test_ids.csv")["image_id"].astype(str)
    return logits, {image_id: row for row, image_id in enumerate(ids)}


@lru_cache(maxsize=1)
def _example_fingerprints() -> dict[str, str]:
    meta = EXAMPLES_DIR / "examples.csv"
    if not meta.is_file():
        return {}
    out = {}
    for image_id in pd.read_csv(meta)["image_id"].astype(str):
        path = EXAMPLES_DIR / f"{image_id}.jpg"
        if path.is_file():
            with Image.open(path) as img:
                out[_fingerprint(img)] = image_id
    return out


def replay(image_id: str) -> dict:
    """Run one test image's saved 50 MC logits through the adaptive loop."""
    logits, rows = _bank()
    if image_id not in rows:
        raise ReplayUnavailable(f"{image_id} is not in the WB2 test bank")
    saved = logits[rows[image_id]][None]  # 1 x 50 x 7
    cursor = 0

    def draw(n: int) -> np.ndarray:
        nonlocal cursor
        cursor += n
        return saved[:, cursor - n:cursor]

    stats, decision = adaptive_decide(draw)
    zero = {"backbone": 0.0, "mc_head": 0.0, "gradcam": 0.0, "total": 0.0}
    return build_result(stats, decision, heatmap=None, latency_ms=zero,
                        checkpoint_sha256=REPLAY_SHA, mode="replay")


# --------------------------------------------------------------------------- live mode

class _Live:
    def __init__(self) -> None:
        self.lock = threading.Lock()  # one model shared by every Streamlit session
        self.path: Path | None = None
        self.model = None
        self.sha256 = ""
        self.device = "cpu"
        self.transform = build_eval_transform()


_live = _Live()


def checkpoint_path() -> Path | None:
    raw = os.environ.get("SAFEDERM_CKPT", "").strip()
    return Path(raw) if raw and Path(raw).is_file() else None


def _sync() -> None:
    if _live.device == "cuda":
        torch.cuda.synchronize()


def _ensure_model(path: Path) -> None:
    """Load (or reload, when the path changed) the V1 model, then warm it up. Caller holds the lock."""
    if _live.model is not None and _live.path == path:
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, info = load_v1(path, device=device)
    _live.model, _live.sha256, _live.device, _live.path = model, str(info["checkpoint_sha256"]), device, path
    _run_live(Image.new("RGB", (224, 224)))  # warm-up so the first timed call is representative


def _gradcam(tensor: torch.Tensor, pred_idx: int) -> np.ndarray | None:
    model = _live.model
    model.eval()  # dropout OFF
    try:
        with GradCAM(model, model.features[-1]) as cam, torch.enable_grad():
            cams, _, _ = cam(tensor, torch.tensor([pred_idx], device=tensor.device))
        return upsample_normalize(cams)[0]
    except (RuntimeError, ValueError, AttributeError, TypeError):
        log.exception("Grad-CAM failed; returning the result without a heatmap")
        return None


def _run_live(image: Image.Image) -> dict:
    model = _live.model
    tensor = _live.transform(image.convert("RGB")).unsqueeze(0).to(_live.device)

    start = time.perf_counter()
    model.eval()
    features = backbone_features(model, tensor)
    _sync()
    backbone_ms = (time.perf_counter() - start) * 1000.0

    start = time.perf_counter()
    devices = [torch.cuda.current_device()] if _live.device == "cuda" else []
    with torch.random.fork_rng(devices=devices), torch.no_grad():
        torch.manual_seed(SEED)
        enable_head_dropout(model)
        try:
            def draw(n: int) -> np.ndarray:
                return torch.stack([model.classifier(features) for _ in range(n)], dim=1).float().cpu().numpy()

            stats, decision = adaptive_decide(draw)
        finally:
            model.eval()
    _sync()
    mc_ms = (time.perf_counter() - start) * 1000.0

    start = time.perf_counter()
    heatmap = _gradcam(tensor, int(decision["pred"]))
    _sync()
    gradcam_ms = (time.perf_counter() - start) * 1000.0 if heatmap is not None else 0.0

    latency = {"backbone": backbone_ms, "mc_head": mc_ms, "gradcam": gradcam_ms,
               "total": backbone_ms + mc_ms + gradcam_ms}
    return build_result(stats, decision, heatmap=heatmap, latency_ms=latency,
                        checkpoint_sha256=_live.sha256, mode="live")


# --------------------------------------------------------------------------- public API

def analyze(image: Image.Image, image_id: str | None = None) -> dict:
    """§2 contract. Live when SAFEDERM_CKPT is a file; otherwise replay for known test images."""
    path = checkpoint_path()
    if path is not None:
        with _live.lock:
            _ensure_model(path)
            return _run_live(image)
    image_id = image_id or _example_fingerprints().get(_fingerprint(image))
    if image_id is None:
        raise ReplayUnavailable(
            "No checkpoint is loaded (set SAFEDERM_CKPT or the sidebar path). Without one, only the "
            "bundled test examples can be replayed from their saved logits."
        )
    return replay(image_id)


def _bench(repeats: int) -> None:
    examples = pd.read_csv(EXAMPLES_DIR / "examples.csv")
    images = [Image.open(EXAMPLES_DIR / f"{i}.jpg").convert("RGB") for i in examples["image_id"]]
    analyze(images[0])  # load + warm-up
    totals = {k: [] for k in ("backbone", "mc_head", "gradcam", "total")}
    for _ in range(repeats):
        for image in images:
            result = analyze(image)
            assert result["mode"] == "live", "set SAFEDERM_CKPT to benchmark the live path"
            for key in totals:
                totals[key].append(result["latency_ms"][key])
    print(f"device={_live.device} runs={len(totals['total'])} checkpoint={_live.sha256[:12]}")
    for key, values in totals.items():
        print(f"  {key:9s} p50={np.percentile(values, 50):8.1f} ms  p90={np.percentile(values, 90):8.1f} ms")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Latency benchmark for the live pipeline.")
    parser.add_argument("--bench", type=int, default=10, help="repeats over the bundled examples")
    _bench(parser.parse_args().bench)
