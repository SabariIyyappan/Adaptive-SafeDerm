"""Tests for app/pipeline.py and src/model/gradcam.py (implementation.md §3 A5, B3).

PARITY NOTE (A5)
----------------
1. Adaptive loop vs saved WB2 decisions: the 5-pass loop in `adaptive_decide`,
   fed each test image's saved 50 MC logits, reproduces passes, tier, decision
   and reasons of `decisions_test.csv.gz` (risk_aware_adaptive) for
   1481 / 1481 test images (`test_replay_loop_matches_saved_decisions`).
   The first version used checkpoints 10..50 instead of the locked 5..50 and
   matched only 49% of pass counts. Fixed by using `features.CHECKPOINTS`.
2. Live MC draws vs the saved bank: exact per-image parity is NOT achievable.
   The bank was drawn on Apple MPS with 64-image batches and
   torch.manual_seed(42 + shard_index) per 256-image shard
   (test_manifest.json). A single image on CPU/CUDA cannot reproduce those
   dropout masks. The live path seeds torch.manual_seed(42) per call, so it is
   repeatable but uses different draws. `test_live_mc_parity_report` prints
   the match rate on 20 fixed test images. Nothing is retuned to force a match.
   MEASURED 2026-11-28 (best.pt SHA256 901a73a6…f9ae0d, RTX 3060 laptop):
   passes 20/20, tier 20/20, decision 20/20. Head-only dropout barely moves
   the predictions on this model (implementation.md §5), so different draws
   still land on the same checkpoint.
3. Deterministic (dropout-off) logits vs `test_det_logits.npz` check the
   weights and the V1 preprocessing (`test_live_deterministic_logits_match_bank`).
   MEASURED: argmax 20/20; max |prob diff| 0.0049, max |logit diff| 0.019
   (median 0.0033), which is MPS-vs-CUDA float noise. The test bounds prob diff at 0.01.

LATENCY (A5), `python -m app.pipeline --bench 10`, 6 examples x 10 = 60 runs, after warm-up:
   CPU  (CUDA_VISIBLE_DEVICES=-1): total p50 94.6 ms  (backbone 16.1, MC head 10.5, Grad-CAM 60.9)
   CUDA (RTX 3060 Laptop):         total p50 66.6 ms  (backbone 13.6, MC head 13.0, Grad-CAM 34.4)

Live tests skip cleanly without SAFEDERM_CKPT; image-based tests skip without
data/raw/images (python -m src.wb2.sampling.fetch_images --splits test).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from app import pipeline
from app.pipeline import ReplayUnavailable, analyze, replay
from src.data.eda import CLASS_ORDER
from src.model.gradcam import GradCAM, overlay, upsample_normalize
from src.wb2.controller.features import softmax

ROOT = Path(__file__).resolve().parents[2]
BANK = ROOT / "results" / "wb2" / "inputs" / "wb2-mc-v1b0-s42"
DECISIONS = ROOT / "results" / "wb2" / "calibrated" / "decisions" / "decisions_test.csv.gz"
IMAGES = ROOT / "data" / "raw" / "images"
EXAMPLES = ROOT / "app" / "assets" / "examples"
CONTRACT_KEYS = {"pred_class", "probs", "suspicious_score", "tier", "decision", "reasons",
                 "clinical_attention", "passes_used", "trajectory", "heatmap", "latency_ms",
                 "checkpoint_sha256", "mode"}
VALID_PASSES = set(range(10, 51, 5))

needs_bank = pytest.mark.skipif(not (BANK / "test_mc_logits.npz").is_file(), reason="WB2 test bank unavailable")
needs_ckpt = pytest.mark.skipif(not os.environ.get("SAFEDERM_CKPT"), reason="no checkpoint (SAFEDERM_CKPT unset)")
needs_images = pytest.mark.skipif(not IMAGES.is_dir(), reason="HAM10000 test images not fetched")


def saved_decisions() -> pd.DataFrame:
    d = pd.read_csv(DECISIONS)
    d = d[d.method == "risk_aware_adaptive"].set_index("image_id")
    d["review_reasons"] = d["review_reasons"].fillna("")
    return d


def assert_contract(result: dict, mode: str) -> None:
    assert set(result) == CONTRACT_KEYS
    assert result["mode"] == mode
    assert result["passes_used"] in VALID_PASSES
    assert list(result["probs"]) == list(CLASS_ORDER)
    assert sum(result["probs"].values()) == pytest.approx(1.0, abs=1e-6)
    assert result["pred_class"] == max(result["probs"], key=result["probs"].get)
    assert result["suspicious_score"] == pytest.approx(result["probs"]["mel"] + result["probs"]["bcc"])
    assert result["tier"] in {"low", "medium", "high", "critical"}
    assert result["decision"] in {"TRUSTED", "NEEDS_REVIEW"}
    assert (result["decision"] == "TRUSTED") == (result["reasons"] == [])
    assert result["clinical_attention"] == (result["pred_class"] in {"mel", "bcc"})
    assert result["trajectory"][-1]["passes"] == result["passes_used"]
    assert [t["passes"] for t in result["trajectory"]] == list(range(5, result["passes_used"] + 1, 5))


def fixed_test_images(n: int = 20) -> list[str]:
    """20 fixed test images: every 74th row of the bank, in split order."""
    ids = pd.read_csv(BANK / "test_ids.csv")["image_id"].astype(str)
    return list(ids.iloc[:: len(ids) // n][:n])




# --------------------------------------------------------------------------- replay / controller

@needs_bank
def test_replay_loop_matches_saved_decisions():
    saved = saved_decisions()
    ids = pd.read_csv(BANK / "test_ids.csv")["image_id"].astype(str)
    mismatches = []
    for image_id in ids:
        r = replay(image_id)
        s = saved.loc[image_id]
        got = (r["passes_used"], r["tier"], r["decision"] == "NEEDS_REVIEW", "|".join(r["reasons"]), r["pred_class"])
        want = (int(s.passes), s.tier, bool(s.review), s.review_reasons, s.pred_dx)
        if got != want:
            mismatches.append((image_id, got, want))
    assert not mismatches, f"{len(mismatches)} / {len(ids)} differ, e.g. {mismatches[:3]}"


@needs_bank
def test_replay_result_contract():
    for image_id in fixed_test_images():
        assert_contract(replay(image_id), "replay")


@needs_bank
def test_unknown_image_without_checkpoint_is_refused(monkeypatch):
    monkeypatch.delenv("SAFEDERM_CKPT", raising=False)
    with pytest.raises(ReplayUnavailable):
        analyze(Image.fromarray(np.full((224, 224, 3), 123, dtype=np.uint8)))
    with pytest.raises(ReplayUnavailable):
        replay("ISIC_NOT_A_TEST_IMAGE")


@needs_bank
def test_bundled_examples_replay_by_pixels(monkeypatch):
    monkeypatch.delenv("SAFEDERM_CKPT", raising=False)
    examples = pd.read_csv(EXAMPLES / "examples.csv")
    present = [i for i in examples.image_id if (EXAMPLES / f"{i}.jpg").is_file()]
    if not present:
        pytest.skip("example images not copied in yet")
    saved = saved_decisions()
    for image_id in present:
        result = analyze(Image.open(EXAMPLES / f"{image_id}.jpg").convert("RGB"))
        assert_contract(result, "replay")
        assert result["passes_used"] == int(saved.loc[image_id].passes)


def test_examples_csv_matches_plan():
    examples = pd.read_csv(EXAMPLES / "examples.csv")
    assert list(examples.columns) == ["image_id", "true_class", "why_chosen"]
    assert sorted(examples.true_class) == sorted(["nv", "nv", "mel", "mel", "bcc", "akiec"])
    test_ids = set(pd.read_csv(ROOT / "data" / "splits" / "test.csv")["image_id"])
    assert set(examples.image_id) <= test_ids
    decided = saved_decisions().loc[examples.image_id]
    assert decided.review.any() and (~decided.review).any()  # both TRUSTED and NEEDS REVIEW


# --------------------------------------------------------------------------- Grad-CAM

class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.features = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, padding=1), torch.nn.ReLU())
        self.head = torch.nn.Linear(4, 7)

    def forward(self, x):
        return self.head(self.features(x).mean(dim=(2, 3)))


def test_gradcam_removes_hooks_and_normalises():
    torch.manual_seed(0)
    model = _Tiny()
    layer = model.features[-1]
    x = torch.randn(1, 3, 16, 16)
    for _ in range(3):
        with GradCAM(model, layer) as cam:
            cams, logits, target = cam(x)
    assert not layer._forward_hooks and not layer._backward_hooks
    assert cams.shape == (1, 16, 16) and logits.shape == (1, 7) and target.shape == (1,)
    heat = upsample_normalize(cams)
    assert heat.shape == (1, 224, 224)
    assert heat.min() == pytest.approx(0.0) and heat.max() == pytest.approx(1.0)
    assert upsample_normalize(cams[0]).shape == (1, 224, 224)
    out = overlay(Image.new("RGB", (600, 450)), heat[0])
    assert out.size == (224, 224) and out.mode == "RGB"


# --------------------------------------------------------------------------- live (needs checkpoint)

@needs_ckpt
def test_live_result_contract():
    image = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))
    first = analyze(image)
    assert_contract(first, "live")
    assert first["heatmap"] is not None and first["heatmap"].shape == (224, 224)
    assert 0.0 <= first["heatmap"].min() and first["heatmap"].max() <= 1.0
    assert len(first["checkpoint_sha256"]) == 64
    second = analyze(image)  # seeded per call: repeatable
    assert second["probs"] == first["probs"] and second["passes_used"] == first["passes_used"]
    layer = pipeline._live.model.features[-1]
    assert not layer._forward_hooks and not layer._backward_hooks


@needs_ckpt
@needs_images
@needs_bank
def test_live_deterministic_logits_match_bank():
    analyze(Image.new("RGB", (224, 224)))  # load the model
    model, transform = pipeline._live.model, pipeline._live.transform
    det = np.load(BANK / "test_det_logits.npz")["logits"]
    rows = {i: r for r, i in enumerate(pd.read_csv(BANK / "test_ids.csv")["image_id"].astype(str))}
    model.eval()
    for image_id in fixed_test_images():
        x = transform(Image.open(IMAGES / f"{image_id}.jpg").convert("RGB")).unsqueeze(0).to(pipeline._live.device)
        with torch.no_grad():
            live = model(x).float().cpu().numpy()[0]
        saved = det[rows[image_id]]
        assert live.argmax() == saved.argmax(), image_id
        # MPS (bank) vs CUDA/CPU float noise: measured max |prob diff| 0.0049 on an RTX 3060.
        assert np.abs(softmax(live) - softmax(saved)).max() < 1e-2, image_id


@needs_ckpt
@needs_images
def test_live_mc_parity_report(capsys):
    saved = saved_decisions()
    ids = fixed_test_images()
    match = {"passes": 0, "tier": 0, "decision": 0}
    for image_id in ids:
        r = analyze(Image.open(IMAGES / f"{image_id}.jpg").convert("RGB"))
        assert_contract(r, "live")
        s = saved.loc[image_id]
        match["passes"] += r["passes_used"] == int(s.passes)
        match["tier"] += r["tier"] == s.tier
        match["decision"] += (r["decision"] == "NEEDS_REVIEW") == bool(s.review)
    with capsys.disabled():
        print("\nlive vs saved WB2 on 20 test images: " + ", ".join(f"{k} {v}/{len(ids)}" for k, v in match.items()))


@needs_bank
def test_live_path_runs_with_random_weights(tmp_path, monkeypatch):
    """Exercises the whole live path (load, 5-pass loop, Grad-CAM, reload) without the real best.pt."""
    from src.model.model import build_model

    torch.manual_seed(0)
    paths = []
    for name in ("a.pt", "b.pt"):
        path = tmp_path / name
        torch.save({"model_state_dict": build_model(pretrained=False).state_dict(), "epoch": 0}, path)
        paths.append(path)
    image = Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 400, 3), dtype=np.uint8))
    shas = []
    try:
        for path in paths:
            monkeypatch.setenv("SAFEDERM_CKPT", str(path))
            result = analyze(image)
            assert_contract(result, "live")
            assert result["heatmap"] is not None and result["heatmap"].shape == (224, 224)
            assert result["latency_ms"]["total"] > 0
            shas.append(result["checkpoint_sha256"])
        assert shas[0] != shas[1]  # changing the checkpoint path reloads the model
        layer = pipeline._live.model.features[-1]
        assert not layer._forward_hooks and not layer._backward_hooks
        assert pipeline._live.model.classifier[2].training is False  # dropout restored to eval
    finally:
        pipeline._live.model, pipeline._live.path = None, None
