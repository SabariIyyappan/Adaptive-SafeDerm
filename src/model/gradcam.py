"""Grad-CAM for the Adaptive SafeDerm demo app (implementation.md §3 B3).

`GradCAM` and `upsample_normalize` are ported from
`origin/second-main:src/model/gradcam.py` with the same maths: hooks on the
target layer, alpha_k = spatial mean of d y_c / d A_k, CAM = ReLU(sum_k alpha_k
A_k), bilinear upsample to 224 and min-max normalise to [0, 1]. The model is
put in eval mode (dropout OFF) for every call.

Additions for the app, which calls Grad-CAM on one cached model many times:
  - `GradCAM.remove()` and context-manager use, so the hooks do not pile up
    on the shared model across requests;
  - `upsample_normalize` also accepts a single h×w map;
  - `overlay()` blends a jet-colormap heatmap over the image.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image

INPUT_SIZE = 224


class GradCAM:
    """Usage: `with GradCAM(model, model.features[-1]) as cam: cams, logits, target = cam(x)`."""

    def __init__(self, model: torch.nn.Module, layer: torch.nn.Module):
        self.model = model
        self._acts = None
        self._grads = None
        self._handles = [
            layer.register_forward_hook(self._save_acts),
            layer.register_full_backward_hook(self._save_grads),
        ]

    def _save_acts(self, _module, _inputs, output):
        self._acts = output

    def _save_grads(self, _module, _grad_input, grad_output):
        self._grads = grad_output[0]

    def remove(self) -> None:
        """Detach the hooks from the layer and drop the saved tensors."""
        for handle in self._handles:
            handle.remove()
        self._handles = []
        self._acts = None
        self._grads = None

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *_exc) -> None:
        self.remove()

    def __call__(self, images: torch.Tensor, target: torch.Tensor | None = None):
        """Returns (raw CAMs B×h×w, logits B×C, target B)."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        logits = self.model(images)
        if target is None:
            target = logits.argmax(dim=1)
        logits.gather(1, target[:, None]).sum().backward()
        weights = self._grads.mean(dim=(2, 3), keepdim=True)
        cams = F.relu((weights * self._acts).sum(dim=1))
        self.model.zero_grad(set_to_none=True)
        return cams.detach(), logits.detach(), target


def upsample_normalize(cams: torch.Tensor | np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    """Bilinear upsample raw CAMs (B×h×w or h×w) to size×size and min-max normalise to [0, 1]."""
    tensor = torch.as_tensor(cams, dtype=torch.float32).cpu()
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    up = F.interpolate(tensor[:, None], size=(size, size), mode="bilinear", align_corners=False)[:, 0]
    low = up.amin(dim=(1, 2), keepdim=True)
    high = up.amax(dim=(1, 2), keepdim=True)
    return ((up - low) / (high - low).clamp_min(1e-12)).numpy()


def overlay(image: Image.Image, cam: np.ndarray, alpha: float = 0.4) -> Image.Image:
    """Blend a jet-colormap rendering of `cam` (h×w, values in [0, 1]) over `image` at the cam's size."""
    cam = np.clip(np.asarray(cam, dtype=np.float32), 0.0, 1.0)
    height, width = cam.shape
    base = image.convert("RGB").resize((width, height))
    heat = Image.fromarray((colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8))
    return Image.blend(base, heat, alpha)
