"""Sanity checks for the Grad-CAM / Grad-CAM++ implementation.

Run from the project root:
    .venv/Scripts/python -m pytest tests -q      (or:  .venv/Scripts/python tests/test_cam.py)
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cam import CAMExtractor  # noqa: E402
from model import build_model, target_layer  # noqa: E402


def _model():
    torch.manual_seed(0)
    m = build_model("resnet18", pretrained=False).eval()
    return m


def test_gradcam_equals_classic_cam_for_resnet():
    """ResNet ends in global-average-pool + linear, so Grad-CAM on layer4 is exactly
    CAM (Zhou et al. 2016): weights are fc.weight[c] / (H*W). After ReLU and min-max
    normalisation the two maps must match."""
    model = _model()
    x = torch.randn(3, 3, 224, 224)
    target = torch.tensor([0, 1, 1])
    with CAMExtractor(model, target_layer(model, "resnet18")) as ext:
        out = ext(x, target, upsample=False)
        acts = ext.activations  # (N, 512, 7, 7)
    w = model.fc.weight.detach()[target]  # (N, 512)
    cam = torch.relu(torch.einsum("nk,nkhw->nhw", w, acts))
    cam = cam / cam.flatten(1).amax(1).clamp_min(1e-12)[:, None, None]
    assert torch.allclose(out["gradcam"], cam, atol=1e-5)


def test_maps_are_normalised_and_upsampled():
    model = _model()
    x = torch.randn(2, 3, 224, 224)
    with CAMExtractor(model, target_layer(model, "resnet18")) as ext:
        out = ext(x)
    for key in ("gradcam", "gradcampp"):
        m = out[key]
        assert m.shape == (2, 224, 224)
        assert m.min() >= 0 and m.max() <= 1 + 1e-6
    assert out["logits"].shape == (2, 2)


def test_batch_independence():
    """Maps for one image must not depend on the rest of the batch (eval-mode BN)."""
    model = _model()
    x = torch.randn(4, 3, 224, 224)
    with CAMExtractor(model, target_layer(model, "resnet18")) as ext:
        full = ext(x)
        single = ext(x[2:3])
    for key in ("gradcam", "gradcampp"):
        assert torch.allclose(full[key][2], single[key][0], atol=1e-5)


def test_hooks_removed():
    model = _model()
    layer = target_layer(model, "resnet18")
    with CAMExtractor(model, layer) as ext:
        ext(torch.randn(1, 3, 224, 224))
    assert not layer._forward_hooks


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
