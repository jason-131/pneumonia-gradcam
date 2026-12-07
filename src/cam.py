"""Grad-CAM and Grad-CAM++ for a PyTorch CNN, implemented from the papers.

Both methods weight the K feature maps A^k (size H x W) of a convolutional layer and keep
the positive part of the weighted sum:

    L_c = ReLU( sum_k w_k^c A^k )

Grad-CAM (Selvaraju et al., ICCV 2017): w_k^c is the spatial mean of the gradient of the
class score y^c with respect to A^k.

Grad-CAM++ (Chattopadhay et al., WACV 2018): w_k^c = sum_ij alpha_ij^kc * ReLU(dy^c/dA_ij^k),
with per-location coefficients that, for an exponential score, have the closed form

    alpha_ij^kc = g^2 / (2 g^2 + sum_ab A_ab^k * g^3),   g = dy^c/dA_ij^k.

Grad-CAM++ lets every positive-gradient location count, rather than averaging, so it tends
to cover several object instances / the whole extent of an object.

Both maps come from one forward and one backward pass, so they are computed together.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CAMExtractor:
    """Use as a context manager so the forward hook is always removed:

        with CAMExtractor(model, model.layer4[-1]) as ext:
            out = ext(images)            # explains the predicted class
            out = ext(images, targets)   # explains the given class per image
        out["gradcam"], out["gradcampp"]  # (N, H_img, W_img), each map scaled to [0, 1]
    """

    def __init__(self, model: nn.Module, layer: nn.Module):
        self.model = model
        self.layer = layer
        self.activations = None
        self._handle = None

    def __enter__(self):
        self._handle = self.layer.register_forward_hook(self._save)
        return self

    def __exit__(self, *exc):
        self._handle.remove()
        self._handle = None

    def _save(self, module, inputs, output):
        self._acts = output

    @staticmethod
    def _normalise(cam: torch.Tensor) -> torch.Tensor:
        """Scale each map to [0, 1] by its own maximum (cam is already >= 0)."""
        peak = cam.flatten(1).amax(1).clamp_min(1e-12)
        return cam / peak[:, None, None]

    def __call__(self, x: torch.Tensor, target: torch.Tensor | None = None, upsample: bool = True):
        self.model.eval()
        with torch.enable_grad():
            logits = self.model(x)
            if target is None:
                target = logits.argmax(1)
            target = torch.as_tensor(target, device=logits.device).view(-1, 1)
            # Each image's score depends only on its own activations (eval-mode BatchNorm),
            # so the gradient of the summed scores gives every image its own gradient.
            score = logits.gather(1, target).sum()
            grads = torch.autograd.grad(score, self._acts)[0]

        acts = self._acts.detach()
        grads = grads.detach()
        self.activations = acts

        # Grad-CAM: global-average-pooled gradients.
        w_gc = grads.mean(dim=(2, 3), keepdim=True)
        gradcam = F.relu((w_gc * acts).sum(1))

        # Grad-CAM++: closed-form alpha coefficients.
        g2, g3 = grads.pow(2), grads.pow(3)
        denom = 2 * g2 + acts.sum(dim=(2, 3), keepdim=True) * g3
        alpha = g2 / torch.where(denom != 0, denom, torch.ones_like(denom))
        w_pp = (alpha * F.relu(grads)).sum(dim=(2, 3), keepdim=True)
        gradcampp = F.relu((w_pp * acts).sum(1))

        maps = {"gradcam": gradcam, "gradcampp": gradcampp}
        for k, m in maps.items():
            if upsample:
                m = F.interpolate(m[:, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
            maps[k] = self._normalise(m)
        maps["logits"] = logits.detach()
        maps["target"] = target.view(-1)
        return maps
