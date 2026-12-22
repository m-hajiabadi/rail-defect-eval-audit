"""GPU-resident image store, per-sample GPU augmentation and image corruptions.

All images are cached once as uint8 (N x 3 x S x S) and kept on the GPU, so
training is never bottlenecked by JPEG decoding on Colab's two CPU cores.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from .common import IMAGENET_MEAN, IMAGENET_STD
from .tensors_meta import CORRUPTIONS  # noqa: F401  (re-exported)


def _memory_format():
    """channels_last speeds up GPUs with tensor cores (compute capability >= 7,
    e.g. T4/L4/A100) but can slow down older ones such as the P100 (6.0)."""
    flag = os.environ.get("RAIL_CHANNELS_LAST", "auto")
    if flag == "0":
        return torch.contiguous_format
    try:
        if torch.cuda.is_available() and (flag == "1" or torch.cuda.get_device_capability(0)[0] >= 7):
            return torch.channels_last
    except Exception:
        pass
    return torch.contiguous_format


MEM_FMT = _memory_format()

# --------------------------------------------------------------------------- #
# Augmentation presets
# --------------------------------------------------------------------------- #
AUG_PRESETS = {
    "none": None,
    "std": dict(scale=(0.6, 1.0), ratio=(0.8, 1.25), hflip=0.5, vflip=0.5, rot=10.0,
                brightness=0.2, contrast=0.2, saturation=0.1, blur_p=0.2, blur_sigma=(0.1, 1.5),
                erase_p=0.0, noise_std=0.0),
    "strong": dict(scale=(0.4, 1.0), ratio=(0.75, 1.33), hflip=0.5, vflip=0.5, rot=20.0,
                   brightness=0.35, contrast=0.35, saturation=0.2, blur_p=0.3, blur_sigma=(0.1, 2.0),
                   erase_p=0.25, noise_std=0.03),
}


def _u(lo, hi, n, dev):
    return torch.empty(n, device=dev).uniform_(lo, hi)


def gaussian_blur_batch(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Per-sample separable Gaussian blur. x: [B,C,H,W] float, sigma: [B] (pixels)."""
    B, C, H, W = x.shape
    sigma = sigma.clamp(min=1e-3).to(x.dtype)
    radius = max(1, int(math.ceil(3.0 * float(sigma.max()))))
    radius = min(radius, min(H, W) // 2 - 1)
    ks = 2 * radius + 1
    coords = torch.arange(ks, device=x.device, dtype=x.dtype) - radius
    kern = torch.exp(-(coords[None, :] ** 2) / (2 * sigma[:, None] ** 2))
    kern = kern / kern.sum(1, keepdim=True)                      # [B, ks]
    kern = kern.repeat_interleave(C, dim=0)                      # [B*C, ks]
    y = x.reshape(1, B * C, H, W)
    y = F.pad(y, (radius, radius, 0, 0), mode="reflect")
    y = F.conv2d(y, kern.view(B * C, 1, 1, ks), groups=B * C)
    y = F.pad(y, (0, 0, radius, radius), mode="reflect")
    y = F.conv2d(y, kern.view(B * C, 1, ks, 1), groups=B * C)
    return y.view(B, C, H, W)


def gpu_augment(x: torch.Tensor, p: dict) -> torch.Tensor:
    """x: float [B,3,H,W] in [0,1] on device. Returns augmented tensor in [0,1]."""
    B, C, H, W = x.shape
    dev = x.device
    # --- geometry: random-resized-crop + rotation + flips in one affine warp ---
    area = _u(p["scale"][0], p["scale"][1], B, dev)
    logr = _u(math.log(p["ratio"][0]), math.log(p["ratio"][1]), B, dev)
    ar = torch.exp(logr)
    sx = torch.sqrt(area * ar).clamp(max=1.0)
    sy = torch.sqrt(area / ar).clamp(max=1.0)
    tx = (torch.rand(B, device=dev) * 2 - 1) * (1 - sx)
    ty = (torch.rand(B, device=dev) * 2 - 1) * (1 - sy)
    ang = _u(-p["rot"], p["rot"], B, dev) * math.pi / 180.0
    fx = 1.0 - 2.0 * (torch.rand(B, device=dev) < p["hflip"]).to(x.dtype)
    fy = 1.0 - 2.0 * (torch.rand(B, device=dev) < p["vflip"]).to(x.dtype)
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.zeros(B, 2, 3, device=dev, dtype=x.dtype)
    theta[:, 0, 0] = cos * sx * fx
    theta[:, 0, 1] = -sin * sy * fy
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin * sx * fx
    theta[:, 1, 1] = cos * sy * fy
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, [B, C, H, W], align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    # --- photometric ---
    if p.get("brightness", 0) > 0:
        x = x * _u(1 - p["brightness"], 1 + p["brightness"], B, dev).view(B, 1, 1, 1)
    if p.get("contrast", 0) > 0:
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - m) * _u(1 - p["contrast"], 1 + p["contrast"], B, dev).view(B, 1, 1, 1) + m
    if p.get("saturation", 0) > 0:
        gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        x = (x - gray) * _u(1 - p["saturation"], 1 + p["saturation"], B, dev).view(B, 1, 1, 1) + gray
    x = x.clamp(0, 1)
    if p.get("blur_p", 0) > 0:
        sel = torch.nonzero(torch.rand(B, device=dev) < p["blur_p"]).flatten()
        if sel.numel() > 0:
            sig = _u(p["blur_sigma"][0], p["blur_sigma"][1], sel.numel(), dev)
            x[sel] = gaussian_blur_batch(x[sel], sig)
    if p.get("noise_std", 0) > 0:
        x = (x + torch.randn_like(x) * p["noise_std"] * torch.rand(B, 1, 1, 1, device=dev)).clamp(0, 1)
    if p.get("erase_p", 0) > 0:
        sel = torch.rand(B, device=dev) < p["erase_p"]
        if sel.any():
            ea = _u(0.02, 0.15, B, dev)
            er = torch.exp(_u(math.log(0.3), math.log(3.3), B, dev))
            eh = (torch.sqrt(ea * er) * H).clamp(max=H - 1)
            ew = (torch.sqrt(ea / er) * W).clamp(max=W - 1)
            y0 = torch.rand(B, device=dev) * (H - eh)
            x0 = torch.rand(B, device=dev) * (W - ew)
            yy = torch.arange(H, device=dev).view(1, H, 1).float()
            xx = torch.arange(W, device=dev).view(1, 1, W).float()
            m = ((yy >= y0.view(B, 1, 1)) & (yy < (y0 + eh).view(B, 1, 1)) &
                 (xx >= x0.view(B, 1, 1)) & (xx < (x0 + ew).view(B, 1, 1)) & sel.view(B, 1, 1))
            fill = torch.rand(B, 1, 1, 1, device=dev).expand(B, C, H, W)
            x = torch.where(m.unsqueeze(1), fill, x)
    return x


# --------------------------------------------------------------------------- #
# Image store
# --------------------------------------------------------------------------- #
class ImageStore:
    """Holds the uint8 image cache on the GPU and serves normalized batches."""

    def __init__(self, arr: np.ndarray, device: str = "cuda", on_gpu: bool = True):
        self.device = torch.device(device)
        t = torch.from_numpy(arr)
        if on_gpu and self.device.type == "cuda":
            self.images = t.to(self.device)
        else:
            self.images = t.pin_memory() if self.device.type == "cuda" else t
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        self.n = arr.shape[0]
        self.size = arr.shape[-1]

    def raw(self, idx) -> torch.Tensor:
        """float [B,3,H,W] in [0,1] on device (no normalization)."""
        if not torch.is_tensor(idx):
            idx = torch.as_tensor(np.asarray(idx), dtype=torch.long)
        idx = idx.to(self.images.device)
        x = self.images.index_select(0, idx)
        return x.to(self.device, non_blocking=True).float().div_(255.0)

    def normalize(self, x01: torch.Tensor) -> torch.Tensor:
        return (x01 - self.mean) / self.std

    def batch(self, idx, aug: dict | None = None) -> torch.Tensor:
        x = self.raw(idx)
        if aug is not None:
            x = gpu_augment(x, aug)
        return self.normalize(x).contiguous(memory_format=MEM_FMT)

    def iterate(self, indices, batch_size: int, shuffle=False, aug=None, drop_last=False, rng=None):
        indices = np.asarray(indices)
        if shuffle:
            rng = rng or np.random.default_rng()
            indices = indices[rng.permutation(len(indices))]
        n = len(indices)
        stop = n - (n % batch_size) if (drop_last and n >= batch_size) else n
        for s in range(0, stop, batch_size):
            b = indices[s: s + batch_size]
            if len(b) == 0:
                break
            yield self.batch(b, aug), b


# --------------------------------------------------------------------------- #
# Corruptions used in the data-quality (robustness) study
# --------------------------------------------------------------------------- #


def _motion_blur(x, length, horizontal=True):
    length = int(length)
    if length <= 1:
        return x
    B, C, H, W = x.shape
    pad = length // 2
    k = torch.ones(C, 1, 1, length, device=x.device, dtype=x.dtype) / length
    if horizontal:
        y = F.pad(x, (pad, length - 1 - pad, 0, 0), mode="replicate")
        return F.conv2d(y, k, groups=C)
    k = k.view(C, 1, length, 1)
    y = F.pad(x, (0, 0, pad, length - 1 - pad), mode="replicate")
    return F.conv2d(y, k, groups=C)


def _jpeg(x, quality):
    from torchvision.io import decode_jpeg, encode_jpeg

    out = []
    xu = (x.clamp(0, 1) * 255).round().to(torch.uint8).cpu()
    for im in xu:
        data = encode_jpeg(im, quality=int(quality))
        out.append(decode_jpeg(data))
    return torch.stack(out).to(x.device).float() / 255.0


def apply_corruption(x01: torch.Tensor, kind: str, value, seed: int = 0) -> torch.Tensor:
    """x01: float [B,3,H,W] in [0,1]. Deterministic given seed."""
    B, C, H, W = x01.shape
    g = torch.Generator(device=x01.device)
    g.manual_seed(int(seed))
    if kind == "gaussian_noise":
        n = torch.randn(x01.shape, generator=g, device=x01.device)
        return (x01 + n * float(value)).clamp(0, 1)
    if kind == "gaussian_blur":
        return gaussian_blur_batch(x01, torch.full((B,), float(value), device=x01.device))
    if kind == "motion_blur_h":
        return _motion_blur(x01, value, True)
    if kind == "motion_blur_v":
        return _motion_blur(x01, value, False)
    if kind == "jpeg":
        return _jpeg(x01, value)
    if kind == "low_resolution":
        s = int(value)
        y = F.interpolate(x01, size=(s, s), mode="bilinear", align_corners=False, antialias=True)
        return F.interpolate(y, size=(H, W), mode="bilinear", align_corners=False).clamp(0, 1)
    if kind == "darkness":
        return (x01 * float(value)).clamp(0, 1)
    if kind == "low_contrast":
        m = x01.mean(dim=(1, 2, 3), keepdim=True)
        return ((x01 - m) * float(value) + m).clamp(0, 1)
    if kind == "glare":
        cy = torch.rand(B, generator=g, device=x01.device) * H
        cx = torch.rand(B, generator=g, device=x01.device) * W
        rad = 0.2 * min(H, W)
        yy = torch.arange(H, device=x01.device).view(1, H, 1).float()
        xx = torch.arange(W, device=x01.device).view(1, 1, W).float()
        blob = torch.exp(-(((yy - cy.view(B, 1, 1)) ** 2 + (xx - cx.view(B, 1, 1)) ** 2) / (2 * rad ** 2)))
        return (x01 + float(value) * blob.unsqueeze(1)).clamp(0, 1)
    raise ValueError(kind)


def make_composites(store: ImageStore, idx_a, idx_b, vertical_split: bool = True) -> torch.Tensor:
    """Left half of image A + right half of image B (or top/bottom).
    Used for the mixed-defect stress test. Returns normalized tensor."""
    a = store.raw(idx_a)
    b = store.raw(idx_b)
    H, W = a.shape[-2:]
    out = a.clone()
    if vertical_split:
        out[..., :, W // 2:] = b[..., :, W // 2:]
    else:
        out[..., H // 2:, :] = b[..., H // 2:, :]
    return store.normalize(out).contiguous(memory_format=MEM_FMT)
