"""Image degradations for the cross-resolution experiments.

All functions take normalised batches (B, 3, H, W) in [-1, 1], as produced by BCDTransforms.
"""
import io

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def lower_resolution(x, factor):
    # Same degradation as experiments/quality_probe/screen.py: area downsampling, bilinear upsampling.
    coarse = F.avg_pool2d(x, kernel_size=factor, stride=factor)
    return F.interpolate(coarse, size=x.shape[-2:], mode="bilinear", align_corners=False)


def resize(x, factor, mode="area"):
    """Downsample by any factor >= 1 with the given kernel, then bilinear back to full size.

    For mode="area" and integer factors dividing the size this equals lower_resolution.
    """
    size = (round(x.shape[-2] / factor), round(x.shape[-1] / factor))
    if mode == "area":
        coarse = F.interpolate(x, size=size, mode="area")
    else:
        coarse = F.interpolate(x, size=size, mode=mode, align_corners=False, antialias=True)
    return F.interpolate(coarse, size=x.shape[-2:], mode="bilinear", align_corners=False).clamp(-1, 1)


def bicubic(x, factor):
    size = (x.shape[-2] // factor, x.shape[-1] // factor)
    coarse = F.interpolate(x, size=size, mode="bicubic", align_corners=False, antialias=True)
    return F.interpolate(coarse, size=x.shape[-2:], mode="bicubic", align_corners=False).clamp(-1, 1)


def blur(x, sigma):
    radius = int(np.ceil(3 * sigma))
    t = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-t**2 / (2 * sigma**2))
    k = k / k.sum()
    c = x.shape[1]
    x = F.pad(x, (radius,) * 4, mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(x, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def jpeg(x, quality):
    out = []
    for image in x:
        pixels = ((image.permute(1, 2, 0).detach().cpu().numpy() * .5 + .5) * 255).round().clip(0, 255).astype(np.uint8)
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="JPEG", quality=int(quality))
        decoded = np.asarray(Image.open(buffer).convert("RGB"), dtype=np.float32) / 255
        out.append(torch.from_numpy(decoded).permute(2, 0, 1))
    return torch.stack(out).to(x.device).sub(.5).div(.5)


def add_noise(x, sigma, draws):
    """Additive Gaussian noise; sigma on the 0-255 scale, draws are standard normals shaped like x."""
    return (x + draws.to(x.device) * (2 * sigma / 255)).clamp(-1, 1)


# Training ranges of the diverse arm. Test severities outside them (8x, noise 20, JPEG 20) stay unseen.
CHAIN = dict(blur_p=.4, blur_sigma=(.5, 2.), resize_p=.8, resize_factor=(1.5, 6.),
             resize_modes=("area", "bilinear", "bicubic"), noise_p=.4, noise_sigma=(1., 15.),
             jpeg_p=.4, jpeg_quality=(30, 95))


def random_chain(x, rng):
    """Blur -> resize -> noise -> JPEG on one image (1, 3, H, W), each step drawn from CHAIN.

    At least one step is applied. Returns the image and the drawn parameters.
    """
    c = CHAIN
    while True:
        steps = dict(blur=rng.random() < c["blur_p"], resize=rng.random() < c["resize_p"],
                     noise=rng.random() < c["noise_p"], jpeg=rng.random() < c["jpeg_p"])
        if any(steps.values()):
            break
    params = {}
    if steps["blur"]:
        params["blur"] = float(rng.uniform(*c["blur_sigma"]))
        x = blur(x, params["blur"])
    if steps["resize"]:
        params["resize"] = float(rng.uniform(*c["resize_factor"]))
        params["mode"] = c["resize_modes"][int(rng.integers(len(c["resize_modes"])))]
        x = resize(x, params["resize"], params["mode"])
    if steps["noise"]:
        params["noise"] = float(rng.uniform(*c["noise_sigma"]))
        x = add_noise(x, params["noise"], torch.from_numpy(rng.standard_normal(x.shape, dtype=np.float32)))
    if steps["jpeg"]:
        params["jpeg"] = int(rng.integers(c["jpeg_quality"][0], c["jpeg_quality"][1] + 1))
        x = jpeg(x, params["jpeg"])
    return x, params
