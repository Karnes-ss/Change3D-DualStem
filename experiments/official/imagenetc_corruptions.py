"""ImageNet-C brightness, contrast and fog (Hendrycks & Dietterich, ICLR 2019), for one image of a pair.

Adapted from hendrycks/robustness ImageNet-C/create_c/make_imagenet_c.py and, for image sizes other than 224, from
bethgelab/imagecorruptions corruptions.py (fog map of the next power of two, cropped to the image). Severity tables are
unchanged. Inputs are RGB uint8 H x W x 3 arrays; outputs are uint8 truncated as np.uint8 does in both sources (the
original pipeline then saved JPEG files at quality 85, which is not done here). Fog draws its fractal from a
RandomState seeded per tile and side instead of the global np.random, so every model sees the same fog.
"""
import hashlib

import numpy as np
import skimage as sk

KINDS = ("brightness", "contrast", "fog")


def brightness(x, severity, rng=None):
    c = [.1, .2, .3, .4, .5][severity - 1]
    x = sk.color.rgb2hsv(np.array(x) / 255.)
    x[:, :, 2] = np.clip(x[:, :, 2] + c, 0, 1)
    return np.clip(sk.color.hsv2rgb(x), 0, 1) * 255


def contrast(x, severity, rng=None):
    c = [.4, .3, .2, .1, .05][severity - 1]
    x = np.array(x) / 255.
    means = np.mean(x, axis=(0, 1), keepdims=True)
    return np.clip((x - means) * c + means, 0, 1) * 255


def plasma_fractal(rng, mapsize=256, wibbledecay=3):
    """Diamond-square heightmap of side mapsize (a power of two), normalised to [0, 1]."""
    assert mapsize & (mapsize - 1) == 0
    maparray = np.empty((mapsize, mapsize), dtype=np.float64)
    maparray[0, 0] = 0
    stepsize = mapsize
    wibble = 100

    def wibbledmean(array):
        return array / 4 + wibble * rng.uniform(-wibble, wibble, array.shape)

    def fillsquares():
        cornerref = maparray[0:mapsize:stepsize, 0:mapsize:stepsize]
        squareaccum = cornerref + np.roll(cornerref, shift=-1, axis=0)
        squareaccum += np.roll(squareaccum, shift=-1, axis=1)
        maparray[stepsize // 2:mapsize:stepsize, stepsize // 2:mapsize:stepsize] = wibbledmean(squareaccum)

    def filldiamonds():
        size = maparray.shape[0]
        drgrid = maparray[stepsize // 2:size:stepsize, stepsize // 2:size:stepsize]
        ulgrid = maparray[0:size:stepsize, 0:size:stepsize]
        ltsum = drgrid + np.roll(drgrid, 1, axis=0) + ulgrid + np.roll(ulgrid, -1, axis=1)
        maparray[0:size:stepsize, stepsize // 2:size:stepsize] = wibbledmean(ltsum)
        ttsum = drgrid + np.roll(drgrid, 1, axis=1) + ulgrid + np.roll(ulgrid, -1, axis=0)
        maparray[stepsize // 2:size:stepsize, 0:size:stepsize] = wibbledmean(ttsum)

    while stepsize >= 2:
        fillsquares()
        filldiamonds()
        stepsize //= 2
        wibble /= wibbledecay
    maparray -= maparray.min()
    return maparray / maparray.max()


def fog(x, severity, rng):
    c = [(1.5, 2), (2., 2), (2.5, 1.7), (2.5, 1.5), (3., 1.4)][severity - 1]
    h, w = np.array(x).shape[:2]
    mapsize = 1 if max(h, w) == 0 else 2 ** (int(max(h, w)) - 1).bit_length()
    x = np.array(x) / 255.
    max_val = x.max()
    x += c[0] * plasma_fractal(rng, mapsize, c[1])[:h, :w][..., np.newaxis]
    return np.clip(x * max_val / (max_val + c[0]), 0, 1) * 255


CORRUPT = dict(brightness=brightness, contrast=contrast, fog=fog)


def apply(img, kind, severity, sample_id, side):
    seed = int.from_bytes(hashlib.md5(f"{sample_id}|{side}".encode("utf-8")).digest()[:4], "big")
    return np.uint8(CORRUPT[kind](img, severity, np.random.RandomState(seed)))
