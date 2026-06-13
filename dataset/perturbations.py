"""
Robustness perturbations for Deepfake detection evaluation.

Six perturbation types follow the DeeperForensics-1.0 / SBI / LSDA / X-ray
robustness benchmarks shown in the corresponding figure of the paper:
    - GaussianBlur
    - GaussianNoise      (additive white Gaussian noise, deterministic per image)
    - BlockWise          (random square block occlusion)
    - JPEGCompression
    - ChangeContrast
    - ChangeSaturation

Each perturbation supports five intensity levels (0..4):
    level 0 -> no perturbation (clean image)
    level 1..4 -> increasing strength

All functions take an ``img`` argument as a uint8 ``numpy.ndarray`` in ``RGB``
order with shape ``(H, W, 3)`` and return a uint8 ``numpy.ndarray`` of the same
shape / dtype / colour space.

Usage from the dataset side::

    from dataset.perturbations import apply_perturbation
    img = apply_perturbation(img, ptype='GaussianBlur', level=2,
                             rng_seed='/path/to/file.png')

The optional ``rng_seed`` is only used by the random ``BlockWise`` perturbation
so that the same image always receives the same occlusion pattern (important to
keep AUC numbers reproducible across runs).
"""
from __future__ import annotations

import hashlib
import io
from typing import Optional, Union

import cv2
import numpy as np
from PIL import Image, ImageEnhance


# ---------------------------------------------------------------------------
# Per-perturbation parameter tables (index = level, level 0 == clean)
# Values follow the DeeperForensics-1.0 robustness benchmark conventions used by
# X-ray / SBI / LSDA / PrePurify and similar works.
# ---------------------------------------------------------------------------
_GAUSSIAN_BLUR_KSIZE = [0, 7, 9, 13, 17]            # square kernel side
_GAUSSIAN_NOISE_SIGMA = [0, 10, 20, 30, 40]         # AWGN std-dev (pixel scale)
_JPEG_QUALITY        = [100, 70, 50, 30, 10]        # JPEG QF (lower = harder)
_BLOCKWISE_NUM       = [0, 4, 8, 16, 24]            # number of 16x16 blocks
_BLOCKWISE_SIZE      = 16                           # block side length (pixels)
_CONTRAST_FACTOR     = [1.0, 0.85, 0.7, 0.55, 0.4]  # PIL contrast factor
_SATURATION_FACTOR   = [1.0, 0.4, 0.3, 0.2, 0.1]    # PIL saturation factor

PERTURBATION_TYPES = [
    'GaussianBlur',
    'GaussianNoise',
    'BlockWise',
    'JPEGCompression',
    'ChangeContrast',
    'ChangeSaturation',
]
PERTURBATION_LEVELS = [0, 1, 2, 3, 4]


def _derive_seed(rng_seed: Optional[Union[int, str, bytes]]) -> int:
    if rng_seed is None:
        return 0
    if isinstance(rng_seed, int):
        return rng_seed
    if isinstance(rng_seed, str):
        rng_seed = rng_seed.encode('utf-8', errors='ignore')
    return int.from_bytes(hashlib.md5(rng_seed).digest()[:4], 'little')


# ---------------------------------------------------------------------------
# Individual perturbations
# ---------------------------------------------------------------------------
def gaussian_blur(img: np.ndarray, level: int) -> np.ndarray:
    if level <= 0:
        return img
    k = _GAUSSIAN_BLUR_KSIZE[level]
    return cv2.GaussianBlur(img, (k, k), sigmaX=0)


def jpeg_compression(img: np.ndarray, level: int) -> np.ndarray:
    if level <= 0:
        return img
    quality = _JPEG_QUALITY[level]
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return img
    decoded = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)


def block_wise(img: np.ndarray,
               level: int,
               rng_seed: Optional[Union[int, str, bytes]] = None) -> np.ndarray:
    """Drop ``num`` random ``BLOCK_SIZE x BLOCK_SIZE`` patches to a flat colour.

    The seed is derived from ``rng_seed`` (typically the image path) so the
    perturbation is deterministic per sample.
    """
    if level <= 0:
        return img
    num = _BLOCKWISE_NUM[level]
    h, w = img.shape[:2]
    bs = _BLOCKWISE_SIZE
    if h <= bs or w <= bs:
        return img

    rng = np.random.RandomState(_derive_seed(rng_seed))
    out = img.copy()
    fill = np.array([128, 128, 128], dtype=np.uint8)
    for _ in range(num):
        y = rng.randint(0, h - bs + 1)
        x = rng.randint(0, w - bs + 1)
        out[y:y + bs, x:x + bs, :] = fill
    return out


def gaussian_noise(img: np.ndarray,
                   level: int,
                   rng_seed: Optional[Union[int, str, bytes]] = None) -> np.ndarray:
    """Additive white Gaussian noise; deterministic per ``rng_seed``."""
    if level <= 0:
        return img
    sigma = _GAUSSIAN_NOISE_SIGMA[level]
    rng = np.random.RandomState(_derive_seed(rng_seed))
    noise = rng.randn(*img.shape).astype(np.float32) * float(sigma)
    out = img.astype(np.float32) + noise
    return np.clip(out, 0, 255).astype(np.uint8)


def _pil_enhance(img: np.ndarray, factor: float, kind: str) -> np.ndarray:
    pil_img = Image.fromarray(img)
    if kind == 'contrast':
        pil_img = ImageEnhance.Contrast(pil_img).enhance(factor)
    elif kind == 'saturation':
        pil_img = ImageEnhance.Color(pil_img).enhance(factor)
    else:
        raise ValueError(f"Unsupported enhance kind: {kind}")
    return np.array(pil_img, dtype=np.uint8)


def change_contrast(img: np.ndarray, level: int) -> np.ndarray:
    if level <= 0:
        return img
    return _pil_enhance(img, _CONTRAST_FACTOR[level], 'contrast')


def change_saturation(img: np.ndarray, level: int) -> np.ndarray:
    if level <= 0:
        return img
    return _pil_enhance(img, _SATURATION_FACTOR[level], 'saturation')


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------
_DISPATCH = {
    'GaussianBlur': gaussian_blur,
    'GaussianNoise': gaussian_noise,
    'BlockWise': block_wise,
    'JPEGCompression': jpeg_compression,
    'ChangeContrast': change_contrast,
    'ChangeSaturation': change_saturation,
}

# Perturbations that need a per-sample RNG seed for reproducibility.
_SEEDED = {'BlockWise', 'GaussianNoise'}


def apply_perturbation(img: np.ndarray,
                       ptype: Optional[str],
                       level: int = 0,
                       rng_seed: Optional[Union[int, str, bytes]] = None) -> np.ndarray:
    """Apply a single perturbation to a uint8 RGB image.

    Returns the original image unchanged when ``ptype`` is falsy / ``'None'`` or
    ``level`` is 0. Unknown ``ptype`` values raise ``ValueError``.
    """
    if not ptype or ptype.lower() == 'none' or level is None or level <= 0:
        return img
    if ptype not in _DISPATCH:
        raise ValueError(
            f"Unknown perturbation type {ptype!r}. "
            f"Choose from {list(_DISPATCH.keys())}."
        )
    fn = _DISPATCH[ptype]
    if ptype in _SEEDED:
        return fn(img, level, rng_seed=rng_seed)
    return fn(img, level)
