"""Hand-crafted per-pixel features for the random forests.

Every appearance feature is a local filter response, so it describes what surrounds a pixel and
not where the pixel is. Forest A sees only those; forest B also sees the distance to the patch
centre. Two weak position cues remain in A: reflected borders, and the black padding of windows
that extend past the mammogram.
"""

from __future__ import annotations

import cv2
import numpy as np

from .common import center_distance

SIGMAS = (1, 2, 4, 8, 16)
APPEARANCE_FEATURES = ("intensity",) + tuple(
    f"{name}_s{sigma}"
    for sigma in SIGMAS
    for name in ("gaussian", "gradient", "hessian_max", "hessian_min", "local_std")
)
POSITION_FEATURE = "center_distance"
ALL_FEATURES = APPEARANCE_FEATURES + (POSITION_FEATURE,)

# Columns each variant reads. Position is the last column, so A is a strict prefix of B.
VARIANTS = {"forest_a": len(APPEARANCE_FEATURES), "forest_b": len(ALL_FEATURES)}


def _blur(image: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REFLECT_101)


def pixel_features(image: np.ndarray) -> np.ndarray:
    """Features of every pixel of a float32 image in [0, 1].

    Returns a float32 array of shape `(height * width, len(ALL_FEATURES))`, in row-major pixel
    order. Derivatives are multiplied by sigma (gradient) or sigma squared (Hessian) so their
    magnitudes stay comparable across scales. The distance is divided by half the patch width.
    """
    image = np.asarray(image, dtype=np.float32)
    maps = [image]
    for sigma in SIGMAS:
        smooth = _blur(image, sigma)
        dy, dx = np.gradient(smooth)
        dyy, dyx = np.gradient(dy)
        dxx = np.gradient(dx, axis=1)
        # Closed-form eigenvalues of the symmetric 2x2 Hessian: bright blobs make both negative,
        # thin bright lines such as spicules make only one strongly negative.
        half_trace = (dxx + dyy) / 2
        spread = np.sqrt(((dxx - dyy) / 2) ** 2 + dyx**2)
        variance = np.maximum(_blur(image * image, sigma) - smooth * smooth, 0)
        maps += [
            smooth,
            np.hypot(dx, dy) * sigma,
            (half_trace + spread) * sigma**2,
            (half_trace - spread) * sigma**2,
            np.sqrt(variance),
        ]
    maps.append(center_distance(image.shape) / (image.shape[1] / 2))
    return np.stack([np.asarray(m, dtype=np.float32).ravel() for m in maps], axis=1)
