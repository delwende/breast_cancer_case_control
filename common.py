"""Shared helpers: filename parsing and image loading.

ASSUMPTIONS (please confirm, see README.md "Open questions"):
  * File names look like  <G><ID>_<TYPE>_<VIEW>[_box].<ext>
      e.g. C0393_CPR_LCC.png, N1038_VPR_RCC_box.tiff
  * G = 'C' means Case (developed cancer, label 1),
    G = 'N' means Control / Normal (label 0).
  * TYPE is one of CPR, DAT, PRO, VPR (meaning still to be confirmed).
  * VIEW is LCC or RCC.
  * A '_box' suffix marks an annotation / box image, not the mammogram itself.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image

# Pattern for the file names seen in the screenshots. Case-insensitive so that
# .TIFF / .Png etc. also match.
FILENAME_RE = re.compile(
    r"^(?P<group>[CN])(?P<num>\d+)_(?P<type>[A-Za-z]+)_(?P<view>[LR]CC|[LR]MLO)"
    r"(?P<box>_box)?\.(?P<ext>png|tiff?|jpe?g)$",
    re.IGNORECASE,
)

# GUESS: C = case (label 1), N = control (label 0).
GROUP_LABEL = {"C": 1, "N": 0}
GROUP_NAME = {"C": "case", "N": "control"}


def parse_filename(name: str) -> dict | None:
    """Return the parts of a mammogram file name, or None if it does not match."""
    m = FILENAME_RE.match(name)
    if not m:
        return None
    group = m["group"].upper()
    ext = m["ext"].lower()
    if ext == "tif":
        ext = "tiff"
    if ext == "jpeg":
        ext = "jpg"
    return {
        "patient_id": f"{group}{m['num']}",
        "group": GROUP_NAME[group],
        "label": GROUP_LABEL[group],
        "img_type": m["type"].upper(),
        "view": m["view"].upper(),
        "is_box": m["box"] is not None,
        "ext": ext,
    }


def read_raw(path: str | Path) -> np.ndarray:
    """Read an image as a 2D array at its own bit depth (no scaling).

    TIFF files are read with tifffile; other formats with Pillow.
    """
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile

        arr = tifffile.imread(str(path))
    else:
        with Image.open(path) as im:
            if im.mode in ("RGB", "RGBA", "P", "LA", "CMYK"):
                im = im.convert("L")
            arr = np.array(im)
    arr = np.squeeze(arr)
    if arr.ndim == 3 and arr.shape[-1] in (3, 4):  # colour -> gray
        arr = arr[..., :3].mean(axis=-1)
    elif arr.ndim == 3:  # multi-page: take the first page
        arr = arr[0]
    return arr


def save_image(arr: np.ndarray, path: str | Path) -> None:
    """Save a 2D array as .tiff (tifffile, dtype kept) or .png (8 or 16 bit)."""
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile

        tifffile.imwrite(str(path), arr)
        return
    if arr.dtype not in (np.uint8, np.uint16):
        # e.g. 32-bit float or int: PNG holds at most 16 bits, so scale to uint16
        a = np.nan_to_num(arr.astype(np.float64))
        lo, hi = a.min(), a.max()
        arr = ((a - lo) / (hi - lo) * 65535 if hi > lo else np.zeros_like(a)).astype(np.uint16)
    Image.fromarray(np.ascontiguousarray(arr)).save(path)


def load_gray(path: str | Path) -> np.ndarray:
    """Load an image (8, 16 or 32 bit int or float; PNG or TIFF) as a float32 array in [0, 1], 2D.

    Each image is min-max scaled on its own, so 8, 16 and 32 bit images end up
    on the same scale.
    """
    arr = read_raw(path)
    # float64 first so 32-bit integers keep their precision; NaN/inf (possible in
    # 32-bit float TIFFs) are replaced by the lowest finite value.
    arr = arr.astype(np.float64)
    finite = np.isfinite(arr)
    if not finite.all():
        fill = arr[finite].min() if finite.any() else 0.0
        arr = np.where(finite, arr, fill)
    lo, hi = float(arr.min()), float(arr.max())
    if hi > lo:
        arr = (arr - lo) / (hi - lo)
    else:
        arr = np.zeros_like(arr)
    return arr.astype(np.float32)


def breast_side(arr: np.ndarray, background_thresh: float = 0.1) -> tuple[str, float]:
    """Guess which side of the image the breast (chest wall) sits on.

    Mammograms have a dark background and the breast tissue is bright and touches
    the chest-wall edge. We compare the amount of bright tissue in the left half
    with the right half. Returns ('left' or 'right', confidence in [0, 1]).
    confidence = |left - right| / (left + right); values near 0 mean unsure
    (for example an inverted image or a nearly empty one).
    """
    h, w = arr.shape
    tissue = arr > background_thresh
    left = float(tissue[:, : w // 2].sum())
    right = float(tissue[:, w // 2:].sum())
    total = left + right
    if total == 0:
        return "unknown", 0.0
    side = "left" if left >= right else "right"
    return side, abs(left - right) / total
