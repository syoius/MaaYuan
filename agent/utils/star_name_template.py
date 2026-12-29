"""Conservative whole-name templates for the star backpack."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


_INDEX = Path(__file__).resolve().parents[1] / "star-name-templates.npz"
_MAX_ASPECT_DIFF = .25
_MIN_SCORE = .92
_MIN_MARGIN = .07


def name_features(crop):
    """Normalize gold name strokes while retaining the original aspect ratio."""
    if min(crop.shape[:2]) < 10:
        return None
    blue, green, red = cv2.split(crop)
    gold = ((red >= 150) & (green >= 113) & (cv2.subtract(red, blue) >= 31)
            & (cv2.subtract(green, blue) >= 18) & (cv2.subtract(red, green) <= 86))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(gold.astype(np.uint8), connectivity=8)
    keep = (stats[:, cv2.CC_STAT_AREA] >= 3).astype(np.uint8)
    keep[0] = 0
    mask = keep[labels]
    x, y, width, height = cv2.boundingRect(mask)
    if (not 10 <= height <= 25 or not 18 <= width <= 75
            or x == 0 or x + width == crop.shape[1]
            or y == 0 or y + height == crop.shape[0] or not 1.3 <= width / height <= 5):
        return None
    strokes = cv2.resize(
        mask[y:y + height, x:x + width].astype(np.float32), (64, 24),
        interpolation=cv2.INTER_AREA,
    )
    vector = cv2.GaussianBlur(strokes, (5, 5), .8).ravel()
    norm = np.linalg.norm(vector)
    return (width / height, vector / norm) if norm else None


@lru_cache(maxsize=1)
def _templates():
    try:
        with np.load(_INDEX, allow_pickle=False) as data:
            return {section: (data[f"{section}_names"], data[f"{section}_aspects"],
                              data[f"{section}_vectors"]) for section in ("main", "support")}
    except FileNotFoundError:
        return {}


def match_name(crop, section):
    """Read a name only when the whole label wins by a clear margin."""
    templates = _templates().get(section)
    if templates is None:
        return None
    features = name_features(crop)
    if features is None:
        return None
    aspect, vector = features
    names, aspects, vectors = templates
    scores = np.where(np.abs(aspects - aspect) <= _MAX_ASPECT_DIFF, vectors @ vector, 0.)
    best = int(scores.argmax())
    name, score = names[best], float(scores[best])
    other = float(scores[names != name].max(initial=0.))
    if score < _MIN_SCORE or score - other < _MIN_MARGIN:
        return None
    return str(name), min(score, 1.)
