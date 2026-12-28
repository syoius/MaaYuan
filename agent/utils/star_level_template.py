"""Conservative full-label templates for the star backpack level field."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


_INDEX = Path(__file__).resolve().parents[1] / "star-level-templates.npz"
_MIN_SCORE = .92
_MIN_MARGIN = .045
_MAX_ASPECT_DIFF = .14


def _without_edge_glare(mask):
    """Discard small detached flecks outside the main glyph components."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    components = stats[1:]
    core = components[(components[:, cv2.CC_STAT_HEIGHT] >= 8)
                      & (components[:, cv2.CC_STAT_AREA] >= 12)]
    if len(core) < 2:
        return mask

    left, top = core[:, :2].min(axis=0)
    right, bottom = (core[:, :2] + core[:, 2:4]).max(axis=0)
    keep = np.ones(len(stats), dtype=np.uint8)
    keep[0] = 0
    for i, (x, y, width, height, area) in enumerate(components, 1):
        outside_width = x + width <= left - 1 or x >= right + 1
        outside_height = y + height <= top - 1 or y >= bottom + 1
        if height <= 7 and area <= 30 and (outside_width or outside_height):
            keep[i] = 0
    return keep[labels]


def level_features(crop, *, remove_edge_glare=False):
    """Describe the white strokes of the number and its suffix separately."""
    if min(crop.shape[:2]) < 12:
        return None
    white = crop.min(axis=2)
    low, high = np.percentile(white, (50, 99))
    if high - low < 55:
        return None
    mask = (white >= max(145, (low + high) / 2)).astype(np.uint8)
    x, y, width, height = cv2.boundingRect(mask)
    crop_height, crop_width = mask.shape
    if remove_edge_glare and (x == 0 or y == 0 or x + width == crop_width or y + height == crop_height):
        mask = _without_edge_glare(mask)
        x, y, width, height = cv2.boundingRect(mask)
    if (x == 0 or y == 0 or x + width == crop_width or y + height == crop_height
            or not 12 <= height <= 25 or not 12 <= width <= 54):
        return None
    strokes = cv2.resize(
        mask[y:y + height, x:x + width].astype(np.float32), (40, 24),
        interpolation=cv2.INTER_AREA,
    )
    strokes = cv2.GaussianBlur((strokes >= .5).astype(np.float32), (5, 5), .8)
    digits = strokes[:, :23].ravel()
    suffix = strokes[:, 23:].ravel()
    digit_norm, suffix_norm = np.linalg.norm(digits), np.linalg.norm(suffix)
    if not digit_norm or not suffix_norm:
        return None
    return width / height, digits / digit_norm, suffix / suffix_norm


@lru_cache(maxsize=1)
def _templates():
    try:
        with np.load(_INDEX, allow_pickle=False) as data:
            return data["levels"], data["aspects"], data["digits"], data["suffixes"]
    except FileNotFoundError:
        return None


def match_level(crop, max_level, *, remove_edge_glare=False):
    """Return a fast reading only when the whole label matches unambiguously."""
    templates = _templates()
    if templates is None or not max_level:
        return None
    features = level_features(crop, remove_edge_glare=remove_edge_glare)
    if features is None:
        return None
    aspect, digits, suffix = features
    levels, aspects, digit_templates, suffix_templates = templates
    suffix_scores = suffix_templates @ suffix
    scores = np.where(
        (np.abs(aspect - aspects) <= _MAX_ASPECT_DIFF) & (suffix_scores > .85),
        .75 * (digit_templates @ digits) + .25 * suffix_scores, 0.,
    )
    best = int(scores.argmax())
    level, score = int(levels[best]), float(scores[best])
    other = float(scores[levels != level].max(initial=0.))
    if level > max_level or score < _MIN_SCORE or score - other < _MIN_MARGIN:
        return None
    return level, min(score, 1.)
