"""背包与派遣奖励数量的多尺度白色笔画匹配。"""
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np


@lru_cache(maxsize=1)
def _templates():
    with np.load(Path(__file__).resolve().parents[2] / "bag-count-digits.npz", allow_pickle=False) as data:
        shapes, pixels = data["shapes"], data["digits"].astype(np.float32)
    groups = []
    offset = 0
    for i, shape in enumerate(shapes):
        if i % 10 == 0:
            groups.append([])
        h, w = map(int, shape)
        template = pixels[offset:offset + h * w].reshape(h, w)
        groups[-1].append((template, template > 255 * .35, float(template.sum()) * .4))
        offset += h * w
    return groups


def _ink(crop):
    white = crop.min(axis=2)
    median, high = np.percentile(white, [50, 99])
    if high - median < 45:
        return None
    kernel = np.array([[5, 12, 12, 12, 12, 12, 5]], np.float32)
    bg = white
    for axis in (kernel, kernel.T):
        for _ in range(3):
            total = cv2.filter2D(bg, cv2.CV_16U, axis, borderType=cv2.BORDER_REPLICATE)
            bg = ((total + 35) // 70).astype(np.uint8)
    ink = cv2.subtract(white, bg)
    return ink.astype(np.float32) / max(1., float(np.percentile(ink, 99)))


class _Hit(NamedTuple):
    score: float
    x: int
    y: int
    digit: int
    mask: np.ndarray


def _near(matches, base, bounds):
    best = None
    for digit, mask, scores in matches:
        h, w = mask.shape
        left, right = bounds(w)
        x, y = max(0, left), max(0, base - h - 2)
        if x > right or y > base - h + 2:
            continue
        region = scores[y:base - h + 3, x:right + 1]
        if not region.size:
            continue
        _, score, _, (dx, dy) = cv2.minMaxLoc(region)
        if score and (best is None or score > best.score):
            best = _Hit(score, x + dx, y + dy, digit, mask)
    return best


def _resolve(hit, neighbors):
    h, w = hit.mask.shape
    base = hit.y + h
    scores = [0.] * 10
    for match in neighbors:
        digit, mask, _ = match
        if (digit == 1) != (hit.digit == 1):
            continue
        left = max(0, round(hit.x + (w - mask.shape[1]) / 2) - 2)
        candidate = _near([match], base, lambda _: (left, left + 4))
        if candidate:
            scores[digit] = max(scores[digit], candidate.score)
    first = max(scores)
    digit = scores.index(first)
    scores[digit] = 0
    if first < .68 or first - max(scores) < .02:
        return None
    if digit != 1 and first < .78:
        one = _near((m for m in neighbors if m[0] == 1), base, lambda _: (hit.x - 2, hit.x + w))
        if one and one.score >= first - .05:
            return None
    return digit


def read_count(crop: np.ndarray) -> int | None:
    if crop.shape[:2] not in ((27, 58), (27, 72)):
        return None
    signal = _ink(crop)
    if signal is None:
        return None
    energy = float(signal[signal > .3].sum(dtype=np.float64))
    if not energy:
        return None
    light = np.minimum(signal, 1.)
    padded_signal = np.pad(signal, ((0, 0), (2, 2)))
    integral = cv2.integral(signal)
    scales = []
    best_value = 0
    best_chain = []
    for i, templates in enumerate(_templates()):
        matches = []
        scales.append(matches)
        seeds = []
        for digit, (template, mask, minimum) in enumerate(templates):
            h, w = template.shape
            total = integral[h:, w:] - integral[:-h, w:] - integral[h:, :-w] + integral[:-h, :-w]
            if digit == 1:
                # 补边让匹配同时检查两侧留白，避免把其他数字的竖笔误认成 1。
                padded_template = np.pad(template, ((0, 0), (2, 2)))
                scores = cv2.matchTemplate(padded_signal, padded_template, cv2.TM_CCOEFF_NORMED)
            else:
                scores = cv2.matchTemplate(signal, template, cv2.TM_CCOEFF_NORMED)
            brightness = cv2.matchTemplate(light, template, cv2.TM_CCORR)
            scores[(total < minimum / 255) | (brightness < minimum) | (scores < .42)] = 0
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            if score:
                matches.append((digit, mask, scores))
                seeds.append(_Hit(score, x, y, digit, mask))
        for seed in sorted(seeds, key=lambda hit: -hit.score)[:4]:
            chain = [seed]
            for forward in (True, False):
                while True:
                    _, x, y, _, mask = chain[-1 if forward else 0]
                    right = x + mask.shape[1]
                    hit = _near(matches, y + mask.shape[0],
                                lambda w: (right, right + 6) if forward else (x - w - 6, x - w))
                    if not hit:
                        break
                    chain.insert(len(chain) if forward else 0, hit)
            covered = sum(signal[y:y + mask.shape[0], x:x + mask.shape[1]][mask].sum(dtype=np.float64)
                          for _, x, y, _, mask in chain)
            value = sum(hit.score for hit in chain) / len(chain) * (.15 + .85 * min(1, covered / energy))
            if value > best_value:
                best_value, best_chain, best_scale = value, chain, i
    if not best_chain:
        return None
    neighbors = [m for group in scales[max(0, best_scale - 1):best_scale + 2] for m in group]
    count = 0
    for hit in best_chain:
        digit = _resolve(hit, neighbors)
        if digit is None or (not count and not digit):
            return None
        count = count * 10 + digit
    return count
