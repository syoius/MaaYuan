"""Build the star level feature index from confirmed, complete scan captures."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "agent"))
from utils.star_level_template import level_features
from utils.star_ocr_postprocess import _has_suffix


def load_samples(runs):
    samples = defaultdict(list)
    seen = set()
    for run in runs:
        for path in sorted((run / "pages").glob("*.json")):
            page = json.loads(path.read_text(encoding="utf-8"))
            capture = run / page["capture"]["file"]
            image = cv2.imdecode(np.frombuffer(capture.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if image is None or hashlib.sha256(image.tobytes()).hexdigest() != page["pixel_sha256"]:
                raise ValueError(f"Capture does not match its page: {capture}")
            top = page["geometry"]["profile"]["contentBounds"]["y"]
            for record in page["records"]:
                field = record["fields"]["level"]
                level = field["resolved"]
                if (type(level) is not int or not 1 <= level <= 60 or field["confidence"] < .8
                        or field["max_raw_confidence"] < .94
                        or not _has_suffix(field["resolution"].get("raw") or "")):
                    continue
                x, y, width, height = (field["source_rect"][key] for key in ("x", "y", "width", "height"))
                if record["card"]["completeness"] != "complete" or y < top + 8:
                    continue
                crop = image[y:y + height, x:x + width]
                key = level, hashlib.sha256(crop.tobytes()).digest()
                if key in seen:
                    continue
                seen.add(key)
                features = level_features(crop)
                if features is not None:
                    samples[level].append(features)
    return samples


def select_templates(samples):
    for level, features in sorted(samples.items()):
        if len(features) < 3:
            continue
        aspects, digits, suffixes = (np.array(values) for values in zip(*features))
        scores = .75 * (digits @ digits.T) + .25 * (suffixes @ suffixes.T)
        scores[np.abs(aspects[:, None] - aspects[None, :]) > .14] = 0.
        support = (scores >= .95).sum(axis=1)
        ranked = sorted(range(len(features)), key=lambda index: -int(support[index]))
        selected = []
        for index in ranked:
            if support[index] < 3 or len(selected) == 4:
                break
            if all(scores[index, previous] < .95 for previous in selected):
                selected.append(index)
        for index in selected:
            yield level, *features[index]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="training run directories with pages and screenshots")
    parser.add_argument("--output", type=Path, default=ROOT / "agent" / "star-level-templates.npz")
    args = parser.parse_args()
    rows = list(select_templates(load_samples(args.runs)))
    if not rows:
        parser.error("No level had three supporting complete label samples")
    levels, aspects, digits, suffixes = zip(*rows)
    np.savez_compressed(args.output, levels=np.asarray(levels, dtype=np.uint8),
                        aspects=np.asarray(aspects, dtype=np.float32),
                        digits=np.asarray(digits, dtype=np.float32),
                        suffixes=np.asarray(suffixes, dtype=np.float32))
    print(f"{len(rows)} templates for levels {sorted(set(levels))}")


if __name__ == "__main__":
    main()
