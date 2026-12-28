"""Build the star name template index from confirmed, complete scan captures."""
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
from utils.star_name_template import name_features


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
            for record in page["records"]:
                field = record["fields"]["name"]
                name = field["resolved"]
                if (not name or field["confidence"] < .8 or field["max_raw_confidence"] < .94
                        or field["resolution"].get("reasons") or record["card"]["completeness"] != "complete"):
                    continue
                x, y, width, height = (field["source_rect"][k] for k in ("x", "y", "width", "height"))
                crop = image[y:y + height, x:x + width]
                key = hashlib.sha256(crop.tobytes()).digest()
                if key in seen:
                    continue
                seen.add(key)
                features = name_features(crop)
                if features is not None:
                    samples[page["section"], name].append(features)
    return samples


def select_templates(samples):
    for (section, name), features in sorted(samples.items()):
        if len(features) < 2:
            continue
        aspects, vectors = (np.array(values) for values in zip(*features))
        scores = vectors @ vectors.T
        scores[np.abs(aspects[:, None] - aspects[None, :]) > .25] = 0
        support = (scores >= .95).sum(axis=1)
        ranked = sorted(range(len(features)), key=lambda index: -int(support[index]))
        selected = []
        for index in ranked:
            if support[index] < 2 or len(selected) == 4:
                break
            if all(scores[index, previous] < .95 for previous in selected):
                selected.append(index)
        for index in selected:
            yield section, name, *features[index]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "agent" / "star-name-templates.npz")
    args = parser.parse_args()
    rows = list(select_templates(load_samples(args.runs)))
    output = {}
    for section in ("main", "support"):
        group = [row[1:] for row in rows if row[0] == section]
        if not group:
            parser.error(f"No complete name templates for {section}")
        names, aspects, vectors = zip(*group)
        output[f"{section}_names"] = np.asarray(names)
        output[f"{section}_aspects"] = np.asarray(aspects, dtype=np.float32)
        output[f"{section}_vectors"] = np.asarray(vectors, dtype=np.float32)
        print(f"{section}: {len(names)} templates for {len(set(names))} names")
    np.savez_compressed(args.output, **output)


if __name__ == "__main__":
    main()
