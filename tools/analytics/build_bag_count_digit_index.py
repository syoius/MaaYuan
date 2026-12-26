#!/usr/bin/env python3
"""生成背包与派遣奖励数量识别的数字模板索引。"""

import argparse
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT.parents[1] / "agent" / "bag-count-digits.npz"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    templates = []
    for size in range(13, 21):
        for digit in range(10):
            path = ROOT / "bag-count-digits" / f"h{size}" / f"{digit}.png"
            image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
            if image is None or image.ndim != 2 or image.dtype != np.uint8 or max(image.shape) > 255:
                parser.error(f"需要宽高不超过 255 的 8 位灰度图：{path}")
            templates.append(image)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        shapes=np.asarray([image.shape for image in templates], dtype=np.uint8),
        digits=np.concatenate([image.ravel() for image in templates]),
    )
    print(f"已生成：{args.output}")


if __name__ == "__main__":
    main()
