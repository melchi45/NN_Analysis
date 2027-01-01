#!/usr/bin/env python3
"""Counts people and vehicles with onnxruntime in Python: the reference for
`tool_run --tool detect` (chapter 11). Needs onnxruntime, numpy and pillow.

  python tools/detect_reference.py yolox_nano.onnx a.jpg b.jpg

Written independently of src/analyst/detector.cpp: another JPEG decoder (libjpeg)
and Pillow's box filter for shrinking; the same thresholds (0.4, overlap 0.45).
"""
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image

CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
PLURAL = {"bus": "buses"}


def count(session, path, min_confidence=0.4, max_overlap=0.45):
    image = Image.open(path).convert("RGB")
    size = session.get_inputs()[0].shape[2]
    scale = min(size / image.width, size / image.height)
    small = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))), Image.BOX)
    x = np.full((size, size, 3), 114, np.float32)
    x[: small.height, : small.width] = np.asarray(small)[:, :, ::-1]  # blue, green, red
    out = session.run(None, {session.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0]

    cells = [(gx, gy, s) for s in (8, 16, 32) for gy in range(size // s) for gx in range(size // s)]
    grid = np.array(cells, np.float64)
    centre = (out[:, :2] + grid[:, :2]) * grid[:, 2:]
    half = np.exp(out[:, 2:4].astype(np.float64)) * grid[:, 2:] / 2
    limit = np.array([small.width, small.height])
    low, high = np.maximum(centre - half, 0), np.minimum(centre + half, limit)

    found = []
    for c, name in CLASSES.items():
        score = out[:, 4].astype(np.float64) * out[:, 5 + c]
        kept = []
        for i in np.argsort(-score):
            if score[i] < min_confidence:
                break
            w = np.minimum(high[i], [high[k] for k in kept]) - np.maximum(low[i], [low[k] for k in kept]) if kept else np.zeros((0, 2))
            both = np.prod(np.maximum(w, 0), axis=1)
            area = lambda k: np.prod(high[k] - low[k])
            if all(b / (area(i) + area(k) - b) <= max_overlap for b, k in zip(both, kept)):
                kept.append(i)
        if kept:
            found.append(f"{len(kept)} {name if len(kept) == 1 else PLURAL.get(name, name + 's')}")
    return ", ".join(found) or "nothing"


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    session = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"])
    for path in sys.argv[2:]:
        print(f"{path}: {count(session, path)}")
