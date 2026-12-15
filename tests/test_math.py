"""Standalone checks for the CPU-only math: preprocess letterboxing and NMS.

Run:  python tests/test_math.py

These deliberately avoid importing TensorRT or pycuda so they run on any
machine, including CI without a GPU.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detect import Detection, postprocess, preprocess  # noqa: E402
from src.visualize import draw_boxes  # noqa: E402

PASSED = 0
FAILED = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASSED, FAILED
    if cond:
        PASSED += 1
        print(f"PASS  {name}" + (f"  ({detail})" if detail else ""))
    else:
        FAILED += 1
        print(f"FAIL  {name}" + (f"  ({detail})" if detail else ""))


def test_preprocess_shape():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    batch, scale, px, py = preprocess(frame, (320, 320))
    check("preprocess batch shape", batch.shape == (1, 3, 320, 320), str(batch.shape))
    check("preprocess dtype float32", batch.dtype == np.float32, str(batch.dtype))
    check("letterbox scale for 640x480 -> 320", abs(scale - 0.5) < 1e-6, f"{scale}")
    check("letterbox pad_x is 0", px == 0, f"{px}")
    check("letterbox pad_y is 40", py == 40, f"{py}")


def test_preprocess_range():
    frame = np.full((100, 100, 3), 255, dtype=np.uint8)
    batch, _, _, _ = preprocess(frame, (320, 320))
    check("preprocess normalises to [0,1]", batch.max() <= 1.0 and batch.min() >= 0.0,
          f"min={batch.min():.3f} max={batch.max():.3f}")


def test_preprocess_pad_colour():
    # 114 grey padding, matching Ultralytics.
    # Use a WIDE frame (200x100) so letterboxing into 320x320 leaves real bars:
    # scale = 320/200 = 1.6, new_h = 160, pad_y = (320-160)//2 = 80.
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    batch, scale, px, py = preprocess(frame, (320, 320))
    check("wide frame letterboxes vertically", py == 80 and px == 0,
          f"px={px} py={py}")
    corner = batch[0, :, 0, 0]  # top-left is padding
    expected = 114 / 255.0
    check("padding value is 114/255", np.allclose(corner, expected, atol=1e-6),
          f"{corner}")
    # and the centre pixel should be the (black) source, not padding
    centre = batch[0, :, 160, 160]
    check("centre is source pixels, not padding", np.allclose(centre, 0.0, atol=1e-6),
          f"{centre}")


def test_nms_removes_duplicate():
    # two overlapping boxes, same class, one higher confidence
    raw = np.zeros((1, 84, 3), dtype=np.float32)
    # anchor 0: cx=160, cy=160, w=100, h=100, class 0 conf 0.9
    raw[0, 0, 0], raw[0, 1, 0], raw[0, 2, 0], raw[0, 3, 0] = 160, 160, 100, 100
    raw[0, 4, 0] = 0.90
    # anchor 1: almost identical, lower conf
    raw[0, 0, 1], raw[0, 1, 1], raw[0, 2, 1], raw[0, 3, 1] = 162, 161, 100, 100
    raw[0, 4, 1] = 0.70
    # anchor 2: far away
    raw[0, 0, 2], raw[0, 1, 2], raw[0, 2, 2], raw[0, 3, 2] = 40, 40, 50, 50
    raw[0, 4, 2] = 0.60

    dets = postprocess(raw, scale=1.0, pad_x=0, pad_y=0, conf_thres=0.3, iou_thres=0.5)
    check("NMS keeps 2 of 3 boxes", len(dets) == 2, f"got {len(dets)}")
    if len(dets) == 2:
        check("NMS keeps the higher-confidence duplicate",
              abs(dets[0].conf - 0.90) < 1e-5, f"{dets[0].conf}")


def test_nms_threshold():
    raw = np.zeros((1, 84, 2), dtype=np.float32)
    raw[0, 0, 0], raw[0, 1, 0], raw[0, 2, 0], raw[0, 3, 0] = 100, 100, 40, 40
    raw[0, 4, 0] = 0.34  # below default 0.35
    raw[0, 0, 1], raw[0, 1, 1], raw[0, 2, 1], raw[0, 3, 1] = 200, 200, 40, 40
    raw[0, 4, 1] = 0.36  # above
    dets = postprocess(raw, 1.0, 0, 0, conf_thres=0.35)
    check("conf threshold filters", len(dets) == 1, f"got {len(dets)}")


def test_coordinate_mapping():
    # box in letterboxed space should map back through pad and scale
    raw = np.zeros((1, 84, 1), dtype=np.float32)
    # centre of the 320x320 letterboxed canvas
    raw[0, 0, 0], raw[0, 1, 0], raw[0, 2, 0], raw[0, 3, 0] = 160, 160, 100, 100
    raw[0, 4, 0] = 0.9
    scale, pad_x, pad_y = 0.5, 0, 40
    dets = postprocess(raw, scale, pad_x, pad_y)
    check("one detection decoded", len(dets) == 1, f"got {len(dets)}")
    if dets:
        d = dets[0]
        # cx in original space = (160 - 0) / 0.5 = 320
        check("cx maps back correctly", abs(d.cx - 320) < 1e-3, f"{d.cx}")
        # cy = (160 - 40) / 0.5 = 240
        check("cy maps back correctly", abs(d.cy - 240) < 1e-3, f"{d.cy}")
        # w = 100 / 0.5 = 200
        check("w maps back correctly", abs(d.w - 200) < 1e-3, f"{d.w}")


def test_draw_clamps():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    # box way outside the frame
    dets = [Detection(-500, -500, 5000, 5000, 0.9, 0)]
    out = draw_boxes(frame, dets)
    check("draw clamps out-of-frame box", out.shape == frame.shape, str(out.shape))
    check("draw actually drew something", out.sum() > 0, f"sum={out.sum()}")


def test_draw_empty():
    frame = np.zeros((50, 50, 3), dtype=np.uint8)
    out = draw_boxes(frame, [])
    check("draw with no dets is identity", np.array_equal(out, frame))


def main() -> int:
    test_preprocess_shape()
    test_preprocess_range()
    test_preprocess_pad_colour()
    test_nms_removes_duplicate()
    test_nms_threshold()
    test_coordinate_mapping()
    test_draw_clamps()
    test_draw_empty()

    print()
    print(f"{PASSED} passed, {FAILED} failed")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
