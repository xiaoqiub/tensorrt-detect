"""Draw detection boxes onto a frame.

Deliberately minimal: no OpenCV dependency. We blit rectangles with numpy
fancy indexing, which is fast enough to keep the demo GPU-bound rather than
drawing-bound.
"""

from __future__ import annotations

import numpy as np

from .detect import Detection

# BGR palette; index is cls % len(PALETTE)
PALETTE = [
    (56, 56, 255),
    (151, 157, 255),
    (31, 112, 255),
    (29, 178, 255),
    (49, 210, 207),
    (10, 249, 72),
    (23, 204, 146),
    (134, 219, 61),
    (52, 147, 26),
    (187, 212, 0),
    (168, 153, 44),
    (255, 194, 0),
    (147, 69, 52),
    (255, 115, 100),
    (236, 24, 0),
    (255, 56, 132),
    (133, 0, 82),
    (255, 56, 203),
    (200, 149, 255),
    (199, 55, 255),
]


def draw_boxes(
    frame: np.ndarray,
    dets: list[Detection],
    thickness: int = 2,
    label: bool = True,
) -> np.ndarray:
    """Return a copy of `frame` with `dets` outlined.

    Boxes are clamped to the image, so out-of-frame detections neither raise
    nor draw past the edge.
    """
    out = frame.copy()
    h, w = out.shape[:2]

    for d in dets:
        x1 = int(round(max(0, min(d.x1, w - 1))))
        y1 = int(round(max(0, min(d.y1, h - 1))))
        x2 = int(round(max(0, min(d.x2, w - 1))))
        y2 = int(round(max(0, min(d.y2, h - 1))))
        if x2 <= x1 or y2 <= y1:
            continue

        color = PALETTE[d.cls % len(PALETTE)]

        # top / bottom / left / right bands, thickness clamped to box size
        t = max(1, min(thickness, (x2 - x1) // 2, (y2 - y1) // 2))
        out[y1 : y1 + t, x1 : x2 + 1] = color
        out[y2 - t + 1 : y2 + 1, x1 : x2 + 1] = color
        out[y1 : y2 + 1, x1 : x1 + t] = color
        out[y1 : y2 + 1, x2 - t + 1 : x2 + 1] = color

        if label:
            _draw_conf_bar(out, x1, y1, x2, d.conf, color)

    return out


def _draw_conf_bar(
    canvas: np.ndarray, x1: int, y1: int, x2: int, conf: float, color
) -> None:
    """A 3px confidence strip above the box. Width encodes confidence."""
    h, w = canvas.shape[:2]
    y0 = max(0, y1 - 5)
    y1c = max(0, y1 - 2)
    if y1c <= y0:
        return
    span = max(1, x2 - x1)
    filled = int(span * max(0.0, min(1.0, conf)))
    x_end = min(w, x1 + filled)
    if x_end > x1:
        canvas[y0:y1c, x1:x_end] = color


def draw_stats(frame: np.ndarray, text: str, origin=(8, 8)) -> np.ndarray:
    """Stamp a stats string in the top-left. Uses a 5x7 bitmap font."""
    out = frame
    x, y = origin
    for ch in text:
        glyph = _FONT.get(ch)
        if glyph is None:
            x += 6
            continue
        _blit_glyph(out, glyph, x, y)
        x += 6
    return out


# 5x7 bitmap font, only the characters used by the benchmark overlay
_FONT = {
    "0": (0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110),
    "1": (0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "2": (0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111),
    "3": (0b11111, 0b00010, 0b00100, 0b00010, 0b00001, 0b10001, 0b01110),
    "4": (0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010),
    "5": (0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110),
    "6": (0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110),
    "7": (0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000),
    "8": (0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110),
    "9": (0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100),
    "f": (0b00110, 0b01001, 0b01000, 0b11110, 0b01000, 0b01000, 0b01000),
    "p": (0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000),
    "s": (0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110),
    "m": (0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001),
    ".": (0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100),
    " ": (0b00000,) * 7,
    ":": (0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000),
    "/": (0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000),
    "|": (0b00100,) * 7,
    "-": (0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000),
}


def _blit_glyph(canvas: np.ndarray, glyph, x: int, y: int) -> None:
    h, w = canvas.shape[:2]
    for row, bits in enumerate(glyph):
        py = y + row
        if py >= h:
            break
        for col in range(5):
            if bits & (1 << (4 - col)):
                px = x + col
                if px < w:
                    canvas[py, px] = (255, 255, 255)
