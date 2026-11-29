"""TensorRT inference wrapper for real-time object detection.

This module handles the inference half of the pipeline:

    ONNX / .engine  ->  TensorRT runtime  ->  bounding boxes

It deliberately does NOT include:
  - engine compilation (use trtexec or build_engine.py from your own toolchain)
  - any input source (see capture.py for screen, or feed your own numpy frames)
  - any output action (drawing lives in visualize.py)

The hot path is: bind_input -> execute_v2 -> read_output. Everything else is
setup and can be done once at startup.
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class Detection:
    """One detected object in pixel coordinates (x1, y1, x2, y2)."""

    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls: int

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) * 0.5

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) * 0.5


class TrtEngine:
    """Loads a serialized TensorRT engine and runs inference.

    The engine file must already be built for the target GPU. See
    docs/build-engine.md for how to produce one.

    Args:
        engine_path: path to a .engine file produced by trtexec / Polygraphy
        input_name:  tensor name of the input (usually "images")
        output_name: tensor name of the output (usually "output0")
        input_hw:    (height, width) the engine was built for
    """

    def __init__(
        self,
        engine_path: str,
        input_name: str = "images",
        output_name: str = "output0",
        input_hw: tuple[int, int] = (320, 320),
    ) -> None:
        import tensorrt as trt  # imported lazily so `import detect` works without TRT

        self._trt = trt
        self._logger = trt.Logger(trt.Logger.WARNING)

        with open(engine_path, "rb") as f:
            serialized = f.read()

        runtime = trt.Runtime(self._logger)
        self._engine = runtime.deserialize_cuda_engine(serialized)
        if self._engine is None:
            raise RuntimeError(f"failed to deserialize {engine_path}")

        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise RuntimeError("failed to create execution context")

        self.input_hw = input_hw
        self._input_name = input_name
        self._output_name = output_name

        # Allocate device buffers once. The engine shape is fixed, so the
        # sizes never change.
        import pycuda.driver as cuda  # noqa: F401  (initialised by caller)

        in_shape = tuple(self._engine.get_tensor_shape(input_name))
        out_shape = tuple(self._engine.get_tensor_shape(output_name))
        self._in_nbytes = int(np.prod(in_shape)) * 4
        self._out_nbytes = int(np.prod(out_shape)) * 4
        self._out_shape = out_shape

        self._d_in = cuda.mem_alloc(self._in_nbytes)
        self._d_out = cuda.mem_alloc(self._out_nbytes)
        self._h_out = np.empty(out_shape, dtype=np.float32)

        self._context.set_tensor_address(input_name, int(self._d_in))
        self._context.set_tensor_address(output_name, int(self._d_out))
        self._stream = cuda.Stream()

    def infer(self, batch: np.ndarray) -> np.ndarray:
        """Run one forward pass.

        Args:
            batch: float32 array of shape (1, 3, H, W), already normalised
                   to [0, 1] and laid out NCHW. Use preprocess() to produce it.

        Returns:
            Raw output array of shape (1, 84, 8400) for YOLOv8-style models.
        """
        import pycuda.driver as cuda

        batch = np.ascontiguousarray(batch, dtype=np.float32)
        cuda.memcpy_htod_async(self._d_in, batch, self._stream)
        self._context.execute_async_v3(stream_handle=self._stream.handle)
        cuda.memcpy_dtoh_async(self._h_out, self._d_out, self._stream)
        self._stream.synchronize()
        return self._h_out

    def close(self) -> None:
        # pycuda frees device memory when the objects go out of scope; explicit
        # close keeps the intent obvious and helps when tests create many engines.
        self._d_in = None
        self._d_out = None
        self._context = None
        self._engine = None


def preprocess(frame: np.ndarray, input_hw: tuple[int, int]) -> tuple[np.ndarray, float, int, int]:
    """Letterbox a BGR frame into an NCHW float32 batch.

    Returns (batch, scale, pad_x, pad_y). The three extras let you map box
    coordinates back to original pixels.
    """
    h, w = input_hw
    src_h, src_w = frame.shape[:2]
    scale = min(h / src_h, w / src_w)
    new_h, new_w = int(round(src_h * scale)), int(round(src_w * scale))

    # nearest-neighbour resize is enough here and avoids a cv2 dependency
    ys = (np.arange(new_h) / scale).astype(np.int32).clip(0, src_h - 1)
    xs = (np.arange(new_w) / scale).astype(np.int32).clip(0, src_w - 1)
    resized = frame[ys][:, xs]

    canvas = np.full((h, w, 3), 114, dtype=np.uint8)
    pad_x = (w - new_w) // 2
    pad_y = (h - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

    # BGR -> RGB, HWC -> CHW, uint8 -> float32 [0,1]
    rgb = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return rgb[np.newaxis], scale, pad_x, pad_y


def postprocess(
    raw: np.ndarray,
    scale: float,
    pad_x: int,
    pad_y: int,
    conf_thres: float = 0.35,
    iou_thres: float = 0.45,
) -> list[Detection]:
    """Decode YOLOv8-style output into Detections in original pixel space.

    Expects raw shape (1, 4 + ncls, n_anchors) where the first four rows are
    cx, cy, w, h and the rest are per-class scores.
    """
    pred = raw[0].T  # (n_anchors, 4 + ncls)
    boxes = pred[:, :4]
    scores = pred[:, 4:]
    cls_ids = scores.argmax(axis=1)
    confs = scores.max(axis=1)

    keep = confs >= conf_thres
    if not keep.any():
        return []
    boxes, confs, cls_ids = boxes[keep], confs[keep], cls_ids[keep]

    # cx,cy,w,h -> x1,y1,x2,y2 in letterboxed space
    half_w = boxes[:, 2] * 0.5
    half_h = boxes[:, 3] * 0.5
    x1 = boxes[:, 0] - half_w
    y1 = boxes[:, 1] - half_h
    x2 = boxes[:, 0] + half_w
    y2 = boxes[:, 1] + half_h

    # letterboxed space -> original pixels
    x1 = (x1 - pad_x) / scale
    y1 = (y1 - pad_y) / scale
    x2 = (x2 - pad_x) / scale
    y2 = (y2 - pad_y) / scale

    result: list[Detection] = []
    for det in _nms(boxes, confs, cls_ids, iou_thres):
        bx1, by1, bx2, by2, cf, cl = det
        result.append(
            Detection(
                x1=(bx1 - pad_x) / scale,
                y1=(by1 - pad_y) / scale,
                x2=(bx2 - pad_x) / scale,
                y2=(by2 - pad_y) / scale,
                conf=float(cf),
                cls=int(cl),
            )
        )
    return result


def _iou(x1a, y1a, x2a, y2a, x1b, y1b, x2b, y2b):
    ix1 = np.maximum(x1a, x1b)
    iy1 = np.maximum(y1a, y1b)
    ix2 = np.minimum(x2a, x2b)
    iy2 = np.minimum(y2a, y2b)
    iw = np.clip(ix2 - ix1, 0, None)
    ih = np.clip(iy2 - iy1, 0, None)
    inter = iw * ih
    area_a = (x2a - x1a) * (y2a - y1a)
    area_b = (x2b - x1b) * (y2b - y1b)
    union = area_a + area_b - inter + 1e-9
    return inter / union


def _nms(boxes: np.ndarray, confs: np.ndarray, cls_ids: np.ndarray, iou_thres: float):
    """Simple class-agnostic NMS over cx,cy,w,h boxes, returning x1,y1,x2,y2."""
    half_w = boxes[:, 2] * 0.5
    half_h = boxes[:, 3] * 0.5
    x1 = boxes[:, 0] - half_w
    y1 = boxes[:, 1] - half_h
    x2 = boxes[:, 0] + half_w
    y2 = boxes[:, 1] + half_h

    order = confs.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        ious = _iou(x1[i], y1[i], x2[i], y2[i], x1[order[1:]], y1[order[1:]], x2[order[1:]], y2[order[1:]])
        rest = order[1:][ious <= iou_thres]
        order = rest

    return [(x1[i], y1[i], x2[i], y2[i], confs[i], cls_ids[i]) for i in keep]
