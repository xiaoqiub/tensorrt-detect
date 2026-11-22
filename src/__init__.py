"""Real-time object detection toolkit built on TensorRT.

Public surface:

    >>> from src import ScreenGrabber, TrtEngine, preprocess, postprocess
    >>> grabber = ScreenGrabber()
    >>> engine = TrtEngine("yolov8n-320.engine")
    >>> batch, scale, px, py = preprocess(grabber.grab(), engine.input_hw)
    >>> dets = postprocess(engine.infer(batch), scale, px, py)
"""

from .capture import Region, ScreenGrabber, list_monitors
from .detect import Detection, TrtEngine, postprocess, preprocess
from .visualize import draw_boxes, draw_stats

__all__ = [
    "Region",
    "ScreenGrabber",
    "list_monitors",
    "Detection",
    "TrtEngine",
    "preprocess",
    "postprocess",
    "draw_boxes",
    "draw_stats",
]

__version__ = "0.1.0"
