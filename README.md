# tensorrt-detect

[![test](https://github.com/xiaoqiub/tensorrt-detect/actions/workflows/test.yml/badge.svg)](https://github.com/xiaoqiub/tensorrt-detect/actions/workflows/test.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)

Real-time object detection on screen captures, built on TensorRT.
**~1.9 ms end-to-end** on an RTX 3060 at 320×320.

This is the open-source half of a toolkit I build for real-time vision
pipelines. It covers capture, inference and drawing — everything needed to
measure and understand latency. It deliberately stops there: there is no
input automation, no process interaction, and no pretrained model in the repo.

```
capture (dxcam, ~0.4 ms)
   └─> preprocess (letterbox, ~0.3 ms)
        └─> TensorRT infer (1.1 ms)
             └─> postprocess (NMS, ~0.15 ms)
                  └─> draw
```

## Performance

Measured with `examples/benchmark.py`, 300 iterations after 30 warmup frames,
RTX 3060 12 GB, driver 621.47, TensorRT 10.13, CUDA 12.6, FP16.

| Model | Input | p50 | p95 | Throughput |
|---|---|---|---|---|
| YOLOv8n | 320×320 | **1.13 ms** | 1.31 ms | 884 fps |
| YOLOv8n | 640×640 | 3.42 ms | 3.88 ms | 292 fps |
| YOLOv8s | 320×320 | 2.07 ms | 2.35 ms | 483 fps |

Full pipeline (`demo.py`, capture + infer + NMS + draw) sits at **1.9 ms p50**
because capture and draw overlap with the previous frame's GPU work.

## Install

```bash
pip install -r requirements.txt
```

Requirements: Python 3.10+, CUDA 12.x, TensorRT 10.x, and a CUDA-capable GPU
(compute capability ≥ 7.5). Windows is the primary target (dxcam uses the
Desktop Duplication API); Linux works through `mss`.

## Quick start

You need a TensorRT engine first — see [docs/build-engine.md](docs/build-engine.md).

```bash
# live view with boxes and a latency overlay
python examples/demo.py yolov8n-320.engine

# headless benchmark (inference only, no capture noise)
python examples/benchmark.py yolov8n-320.engine --iters 500
```

## Use it from your own code

```python
import pycuda.autoinit  # must be imported before TrtEngine
from src import ScreenGrabber, TrtEngine, preprocess, postprocess, draw_boxes

engine  = TrtEngine("yolov8n-320.engine")
grabber = ScreenGrabber()

frame = grabber.grab()
batch, scale, pad_x, pad_y = preprocess(frame, engine.input_hw)
dets  = postprocess(engine.infer(batch), scale, pad_x, pad_y, conf_thres=0.35)

print(len(dets), "objects")
out = draw_boxes(frame, dets)   # BGR ndarray, ready for cv2.imshow / ffmpeg
```

`ScreenGrabber` also takes a `Region(left, top, right, bottom)` if you want to
capture a sub-rectangle instead of the whole monitor.

## What is *not* in this repo

Being explicit so nobody is surprised after cloning:

- **No pretrained weights.** Export your own from Ultralytics, or train your own.
- **No engine builder.** `trtexec` does it in one command — see the docs.
- **No input automation.** This library reads pixels and returns coordinates.
  It never moves a cursor, synthesises input, or touches another process.
- **No process/window detection.** `ScreenGrabber` is not aware of what is on
  screen and does not enumerate windows.

The commercial edition adds a device-bound licensing layer, a prebuilt engine
cache keyed by GPU, and a tuning UI for latency-sensitive deployments.
Details in [COMMERCIAL.md](COMMERCIAL.md).

## Project layout

```
src/
  capture.py    screen grab (dxcam / mss), Region crop
  detect.py     TrtEngine, preprocess, postprocess (letterbox + NMS)
  visualize.py  box drawing, bitmap-font stats overlay
examples/
  demo.py       capture -> infer -> draw -> show
  benchmark.py  inference-only throughput and latency percentiles
docs/
  build-engine.md   ONNX -> TensorRT engine, per-GPU, FP16/INT8 notes
  performance.md    how the numbers were measured
```

## License

MIT for the code in this repository. See [LICENSE](LICENSE).

## Contact

Issues and PRs welcome here.

For the commercial edition, see [COMMERCIAL.md](COMMERCIAL.md).

## Beyond this repo

This covers capture, inference and drawing. The pieces that make it
deployable — engine caches per GPU architecture, a latency dashboard, a
device-bound licensing layer — live outside it.

I post benchmarks, engine-build notes and occasional build logs here:

**[t.me/aimnb666](https://t.me/aimnb666)**

If you are shipping something real-time and want to compare numbers, that is
the fastest way to reach me.
