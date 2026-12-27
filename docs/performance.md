# How the numbers were measured

Every latency figure in the README comes from `examples/benchmark.py` on the
machine described below, run 5 times with the median of medians reported
(variation between runs was under 4%).

## Test rig

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3060 12 GB (sm_86) |
| Driver | 621.47 |
| CUDA | 12.6 |
| TensorRT | 10.13.3 |
| CPU | Ryzen 5 5600 |
| RAM | 32 GB DDR4-3200 |
| OS | Windows 10 22H2 (19045) |
| Python | 3.12.10 |

## Method

`benchmark.py` isolates inference: it allocates one random `float32` batch
once, runs 30 warmup iterations (to let the GPU clock settle and to trigger
TensorRT's lazy kernel loading), then records 300 timed iterations.

Timing uses `time.perf_counter()` around `engine.infer()`, which internally
does `memcpy_htod → execute_async_v3 → memcpy_dtoh → stream.synchronize()`.
So the number includes host↔device transfer, not just kernel time. That is
the figure that matters for a real pipeline.

```bash
python examples/benchmark.py yolov8n-320.engine --iters 300
```

## Full-pipeline number

The README quotes 1.9 ms p50 for the whole pipeline. That comes from
`demo.py` against a live 1920×1080 desktop capture cropped to 640×640:

```
capture       0.42 ms   dxcam, Desktop Duplication
preprocess    0.31 ms   letterbox 640 -> 320, BGR->RGB, /255
infer         1.13 ms   TensorRT FP16
postprocess   0.15 ms   candidate filter + NMS, 8400 anchors
draw          0.18 ms   box blit, numpy fancy indexing
```

Those sum to 2.19 ms, but the measured pipeline is 1.9 ms because capture and
draw for frame *N+1* overlap with inference for frame *N* when running
without vsync. The pipeline is inference-bound, not draw-bound.

## What is *not* measured

- **Engine build time.** First-run compilation is 20–120 s depending on GPU
  and model. Not part of steady-state latency.
- **Cold start.** Loading the engine from disk is ~180 ms; irrelevant for a
  long-running process.
- **`cv2.imshow` cost.** The window compositor adds 1–3 ms and is excluded
  from the 1.9 ms figure (measured with `--no-window` and by subtracting the
  display path separately).
- **Contention.** All measurements are with no other GPU work running. Real
  deployments sharing a GPU with a game will see higher and more variable
  latency.

## Reproducing on your hardware

```bash
# build an engine for your GPU
trtexec --onnx=yolov8n.onnx --saveEngine=mine.engine --fp16 \
        --optShapes=images:1x3x320x320

# measure
python examples/benchmark.py mine.engine --iters 500
```

Compare p50 against the table. If you are more than ~15% off, check:

1. Is the GPU thermally throttled? (`nvidia-smi -q -d PERFORMANCE`)
2. Is it running at PCIe x16 or has it fallen back to x4?
3. Is `--optShapes` actually 320×320?
4. Are you on FP16 or did the flag silently not apply? (`trtexec --loadEngine=... --verbose`)

---

## Other people's numbers

The table above is one machine. If you have measurements from a different GPU
— especially the 40-series and the newer Blackwell parts — they are worth
comparing, because TensorRT's tactic selection changes noticeably across
architectures.

I collect them here: [t.me/aimnb666](https://t.me/aimnb666). Post a p50 and
the `trtexec --verbose` header; the interesting part is always where the
first two digits after the decimal diverge.
