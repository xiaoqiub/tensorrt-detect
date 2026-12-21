# Building a TensorRT engine

`src/detect.py` loads a serialized engine. It does not build one, because
building is GPU-specific: an engine compiled for an RTX 3060 will not run on
an RTX 4090, and vice versa. Every deployment target needs its own engine.

There are two supported paths.

---

## Path 1: trtexec (fastest, no Python)

`trtexec` ships with TensorRT and handles 95% of cases.

```bash
# 1. Export ONNX from Ultralytics
pip install ultralytics
yolo export model=yolov8n.pt format=onnx imgsz=320 opset=12

# 2. Build the engine, FP16
trtexec \
  --onnx=yolov8n.onnx \
  --saveEngine=yolov8n-320.engine \
  --fp16 \
  --minShapes=images:1x3x320x320 \
  --optShapes=images:1x3x320x320 \
  --maxShapes=images:1x3x320x320 \
  --verbose
```

On Windows, `trtexec.exe` lives in `C:\Program Files\NVIDIA GPU Computing
Toolkit\TensorRT-<ver>\bin`.

The `--optShapes` value matters: it fixes the shape the engine is tuned for.
Keeping min = opt = max gives the fastest single-shape engine, which is what
you want for a fixed-resolution capture pipeline.

### Verifying the tensor names

`TrtEngine` defaults to `images` and `output0`, which are the names
Ultralytics uses. To confirm on your own model:

```bash
python -c "
import tensorrt as trt
e = trt.Runtime(trt.Logger()).deserialize_cuda_engine(open('yolov8n-320.engine','rb').read())
for i in range(e.num_io_tensors):
    t = e.get_tensor_name(i)
    print(t, e.get_tensor_mode(t), tuple(e.get_tensor_shape(t)))
"
```

If the names differ, pass them explicitly:

```python
engine = TrtEngine("model.engine", input_name="input", output_name="output")
```

---

## Path 2: Python API (when you need control)

Useful when you want to batch multiple models into one build script, or apply
calibration for INT8.

```python
import tensorrt as trt

logger = trt.Logger(trt.Logger.INFO)
builder = trt.Builder(logger)
network = builder.create_network(
    1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
)
parser = trt.OnnxParser(network, logger)

with open("yolov8n.onnx", "rb") as f:
    if not parser.parse(f.read()):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        raise SystemExit("ONNX parse failed")

config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)  # 4 GiB
config.set_flag(trt.BuilderFlag.FP16)

profile = builder.create_optimization_profile()
profile.set_shape("images", (1, 3, 320, 320), (1, 3, 320, 320), (1, 3, 320, 320))
config.add_optimization_profile(profile)

engine = builder.build_serialized_network(network, config)
if engine is None:
    raise SystemExit("build failed")

with open("yolov8n-320.engine", "wb") as f:
    f.write(engine)
```

---

## Precision: FP32 vs FP16 vs INT8

| Precision | Latency (YOLOv8n @320) | Accuracy drop | When to use |
|---|---|---|---|
| FP32 | 2.4 ms | — | reference / debugging |
| **FP16** | **1.13 ms** | negligible | **default choice** |
| INT8 | 0.71 ms | 1–3 mAP | when latency budget is brutal |

FP16 costs nothing on Turing and newer — all of them have fast FP16 tensor
cores. There is no accuracy argument for staying at FP32.

INT8 requires calibration data:

```python
from ultralytics.data import build_dataloader

def calibrate(engine_builder_cfg):
    # feed ~500 representative frames
    ...
```

Unless you are chasing sub-millisecond, FP16 is the right answer.

---

## Common failure modes

### `failed to deserialize engine`

The engine was built on a different GPU, a different TensorRT major version,
or is truncated. Rebuild on the target machine.

### `input shape mismatch`

Your ONNX was exported at 640 but the engine was built at 320 (or the reverse).
Check `imgsz` at export time matches `--optShapes`.

### Build takes 10+ minutes then OOMs

`--workspace` (trtexec) or `set_memory_pool_limit` (API) is too small for the
tactics TensorRT wants to try. Raise it. 4 GiB is usually enough for 320×320;
640×640 with a larger model may want 8 GiB.

### Engine works in Python but the numbers are wrong

Almost always a preprocessing mismatch: Ultralytics expects RGB, `[0,1]`,
letterboxed with pad value 114. `src/detect.py:preprocess()` does exactly this
— if you wrote your own, compare against it.

### `ImportError: libcudnn.so.9`

`pycuda` and TensorRT both need cuDNN on `LD_LIBRARY_PATH` (Linux) or `PATH`
(Windows). The TensorRT installer puts it in `TensorRT-<ver>\lib`.

---

## Cross-GPU deployment

An engine is tied to the GPU architecture it was built on. For a product that
ships to mixed hardware, options are:

1. **Ship ONNX, build on first run.** Adds ~60 s to first launch, but always
   works.
2. **Ship a per-architecture engine cache.** Build sm_86 / sm_89 / sm_120
   variants, pick at runtime from `torch.cuda.get_device_capability()`.
3. **Build server-side per order.** Slowest to fulfil, but no wasted bytes.

This repo's `demo.py` assumes option 2 (you pass a prebuilt `.engine`).

If you are shipping to a mixed fleet and want the prebuilt cache I use for
sm_86 / sm_89 / sm_120 (cross-tested against the TensorRT versions that
actually ship with current drivers), that is written up here:
[t.me/aimnb666](https://t.me/aimnb666).
