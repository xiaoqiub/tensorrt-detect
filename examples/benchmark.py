"""Throughput benchmark with no window and no capture noise.

Feeds the engine the same synthetic frame repeatedly so the number you see is
inference cost alone -- useful when comparing engine builds, not the whole
capture->draw pipeline (examples/demo.py measures that).

    python examples/benchmark.py model.engine --iters 500
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import TrtEngine, postprocess  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("engine")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=30)
    args = ap.parse_args()

    if not Path(args.engine).exists():
        print(f"engine not found: {args.engine}", file=sys.stderr)
        return 2

    import pycuda.autoinit  # noqa: F401
    import pycuda.driver as cuda

    cuda.init()
    dev = cuda.Device(0)
    print(f"device    : {dev.name()}")
    print(f"compute   : {dev.compute_capability()}")

    engine = TrtEngine(args.engine)
    h, w = engine.input_hw
    batch = np.random.rand(1, 3, h, w).astype(np.float32)

    print(f"input     : {h}x{w}")
    print(f"warmup    : {args.warmup} iters")
    for _ in range(args.warmup):
        engine.infer(batch)

    print(f"measure   : {args.iters} iters")
    times: list[float] = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        engine.infer(batch)
        times.append((time.perf_counter() - t0) * 1000.0)

    times.sort()
    p50 = statistics.median(times)
    p95 = times[int(len(times) * 0.95)]
    p99 = times[int(len(times) * 0.99)]

    print()
    print(f"p50       : {p50:.3f} ms   ({1000 / p50:.0f} fps)")
    print(f"p95       : {p95:.3f} ms")
    print(f"p99       : {p99:.3f} ms")
    print(f"min / max : {times[0]:.3f} / {times[-1]:.3f} ms")

    # postprocess cost is worth separating: it runs on CPU and is often the
    # bottleneck once inference drops below ~2 ms.
    raw = engine.infer(batch)
    t0 = time.perf_counter()
    for _ in range(args.iters):
        postprocess(raw, 1.0, 0, 0)
    pp = (time.perf_counter() - t0) * 1000.0 / args.iters
    print()
    print(f"postproc  : {pp:.3f} ms/frame (CPU, NMS only)")

    engine.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
