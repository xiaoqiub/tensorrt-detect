"""Minimal end-to-end demo: capture -> infer -> draw -> show.

Run:
    python examples/demo.py path/to/yolov8n-320.engine

Press ESC or Ctrl+C to stop.

The first run needs a TensorRT engine. If you only have an ONNX file, build
one first -- see docs/build-engine.md.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import (  # noqa: E402
    ScreenGrabber,
    TrtEngine,
    draw_boxes,
    draw_stats,
    postprocess,
    preprocess,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("engine", help="path to a .engine file")
    ap.add_argument("--conf", type=float, default=0.35, help="confidence threshold")
    ap.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    ap.add_argument("--frames", type=int, default=0, help="stop after N frames (0 = forever)")
    ap.add_argument("--no-window", action="store_true", help="benchmark only, no imshow")
    args = ap.parse_args()

    if not Path(args.engine).exists():
        print(f"engine not found: {args.engine}", file=sys.stderr)
        print("see docs/build-engine.md for how to produce one", file=sys.stderr)
        return 2

    import pycuda.autoinit  # noqa: F401  must come before TrtEngine
    import pycuda.driver as cuda

    cuda.init()
    print(f"device: {cuda.Device(0).name()}")

    engine = TrtEngine(args.engine)
    print(f"input:  {engine.input_hw}")
    grabber = ScreenGrabber()

    if not args.no_window:
        try:
            import cv2
        except ImportError:
            print("opencv-python not installed; falling back to --no-window", file=sys.stderr)
            args.no_window = True

    n = 0
    t_start = time.perf_counter()
    latencies: list[float] = []

    try:
        while True:
            frame = grabber.grab()
            if frame is None:
                continue

            t0 = time.perf_counter()
            batch, scale, px, py = preprocess(frame, engine.input_hw)
            raw = engine.infer(batch)
            dets = postprocess(raw, scale, px, py, args.conf, args.iou)
            t1 = time.perf_counter()

            latencies.append((t1 - t0) * 1000.0)
            n += 1

            if not args.no_window:
                out = draw_boxes(frame, dets)
                elapsed = t1 - t_start
                fps = n / elapsed if elapsed > 0 else 0.0
                p50 = sorted(latencies)[len(latencies) // 2] if latencies else 0.0
                draw_stats(out, f"{fps:.1f} fps  {p50:.2f} ms  {len(dets)} det")
                cv2.imshow("detect", out)
                if cv2.waitKey(1) & 0xFF == 27:  # ESC
                    break
            elif n % 60 == 0:
                elapsed = t1 - t_start
                print(f"[{n}] {n / elapsed:.1f} fps, {latencies[-1]:.2f} ms, {len(dets)} det")

            if args.frames and n >= args.frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        grabber.close()
        engine.close()
        if not args.no_window:
            cv2.destroyAllWindows()

    if latencies:
        latencies.sort()
        total = time.perf_counter() - t_start
        print()
        print(f"frames    : {n}")
        print(f"wall time : {total:.2f} s")
        print(f"throughput: {n / total:.1f} fps")
        print(f"p50       : {latencies[len(latencies) // 2]:.2f} ms")
        print(f"p95       : {latencies[int(len(latencies) * 0.95)]:.2f} ms")
        print(f"max       : {latencies[-1]:.2f} ms")

    return 0


if __name__ == "__main__":
    sys.exit(main())
