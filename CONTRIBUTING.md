# Contributing

Two things are worth saying up front, because they explain most of the
design decisions you will see here.

## 1. The tests must run without a GPU

`tests/test_math.py` imports only numpy. It covers the parts that are
actually bug-prone — letterbox geometry, the 114 grey fill, coordinate
mapping back to source pixels, IoU suppression, out-of-frame clamping — and
none of that needs CUDA.

If a change requires TensorRT to test, it needs a decision about where the
boundary goes, not a CI runner with a GPU. Prefer extracting the pure part.

CI runs the suite on Python 3.10, 3.11 and 3.12 on stock Ubuntu runners.

## 2. Numbers in the README must be reproducible

The performance table is not a marketing claim; `docs/performance.md`
records the exact rig, the warmup count, the iteration count, and what was
deliberately excluded. If you change the hot path, either:

- re-measure and update the table **and** the methodology note, or
- leave both alone and say so in the PR.

Half-updated numbers are worse than no numbers — the next reader cannot tell
which half moved.

## What is in scope

- Capture backends (another way to get a frame cheaply)
- Preprocessing variants (different letterbox strategies, colour orders)
- Postprocessing (alternative NMS, batched decode)
- Honest benchmarks on hardware not in the table
- Bug reports with a minimal reproduction

## What is out of scope

This is deliberate, not an oversight:

- **Input automation.** The library reads pixels and returns coordinates. It
  does not move a cursor, synthesise input, or interact with other processes.
- **Process or window enumeration.** `ScreenGrabber` is not aware of what is
  on screen.
- **Bundled pretrained weights.** Export your own; `docs/build-engine.md`
  shows how.
- **Engine builders.** `trtexec` does this in one command and is better
  maintained than anything I would write.

PRs adding any of the above will be closed with a pointer to this section.

## Submitting

1. Open an issue first for anything non-trivial — it saves you writing code
   that gets declined.
2. Keep PRs to one concern.
3. If you touch the hot path, include a `benchmark.py` run before and after,
   with the GPU named.

## Reporting a bug

Include:

```
GPU + driver:
CUDA / TensorRT version:
Python version:
engine input shape:
what you ran:
what you expected:
what happened:
```

If it is an accuracy problem, paste the `trtexec --verbose` header — the
tensor names and shapes answer half of these before anyone reads the code.
