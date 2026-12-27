# Commercial edition

The code in this repository is the capture + inference + drawing half of a
real-time detection pipeline. It is complete and MIT-licensed; nothing is
crippled.

The commercial edition is for deployments that need the operational layer
around it. It is a separate private tree, not a paid unlock of code you can
already see here.

## What it adds

### Device-bound licensing

An AES-256-GCM sealed record bound to a machine fingerprint derived from
GPU UUID + board serial + volume serial. The verification runs inside a
NativeAOT native DLL — the Python layer only marshals calls into it, so
editing the Python source does not bypass the check (measured: two independent
integrity pins, both fail closed).

Ships with: offline 72-hour grace window, clock-rollback detection, per-device
token issuance, and a server-side admin console for issuing / renewing /
revoking.

### Prebuilt engine cache

Engines for common architectures (sm_86 / sm_89 / sm_120) cross-tested against
the TensorRT versions that actually ship with current drivers. Removes the
20–120 s first-run compile and the "works on my machine" class of build
failures.

### Tuning UI

A latency dashboard: per-stage timing breakdown, p50/p95/p99 over a rolling
window, and A/B compare between two engine builds on the same capture stream.

### Deployment tooling

Windows installer with per-GPU first-run setup, headless service mode,
crash-report collection, and an update channel.

## What it does NOT add

- No input automation (no cursor movement, no synthesised input)
- No process enumeration or window targeting
- No anti-cheat interaction
- No pretrained weights (licensing only)

If what you want is one of those, this is not the right product and I would
rather say so than sell it to you.

## Pricing

| Tier | Includes | Price |
|---|---|---|
| **Basic** | Licensing SDK + prebuilt engines | $250 |
| **Pro** | + tuning UI + deployment tooling | $550 |
| **OEM** | + white-label + custom model integration | $1,200 |

Perpetual, single-organisation licence. Source included at Pro and above.

## Contact

**[t.me/aimnb666](https://t.me/aimnb666)**

That channel carries build logs, latency comparisons and answers to "which
engine config for which GPU" — the questions that come up before anyone is
ready to buy anything. Ask there first.

Bring your use case — the first question I ask is what pipeline you are
building, because half the time the answer is "you don't need this, use
`trtexec` and `examples/benchmark.py`".
