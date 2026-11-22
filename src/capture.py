"""Screen capture with an optional ROI crop.

Uses dxcam on Windows (Desktop Duplication API, ~0.5 ms per frame at 1080p).
Falls back to mss on other platforms so the demo runs anywhere.

The module is intentionally action-free: it hands you a BGR numpy frame and
nothing else. What you do with the frame is up to you.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class Region:
    """A rectangle in screen coordinates."""

    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.left, self.top, self.right, self.bottom)


class ScreenGrabber:
    """Grabs frames from the primary monitor (or a sub-region of it).

    Args:
        region: crop rectangle, or None for the full monitor
        target_fps: dxcam's internal pacing; 0 means "as fast as possible"
        device_idx: which monitor to capture (0 = primary)

    Example:
        >>> g = ScreenGrabber()
        >>> frame = g.grab()          # np.ndarray (H, W, 3), BGR
        >>> print(frame.shape)
    """

    def __init__(
        self,
        region: Optional[Region] = None,
        target_fps: int = 0,
        device_idx: int = 0,
    ) -> None:
        self.region = region
        self._target_fps = target_fps
        self._device_idx = device_idx
        self._impl = None
        self._open()

    def _open(self) -> None:
        if sys.platform == "win32":
            try:
                import dxcam

                self._impl = dxcam.create(
                    device_idx=self._device_idx, output_color="BGR"
                )
                if target_fps_set := self._target_fps:
                    self._impl.start(target_fps=target_fps_set, video_mode=True)
                return
            except Exception:
                # dxcam needs Windows 8+ and a DXGI-capable adapter; fall through
                pass

        try:
            import mss

            self._impl = mss.mss()
        except Exception as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "no screen-capture backend available: install dxcam (Windows) "
                "or mss (cross-platform)"
            ) from exc

    def grab(self) -> Optional[np.ndarray]:
        """Return one BGR frame, or None if nothing new is available.

        dxcam in video mode returns None when no new frame arrived since the
        last call; callers should treat that as "try again", not as an error.
        """
        if hasattr(self._impl, "get_latest_frame"):
            if self._target_fps:
                return self._impl.get_latest_frame()
            frame = self._impl.grab(region=self.region.as_tuple() if self.region else None)
            return frame

        # mss path
        monitor = (
            {
                "left": self.region.left,
                "top": self.region.top,
                "width": self.region.width,
                "height": self.region.height,
            }
            if self.region
            else self._impl.monitors[self._device_idx + 1]
        )
        shot = self._impl.grab(monitor)
        return np.asarray(shot)[:, :, :3]

    def close(self) -> None:
        if hasattr(self._impl, "stop"):
            try:
                self._impl.stop()
            except Exception:
                pass
        if hasattr(self._impl, "close"):
            try:
                self._impl.close()
            except Exception:
                pass
        self._impl = None

    def __enter__(self) -> "ScreenGrabber":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def list_monitors() -> list[dict]:
    """Return monitor geometry. Useful for picking a Region."""
    try:
        import mss

        with mss.mss() as s:
            # index 0 is the union of all monitors; skip it
            return list(s.monitors[1:])
    except Exception:
        return []
