"""Always-on camera: every frame goes to shared memory (`core.feed.Eye("head")`), the newest stays here so a snapshot is
instant. Survives the camera being unplugged."""

from __future__ import annotations

import fcntl
import glob
import logging
import os
import struct
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

from tonypi.core.feed import EyeWriter

log = logging.getLogger(__name__)
SET_CONTROL, POWER_LINE = 0xC008561C, 0x00980918  # VIDIOC_S_CTRL, V4L2_CID_POWER_LINE_FREQUENCY
HEARD_S = 60  # after the start his voice listens too: a camera that is missing from the beginning is told only then


def find_device() -> str | None:
    if dev := os.environ.get("TONYPI_CAMERA"):
        return dev
    # the UVC camera; /dev/video19+ on the Pi 5 are codec devices, not cameras
    by_id = sorted(glob.glob("/dev/v4l/by-id/usb-*-video-index0"))
    if by_id:
        return by_id[0]
    return "/dev/video0" if os.path.exists("/dev/video0") else None


def no_stripes(device: str, mains_hz: int) -> bool:
    """Lamps flicker with the mains, and an exposure that does not last as long as they do leaves stripes in the picture.
    This camera takes 50 Hz for granted whenever it is plugged in."""
    try:
        fd = os.open(device, os.O_RDWR | os.O_NONBLOCK)
        try:
            fcntl.ioctl(fd, SET_CONTROL, struct.pack("Ii", POWER_LINE, {50: 1, 60: 2}[mains_hz]))
        finally:
            os.close(fd)
    except (OSError, KeyError) as e:
        log.info("the camera goes by its own idea of the mains: %r", e)
        return False
    return True


class Camera:
    def __init__(self, width: int = 640, height: int = 480, fps: int | None = None) -> None:
        self.width, self.height, self.fps = width, height, fps or int(os.environ.get("TONYPI_CAMERA_FPS", 30))
        self.eye: EyeWriter | None = None
        self.device: str | None = None
        self._frame = None
        self._t = 0.0
        self._metadata: dict = {}
        self.head_state: Callable[[], dict] = lambda: {}
        self._lock = threading.Lock()
        self._running = False
        self._missing_logged = False
        self.frames = 0
        self.connected: bool | None = None  # None until it opens for the first time, or does not for HEARD_S
        self.on_change: Callable[[bool], None] | None = None  # called when the camera is lost / found again

    def _set_connected(self, ok: bool) -> None:
        prev, self.connected = self.connected, ok
        if ok == prev or (prev is None and ok) or self.on_change is None:  # opening fine at startup is no news
            return
        try:
            self.on_change(ok)
        except Exception:
            log.exception("camera on_change failed")

    def start(self) -> "Camera":
        self._running = True
        self.eye = EyeWriter("head", self.width, self.height)
        threading.Thread(target=self._loop, name="camera", daemon=True).start()
        return self

    def stop(self) -> None:
        self._running = False

    def _open(self):
        import cv2

        self.device = find_device()
        if self.device is None:
            return None
        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        no_stripes(self.device, int(os.environ.get("TONYPI_MAINS_HZ", 60)))
        return cap

    def _loop(self) -> None:
        try:
            import cv2  # noqa: F401
        except ImportError:
            log.error("opencv not installed (uv sync --extra vision): camera disabled")
            return
        cap, failures, began = None, 0, time.monotonic()
        while self._running:
            if cap is None:
                cap = self._open()
                if cap is None:
                    if self.connected or time.monotonic() - began > HEARD_S:
                        self._set_connected(False)  # the device is gone (a reopen that works at once is not a loss)
                    if not self._missing_logged:
                        log.warning("no camera found (is the USB cable seated?); retrying every 3 s")
                        self._missing_logged = True
                    time.sleep(3)
                    continue
                log.info("camera open: %s", self.device)
                self._set_connected(True)
                self._missing_logged, failures = False, 0
            # Never hold a camera/control lock over an exposure or device read. OpenCV supplies
            # dequeue time, not sensor exposure time; conservatively include two frame periods.
            before = self.head_state()
            started = time.monotonic()
            ok, frame = cap.read()
            captured, epoch = time.monotonic(), time.time()
            after = self.head_state()
            if not ok:
                failures += 1
                if failures > 10:
                    log.warning("camera stopped delivering frames; reopening")
                    cap.release()
                    cap = None
                    with self._lock:
                        self._frame = None
                time.sleep(0.1)
                continue
            failures = 0
            moving = (before.get("head_moving", False) or after.get("head_moving", False)
                      or before.get("head_revision") != after.get("head_revision")
                      or started - 2 / self.fps < after.get("head_settled_at", 0))
            metadata = {"captured_monotonic_s": captured, "captured_epoch_s": epoch,
                        "capture_started_monotonic_s": started, "head_moving": moving,
                        "head_deg": dict(after.get("head_deg", {})),
                        "head_pose_known": after.get("head_pose_known", False),
                        "head_pose_basis": "commanded target; not encoder feedback",
                        "head_revision": after.get("head_revision"),
                        "timestamp_basis": "UVC dequeue UTC; exposure precedes dequeue",
                        "capture_uncertainty_s": round(captured - started + 2 / self.fps, 4)}
            with self._lock:
                self._frame, self._t, self._metadata = frame, captured, metadata
            self.frames += 1
            if self.eye is not None:
                self.eye.write(frame, epoch, metadata)
        if cap is not None:
            cap.release()

    def newest(self, max_age: float = 1.0) -> SimpleNamespace | None:
        """The newest frame (.bgr, .mono = when it was captured, .meta), or None when there is none that young."""
        with self._lock:
            if self._frame is None or time.monotonic() - self._t > max_age:
                return None
            return SimpleNamespace(bgr=self._frame, mono=self._t, meta=self._metadata)

    def jpeg(self, quality: int = 85, max_age: float = 2.0,
             newer_than: float | None = None) -> tuple[bytes, dict] | None:
        """Encode a reference to the latest published frame; freshness is a filter, never a wait."""
        import cv2

        with self._lock:
            if (self._frame is None or time.monotonic() - self._t > max_age
                    or (newer_than is not None and self._t <= newer_than)):
                return None
            frame, metadata = self._frame, dict(self._metadata)
        # The capture loop replaces frames rather than mutating them. Encoding cannot block capture/head.
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return (buf.tobytes(), metadata) if ok else None

    def snapshot(self, path: Path, quality: int = 85, newer_than: float | None = None) -> dict | None:
        """Write the latest frame atomically with metadata belonging to that exact frame."""
        got = self.jpeg(quality, newer_than=newer_than)
        if got is None:
            return None
        data, metadata = got
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
        return {**metadata, "frame_age_s": time.monotonic() - metadata["captured_monotonic_s"]}

    def status(self) -> dict:
        with self._lock:
            age = None if self._frame is None else round(time.monotonic() - self._t, 2)
        return {"ok": age is not None and age < 2.0, "device": self.device, "frame_age_s": age,
                "width": self.width, "height": self.height}
