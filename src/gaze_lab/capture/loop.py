"""Bounded synchronous reads with short event polling, not long UI sleeps."""
from time import monotonic

import cv2


class CaptureCancelled(Exception):
    pass


def check_exit(key: int) -> None:
    if key & 0xff in (27, ord('q'), ord('Q')):
        raise CaptureCancelled()


def capture_for(camera, duration_ms: int, on_frame, *, clock=monotonic, poll_key=None) -> None:
    if duration_ms < 0:
        raise ValueError('duration must be nonnegative')
    poll_key = poll_key or (lambda: cv2.waitKey(1))
    deadline = clock() + duration_ms/1000
    while clock() < deadline:
        timestamp, frame = camera.read()
        if clock() < deadline:
            on_frame(timestamp, frame)
        check_exit(poll_key())
