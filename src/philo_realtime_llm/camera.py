from __future__ import annotations

import base64
from dataclasses import dataclass

import cv2
import numpy as np

from .config import Settings


@dataclass(slots=True)
class CapturedFrame:
    frame: np.ndarray
    preview: np.ndarray
    jpeg_b64: str


class Camera:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._capture = cv2.VideoCapture(settings.camera_index)
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, settings.frame_width)

    def read(self) -> CapturedFrame:
        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise RuntimeError("Unable to read a frame from the webcam.")

        preview = frame.copy()
        ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), self._settings.frame_jpeg_quality],
        )
        if not ok:
            raise RuntimeError("Unable to encode webcam frame as JPEG.")

        jpeg_b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
        return CapturedFrame(frame=frame, preview=preview, jpeg_b64=jpeg_b64)

    def show(self, image: np.ndarray) -> bool:
        cv2.imshow(self._settings.window_name, image)
        key = cv2.waitKey(1) & 0xFF
        return key != ord("q")

    def close(self) -> None:
        self._capture.release()
        cv2.destroyAllWindows()
