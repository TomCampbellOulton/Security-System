from __future__ import annotations
import cv2
from pathlib import Path
from utils import ensure_dir, ts


class Recorder:
    def __init__(self, output_dir: str, camera_id: str, fps: float = 20.0):
        self.output_dir = ensure_dir(Path(output_dir)/camera_id)
        self.camera_id = camera_id
        self.fps = fps
        self.writer = None
        self.current_path = None


    def start(self, frame_shape):
        if self.writer is not None:
            return
        h, w = frame_shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        filename = f"{ts()}_{self.camera_id}.mp4"
        out_path = self.output_dir / filename
        self.writer = cv2.VideoWriter(str(out_path), fourcc, self.fps, (w, h))
        self.current_path = out_path


    def write(self, frame):
        if self.writer is not None:
            self.writer.write(frame)


    def stop(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            path = self.current_path
            self.current_path = None
            return path
        return None


    def is_recording(self) -> bool:
        return self.writer is not None
