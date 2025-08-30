"""
CameraWorker — threaded camera capture, recognition, recording, and event logging.
Each worker runs in its own QThread to keep the GUI responsive.

Signals:
  - frame_signal(camera_id, frame_bgr, recognized_names)
  - started_recording(camera_id, path)
  - stopped_recording(camera_id, path)
  - appearance_signal(camera_id, person)
"""

from __future__ import annotations
import cv2
from PySide6.QtCore import QObject, Signal, Slot
from recognition import FaceDatabase, should_record
from recorder import Recorder
from utils import append_event, ts
from motion import MotionDetector   # <- NEW

class CameraWorker(QObject):
    frame_signal = Signal(str, object, list)  # camera_id, frame (BGR), recognized list[str]
    started_recording = Signal(str, str)      # camera_id, path
    stopped_recording = Signal(str, str)      # camera_id, path
    appearance_signal = Signal(str, str)      # camera_id, person

    def __init__(self, camera_id: str, source, facedb: FaceDatabase,
                 log_file: str, output_dir: str, mode: str, ignore_list: list[str]):
        super().__init__()
        self.camera_id = camera_id
        self.source = source
        self.cap = None
        self.facedb = facedb
        self.recorder = Recorder(output_dir, camera_id)
        self.log_file = log_file
        self.mode = mode
        self.ignore_list = ignore_list
        self.running = False
        self._last_seen = set()  # to throttle appearance pings
        self.motion = MotionDetector(min_area=500)  # <- NEW

    @Slot()
    def run(self):
        self.running = True
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            append_event(self.log_file, self.camera_id,
                         "camera_open_failed", None, str(self.source))
            return

        # try to infer fps
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 20.0
        if fps and fps > 0:
            self.recorder.fps = float(fps)

        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                break

            # Motion detection (gray scale)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            motion_detected = self.motion.detect(gray)

            recogs = []
            names = []
            if motion_detected:
                recogs = self.facedb.recognize(frame)
                names = [r.name for r in recogs]

                # Signal new appearances once when a person enters frame
                for n in names:
                    if n not in self._last_seen and n != "":
                        self.appearance_signal.emit(self.camera_id, n)
                        append_event(self.log_file, self.camera_id,
                                     "appearance", n)
                self._last_seen = set(names)

            # Recording policy
            if motion_detected and should_record(self.mode, names, self.ignore_list):
                if not self.recorder.is_recording():
                    self.recorder.start(frame.shape)
                    append_event(self.log_file, self.camera_id,
                                 "record_start", ",".join(names))
                    self.started_recording.emit(self.camera_id, str(self.recorder.current_path))
                self.recorder.write(frame)
            else:
                if self.recorder.is_recording():
                    path = self.recorder.stop()
                    append_event(self.log_file, self.camera_id,
                                 "record_stop", None, str(path))
                    self.stopped_recording.emit(self.camera_id, str(path))

            # Emit frame to GUI (even if no motion, so user sees live feed)
            self.frame_signal.emit(self.camera_id, frame, names)

        # Cleanup
        if self.recorder.is_recording():
            path = self.recorder.stop()
            self.stopped_recording.emit(self.camera_id, str(path))
        if self.cap:
            self.cap.release()

    def stop(self):
        self.running = False
