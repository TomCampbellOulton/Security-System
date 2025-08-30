import sys
import yaml
from pathlib import Path
import cv2
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QFileDialog, QCheckBox, QListWidget, QMessageBox
)
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtCore import QThread, Qt

from recognition import FaceDatabase
from camera_worker import CameraWorker
from utils import ts


class CameraWidget(QWidget):
    """Small widget showing live video + overlay for one camera."""
    def __init__(self, camera_id: str):
        super().__init__()
        self.camera_id = camera_id
        self.layout = QVBoxLayout(self)
        self.label = QLabel("No feed")
        self.label.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.label)

    def update_frame(self, frame_bgr, names):
        # Draw overlays on a copy
        display = frame_bgr.copy()

        # Convert to RGB for Qt
        frame_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)

        # Convert to QImage
        h, w, ch = frame_rgb.shape
        bytes_per_line = ch * w
        qimg = QImage(frame_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)

        # Scale to widget
        pixmap = QPixmap.fromImage(qimg).scaled(
            400, 300, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.label.setPixmap(pixmap)


class MainWindow(QWidget):
    def __init__(self, config_file="config.yaml"):
        super().__init__()
        self.setWindowTitle("Offline Security System")

        self.facedb = FaceDatabase()
        self.log_file = "events.csv"
        self.output_dir = Path("recordings")
        self.output_dir.mkdir(exist_ok=True)

        self.workers = {}
        self.threads = {}
        self.cam_widgets = {}

        self.layout = QHBoxLayout(self)

        # Left panel (controls)
        left_layout = QVBoxLayout()

        self.add_cam_btn = QPushButton("Add Camera")
        self.add_cam_btn.clicked.connect(self.add_camera)
        left_layout.addWidget(self.add_cam_btn)

        self.start_btn = QPushButton("Start")
        self.start_btn.clicked.connect(self.start_all)
        left_layout.addWidget(self.start_btn)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop_all)
        left_layout.addWidget(self.stop_btn)

        # Recording policy checkboxes
        self.record_all = QCheckBox("Record all")
        self.record_unrec = QCheckBox("Record unrecognized only")
        self.record_ignore = QCheckBox("Ignore selected people")
        self.record_all.setChecked(True)
        left_layout.addWidget(self.record_all)
        left_layout.addWidget(self.record_unrec)
        left_layout.addWidget(self.record_ignore)

        # Motion detection toggle
        self.motion_checkbox = QCheckBox("Enable motion detection")
        self.motion_checkbox.setChecked(True)
        left_layout.addWidget(self.motion_checkbox)

        # Ignore list widget
        left_layout.addWidget(QLabel("Ignore list"))
        self.ignore_list = QListWidget()
        left_layout.addWidget(self.ignore_list)

        self.layout.addLayout(left_layout)

        # Right panel (video feeds)
        self.right_layout = QVBoxLayout()
        self.layout.addLayout(self.right_layout)

        # Load config
        self.cameras_cfg = {}
        if Path(config_file).exists():
            with open(config_file) as f:
                self.cameras_cfg = yaml.safe_load(f) or {}

    def add_camera(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Select Video File")
        if fname:
            cam_id = f"file-{ts()}"
            self.cameras_cfg[cam_id] = {"source": fname}
            QMessageBox.information(self, "Camera Added", f"Added {fname}")

    def start_all(self):
        mode = "all"
        if self.record_unrec.isChecked():
            mode = "unrecognized"
        elif self.record_ignore.isChecked():
            mode = "ignore"

        ignore_list = [self.ignore_list.item(i).text() for i in range(self.ignore_list.count())]

        for cam_id, cfg in self.cameras_cfg.items():
            if cam_id in self.workers:
                continue

            # Create video widget
            cam_widget = CameraWidget(cam_id)
            self.right_layout.addWidget(cam_widget)
            self.cam_widgets[cam_id] = cam_widget

            thread = QThread()
            worker = CameraWorker(
                cam_id,
                cfg["source"],
                self.facedb,
                log_file=self.log_file,
                output_dir=str(self.output_dir),
                mode=mode,
                ignore_list=ignore_list,
                use_motion=self.motion_checkbox.isChecked()
            )
            worker.moveToThread(thread)

            # Connect worker signals
            worker.frame_signal.connect(
                lambda cam_id=cam_id, f=None, names=None:
                    self.update_display(cam_id, f, names),
                Qt.QueuedConnection
            )

            thread.started.connect(worker.run)
            thread.finished.connect(thread.deleteLater)

            self.workers[cam_id] = worker
            self.threads[cam_id] = thread

            thread.start()

    def update_display(self, cam_id, frame, names):
        if cam_id in self.cam_widgets:
            self.cam_widgets[cam_id].update_frame(frame, names)

    def stop_all(self):
        for cam_id, worker in self.workers.items():
            worker.stop()
        self.workers.clear()
        self.threads.clear()
        # Clear video feeds
        for w in self.cam_widgets.values():
            w.label.setText("Stopped")
        self.cam_widgets.clear()


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
