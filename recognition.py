"""
recognition.py — Face detection + recognition utilities.

Encapsulates:
- loading a face database of known embeddings
- detecting faces in frames
- recognizing who is present
- returning structured results for the GUI/worker
"""

import os
import cv2
import face_recognition
import numpy as np
from dataclasses import dataclass
from typing import List


@dataclass
class RecognitionResult:
    name: str
    location: tuple  # (top, right, bottom, left)
    distance: float


class FaceDatabase:
    def __init__(self, encodings_dir: str = "encodings"):
        """
        :param encodings_dir: directory where known faces are stored as .npy
        """
        self.encodings_dir = encodings_dir
        self.known_encodings = []
        self.known_names = []
        self.load_known()

    def load_known(self):
        """Load all saved encodings from encodings_dir."""
        self.known_encodings.clear()
        self.known_names.clear()

        if not os.path.isdir(self.encodings_dir):
            os.makedirs(self.encodings_dir, exist_ok=True)
            return

        for fname in os.listdir(self.encodings_dir):
            if fname.endswith(".npy"):
                path = os.path.join(self.encodings_dir, fname)
                enc = np.load(path)
                name = os.path.splitext(fname)[0]
                self.known_encodings.append(enc)
                self.known_names.append(name)

    def add_face(self, image_path: str, name: str):
        """Add a new face from an image and save encoding."""
        img = face_recognition.load_image_file(image_path)
        encs = face_recognition.face_encodings(img)
        if not encs:
            raise ValueError("No face found in image")
        enc = encs[0]
        np.save(os.path.join(self.encodings_dir, f"{name}.npy"), enc)
        self.known_encodings.append(enc)
        self.known_names.append(name)

    def recognize(self, frame) -> List[RecognitionResult]:
        """
        Recognize faces in a given frame.

        :param frame: BGR image (from OpenCV)
        :return: list of RecognitionResult
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(rgb, model="hog")
        encs = face_recognition.face_encodings(rgb, boxes)

        results = []
        for enc, loc in zip(encs, boxes):
            if self.known_encodings:
                dists = face_recognition.face_distance(self.known_encodings, enc)
                idx = np.argmin(dists)
                dist = dists[idx]
                if dist < 0.45:  # threshold
                    name = self.known_names[idx]
                else:
                    name = "Unknown"
            else:
                name = "Unknown"
                dist = 1.0

            results.append(RecognitionResult(name=name, location=loc, distance=dist))
        return results
    
def should_record(name: str, mode: str, ignore_list: list[str]) -> bool:
    """
    Decide if a given face name should trigger recording.

    :param name: recognized person's name ("Unknown" if not matched)
    :param mode: "all", "unrecognized", or "ignore"
    :param ignore_list: list of names to ignore
    :return: True if we should record this person
    """
    if mode == "all":
        return True
    elif mode == "unrecognized":
        return name == "Unknown"
    elif mode == "ignore":
        return name not in ignore_list
    else:
        return True

