"""
motion.py — Simple motion detection helper for gating recognition/recording.

Approach:
- Maintains a running average of frames (grayscale).
- Computes frame delta against the background model.
- Threshold + contour detection to decide if motion above min_area exists.
"""

import cv2
import numpy as np


class MotionDetector:
    def __init__(self, min_area: int = 500):
        """
        :param min_area: minimum contour area (in pixels) to trigger motion
        """
        self.avg = None
        self.min_area = min_area

    def detect(self, frame_gray: np.ndarray) -> bool:
        """
        Detect motion from a grayscale frame.

        :param frame_gray: single-channel grayscale frame
        :return: True if motion detected, False otherwise
        """
        frame = frame_gray.astype("float")

        if self.avg is None:
            # initialize background model
            self.avg = frame
            return False

        # accumulate weighted average for background model
        cv2.accumulateWeighted(frame, self.avg, 0.5)
        frame_delta = cv2.absdiff(frame, cv2.convertScaleAbs(self.avg))

        # threshold the delta image
        thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)

        # find contours
        contours, _ = cv2.findContours(
            thresh.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for c in contours:
            if cv2.contourArea(c) >= self.min_area:
                return True

        return False
