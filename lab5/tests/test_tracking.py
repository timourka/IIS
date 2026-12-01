import unittest

import cv2
import numpy as np

from tracking import ContourTracker


class ContourTrackerTests(unittest.TestCase):
    def test_tracks_learned_appearance_not_pixel_or_color_constant(self):
        first = np.full((120, 160, 3), 135, np.uint8)
        mask = np.zeros(first.shape[:2], np.uint8)
        cv2.circle(mask, (72, 60), 12, 1, -1)
        first[mask != 0] = [32, 146, 185]
        tracker = ContourTracker(first, mask)
        frame = np.full_like(first, 135)
        cv2.circle(frame, (98, 55), 12, (25, 114, 145), -1)
        cv2.circle(frame, (70, 52), 12, (185, 90, 30), -1)
        result = tracker.find(frame, (95, 58))
        ys, xs = np.nonzero(result)
        self.assertAlmostEqual(xs.mean(), 98, delta=1)
        self.assertAlmostEqual(ys.mean(), 55, delta=1)

    def test_rejects_missing_target_instead_of_inventing_mask(self):
        frame = np.full((100, 100, 3), 128, np.uint8)
        mask = np.zeros(frame.shape[:2], bool)
        mask[37:63, 37:63] = True
        frame[mask] = [150, 30, 40]
        tracker = ContourTracker(frame, mask)
        self.assertIsNone(tracker.find(np.full_like(frame, 128), (50, 50)))
