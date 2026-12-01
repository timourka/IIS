"""Associate multiview contours using the appearance of the selected SAM mask."""
import cv2
import numpy as np


class ContourTracker:
    def __init__(self, rgb, mask):
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        samples = hsv[np.asarray(mask, dtype=bool)]
        samples = samples[(samples[:, 1] >= 65) & (samples[:, 2] >= 35)]
        if len(samples) < 10:
            raise ValueError('В маске недостаточно различимых пикселей для сопровождения')
        counts = np.bincount(samples[:, 0], minlength=180)
        smooth = sum(np.roll(counts, i) for i in range(-4, 5))
        self.hue = int(np.argmax(smooth))
        self.saturation = max(55, int(np.percentile(samples[:, 1], 25) * .53))

    def find(self, rgb, predicted, *, gate=65):
        """Select a component close to the projected target; miss on ambiguity/border."""
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        d = np.abs(hsv[:, :, 0].astype(np.int16) - self.hue)
        d = np.minimum(d, 180-d)
        eligible = (d <= 11) & (hsv[:, :, 1] >= self.saturation) & (hsv[:, :, 2] >= 27)
        count, labels, stats, centers = cv2.connectedComponentsWithStats(eligible.astype(np.uint8), 8)
        h, w = eligible.shape
        options = []
        for label in range(1, count):
            x, y, width, height, area = stats[label]
            if not 14 <= area <= w*h*.14 or x==0 or y==0 or x+width>=w or y+height>=h:
                continue
            distance = np.linalg.norm(centers[label] - predicted)
            if distance <= gate:
                options.append((distance, label))
        if not options:
            return None
        options.sort()
        if len(options) > 1 and options[1][0] - options[0][0] < 7:
            return None
        return labels == options[0][1]
