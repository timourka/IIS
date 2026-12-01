import sys
import unittest
import zlib
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from neural import Masker


def read_rgb(path):
    data = Path(path).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("PNG required")
    index = 8
    width = height = color = None
    compressed = b""
    while index < len(data):
        length = struct.unpack(">I", data[index:index + 4])[0]
        kind = data[index + 4:index + 8]
        chunk = data[index + 8:index + 8 + length]
        index += 12 + length
        if kind == b"IHDR":
            width, height, bit, color = struct.unpack(">IIBB", chunk[:10])
            if bit != 8 or color not in (2, 6):
                raise ValueError("Unsupported PNG")
        elif kind == b"IDAT":
            compressed += chunk
        elif kind == b"IEND":
            break
    channels = 4 if color == 6 else 3
    raw = zlib.decompress(compressed)
    stride = width * channels
    rows = np.empty((height, stride), np.uint8)
    previous = np.zeros(stride, np.uint8)
    offset = 0

    def paeth(left, up, upper_left):
        estimate = left + up - upper_left
        distances = (abs(estimate - left), abs(estimate - up), abs(estimate - upper_left))
        return (left, up, upper_left)[distances.index(min(distances))]

    for y in range(height):
        filter_type = raw[offset]
        offset += 1
        row = np.frombuffer(raw, np.uint8, stride, offset).copy()
        offset += stride
        if filter_type == 1:
            for x in range(stride):
                left = int(row[x - channels]) if x >= channels else 0
                row[x] = (int(row[x]) + left) & 255
        elif filter_type == 2:
            row = (row.astype(np.uint16) + previous) & 255
            row = row.astype(np.uint8)
        elif filter_type == 3:
            for x in range(stride):
                left = int(row[x - channels]) if x >= channels else 0
                row[x] = (int(row[x]) + ((left + int(previous[x])) // 2)) & 255
        elif filter_type == 4:
            for x in range(stride):
                left = int(row[x - channels]) if x >= channels else 0
                up = int(previous[x])
                upper_left = int(previous[x - channels]) if x >= channels else 0
                row[x] = (int(row[x]) + paeth(left, up, upper_left)) & 255
        elif filter_type != 0:
            raise ValueError("Bad PNG filter")
        rows[y] = row
        previous = row
    image = rows.reshape(height, width, channels)
    return np.ascontiguousarray(image[..., :3])


def color_mask(rgb, kind):
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    if kind == "red":
        return (red > 140) & (red > 1.4 * green) & (red > 1.4 * blue)
    if kind == "green":
        return (green > 140) & (green > 1.4 * red) & (green > 1.4 * blue)
    raise ValueError(kind)


class NeuralTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.masker = Masker(weights=None)
        cls.view = read_rgb(ROOT / "results/baseline/view_1.png")

    def test_point_selects_red_cube_not_green_target(self):
        red = color_mask(self.view, "red")
        green = color_mask(self.view, "green")
        mask = self.masker.segment(self.view, (112, 120))
        self.assertEqual(mask.dtype, np.bool_)
        self.assertEqual(mask.shape, self.view.shape[:2])
        self.assertGreaterEqual((mask & red).sum() / red.sum(), 0.5)
        self.assertLess((mask & green).sum() / green.sum(), 0.2)
        self.assertLess(mask.sum(), 8 * red.sum())

    def test_point_selects_green_target_not_red_cube(self):
        red = color_mask(self.view, "red")
        green = color_mask(self.view, "green")
        mask = self.masker.segment(self.view, (245, 102))
        self.assertGreaterEqual((mask & green).sum() / green.sum(), 0.5)
        self.assertLess((mask & red).sum() / red.sum(), 0.2)
        self.assertLess(mask.sum(), 8 * green.sum())

    def test_prompts_are_not_a_fixed_color_lookup(self):
        red = self.masker.segment(self.view, (112, 120))
        green = self.masker.segment(self.view, (245, 102))
        background = self.masker.segment(self.view, (20, 20))
        self.assertLess(float((red & green).sum()) / red.sum(), 0.25)
        self.assertFalse(np.array_equal(red, background))
        self.assertLess((background & color_mask(self.view, "red")).sum(), 10)

    def test_box_rejects_the_other_object(self):
        green = color_mask(self.view, "green")
        mask = self.masker.segment(self.view, (112, 120), box=(95, 105, 130, 135))
        self.assertGreater(mask.sum(), 20)
        self.assertLess((mask & green).sum() / max(green.sum(), 1), 0.05)

    def test_synthetic_prompt_follows_the_clicked_blob(self):
        scene = np.full((80, 120, 3), 40, np.uint8)
        scene[20:45, 15:40] = (220, 30, 30)
        scene[10:50, 70:110] = (30, 210, 40)
        red = self.masker.segment(scene, (27, 32))
        green = self.masker.segment(scene, (90, 30))
        self.assertTrue(bool(red[32, 27]))
        self.assertFalse(bool(red[30, 90]))
        self.assertTrue(bool(green[30, 90]))
        self.assertFalse(bool(green[32, 27]))

    def test_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            self.masker.segment(self.view[..., :2], (1, 1))
        with self.assertRaises(ValueError):
            self.masker.segment(self.view.astype(np.float32), (1, 1))
        with self.assertRaises(ValueError):
            self.masker.segment(self.view, (-1, 0))
        with self.assertRaises(ValueError):
            self.masker.segment(self.view, (1, 1), box=(10, 10, 4, 4))


if __name__ == "__main__":
    unittest.main()
