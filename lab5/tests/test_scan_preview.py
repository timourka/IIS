import unittest
from types import SimpleNamespace

import numpy as np

from scan_preview import contour_overlay, mesh_preview


class ScanPreviewTests(unittest.TestCase):
    def test_overlay_does_not_change_source_and_highlights_edge(self):
        rgb = np.zeros((80, 120, 3), dtype=np.uint8)
        mask = np.zeros(rgb.shape[:2], bool)
        mask[20:60, 40:80] = True
        result = contour_overlay(rgb, mask)
        self.assertFalse(rgb.any())
        self.assertTrue(result[20, 60].any())
        self.assertFalse(result[5, 5].any())

    def test_mesh_renders_faces(self):
        mesh = SimpleNamespace(vertices=np.asarray([[0,0,0],[1,0,0],[0,1,0],[0,0,1]]),
                               faces=[[0,1,2],[0,2,3],[0,1,3],[1,2,3]])
        preview = np.asarray(mesh_preview(mesh))
        background = preview[0, 0]
        self.assertGreater(np.count_nonzero(np.any(preview != background, axis=2)), 1000)
        self.assertGreater(len(np.unique(preview.reshape(-1, 3), axis=0)), 2)
