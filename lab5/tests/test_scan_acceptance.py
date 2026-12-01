import unittest
from types import SimpleNamespace

import numpy as np

from scan_acceptance import compare_scan


class ScanAcceptanceTests(unittest.TestCase):
    def test_rejects_high_silhouette_hull_even_when_xy_is_correct(self):
        truth = np.array([[x, y, z] for x in (0, .04) for y in (0, .04) for z in (.74, .78)])
        estimate = truth.copy()
        estimate[estimate[:, 2] > .75, 2] = .85
        self.assertFalse(compare_scan(estimate, truth)['passed'])

    def test_accepts_model_with_small_position_error(self):
        truth = np.array([[x, y, z] for x in (0, .04) for y in (0, .04) for z in (.74, .78)])
        self.assertTrue(compare_scan(truth + [.003, -.002, .001], truth)['passed'])

    def test_rejects_wrong_shape_even_if_bounds_match(self):
        cube = np.array([[x, y, z] for x in (0, .06) for y in (0, .06) for z in (.74, .8)])
        tetra = cube[[0, 2, 4, 7]]
        self.assertFalse(compare_scan(cube, tetra)['passed'])
