import unittest
from types import SimpleNamespace

import numpy as np

from orbital_scan import scan_bounds, sample_separated
from hull import silhouette_preview
from test_hull import downward, silhouette, box_samples


class OrbitalScanTests(unittest.TestCase):
    def test_scan_bound_begins_at_known_table_without_assumed_object_height(self):
        low, high = scan_bounds((.48, .13, .74), .74)
        self.assertEqual(low[2], .74)
        self.assertGreater(high[2], .85)
        self.assertTrue(np.all(low < high))

    def test_first_contour_produces_a_bounded_provisional_mesh(self):
        cam=downward(position=(.48,.13,1.2))
        bounds=scan_bounds((.48,.13,.74),.74)
        mask=silhouette(cam,box_samples((.46,.11,.74),(.50,.15,.78)))
        mesh=silhouette_preview((cam,mask),bounds)
        self.assertLess(np.ptp(mesh.vertices[:,0]), .065)
        self.assertGreater(len(mesh.faces), 4)

    def test_duplicate_view_does_not_count_as_another_camera_baseline(self):
        self.assertFalse(sample_separated([0,0,1], [[.001,0,1]]))
        self.assertTrue(sample_separated([0,0,1], [[.040,0,1]]))
