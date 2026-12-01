import unittest

import numpy as np
from scipy.spatial import ConvexHull

from hull import Mesh, simplify_preview


class MeshPreviewBudgetTests(unittest.TestCase):
    def test_preview_bounds_complexity_and_preserves_extrema(self):
        angle=np.linspace(0,2*np.pi,240,endpoint=False)
        points=np.array([[.02*np.cos(a),.02*np.sin(a),z] for a in angle for z in (0,.05)])
        exact=Mesh(points,ConvexHull(points).simplices)
        preview=simplify_preview(exact)
        self.assertLessEqual(len(preview.faces),124)
        np.testing.assert_array_equal(preview.vertices.min(0),exact.vertices.min(0))
        np.testing.assert_array_equal(preview.vertices.max(0),exact.vertices.max(0))
        self.assertGreater(ConvexHull(preview.vertices).volume/ConvexHull(points).volume,.97)
        self.assertEqual(len(exact.vertices),480)
