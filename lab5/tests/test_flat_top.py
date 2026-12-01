import unittest

import numpy as np
from scipy.spatial import ConvexHull
from hull import Mesh
from flat_top import regularize_top, regularize_faces


def mesh(vertices):
    return Mesh(vertices, ConvexHull(vertices).simplices)


class FlatTopTests(unittest.TestCase):
    def test_flat_top_uses_wall_shoulders_not_the_silhouette_apex(self):
        for footprint in ([(x,y) for x in (-.02,.02) for y in (-.02,.02)],
                          [(.017*np.cos(a),.017*np.sin(a)) for a in np.linspace(0,2*np.pi,32,endpoint=False)]):
            raw=mesh([(*p,z) for p in footprint for z in (0.,.04)]+[(0.,0.,.05)])
            fixed,height=regularize_top(raw)
            self.assertIsNotNone(height)
            self.assertAlmostEqual(fixed.vertices[:,2].max(),.04,delta=.002)

    def test_same_face_rule_handles_a_side_instead_of_the_top(self):
        raw=mesh([(z,x,y) for x in (-.02,.02) for y in (-.02,.02) for z in (0.,.04)]+[(.05,0.,0.)])
        fixed, planes=regularize_faces(raw)
        self.assertTrue(planes)
        self.assertAlmostEqual(fixed.vertices[:,0].max(),.04,delta=.002)

    def test_tetrahedron_is_not_flattened(self):
        raw=mesh([(-.04,-.03,0),(.05,-.016,0),(-.006,.04,0),(.027,.002,.045)])
        fixed,height=regularize_top(raw)
        self.assertIsNone(height)
        self.assertIs(fixed,raw)
