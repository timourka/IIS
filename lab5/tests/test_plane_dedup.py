import unittest

import numpy as np

from hull import _dedup, _dedup_indices


class PlaneDedupTests(unittest.TestCase):
    def test_greedy_keeps_first_plane_and_does_not_drop_transitive_neighbor(self):
        a=np.deg2rad([0,1,2,0,0])
        normals=np.column_stack((np.cos(a),np.sin(a),np.zeros(5)))
        levels=np.array([.2,.2,.2,.21,.2])
        self.assertEqual(_dedup_indices(normals,levels,np.deg2rad(1.5),.002),[0,2,3])

    def test_matches_reference_search(self):
        rng=np.random.default_rng(221)
        normals=rng.normal(size=(700,3))
        normals/=np.linalg.norm(normals,axis=1)[:,None]
        normals[1::5]=normals[::5]
        levels=rng.uniform(.1,.105,len(normals))
        angle=np.deg2rad(1.5)
        kept=[]
        for i,n in enumerate(normals):
            if not any(np.dot(n,normals[j])>np.cos(angle) and abs(levels[i]-levels[j])<=.002 for j in kept):
                kept.append(i)
        actual=_dedup(list(zip(normals,levels)),angle,.002)
        np.testing.assert_array_equal([n for n,_ in actual],normals[kept])
        np.testing.assert_array_equal([d for _,d in actual],levels[kept])
