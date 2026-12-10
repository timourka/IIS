import unittest

import numpy as np
from geometry import project
import rgb_refinement as reconstruction
from rgb_refinement import triangulate


class RGBRefinementTests(unittest.TestCase):
    def test_triangulates_corresponding_pixels_in_webots_axes(self):
        k = np.array([[300, 0, 159.5], [0, 300, 119.5], [0, 0, 1]])
        cameras = [(k, np.zeros(3), np.array([0, offset, 0])) for offset in (0, .04, -.04)]
        point = np.array([.3, .015, -.01])
        pixels = [project([point], cam)[0] for cam in cameras]
        np.testing.assert_allclose(triangulate(cameras, pixels), point, atol=1e-8)
        self.assertIsNone(triangulate([cameras[0]] * 3, [pixels[0]] * 3))

    def test_one_bad_observation_does_not_discard_a_consistent_track(self):
        k = np.array([[300, 0, 159.5], [0, 300, 119.5], [0, 0, 1]])
        cameras = [(k, np.zeros(3), np.array([0, offset, 0])) for offset in (-.06, -.03, 0, .03, .06)]
        point = np.array([.3, .015, -.01])
        pixels = np.array([project([point], cam)[0] for cam in cameras])
        pixels[2] += [8, 5]
        estimated, inliers = reconstruction.robust_track(cameras, pixels)
        np.testing.assert_allclose(estimated, point, atol=1e-8)
        np.testing.assert_array_equal(inliers, [True, True, False, True, True])

    def test_builds_closed_region_mesh_from_points_without_a_seed_mesh(self):
        points = np.array([(x, y, z) for x in (0, .02, .04) for y in (0, .02, .04)
                           for z in (0, .02, .04)])
        mesh = reconstruction.mesh_from_points(points)
        np.testing.assert_allclose(mesh.vertices.min(0), [0, 0, 0])
        np.testing.assert_allclose(mesh.vertices.max(0), [.04, .04, .04])
        self.assertEqual(len(mesh.faces), 12)

    def test_missing_rgb_evidence_returns_no_model_for_either_method(self):
        k = np.array([[300, 0, 159.5], [0, 300, 119.5], [0, 0, 1]])
        cameras = [(k, np.zeros(3), np.array([0, offset, 0])) for offset in (0, .04, -.04)]
        images = [np.zeros((240, 320, 3), dtype=np.uint8)] * 3
        observations = [(cam, np.ones((240, 320), dtype=bool)) for cam in cameras]
        for method in ('edges', 'regions'):
            with self.subTest(method=method):
                mesh, details = reconstruction.reconstruct_rgb(images, observations, method)
                self.assertIsNone(mesh)
                self.assertEqual(details['triangulated'], 0)
