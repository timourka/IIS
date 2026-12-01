import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geometry import camera, project
from hull import Mesh, flat_grip, reconstruct_hull


def downward(width=200, height=150, fov=0.9, position=(0.41, 0.01, 0.55)):
    rotation = np.array([[0.0, 0.0, 1.0],
                         [0.0, 1.0, 0.0],
                         [-1.0, 0.0, 0.0]])
    return camera(width, height, fov, position, rotation)


def look_at(position, target, width=200, height=150, fov=0.9):
    """Camera at `position` with optical +X toward `target` and +Z toward world up."""
    position = np.asarray(position, dtype=float)
    forward = np.asarray(target, dtype=float) - position
    forward = forward / np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(forward, world_up)) > 0.95:
        world_up = np.array([0.0, 1.0, 0.0])
    up = world_up - forward * np.dot(world_up, forward)
    up = up / np.linalg.norm(up)
    left = np.cross(up, forward)
    left = left / np.linalg.norm(left)
    rotation = np.column_stack([forward, left, up])
    return camera(width, height, fov, position, rotation)


def silhouette(cam, samples, width=200, height=150):
    mask = np.zeros((height, width), dtype=np.uint8)
    uv = project(samples, cam)
    ok = np.isfinite(uv).all(axis=1)
    if int(ok.sum()) < 3:
        return mask
    hull = cv2.convexHull(uv[ok].astype(np.float32))
    cv2.fillConvexPoly(mask, np.rint(hull).astype(np.int32), 255)
    return mask


def box_samples(lo, hi, n=12):
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    axes = [np.linspace(lo[i], hi[i], n) for i in range(3)]
    faces = []
    for axis, value in ((2, lo[2]), (2, hi[2]), (1, lo[1]), (1, hi[1]), (0, lo[0]), (0, hi[0])):
        grids = [axes[0], axes[1], axes[2]]
        grids[axis] = np.array([value])
        mesh = np.stack(np.meshgrid(*grids, indexing='ij'), -1).reshape(-1, 3)
        faces.append(mesh)
    return np.concatenate(faces)


def box_views(lo, hi):
    centre = (np.asarray(lo) + np.asarray(hi)) / 2.0
    return [
        downward(position=(centre[0], centre[1], centre[2] + 0.50)),
        look_at((centre[0], centre[1] + 0.32, centre[2] + 0.04), centre),
        look_at((centre[0], centre[1] - 0.32, centre[2] + 0.04), centre),
        look_at((centre[0] + 0.34, centre[1], centre[2] + 0.05), centre),
        look_at((centre[0] - 0.34, centre[1] + 0.04, centre[2] + 0.06), centre),
    ]


def observations_of(samples, views, width=200, height=150):
    return [(cam, silhouette(cam, samples, width, height)) for cam in views]


def outward_planes(mesh):
    centre = mesh.vertices.mean(axis=0)
    planes = []
    for tri in mesh.faces:
        poly = mesh.vertices[tri]
        normal = np.cross(poly[1] - poly[0], poly[2] - poly[0])
        length = np.linalg.norm(normal)
        if length < 1e-12:
            continue
        normal = normal / length
        if np.dot(normal, poly[0] - centre) < 0.0:
            normal = -normal
        planes.append((normal, float(np.dot(normal, poly[0]))))
    return planes


def inside(mesh, points, tol=1e-4):
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    for normal, level in outward_planes(mesh):
        if np.any(pts @ normal > level + tol):
            return False
    return True


def disk_samples(point, normal, radius, count=16):
    axis = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    tangent = np.cross(normal, axis)
    tangent /= np.linalg.norm(tangent)
    bitangent = np.cross(normal, tangent)
    angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    return point + radius * (
        np.cos(angles)[:, None] * tangent + np.sin(angles)[:, None] * bitangent)


class HullTests(unittest.TestCase):
    def test_box_is_the_intersection_not_the_bounds(self):
        lo, hi = np.array([0.36, -0.04, 0.0]), np.array([0.46, 0.06, 0.05])
        bounds = ((0.05, -0.40, -0.01), (0.90, 0.40, 0.25))
        mesh = reconstruct_hull(
            observations_of(box_samples(lo, hi), box_views(lo, hi)),
            bounds, step=0.002)
        self.assertGreaterEqual(len(mesh.vertices), 4)
        self.assertGreaterEqual(len(mesh.faces), 4)
        self.assertTrue(np.all(mesh.faces >= 0))
        self.assertTrue(np.all(mesh.faces < len(mesh.vertices)))
        # Silhouettes cut the search box down to the solid.
        self.assertTrue(np.all(mesh.vertices[:, 0] > bounds[0][0] + 0.1))
        self.assertTrue(np.all(mesh.vertices[:, 0] < bounds[1][0] - 0.1))
        self.assertTrue(np.all(mesh.vertices[:, 1] > bounds[0][1] + 0.1))
        self.assertTrue(np.all(mesh.vertices[:, 1] < bounds[1][1] - 0.1))
        self.assertLess(mesh.vertices[:, 2].max(), bounds[1][2] - 0.05)
        self.assertGreaterEqual(mesh.vertices[:, 2].min(), bounds[0][2] - 1e-4)
        tol = 0.012
        self.assertTrue(np.all(mesh.vertices[:, 0] > lo[0] - tol))
        self.assertTrue(np.all(mesh.vertices[:, 0] < hi[0] + tol))
        self.assertTrue(np.all(mesh.vertices[:, 1] > lo[1] - tol))
        self.assertTrue(np.all(mesh.vertices[:, 1] < hi[1] + tol))
        self.assertTrue(np.all(mesh.vertices[:, 2] < hi[2] + tol))
        self.assertGreater(mesh.vertices[:, 0].max(), hi[0] - tol)
        self.assertLess(mesh.vertices[:, 0].min(), lo[0] + tol)
        self.assertGreater(mesh.vertices[:, 1].max(), hi[1] - tol)
        self.assertLess(mesh.vertices[:, 1].min(), lo[1] + tol)
        self.assertGreater(mesh.vertices[:, 2].max(), hi[2] - tol)
        centre = (lo + hi) / 2.0
        self.assertTrue(inside(mesh, [centre]))
        outside = centre + np.array([0.0, 0.0, 0.04])
        self.assertFalse(inside(mesh, [outside]))

    def test_table_plane_cuts_below_the_bound(self):
        lo, hi = np.array([0.36, -0.04, 0.0]), np.array([0.46, 0.06, 0.05])
        raised = ((0.05, -0.40, 0.02), (0.90, 0.40, 0.25))
        mesh = reconstruct_hull(
            observations_of(box_samples(lo, hi), box_views(lo, hi)),
            raised, step=0.002)
        self.assertGreaterEqual(mesh.vertices[:, 2].min(), 0.02 - 1e-3)
        self.assertLess(mesh.vertices[:, 2].min(), 0.02 + 0.008)

    def test_noise_and_a_tight_mask_still_recover_the_solid(self):
        lo, hi = np.array([0.36, -0.04, 0.0]), np.array([0.46, 0.06, 0.05])
        bounds = ((0.05, -0.40, -0.01), (0.90, 0.40, 0.25))
        views = box_views(lo, hi)
        samples = box_samples(lo, hi)
        rng = np.random.default_rng(2)
        noisy = []
        tight = []
        for cam in views:
            mask = silhouette(cam, samples)
            speckled = mask.copy()
            for _ in range(25):
                speckled[rng.integers(0, mask.shape[0]), rng.integers(0, mask.shape[1])] = 255
            ys, xs = np.nonzero(mask)
            for index in rng.choice(len(ys), size=min(40, len(ys)), replace=False):
                speckled[ys[index], xs[index]] = 0
            noisy.append((cam, speckled))
            eroded = mask.copy()
            kernel = np.ones((3, 3), np.uint8)
            eroded = cv2.erode(eroded, kernel, iterations=1)
            tight.append((cam, eroded))
        for obs in (noisy, tight):
            mesh = reconstruct_hull(obs, bounds, step=0.002)
            centre = (lo + hi) / 2.0
            self.assertTrue(inside(mesh, [centre]))
            self.assertLess(np.linalg.norm(mesh.vertices.max(0) - mesh.vertices.min(0)), 0.25)
            self.assertGreater(mesh.vertices[:, 2].max(), 0.03)

    def test_one_view_is_rejected(self):
        cam = downward()
        with self.assertRaises(ValueError):
            reconstruct_hull([(cam, np.zeros((8, 8), np.uint8))],
                             ((0, 0, 0), (1, 1, 1)), step=0.002)

    def test_tetrahedron_grip_is_oblique_and_the_disk_fits(self):
        # Base on the table, apex shifted so every upper face is slanted.
        verts = np.array([
            [0.34, -0.04, 0.0],
            [0.50, -0.03, 0.0],
            [0.40, 0.09, 0.0],
            [0.52, 0.05, 0.07],
        ])
        faces = (
            (0, 2, 1),
            (0, 1, 3),
            (1, 2, 3),
            (2, 0, 3),
        )
        samples = [verts]
        for tri in faces:
            corner = verts[list(tri)]
            weights = np.random.default_rng(1).dirichlet((1, 1, 1), size=80)
            samples.append(weights @ corner)
        samples = np.concatenate(samples)
        centre = verts.mean(axis=0)
        views = [
            downward(position=(centre[0], centre[1], 0.55)),
            look_at((centre[0], centre[1] + 0.36, 0.08), centre),
            look_at((centre[0], centre[1] - 0.36, 0.09), centre),
            look_at((centre[0] + 0.38, centre[1] - 0.05, 0.10), centre),
            look_at((centre[0] - 0.36, centre[1] + 0.08, 0.12), centre),
            look_at((0.62, 0.22, 0.28), centre),
        ]
        bounds = ((0.10, -0.30, -0.005), (0.75, 0.30, 0.20))
        mesh = reconstruct_hull(observations_of(samples, views), bounds, step=0.002)
        # The apex is not a flat cap: the hull reaches it and stays off the bound box.
        self.assertGreater(mesh.vertices[:, 2].max(), 0.045)
        self.assertLess(mesh.vertices[:, 2].max(), 0.12)
        self.assertTrue(inside(mesh, [verts.mean(axis=0)], tol=2e-3))

        direct = flat_grip(Mesh(verts, faces), radius=0.008)
        self.assertIsNotNone(direct)
        self._assert_oblique_footprint(Mesh(verts, faces), direct, 0.008)

        found = flat_grip(mesh, radius=0.008)
        self.assertIsNotNone(found)
        self._assert_oblique_footprint(mesh, found, 0.008)

    def test_oversized_disk_is_not_certified(self):
        verts = np.array([
            [0.0, 0.0, 0.0],
            [0.04, 0.0, 0.0],
            [0.0, 0.04, 0.0],
            [0.01, 0.01, 0.03],
        ])
        faces = ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3))
        self.assertIsNone(flat_grip(Mesh(verts, faces), radius=0.05))

    def _assert_oblique_footprint(self, mesh, grip, radius):
        point, normal = grip
        point = np.asarray(point, dtype=float)
        normal = np.asarray(normal, dtype=float)
        self.assertAlmostEqual(np.linalg.norm(normal), 1.0, places=5)
        self.assertGreater(point[2], mesh.vertices[:, 2].min() + 0.008)
        self.assertLess(abs(normal[2]), 0.95)
        self.assertTrue(inside(mesh, [point], tol=1e-3))
        samples = disk_samples(point, normal, radius * 0.98)
        self.assertTrue(inside(mesh, samples, tol=1.5e-3))
        # The disk lies on the chosen face, not sunk into the solid or above it.
        planes = outward_planes(mesh)
        gap = min(level - np.dot(n, point) for n, level in planes)
        self.assertLess(abs(gap), 1.5e-3)


if __name__ == '__main__':
    unittest.main()
