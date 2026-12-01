import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geometry import FIDUCIALS, calibrate, camera, pick_surface, project, ray_to_plane, reconstruct


def downward(width=160, height=120, fov=1.0, position=(0.4, 0.0, 0.6)):
    # Lab mount: rotation 0 1 0 pi/2. Optical +X points down.
    # Image right is world -Y, image down is world -X.
    rotation = np.array([[0.0, 0.0, 1.0],
                         [0.0, 1.0, 0.0],
                         [-1.0, 0.0, 0.0]])
    return camera(width, height, fov, position, rotation)


def look_y(position, sign, width=160, height=120, fov=1.0):
    """Look along world sign*Y, with camera +Z still world up."""
    rotation = np.array([[0.0, -sign, 0.0],
                         [sign, 0.0, 0.0],
                         [0.0, 0.0, 1.0]])
    return camera(width, height, fov, position, rotation)


def paint(cam, world_points, color, image, radius=2):
    height, width = image.shape[:2]
    uv = project(world_points, cam)
    for u, v in uv:
        if not np.isfinite(u):
            continue
        x, y = int(round(u)), int(round(v))
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if 0 <= x + dx < width and 0 <= y + dy < height:
                    image[y + dy, x + dx] = color
    return image


def silhouette(cam, samples, width=160, height=120):
    """Filled silhouette of a convex body: hull of the projected samples."""
    mask = np.zeros((height, width), dtype=np.uint8)
    uv = project(samples, cam)
    ok = np.isfinite(uv).all(axis=1)
    if int(ok.sum()) < 3:
        return mask
    hull = cv2.convexHull(uv[ok].astype(np.float32))
    cv2.fillConvexPoly(mask, np.rint(hull).astype(np.int32), 255)
    return mask


def box_samples(lo, hi, n=14):
    xs = np.linspace(lo[0], hi[0], n)
    ys = np.linspace(lo[1], hi[1], n)
    zs = np.linspace(lo[2], hi[2], n)
    faces = []
    for z in (lo[2], hi[2]):
        g = np.stack(np.meshgrid(xs, ys, [z], indexing='ij'), -1).reshape(-1, 3)
        faces.append(g)
    for y in (lo[1], hi[1]):
        g = np.stack(np.meshgrid(xs, [y], zs, indexing='ij'), -1).reshape(-1, 3)
        faces.append(g)
    for x in (lo[0], hi[0]):
        g = np.stack(np.meshgrid([x], ys, zs, indexing='ij'), -1).reshape(-1, 3)
        faces.append(g)
    return np.concatenate(faces)


def cylinder_samples(radius=0.03, z0=0.0, z1=0.05, n=24):
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    zs = np.linspace(z0, z1, n)
    wall = np.stack([radius * np.cos(ang)[:, None] + 0.4,
                     radius * np.sin(ang)[:, None],
                     np.broadcast_to(zs, (n, n))], -1).reshape(-1, 3)
    # The wall grid above broadcasts badly; build it explicitly.
    a, z = np.meshgrid(ang, zs, indexing='ij')
    wall = np.stack([0.4 + radius * np.cos(a), radius * np.sin(a), z], -1).reshape(-1, 3)
    caps = []
    rr = np.linspace(0, radius, 8)
    for zz in (z0, z1):
        r, th = np.meshgrid(rr, ang, indexing='ij')
        caps.append(np.stack([0.4 + r * np.cos(th), r * np.sin(th), np.full_like(r, zz)], -1).reshape(-1, 3))
    return np.concatenate([wall, *caps])


class GeometryTests(unittest.TestCase):
    def test_project_and_ray_roundtrip_on_a_plane(self):
        cam = downward()
        world = np.array([[0.30, 0.08, 0.0], [0.55, -0.12, 0.0], [0.40, 0.0, 0.02]])
        pixels = project(world, cam)
        for pixel, expected in zip(pixels, world):
            hit = ray_to_plane(pixel, cam, expected[2])
            self.assertTrue(np.allclose(hit, expected, atol=1e-6))

    def test_project_marks_points_behind_the_camera(self):
        cam = downward(position=(0.4, 0.0, 0.3))
        pixels = project([[0.4, 0.0, 0.5]], cam)
        self.assertTrue(np.isnan(pixels).all())

    def test_ray_rejects_a_plane_behind_the_camera(self):
        cam = downward()
        with self.assertRaises(ValueError):
            ray_to_plane((80, 60), cam, 0.9)

    def test_calibration_recovers_the_downward_camera(self):
        truth = downward(width=320, height=240, fov=1.2, position=(0.41, 0.02, 0.55))
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        image[:] = (40, 42, 44)
        # Target colors must be ignored even when they sit in the frame.
        paint(truth, [[0.39, 0.19, 0.05]], (200, 10, 10), image)
        paint(truth, [[0.44, -0.20, 0.001]], (10, 190, 10), image)
        for xyz, rgb in FIDUCIALS:
            blob = xyz + np.array([[0, 0, 0], [0.004, 0, 0], [-0.004, 0, 0],
                                   [0, 0.004, 0], [0, -0.004, 0], [0.004, 0.004, 0]])
            paint(truth, blob, rgb, image)
        K, rvec, tvec = calibrate(image, (0.41, 0.02, 0.55))
        self.assertAlmostEqual(K[0, 0], truth[0][0, 0], delta=2.0)
        center = -cv_rotation(rvec).T @ tvec
        self.assertTrue(np.allclose(center, (0.41, 0.02, 0.55), atol=1e-6))
        again = project(np.array([p for p, _ in FIDUCIALS]), (K, rvec, tvec))
        original = project(np.array([p for p, _ in FIDUCIALS]), truth)
        self.assertLess(np.linalg.norm(again - original, axis=1).mean(), 1.0)

    def test_calibration_rejects_a_missing_fiducial(self):
        truth = downward(width=160, height=120)
        image = np.zeros((120, 160, 3), dtype=np.uint8)
        for xyz, rgb in FIDUCIALS[:5]:
            paint(truth, [xyz], rgb, image)
        with self.assertRaises(ValueError):
            calibrate(image, (0.4, 0.0, 0.6))

    def test_reconstruct_box_without_assuming_a_cube(self):
        lo, hi = np.array([0.36, -0.04, 0.0]), np.array([0.46, 0.06, 0.05])
        samples = box_samples(lo, hi)
        views = [
            downward(position=(0.41, 0.0, 0.45)),
            look_y((0.41, 0.28, 0.08), sign=-1.0),
            look_y((0.41, -0.28, 0.08), sign=1.0),
        ]
        obs = [(cam, silhouette(cam, samples)) for cam in views]
        voxels = reconstruct(obs, ((0.30, -0.12, -0.004), (0.52, 0.14, 0.08)), step=0.008)
        self.assertGreater(len(voxels), 20)
        self.assertTrue(np.all(voxels[:, 0] > lo[0] - 0.012))
        self.assertTrue(np.all(voxels[:, 0] < hi[0] + 0.012))
        self.assertTrue(np.all(voxels[:, 1] > lo[1] - 0.012))
        self.assertTrue(np.all(voxels[:, 1] < hi[1] + 0.012))
        self.assertTrue(np.all(voxels[:, 2] < hi[2] + 0.012))
        self.assertGreater(voxels[:, 2].max(), 0.03)

    def test_offimage_and_occluded_rays_do_not_carve(self):
        # A tall post is seen by two cameras. A third camera only frames the
        # empty space beside it; that must not delete the post.
        post = box_samples((0.38, -0.02, 0.0), (0.44, 0.02, 0.08), n=10)
        looking = [
            downward(position=(0.41, 0.0, 0.5)),
            look_y((0.41, 0.30, 0.06), sign=-1.0),
        ]
        blind = downward(width=160, height=120, fov=0.5, position=(0.15, 0.0, 0.35))
        obs = [(c, silhouette(c, post)) for c in looking]
        obs.append((blind, np.zeros((120, 160), dtype=np.uint8)))
        voxels = reconstruct(obs, ((0.34, -0.08, 0.0), (0.50, 0.08, 0.10)), step=0.01)
        self.assertGreater(len(voxels), 5)
        self.assertGreater(voxels[:, 2].max(), 0.05)

    def test_one_view_is_not_enough(self):
        cam = downward()
        with self.assertRaises(ValueError):
            reconstruct([(cam, np.zeros((8, 8), np.uint8))], ((0, 0, 0), (1, 1, 1)))

    def test_pick_surface_finds_the_top_of_an_unknown_shape(self):
        # A cylinder standing on a wider slab: the pick must land on the
        # cylinder top, whose height is not given to the function.
        rng = np.random.default_rng(0)
        slab = rng.uniform((0.30, -0.08, 0.0), (0.50, 0.08, 0.004), (80, 3))
        slab[:, 2] = 0.002
        ang = rng.uniform(0, 2 * np.pi, 200)
        rad = np.sqrt(rng.uniform(0, 0.02 ** 2, 200))
        column = np.stack([0.40 + rad * np.cos(ang), rad * np.sin(ang),
                           rng.uniform(0.004, 0.048, 200)], -1)
        cap = np.stack([0.40 + rad[:40] * np.cos(ang[:40]),
                        rad[:40] * np.sin(ang[:40]),
                        np.full(40, 0.05)], -1)
        # A lone high voxel must not win over the cap.
        stray = np.array([[0.47, 0.07, 0.09]])
        surface = pick_surface(np.concatenate([slab, column, cap, stray]), step=0.004)
        self.assertAlmostEqual(surface[2], 0.05, delta=0.004)
        self.assertAlmostEqual(surface[0], 0.40, delta=0.015)
        self.assertAlmostEqual(surface[1], 0.0, delta=0.015)

    def test_pick_surface_rejects_an_empty_cloud(self):
        with self.assertRaises(ValueError):
            pick_surface(np.zeros((0, 3)))


def cv_rotation(rvec):
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=float).reshape(3, 1))
    return R


if __name__ == '__main__':
    unittest.main()
