"""Independent convex reconstruction from RGB tracks and camera poses."""

import cv2
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from geometry import _Rt, project
from hull import Mesh

METHODS = {'silhouettes': 'Силуэты', 'edges': 'Построение по рёбрам',
           'regions': 'Трекинг областей'}
MIN_PARALLAX_COS = np.cos(np.deg2rad(2.5))
MAX_REPROJECTION_PX = 1.8


def triangulate(cameras, pixels):
    """Least-squares intersection of corresponding rays with a parallax/reprojection gate."""
    point, inliers = robust_track(cameras, pixels)
    return point if inliers.all() else None


def robust_track(cameras, pixels):
    """Fit a static point by multiview consensus, then refit only inlier rays."""
    centers, rays = [], []
    count = len(cameras)
    rejected = np.zeros(count, dtype=bool)
    pixels = np.asarray(pixels, dtype=float)
    for cam, (u, v) in zip(cameras, pixels, strict=True):
        k, r, t = _Rt(cam)
        direction = r.T @ [1, (k[0, 2] - u)/k[0, 0], (k[1, 2] - v)/k[1, 1]]
        rays.append(direction/np.linalg.norm(direction))
        centers.append(-r.T @ t)
    if count < 3:
        return None, rejected
    rays, centers = np.asarray(rays), np.asarray(centers)
    parallax = np.abs(rays @ rays.T) < MIN_PARALLAX_COS
    if not parallax.any():
        return None, rejected
    a = np.eye(3) - np.einsum('ni,nj->nij', rays, rays)
    b = np.einsum('nij,nj->ni', a, centers)
    left, right = np.where(np.triu(parallax, 1))
    hypotheses = np.linalg.solve(a[left]+a[right], (b[left]+b[right])[..., None])[..., 0]
    uv = np.stack([project(hypotheses, cam) for cam in cameras], axis=1)
    errors = np.linalg.norm(uv-pixels, axis=2)
    valid = np.isfinite(errors) & (errors <= MAX_REPROJECTION_PX)
    order = np.lexsort((np.where(valid, errors**2, 0).sum(axis=1), -valid.sum(axis=1)))
    use = valid[order[0]]
    if use.sum() < max(3, (2*count+2)//3) or not parallax[np.ix_(use, use)].any():
        return None, rejected
    point = np.linalg.solve(a[use].sum(axis=0), b[use].sum(axis=0))
    uv = np.array([project([point], cam)[0] for cam in cameras])
    errors = np.linalg.norm(uv-pixels, axis=1)
    if not np.all(errors[use] <= MAX_REPROJECTION_PX):
        return None, rejected
    return point, use


def mesh_from_points(points):
    """Close the observed 3D samples by convex triangulation, without a seed mesh."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    points = np.unique(points[np.isfinite(points).all(axis=1)], axis=0)
    if len(points) < 4 or np.linalg.svd(points-points.mean(0), compute_uv=False)[-1]/np.sqrt(len(points)) < .001:
        return None
    try:
        hull = ConvexHull(points)
    except QhullError:
        return None
    ids = hull.vertices
    remap = np.empty(len(points), dtype=int)
    remap[ids] = np.arange(len(ids))
    faces = remap[hull.simplices]
    vertices = points[ids]
    a, b, c = vertices[faces].transpose(1, 0, 2)
    flipped = np.einsum('ij,ij->i', np.cross(b-a, c-a), hull.equations[:, :3]) < 0
    faces[flipped] = faces[flipped][:, [0, 2, 1]]
    return Mesh(vertices, faces)


def _segments(gray, detector):
    lines = detector.detect(gray)[0]
    if lines is None:
        return np.empty((0, 2, 2))
    lines = lines.reshape(-1, 2, 2)
    return lines[np.linalg.norm(lines[:, 1]-lines[:, 0], axis=1) >= 9]


def _edge_neighborhood(gray, lines):
    edge = np.zeros_like(gray)
    for (u, v), (s, t) in lines:
        cv2.line(edge, (round(u), round(v)), (round(s), round(t)), 255, 1)
    return cv2.distanceTransform(cv2.bitwise_not(edge), cv2.DIST_L2, 3) < 2.4


def _at(mask, uv):
    uv = np.nan_to_num(uv, nan=-1000, posinf=-1000, neginf=-1000)
    x, y = np.rint(uv).astype(int).T
    valid = (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
    return valid & (mask[y.clip(0, mask.shape[0]-1), x.clip(0, mask.shape[1]-1)] > 0)


def _edge_point(point, cameras, pixels, segments):
    """Use a patch track to associate lines; fit their intersecting viewing planes."""
    normals, centers = [], []
    for cam, pixel, lines in zip(cameras, pixels, segments, strict=True):
        if not len(lines):
            continue
        delta = lines[:, 1]-lines[:, 0]
        along = np.sum((pixel-lines[:, 0])*delta, axis=1)/np.sum(delta**2, axis=1)
        nearest = lines[:, 0]+along.clip(0, 1)[:, None]*delta
        distances = np.linalg.norm(nearest-pixel, axis=1)
        i = distances.argmin()
        if distances[i] > 2.4:
            continue
        k, r, t = _Rt(cam)
        u, v = lines[i].T
        rays = np.column_stack((np.ones(2), (k[0, 2]-u)/k[0, 0], (k[1, 2]-v)/k[1, 1])) @ r
        normal = np.cross(*rays)
        normals.append(normal/np.linalg.norm(normal))
        centers.append(-r.T @ t)
    if len(normals) < 3:
        return None
    normals = np.asarray(normals)
    _, s, axes = np.linalg.svd(normals, full_matrices=False)
    if s[1] < .045 or s[2] > .25*s[1]:
        return None
    rhs = np.einsum('ij,ij->i', normals, centers)
    basis = axes[:2].T
    shift = basis @ np.linalg.lstsq(normals @ basis, rhs-normals @ point, rcond=None)[0]
    if np.linalg.norm(shift) > .005:
        return None
    return point+shift


def _track_points(images, observations, method):
    gray = [cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) for image in images]
    masks = [(np.asarray(mask) > 0).astype(np.uint8)*255 for _, mask in observations]
    segments = None
    if method == 'edges':
        detector = cv2.createLineSegmentDetector()
        segments = [_segments(g, detector) for g in gray]
        allowed = [cv2.dilate(mask, np.ones((3, 3), np.uint8)) &
                   (near.astype(np.uint8)*255)
                   for mask, near in zip(masks, (_edge_neighborhood(g, lines)
                                                for g, lines in zip(gray, segments)))]
    else:
        # A patch must be centered away from the background; no pixel-color IDs.
        allowed = [cv2.erode(mask, np.ones((7, 7), np.uint8)) for mask in masks]
    points = []
    win = (13, 13) if method == 'edges' else (11, 11)
    # Line viewing planes benefit from a longer baseline. Region patches need
    # denser observations so local optical flow can follow appearance changes.
    stride = 2 if method == 'edges' else 1
    for start in range(0, len(gray)-2*stride, 2):
        seeds = cv2.goodFeaturesToTrack(gray[start], 52, .009, 4, mask=allowed[start])
        if seeds is None:
            continue
        tracks = [[p] for p in seeds.reshape(-1, 2)]
        prev = seeds
        active = np.arange(len(tracks))
        for end in range(start+stride, min(len(gray), start+8*stride+1), stride):
            next_uv, ok, error = cv2.calcOpticalFlowPyrLK(gray[end-stride], gray[end], prev, None,
                                                        winSize=win, maxLevel=2)
            if next_uv is None:
                break
            next_uv = np.nan_to_num(next_uv, nan=-1000, posinf=-1000, neginf=-1000)
            back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray[end], gray[end-stride], next_uv, None,
                                                       winSize=win, maxLevel=2)
            if back is None:
                break
            keep = ((ok[:, 0] > 0) & (reverse[:, 0] > 0) & (error[:, 0] < 16) &
                    (np.linalg.norm((back-prev).reshape(-1, 2), axis=1) < .85) &
                    _at(allowed[end], next_uv.reshape(-1, 2)))
            active = active[keep]
            if len(active) == 0:
                break
            prev = next_uv[keep]
            for i, pixel in zip(active, prev.reshape(-1, 2)):
                tracks[i].append(pixel)
        for track in tracks:
            if len(track) >= 3:
                stop = start+stride*len(track)
                cameras = [cam for cam, _ in observations[start:stop:stride]]
                point, inliers = robust_track(cameras, track)
                if point is not None and segments is not None:
                    matches = [(cam, pixel, lines) for cam, pixel, lines, keep in
                               zip(cameras, track, segments[start:stop:stride], inliers, strict=True) if keep]
                    edge_cameras, pixels, lines = zip(*matches)
                    point = _edge_point(point, edge_cameras, pixels, lines)
                if point is not None:
                    points.append(point)
    return points


def reconstruct_rgb(images, observations, method):
    if method not in ('edges', 'regions'):
        raise ValueError(f'Unknown reconstruction method: {method}')
    if len(images) != len(observations):
        raise ValueError('RGB frames and camera observations must be paired')
    points = _track_points(images, observations, method)
    # Masks reject mismatches; no silhouettes are intersected to construct a mesh.
    points = np.asarray(points).reshape(-1, 3)
    if len(points):
        masks = [cv2.dilate(np.asarray(mask, dtype=np.uint8), np.ones((5, 5), np.uint8))
                 for _, mask in observations]
        agree = np.mean([_at(mask, project(points, cam))
                         for mask, (cam, _) in zip(masks, observations, strict=True)], axis=0)
        supported = points[agree >= .85]
    else:
        supported = points
    mesh = mesh_from_points(supported)
    return mesh, dict(triangulated=len(points), supported=len(supported))
