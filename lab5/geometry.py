"""Multiview silhouette geometry for the lab5 camera.

Webots camera frame: +X forward (optical axis), +Y left, +Z up.
Image: origin at the top-left pixel center, u right, v down.
A camera tuple is (K, rvec, tvec) with OpenCV extrinsics of the world
point in the camera frame: X_cam = R @ X_world + t.
"""
from __future__ import annotations

import numpy as np
import cv2

# Six table fiducials, distinct from the red cube and the green goal.
# (world xyz meters, RGB). Two sit slightly above the table so the pose
# is not a single plane, and none of the hues pass the target test.
FIDUCIALS = (
    ((0.18, 0.28, 0.001), (20, 60, 255)),
    ((0.62, 0.28, 0.001), (0, 210, 255)),
    ((0.18, -0.28, 0.001), (255, 190, 40)),
    ((0.62, -0.28, 0.001), (230, 20, 210)),
    ((0.40, 0.34, 0.012), (240, 230, 30)),
    ((0.40, -0.34, 0.012), (150, 40, 230)),
)

_MIN_BLOB = 6


def camera(width, height, fov, position, rotation):
    """Intrinsics and extrinsics from a Webots camera description.

    fov is the horizontal field of view in radians. rotation is the 3x3
    matrix mapping Webots camera axes (local) to world axes.
    """
    width = int(width)
    height = int(height)
    fov = float(fov)
    if width < 2 or height < 2 or not 0.0 < fov < np.pi:
        raise ValueError('Invalid camera intrinsics')
    position = np.asarray(position, dtype=float).reshape(3)
    rotation = np.asarray(rotation, dtype=float).reshape(3, 3)
    if abs(np.linalg.det(rotation)) < 0.5:
        raise ValueError('Invalid camera rotation')
    fx = width / (2.0 * np.tan(fov / 2.0))
    fy = fx
    K = np.array([[fx, 0.0, (width - 1) / 2.0],
                  [0.0, fy, (height - 1) / 2.0],
                  [0.0, 0.0, 1.0]], dtype=float)
    # Columns of R_cw are the world axes expressed in the camera frame.
    R = rotation.T
    rvec, _ = cv2.Rodrigues(R)
    tvec = -R @ position
    return K, rvec.reshape(3), tvec.reshape(3)


def _Rt(cam):
    K, rvec, tvec = cam
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=float).reshape(3, 1))
    return np.asarray(K, dtype=float).reshape(3, 3), R, np.asarray(tvec, dtype=float).reshape(3)


def _center(cam):
    _, R, t = _Rt(cam)
    return -R.T @ t


def project(points, cam):
    """Project world points to pixel centers. Points behind the camera are NaN."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    K, R, t = _Rt(cam)
    local = (R @ pts.T).T + t
    out = np.full((len(pts), 2), np.nan)
    front = local[:, 0] > 1e-9
    if not np.any(front):
        return out
    x = local[front]
    # Webots +X forward, +Y left, +Z up -> u right, v down.
    u = K[0, 2] - K[0, 0] * x[:, 1] / x[:, 0]
    v = K[1, 2] - K[1, 1] * x[:, 2] / x[:, 0]
    out[front, 0] = u
    out[front, 1] = v
    return out


def ray_to_plane(pixel, cam, z):
    """Intersect the pixel ray with the horizontal plane of height z."""
    u, v = np.asarray(pixel, dtype=float).reshape(2)
    K, R, t = _Rt(cam)
    origin = -R.T @ t
    # Local ray: +X forward, +Y left, +Z up.
    local = np.array([
        1.0,
        -(u - K[0, 2]) / K[0, 0],
        -(v - K[1, 2]) / K[1, 1],
    ])
    direction = R.T @ local
    if abs(direction[2]) < 1e-12:
        raise ValueError('Ray is parallel to the plane')
    scale = (float(z) - origin[2]) / direction[2]
    if scale <= 0.0:
        raise ValueError('Plane is behind the camera')
    return origin + scale * direction


def _blobs(rgb):
    """Colored blobs that are not the red cube or the green goal."""
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError('Expected an RGB image')
    pixels = image[:, :, :3].astype(np.int16)
    red, green, blue = pixels[:, :, 0], pixels[:, :, 1], pixels[:, :, 2]
    target = ((red > 90) & (red > 1.45 * np.maximum(green, blue))) | \
             ((green > 90) & (green > 1.45 * np.maximum(red, blue)))
    colored = (pixels.max(axis=2) > 70) & \
              (pixels.max(axis=2) > 1.35 * pixels.min(axis=2)) & ~target
    mask = colored.astype(np.uint8)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    found = []
    for i in range(1, count):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < _MIN_BLOB:
            continue
        ys, xs = np.nonzero(labels == i)
        color = pixels[ys, xs].mean(axis=0)
        found.append((centroids[i], color, area))
    return found


def calibrate(rgb, mount_xyz):
    """Solve the camera from six colored fiducials and the mount position.

    The mount is the camera optical center (the arm pose the adapter already
    knows). Fiducial colors must not be the red or green target colors.
    Returns (K, rvec, tvec).
    """
    image = np.asarray(rgb)
    height, width = image.shape[:2]
    mount = np.asarray(mount_xyz, dtype=float).reshape(3)
    blobs = _blobs(image)
    if len(blobs) < 6:
        raise ValueError('Need six calibration fiducials')
    world = np.array([p for p, _ in FIDUCIALS], dtype=float)
    peaks = np.array([c for _, c in FIDUCIALS], dtype=float)
    pairs = []
    used = set()
    for peak, xyz in zip(peaks, world):
        best = None
        best_d = 1e9
        for i, (uv, color, _area) in enumerate(blobs):
            if i in used:
                continue
            # Match in chroma so brightness of the render does not matter.
            d = np.linalg.norm(color / (np.linalg.norm(color) + 1e-9) -
                               peak / (np.linalg.norm(peak) + 1e-9))
            if d < best_d:
                best, best_d = i, d
        if best is None or best_d > 0.35:
            raise ValueError('Calibration fiducial not visible')
        used.add(best)
        pairs.append((blobs[best][0], xyz))
    pixels = np.array([uv for uv, _ in pairs], dtype=float)
    object_points = np.array([xyz for _, xyz in pairs], dtype=float)
    # Mount is the optical center, so the translation is fixed by it and
    # only the rotation (and a shared focal length) remains.
    def residual(param):
        yaw, pitch, roll, log_f = param
        R = _euler(yaw, pitch, roll)
        f = np.exp(log_f)
        K = np.array([[f, 0.0, (width - 1) / 2.0],
                      [0.0, f, (height - 1) / 2.0],
                      [0.0, 0.0, 1.0]])
        pred = project(object_points, (K, cv2.Rodrigues(R.T)[0], -R.T @ mount))
        return (pred - pixels).ravel()

    guess = np.array([0.0, np.pi / 2, 0.0, np.log(width / (2 * np.tan(0.6)))])
    solved = _least_squares(residual, guess)
    yaw, pitch, roll, log_f = solved
    R = _euler(yaw, pitch, roll)
    f = float(np.exp(log_f))
    K = np.array([[f, 0.0, (width - 1) / 2.0],
                  [0.0, f, (height - 1) / 2.0],
                  [0.0, 0.0, 1.0]])
    rvec = cv2.Rodrigues(R.T)[0].reshape(3)
    tvec = -R.T @ mount
    cam = (K, rvec, tvec)
    error = np.linalg.norm(project(object_points, cam) - pixels, axis=1).mean()
    if not np.isfinite(error) or error > 1.5:
        raise ValueError('Calibration did not converge')
    return cam


def _euler(yaw, pitch, roll):
    """World-from-camera rotation: yaw about Z, pitch about Y, roll about X."""
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def _least_squares(fun, x0):
    x = np.array(x0, dtype=float)
    for _ in range(40):
        base = fun(x)
        jac = np.zeros((base.size, x.size))
        for i in range(x.size):
            step = 1e-5 if i < 3 else 1e-4
            trial = x.copy()
            trial[i] += step
            jac[:, i] = (fun(trial) - base) / step
        delta, *_ = np.linalg.lstsq(jac, -base, rcond=None)
        # Retract if the step diverges; the fiducial layout is well posed.
        gain = 1.0
        current = np.dot(base, base)
        for _line in range(8):
            nxt = fun(x + gain * delta)
            if np.dot(nxt, nxt) < current:
                x = x + gain * delta
                break
            gain *= 0.5
        else:
            break
        if np.linalg.norm(delta) < 1e-8:
            break
    return x


def _inside(pixel, shape):
    u, v = pixel
    height, width = shape
    return np.isfinite(u) and np.isfinite(v) and -0.5 <= u < width - 0.5 and -0.5 <= v < height - 0.5


def reconstruct(observations, bounds, step=0.004):
    """Voxel carving from silhouettes.

    Each observation is (cam, mask). A voxel is occupied only when every
    camera that can see it agrees, and at least two cameras see it inside
    the frame. Pixels outside an image, and cameras for which the voxel is
    behind the lens, abstain instead of carving.
    """
    if len(observations) < 2:
        raise ValueError('Need at least two views')
    step = float(step)
    if step <= 0:
        raise ValueError('Invalid voxel step')
    (lo, hi) = bounds
    lo = np.asarray(lo, dtype=float).reshape(3)
    hi = np.asarray(hi, dtype=float).reshape(3)
    if np.any(hi <= lo):
        raise ValueError('Invalid bounds')
    axes = [np.arange(lo[i] + step / 2, hi[i], step) for i in range(3)]
    if any(len(a) == 0 for a in axes):
        return np.zeros((0, 3))
    grid = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    votes = np.zeros(len(grid), dtype=int)
    carved = np.zeros(len(grid), dtype=bool)
    for cam, mask in observations:
        image = np.asarray(mask)
        if image.ndim != 2:
            raise ValueError('Mask must be a single channel image')
        binary = image > 0
        height, width = binary.shape
        K, R, t = _Rt(cam)
        local = (R @ grid.T).T + t
        front = local[:, 0] > 1e-9
        pixels = np.full((len(grid), 2), np.nan)
        x = local[front]
        pixels[front, 0] = K[0, 2] - K[0, 0] * x[:, 1] / x[:, 0]
        pixels[front, 1] = K[1, 2] - K[1, 1] * x[:, 2] / x[:, 0]
        ui = np.full(len(grid), -1, dtype=int)
        vi = np.full(len(grid), -1, dtype=int)
        ui[front] = np.rint(pixels[front, 0]).astype(int)
        vi[front] = np.rint(pixels[front, 1]).astype(int)
        inside = front & (ui >= 0) & (vi >= 0) & (ui < width) & (vi < height)
        seen = np.zeros(len(grid), dtype=bool)
        seen[inside] = binary[vi[inside], ui[inside]]
        votes += seen
        # Only an in-frame miss carves. Occlusion and off-image rays abstain.
        carved |= inside & ~seen
    keep = (votes >= 2) & ~carved
    return grid[keep]


def pick_surface(voxels, step=0.004):
    """Highest reachable horizontal patch, without a known object height.

    The top surface is the highest band that still holds a compact patch of
    neighboring voxels, not a single noisy peak.
    """
    pts = np.asarray(voxels, dtype=float).reshape(-1, 3)
    if len(pts) == 0:
        raise ValueError('No voxels')
    step = float(step)
    if step <= 0:
        raise ValueError('Invalid voxel step')
    order = np.argsort(pts[:, 2])[::-1]
    pts = pts[order]
    top = pts[0, 2]
    # Walk down until a layer has a real patch, so one stray voxel is ignored.
    for band in np.arange(top + step / 2, pts[:, 2].min() - step, -step):
        layer = pts[np.abs(pts[:, 2] - (band - step / 2)) <= step * 0.51]
        if len(layer) < 4:
            continue
        keys = np.round(layer[:, :2] / step).astype(int)
        best = _largest_component(keys)
        if best is None or len(best) < 4:
            continue
        chosen = layer[best]
        center = chosen.mean(axis=0)
        center[2] = chosen[:, 2].mean()
        return center
    raise ValueError('No top surface')


def _largest_component(keys):
    index = {tuple(k): i for i, k in enumerate(keys)}
    seen = np.zeros(len(keys), dtype=bool)
    best = None
    for start in range(len(keys)):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = True
        group = []
        while stack:
            cur = stack.pop()
            group.append(cur)
            x, y = keys[cur]
            for nb in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                j = index.get(nb)
                if j is not None and not seen[j]:
                    seen[j] = True
                    stack.append(j)
        if best is None or len(group) > len(best):
            best = group
    return None if best is None else np.array(best)
