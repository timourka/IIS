"""Convex visual hull from silhouettes, and a certified flat grip.

Webots cameras are the tuples geometry.camera returns. A convex body projects
to a convex silhouette, so each boundary pixel is a supporting plane through
the optical centre. The solid is the intersection of those halfspaces with the
world bounds. Bounds close an unbounded cone (the lower plane is the table);
they are not a reconstruction by themselves.

Masks are rasterized and sometimes tight or speckled. Specks are dropped, the
silhouette is filled to its convex hull, and one pixel of dilation keeps a
tight or rasterized outline from cutting the solid. Image-border pixels
abstain: a frame edge is not a measured tangent, so the hull is not a
rectangular crop of the picture.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError, cKDTree

from geometry import _Rt


class Mesh:
    """Triangle mesh of one convex polyhedron."""

    def __init__(self, vertices, faces):
        self.vertices = np.asarray(vertices, dtype=float).reshape(-1, 3)
        self.faces = np.asarray(faces, dtype=int).reshape(-1, 3)


def simplify_preview(mesh, max_vertices=64):
    """Budget the display mesh only; keep the exact hull for geometry and motion."""
    if len(mesh.vertices)<=max_vertices:
        return mesh
    points=mesh.vertices
    chosen=list(dict.fromkeys([*points.argmin(axis=0),*points.argmax(axis=0)]))
    nearest=np.full(len(points),np.inf)

    def update(index):
        delta=points-points[index]
        np.minimum(nearest,np.einsum('ij,ij->i',delta,delta),out=nearest)

    for index in chosen:
        update(index)
    while len(chosen)<max_vertices:
        index=int(nearest.argmax())
        if nearest[index]<=0:
            break
        chosen.append(index)
        update(index)
    subset=points[chosen]
    return Mesh(subset,ConvexHull(subset).simplices)


def reconstruct_hull(observations, bounds, *, step=0.002):
    """Intersect silhouette halfspaces into a convex mesh.

    observations: sequence of (cam, binary mask). At least two views.
    bounds: ((xmin, ymin, zmin), (xmax, ymax, zmax)), metres.
    step: geometric tolerance in metres. Boundary rays are thinned to this
    scale, and vertices closer than this are merged. Smaller tightens the
    hull and costs more planes.
    """
    if len(observations) < 2:
        raise ValueError('Need at least two views')
    return _build_hull(observations,bounds,step)


def silhouette_preview(observation,bounds):
    """A single silhouette bounds possible volume but cannot measure depth."""
    return _build_hull([observation],bounds,.002)


def refine_hull(mesh, observation, bounds):
    """Intersect the current volume with one new silhouette, without replaying old frames."""
    cam,mask=observation
    added=_silhouette_planes(cam,mask,.002)
    if not added:
        raise ValueError('No silhouette constraints')
    hull=ConvexHull(mesh.vertices)
    planes=[(row[:3],-row[3]) for row in hull.equations]+added
    vertices=_halfspace_vertices(planes,*bounds,tol=.0001)
    try:
        return Mesh(vertices,ConvexHull(vertices).simplices)
    except (ValueError,QhullError) as exc:
        raise ValueError('Silhouettes do not enclose a volume') from exc


def _build_hull(observations,bounds,step):
    step = float(step)
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError('Invalid step')
    lo = np.asarray(bounds[0], dtype=float).reshape(3)
    hi = np.asarray(bounds[1], dtype=float).reshape(3)
    if not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(hi <= lo):
        raise ValueError('Invalid bounds')

    bound = _bound_planes(lo, hi)
    measured = []
    for cam, mask in observations:
        measured.extend(_silhouette_planes(cam, mask, step))
    if len(measured) < 4:
        raise ValueError('Not enough silhouette constraints')

    planes = bound + _dedup(measured, angle=np.deg2rad(1.5), offset=step)
    vertices = _halfspace_vertices(planes, lo, hi, tol=max(1e-5, step * 0.05))
    if len(vertices) < 4 or _is_bare_bounds(vertices, lo, hi, step):
        raise ValueError('Silhouettes do not enclose a volume')
    try:
        faces = ConvexHull(vertices).simplices
    except QhullError as exc:
        raise ValueError('Silhouettes do not enclose a volume') from exc
    if len(faces) < 4:
        raise ValueError('Silhouettes do not enclose a volume')
    return Mesh(vertices, faces)


def flat_grip(mesh, radius=0.008):
    """Point and outward unit normal where a disk of `radius` lies on one face.

    The base (lowest near-horizontal face, the table contact) is excluded.
    Returns (point_xyz, normal_xyz) or None when no remaining face can hold
    the disk. A tetrahedron therefore yields an oblique face, not the base.
    """
    radius = float(radius)
    if not np.isfinite(radius) or radius < 0.0:
        raise ValueError('Invalid radius')
    vertices = np.asarray(mesh.vertices, dtype=float).reshape(-1, 3)
    faces = np.asarray(mesh.faces, dtype=int).reshape(-1, 3)
    if len(vertices) < 4 or len(faces) == 0:
        return None

    polygons = _supporting_polygons(vertices, faces)
    if not polygons:
        return None
    base = _base_index(polygons)
    best = None
    for index, (poly, normal) in enumerate(polygons):
        if index == base:
            continue
        point, clearance = _chebyshev(poly, normal)
        if point is None or clearance + 1e-9 < radius:
            continue
        if abs(np.dot(normal, point - poly[0])) > 1e-4:
            continue
        if not _point_in_polygon(point, poly, normal):
            continue
        # A usable cup faces the robot, not the floor.
        if normal[2] < 0.15:
            continue
        score = (clearance - radius, float(point[2]))
        if best is None or score > best[0]:
            best = (score, point, normal)
    if best is None:
        return None
    return best[1], best[2]


def _bound_planes(lo, hi):
    """Inward bounds: n·x <= d."""
    planes = []
    for axis in range(3):
        normal = np.zeros(3)
        normal[axis] = 1.0
        planes.append((normal.copy(), float(hi[axis])))
        normal[axis] = -1.0
        planes.append((normal, float(-lo[axis])))
    return planes


def _silhouette_planes(cam, mask, step):
    image = np.asarray(mask)
    if image.ndim != 2:
        raise ValueError('Mask must be a single channel image')
    binary = image > 0
    if int(binary.sum()) < 3:
        return []
    if binary[[0,-1],:].any() or binary[:,[0,-1]].any():
        return []
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), 8)
    if count < 2:
        return []
    ys, xs = np.nonzero(labels == (1+np.argmax(stats[1:, cv2.CC_STAT_AREA])))
    vertices = cv2.convexHull(np.column_stack((xs,ys)).astype(np.float32)).reshape(-1,2)
    if len(vertices) < 3:
        return []
    K, R, t = _Rt(cam)
    origin = -R.T @ t
    planes = []
    center = vertices.mean(axis=0)
    for a,b in zip(vertices,np.roll(vertices,-1,axis=0)):
        edge=b-a
        outward=np.array([edge[1],-edge[0]],dtype=float)
        outward/=np.linalg.norm(outward)
        if outward @ (a-center)<0: outward=-outward
        # Pixel-centre quantization; offset the silhouette support by one pixel.
        u,v=a+outward
        image_normal = np.array([-outward[0]*(u-K[0,2])-outward[1]*(v-K[1,2]),
                                 -outward[0]*K[0,0],-outward[1]*K[1,1]])
        normal=R.T @ image_normal
        normal/=np.linalg.norm(normal)
        planes.append((normal,float(normal @ origin)))
    return planes


def _prepare_mask(binary):
    """Largest blob, filled to a convex silhouette, then one pixel of dilation.

    Dilation covers a tight mask and the one-pixel uncertainty of rasterization.
    Filling removes holes that would otherwise open the cone.
    """
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        binary.astype(np.uint8), 8)
    if count <= 1:
        return binary
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    blob = labels == keep
    ys, xs = np.nonzero(blob)
    if len(xs) < 3:
        return blob
    hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.float32))
    filled = np.zeros(binary.shape, np.uint8)
    cv2.fillConvexPoly(filled, np.rint(hull).astype(np.int32), 1)
    return _dilate(filled.astype(bool))


def _dilate(binary):
    padded = np.pad(binary, 1, constant_values=False)
    height, width = binary.shape
    acc = np.zeros((height, width), dtype=np.uint8)
    for dy in range(3):
        for dx in range(3):
            acc += padded[dy:dy + height, dx:dx + width]
    return acc > 0


def _erode(binary):
    padded = np.pad(binary, 1, constant_values=False)
    height, width = binary.shape
    acc = np.zeros((height, width), dtype=np.uint8)
    for dy in range(3):
        for dx in range(3):
            acc += padded[dy:dy + height, dx:dx + width]
    return acc == 9


def _contour_samples(binary, step):
    """Boundary pixels, evenly in angle, never the image frame itself."""
    height, width = binary.shape
    edge = binary & ~_erode(binary)
    if not edge.any():
        edge = binary
    ys, xs = np.nonzero(edge)
    interior = (xs > 0) & (ys > 0) & (xs < width - 1) & (ys < height - 1)
    xs, ys = xs[interior], ys[interior]
    if len(xs) < 3:
        return np.zeros((0, 2))
    points = np.stack([xs.astype(float), ys.astype(float)], axis=1)
    centre = points.mean(axis=0)
    angle = np.arctan2(points[:, 1] - centre[1], points[:, 0] - centre[0])
    order = np.argsort(angle)
    points = points[order]
    budget = int(np.clip(round(0.02 / step), 12, 24))
    keep = {
        int(np.argmin(points[:, 0])), int(np.argmax(points[:, 0])),
        int(np.argmin(points[:, 1])), int(np.argmax(points[:, 1])),
    }
    if len(points) > budget:
        keep.update(int(i) for i in np.linspace(0, len(points) - 1, budget))
    else:
        keep.update(range(len(points)))
    chosen_points = points[sorted(keep)]
    chosen = []
    count = len(chosen_points)
    for index in range(count):
        outward = _contour_outward(chosen_points, index)
        if outward is None:
            continue
        chosen.append((chosen_points[index, 0], chosen_points[index, 1], outward))
    return chosen


def _contour_outward(points, index):
    """Unit image normal of the ordered contour, pointing out of the solid."""
    previous = points[(index - 1) % len(points)]
    nxt = points[(index + 1) % len(points)]
    # A thinned sample must not borrow a neighbour from the far side of a
    # corner: the tangent is the local edge, not the chord across the gap.
    here = points[index]
    if np.linalg.norm(nxt - here) > np.linalg.norm(here - previous) * 3.0:
        nxt = here + (here - previous)
    elif np.linalg.norm(here - previous) > np.linalg.norm(nxt - here) * 3.0:
        previous = here - (nxt - here)
    tangent = nxt - previous
    length = np.linalg.norm(tangent)
    if length < 1e-9:
        return None
    # points run by increasing angle about the mask centre, so CCW, and
    # rotating the tangent clockwise points outside the silhouette.
    return np.array([tangent[1], -tangent[0]]) / length


def _pixel_plane(origin, rotation_cw, K, pixel, outward):
    """Outward halfspace through the camera and a boundary pixel: n·x <= n·origin.

    Camera local axes are +X forward, +Y left, +Z up. Image +u is right and
    +v is down, so an image step (du, dv) is camera (-dY, -dZ).
    """
    u, v = pixel
    local = np.array([
        1.0,
        -(float(u) - K[0, 2]) / K[0, 0],
        -(float(v) - K[1, 2]) / K[1, 1],
    ])
    direction = rotation_cw.T @ local
    direction = direction / np.linalg.norm(direction)
    local_n = np.array([0.0, -outward[0], -outward[1]])
    normal = rotation_cw.T @ local_n
    normal = normal - direction * np.dot(normal, direction)
    length = np.linalg.norm(normal)
    if length < 1e-9:
        return None
    normal = normal / length
    return normal, float(np.dot(normal, origin))


def _dedup(planes, angle, offset):
    if not planes:
        return []
    normals=np.stack([n for n,_ in planes])
    levels=np.array([level for _,level in planes])
    return [planes[i] for i in _dedup_indices(normals,levels,angle,offset)]


def _dedup_indices(normals,levels,angle,offset):
    # Unit normals: dot(a,b) > cos(angle) implies chord distance below
    # sqrt(2-2*cos(angle)). Query only around planes actually kept.
    limit = np.cos(angle)
    radius=np.sqrt(2-2*limit)+1e-10
    tree=cKDTree(normals)
    suppressed=np.zeros(len(normals),dtype=bool)
    kept=[]
    for i,normal in enumerate(normals):
        if suppressed[i]:
            continue
        kept.append(i)
        neighbors=np.asarray(tree.query_ball_point(normal,radius),dtype=int)
        neighbors=neighbors[(neighbors>i) & (abs(levels[neighbors]-levels[i])<=offset)]
        suppressed[neighbors[normals[neighbors] @ normal > limit]]=True
    return kept


def _halfspace_vertices(planes, lo, hi, tol):
    """Get a strictly interior point before clipping all supporting planes."""
    normals = np.stack([normal for normal, _level in planes])
    levels = np.array([level for _normal, level in planes], dtype=float)
    origin = linprog([0,0,0,-1], A_ub=np.column_stack((normals,np.ones(len(normals)))),
                     b_ub=levels,bounds=[(None,None)]*4, method='highs')
    if not origin.success or origin.x[3] <= tol:
        return np.zeros((0, 3))
    try:
        return HalfspaceIntersection(np.column_stack((normals,-levels)),origin.x[:3]).intersections
    except QhullError:
        return np.zeros((0,3))


def _is_bare_bounds(vertices, lo, hi, step):
    """True when the polyhedron is just the bound box, so silhouettes did nothing."""
    tol = max(step, 1e-4)
    spans = np.all(np.abs(vertices.min(axis=0) - lo) <= tol) and \
        np.all(np.abs(vertices.max(axis=0) - hi) <= tol)
    return bool(spans)


def _convex_faces(vertices):
    """Outward triangles. Coplanar triples are kept; grip groups them by plane."""
    centre = vertices.mean(axis=0)
    count = len(vertices)
    scale = np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0)) + 1e-9
    faces = []
    seen = set()
    for i in range(count):
        for j in range(i + 1, count):
            for k in range(j + 1, count):
                normal = np.cross(vertices[j] - vertices[i], vertices[k] - vertices[i])
                area = np.linalg.norm(normal)
                if area < 1e-12 * scale:
                    continue
                normal = normal / area
                offset = np.dot(normal, vertices[i])
                side = vertices @ normal - offset
                side[[i, j, k]] = 0.0
                if not (np.all(side <= 1e-5) or np.all(side >= -1e-5)):
                    continue
                if np.dot(normal, vertices[i] - centre) < 0.0:
                    tri = (i, k, j)
                else:
                    tri = (i, j, k)
                key = tuple(sorted(tri))
                if key in seen:
                    continue
                seen.add(key)
                faces.append(tri)
    if not faces:
        return np.zeros((0, 3), dtype=int)
    return np.asarray(faces, dtype=int)


def _supporting_polygons(vertices, faces):
    """One convex polygon per supporting plane, ordered CCW about the outward normal."""
    centre = vertices.mean(axis=0)
    groups = []
    for tri in faces:
        poly = vertices[tri]
        normal = np.cross(poly[1] - poly[0], poly[2] - poly[0])
        length = np.linalg.norm(normal)
        if length < 1e-12:
            continue
        normal = normal / length
        if np.dot(normal, poly[0] - centre) < 0.0:
            normal = -normal
        level = float(np.dot(normal, poly[0]))
        placed = False
        for group in groups:
            gap = abs(np.dot(group[0], poly).mean() - group[1])
            if np.dot(group[0], normal) > np.cos(np.deg2rad(8.0)) and gap < 0.002:
                group[2].append(poly)
                placed = True
                break
        if not placed:
            groups.append([normal, level, [poly]])
    polygons = []
    for normal, level, triangles in groups:
        stacked = np.concatenate(triangles, axis=0)
        polygon = _planar_hull(stacked, normal)
        if polygon is None or len(polygon) < 3:
            continue
        polygons.append((polygon, normal))
    return polygons


def _planar_hull(points, normal):
    axis_x = points[1] - points[0]
    if np.linalg.norm(axis_x) < 1e-12:
        return None
    axis_x = axis_x / np.linalg.norm(axis_x)
    axis_y = np.cross(normal, axis_x)
    length = np.linalg.norm(axis_y)
    if length < 1e-12:
        return None
    axis_y = axis_y / length
    origin = points[0]
    flat = np.stack([
        (points - origin) @ axis_x,
        (points - origin) @ axis_y,
    ], axis=1)
    hull = _monotone_chain(flat)
    if hull is None:
        return None
    return origin + hull[:, 0:1] * axis_x + hull[:, 1:2] * axis_y


def _monotone_chain(points):
    order = np.lexsort((points[:, 1], points[:, 0]))
    ordered = points[order]
    unique = [ordered[0]]
    for point in ordered[1:]:
        if np.linalg.norm(point - unique[-1]) > 1e-8:
            unique.append(point)
    if len(unique) < 3:
        return None

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    lower = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 1e-12:
            lower.pop()
        lower.append(point)
    upper = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 1e-12:
            upper.pop()
        upper.append(point)
    ring = lower[:-1] + upper[:-1]
    if len(ring) < 3:
        return None
    polygon = np.asarray(ring, dtype=float)
    area = 0.0
    for index in range(len(polygon)):
        x1, y1 = polygon[index]
        x2, y2 = polygon[(index + 1) % len(polygon)]
        area += x1 * y2 - x2 * y1
    if area < 0.0:
        polygon = polygon[::-1]
    return polygon


def _base_index(polygons):
    """Lowest face that faces down, else the lowest face of any orientation."""
    facing = []
    for index, (poly, normal) in enumerate(polygons):
        if normal[2] < -0.85:
            facing.append((float(poly[:, 2].mean()), index))
    if facing:
        facing.sort()
        return facing[0][1]
    return min(range(len(polygons)), key=lambda i: float(polygons[i][0][:, 2].mean()))


def _chebyshev(poly, normal):
    """Centre and radius of a largest circle inside a convex polygon."""
    axis_x = poly[1] - poly[0]
    span = np.linalg.norm(axis_x)
    if span < 1e-12:
        return None, 0.0
    axis_x = axis_x / span
    axis_y = np.cross(normal, axis_x)
    axis_y = axis_y / np.linalg.norm(axis_y)
    origin = poly[0]
    flat = np.stack([(poly - origin) @ axis_x, (poly - origin) @ axis_y], axis=1)
    lines = []
    count = len(flat)
    for index in range(count):
        start = flat[index]
        end = flat[(index + 1) % count]
        edge = end - start
        length = np.linalg.norm(edge)
        if length < 1e-12:
            continue
        inward = np.array([-edge[1], edge[0]]) / length
        lines.append((inward, float(np.dot(inward, start))))
    if len(lines) < 3:
        return None, 0.0
    best = None
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            for k in range(j + 1, len(lines)):
                matrix = np.array([
                    [lines[i][0][0], lines[i][0][1], -1.0],
                    [lines[j][0][0], lines[j][0][1], -1.0],
                    [lines[k][0][0], lines[k][0][1], -1.0],
                ])
                if abs(np.linalg.det(matrix)) < 1e-10:
                    continue
                solved = np.linalg.solve(matrix, [lines[i][1], lines[j][1], lines[k][1]])
                if not np.isfinite(solved).all() or solved[2] <= 1e-8:
                    continue
                centre = solved[:2]
                clearance = float(solved[2])
                if any(np.dot(direction, centre) - clearance < level - 1e-7
                       for direction, level in lines):
                    continue
                if best is None or clearance > best[0]:
                    best = (clearance, centre)
    if best is None:
        return None, 0.0
    clearance, centre = best
    point = origin + centre[0] * axis_x + centre[1] * axis_y
    point = point - normal * np.dot(normal, point - poly[0])
    return point, clearance


def _point_in_polygon(point, poly, normal):
    axis_x = poly[1] - poly[0]
    axis_x = axis_x / np.linalg.norm(axis_x)
    axis_y = np.cross(normal, axis_x)
    axis_y = axis_y / np.linalg.norm(axis_y)
    flat = np.stack([(poly - point) @ axis_x, (poly - point) @ axis_y], axis=1)
    winding = 0.0
    for index in range(len(flat)):
        x1, y1 = flat[index]
        x2, y2 = flat[(index + 1) % len(flat)]
        winding += x1 * y2 - x2 * y1
    return winding > 1e-8
