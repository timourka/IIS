"""Compare a scan against simulator truth. Never imported by motion control."""
import numpy as np
from scipy.spatial import ConvexHull


def compare_scan(vertices, reference, *, bounds=None):
    estimate = np.asarray(vertices, dtype=float)
    truth = np.asarray(reference, dtype=float)
    a, b = ConvexHull(estimate), ConvexHull(truth)
    if bounds is None:
        lo = np.minimum(estimate.min(axis=0), truth.min(axis=0))
        hi = np.maximum(estimate.max(axis=0), truth.max(axis=0))
    else:
        lo, hi = bounds
    axes = [np.arange(x+.001, y, .002) for x, y in zip(lo, hi)]
    grid = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)

    def inside(hull):
        keep = np.ones(len(grid), dtype=bool)
        for plane in hull.equations:
            keep &= grid @ plane[:3] + plane[3] <= 1e-8
        return keep

    in_a, in_b = inside(a), inside(b)
    iou = float(np.count_nonzero(in_a & in_b) / np.count_nonzero(in_a | in_b))
    midpoint = lambda p: (p.min(axis=0) + p.max(axis=0))/2
    xy_error = float(np.linalg.norm((midpoint(estimate) - midpoint(truth))[:2]))
    height_error = float(abs(estimate[:, 2].max() - truth[:, 2].max()))
    return dict(passed=iou >= .55 and xy_error <= .012 and height_error <= .01,
                volume_iou=iou, xy_error_mm=xy_error*1000, height_error_mm=height_error*1000)
