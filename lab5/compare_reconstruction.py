"""Replay three reconstruction methods on exactly the same recorded observations."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from hull import Mesh
from rgb_refinement import METHODS, reconstruct_rgb
from scan_acceptance import compare_scan


def evaluate(folder, part, methods, *, world_grid=False):
    with np.load(folder/'reconstruction_input.npz', allow_pickle=False) as data:
        images = data['rgb']
        observations = list(zip(zip(data['K'], data['r'], data['t'], strict=True),
                                data['masks'], strict=True))
        baseline = Mesh(data['vertices'], data['faces'])
    truth = np.asarray(json.loads((folder/'truth.json').read_text(encoding='utf-8'))[part])
    # Build all variants before scoring so even --method uses the same grid.
    models = {}
    for method in METHODS:
        start = perf_counter()
        if method == 'silhouettes':
            models[method] = baseline, dict(triangulated=0, supported=0), None
        else:
            mesh, diagnostics = reconstruct_rgb(images, observations, method)
            models[method] = mesh, diagnostics, perf_counter()-start
    all_points = np.concatenate([truth, *(mesh.vertices for mesh, _, _ in models.values() if mesh is not None)])
    bounds = all_points.min(0), all_points.max(0)
    if world_grid:
        bounds = np.floor(bounds[0]/.002)*.002, np.ceil(bounds[1]/.002)*.002
    for method in methods:
        mesh, diagnostics, seconds = models[method]
        score = compare_scan(mesh.vertices, truth, bounds=bounds) if mesh is not None else None
        height = float((mesh.vertices[:, 2].max()-truth[:, 2].max())*1000) if mesh is not None else None
        yield dict(part=part, method=method, frames=len(images), status='built' if score else 'insufficient_data',
                   volume_iou=score['volume_iou'] if score else None,
                   height_error_mm=score['height_error_mm'] if score else None,
                   signed_height_error_mm=height, reconstruction_s=seconds, **diagnostics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path(__file__).parent/'results')
    parser.add_argument('--output', type=Path, default=Path(__file__).parent/'publication/reconstruction_comparison.csv')
    parser.add_argument('--method', choices=(*METHODS, 'all'), default='all')
    parser.add_argument('--world-grid', action='store_true', help='Anchor 2 mm grid to world coordinates')
    args = parser.parse_args()
    methods = tuple(METHODS) if args.method=='all' else (args.method,)
    rows = [row for part in ('PART0', 'PART1', 'PART2')
            for row in evaluate(args.results/f'{part.lower()}-scan-rgb', part, methods, world_grid=args.world_grid)]
    with args.output.open('w', encoding='utf-8', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        value = row['volume_iou']
        iou = 'no mesh' if value is None else f'{value:.2%}'
        print('{part} {method:11s} views={frames} points={triangulated}/{supported} '.format(**row) + f'IoU={iou}')


if __name__ == '__main__':
    main()
