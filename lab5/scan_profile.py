"""Opt-in timings for the scan, including its reconstruction worker."""
from collections import defaultdict
from contextlib import contextmanager
from functools import wraps
import json
import os
from pathlib import Path
from statistics import median, quantiles
from threading import Lock
from time import perf_counter


class ScanProfile:
    def __init__(self, folder):
        self.folder=Path(folder)
        self.samples=defaultdict(list)
        self.lock=Lock()
        self.largest=0

    def wrap(self, name, fn):
        @wraps(fn)
        def timed(*args, **kwargs):
            start=perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                elapsed=1000*(perf_counter()-start)
                with self.lock:
                    self.samples[name].append(elapsed)
                if name=='dedup' and len(args[0])>self.largest:
                    import numpy as np
                    self.largest=len(args[0])
                    np.savez(self.folder/'profile_planes.npz',
                             normals=[n for n,_ in args[0]],levels=[d for _,d in args[0]],
                             angle=kwargs['angle'],offset=kwargs['offset'])
        return timed

    def save(self):
        data={name:dict(calls=len(values),total_ms=round(sum(values),2),
                        median_ms=round(median(values),3),
                        p95_ms=round(quantiles(values,n=20,method='inclusive')[18] if len(values)>1 else values[0],3))
              for name,values in self.samples.items()}
        (self.folder/'scan_profile.json').write_text(json.dumps(data,indent=2),encoding='utf-8')


@contextmanager
def profile_scan(folder, globals_):
    if not folder or os.getenv('PICKER_PROFILE')!='1':
        yield
        return
    import hull
    profile=ScanProfile(folder)
    hooks=[(globals_,'reconstruct_hull','hull_rebuild'),(globals_,'refine_hull','hull_refine'),
           (globals_,'regularize_faces','regularize'),(globals_,'tilt_from_origin','ik'),
           (vars(hull),'_dedup','dedup'),(vars(hull),'_silhouette_planes','silhouette_planes'),
           (vars(hull),'_halfspace_vertices','halfspace')]
    original=[(namespace,key,namespace[key]) for namespace,key,_ in hooks]
    try:
        for namespace,key,label in hooks:
            namespace[key]=profile.wrap(label,namespace[key])
        yield
    finally:
        for namespace,key,fn in original:
            namespace[key]=fn
        profile.save()
