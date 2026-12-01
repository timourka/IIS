"""Short wrist-camera descents and continuous joint setpoints."""
import math

import numpy as np
from scipy.interpolate import PchipInterpolator

from orbit import tilt_pose


def nearest_joint_pose(pose, reference):
    """Use the closest equivalent angles within the UR5e joint range."""
    return [min((q+k*math.tau for k in (-1,0,1) if abs(q+k*math.tau)<=limit),
                key=lambda value:abs(value-r))
            for i,(q,r) in enumerate(zip(pose,reference))
            for limit in (math.pi if i==2 else math.tau,)]


def joint_profile(waypoints, dt, velocity=.8):
    path=[waypoints[0]]
    for pose in waypoints[1:]:
        path.append(nearest_joint_pose(pose,path[-1]))
    points=np.asarray(path,dtype=float)
    distance=np.max(np.abs(np.diff(points,axis=0)),axis=1)
    keep=np.r_[True,distance>1e-8]
    points=points[keep]
    if len(points)<2:
        yield points[-1]
        return
    length=np.r_[0,np.cumsum(distance[keep[1:]])]
    curve=PchipInterpolator(length/length[-1],points,axis=0)
    peak=float(np.abs(curve.derivative()(np.linspace(0,1,400))).max())
    count=max(2,math.ceil(1.55*peak/(velocity*dt)))
    t=np.arange(1,count+1)/count
    yield from curve(t*t*(3-2*t))


def scan_passes(center,seed):
    # Try whole triplets; never replace one direction independently.
    for phase in (55,50,60,45,65):
        passes=[]
        for azimuth in (phase,phase+120,phase-120):
            path=[]
            angles=[]
            current=seed
            minimum=20 if azimuth==phase else (35 if azimuth==phase+120 else 25)
            for angle in range(65,minimum-1,-5):
                try:
                    current=tilt_pose(center,azimuth,angle,.245,current,seed[5])
                except ValueError:
                    break
                if path and max(abs(a-b) for a,b in zip(path[-1],current))>.48:
                    break
                path.append(current)
                angles.append(angle)
            if not angles or angles[-1]!=minimum:
                break
            passes.append((azimuth,angles,path))
        if len(passes)==3:
            return passes
    return []
