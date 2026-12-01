"""Adaptive descent and conservative table clearance for the Webots cell."""
import math

import numpy as np

from arm_kinematics import AXES, FIXED, OFFSETS, rotate
from orbit import CAMERA_TRANSLATION, CAMERA_YAW

TABLE_MIN_XY=np.array([.16,-.5])
TABLE_MAX_XY=np.array([.86,.5])
MARGIN=.008

# Collision primitives from TrainingUR5e.proto, indexed by the moving link.
# Each has local centre, local cylinder axis (Y or Z), length and radius.
LINKS=(
    (((0,0,0),2,.135,.059),((0,.03,0),1,.093,.059)),
    (((0,0,.22),2,.407,.059),((0,0,0),1,.133,.059),((0,-.005,.424),1,.149,.059)),
    (((0,0,.207),2,.36,.038),((0,-.001,.39),1,.109,.039),
     ((0,.06,0),1,.166,.058),((0,0,.07),2,.18,.04)),
    (((0,.089,0),1,.086,.038),((0,.126,0),1,.112,.038)),
    (((0,-.001,.0995),1,.108,.04),((0,-.001,.0676),2,.043,.038)),
    (((0,.07,0),1,.048,.038),((0,.09,0),1,.018,.032)),
)


def next_camera_height(current, top, dt, speed=.020, tolerance=.002):
    remaining=current-top
    if remaining<=tolerance+1e-9:
        return None
    return current-min(remaining-tolerance, speed*dt, 3*remaining*dt)


def tabletop_clearance(joints,table):
    origins=[]
    rotation=np.eye(3)
    point=np.array([0.,0.,.7])
    for offset,axis,fixed,q in zip(OFFSETS,AXES,FIXED,joints):
        point=point+rotation@offset
        rotation=rotation@rotate(axis,q+fixed)
        origins.append((point,rotation))

    clear=math.inf

    def consider(center,extent):
        nonlocal clear
        if np.all(center[:2]+extent[:2]>=TABLE_MIN_XY-MARGIN) and np.all(center[:2]-extent[:2]<=TABLE_MAX_XY+MARGIN):
            clear=min(clear,float(center[2]-extent[2]-table))

    def cylinder(p,r,center,axis,length,radius):
        direction=r[:,axis]
        extent=abs(direction)*length/2+radius*np.sqrt(np.maximum(0.,1-direction**2))
        consider(p+r@center,extent)

    for (p,r),primitives in zip(origins,LINKS):
        for params in primitives:
            cylinder(p,r,*params)
    tool=point+.10*rotation[:,1]
    cylinder(tool,rotation,(0,.05,0),1,.10,.015)
    consider(tool+rotation@[0,.11,0],abs(rotation)@[.020,.010,.020])
    camera_rotation=rotation@rotate('z',CAMERA_YAW)
    consider(tool+rotation@CAMERA_TRANSLATION,abs(camera_rotation)@[.020,.0175,.0175])
    return clear


def clear_segment(start,end,table):
    a,b=np.asarray(start),np.asarray(end)
    count=max(2,math.ceil(np.max(abs(a-b))/.008))
    return all(tabletop_clearance(a+t*(b-a),table)>=MARGIN for t in np.linspace(0,1,count+1))
