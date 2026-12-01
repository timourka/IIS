"""Find a cup-sized near-planar patch, including oblique faces."""
import numpy as np
from scipy.spatial import ConvexHull


def surface_grip(mesh, radius=.008):
    vertices=np.asarray(mesh.vertices)
    planes=ConvexHull(vertices).equations
    best=None
    horizontal=None
    for normal in [np.array([0.,0.,1.]),*[p[:3] for p in planes if .53 < p[2] < .92]]:
        # Sample the surface along this normal over a disk. Every point of the
        # patch must be supported by observed hull planes, not the table base.
        u=np.cross(normal,[0.,1.,0.]); u/=np.linalg.norm(u)
        v=np.cross(normal,u)
        basis=np.column_stack((u,v))
        xy=vertices @ basis
        lo,hi=xy.min(axis=0),xy.max(axis=0)
        sample=np.array([[0.,0.]]+[[r*np.cos(a),r*np.sin(a)] for r in (radius/2,radius)
                                     for a in np.linspace(0,2*np.pi,16,endpoint=False)])
        aa,bb=np.meshgrid(*[np.linspace(a+radius,b-radius,11) for a,b in zip(lo,hi)])
        centers=np.column_stack((aa.ravel(),bb.ravel()))
        points=(centers[:,None,:]+sample)@basis.T
        projections=planes[:,:3]@normal
        terms=-planes[:,3]-points@planes[:,:3].T
        upper=np.min(terms[...,projections>1e-7]/projections[projections>1e-7],axis=-1)
        lower=np.max(terms[...,projections < -1e-7]/projections[projections < -1e-7],axis=-1)
        heights=upper.mean(axis=1)
        flatness=np.ptp(upper,axis=1)
        feasible=(upper>=lower+.001).all(axis=1)
        feasible &= (terms[...,abs(projections)<=1e-7]>=-1e-8).all(axis=(1,2))
        feasible &= flatness <= (.0042 if normal[2]>.99 else .0026)
        side_dist=np.linalg.norm(centers-(hi+lo)/2,axis=1)
        for i in np.flatnonzero(feasible):
            point=centers[i]@basis.T+normal*heights[i]
            if point[2]-vertices[:,2].min() < .012:
                continue
            score=flatness[i]+.16*side_dist[i]+(.0015 if normal[2]<.99 else 0)
            if best is None or score<best[0]: best=(score,point,normal)
            if normal[2]>.99 and (horizontal is None or score<horizontal[0]):
                horizontal=(score,point,normal)
    # When a top patch already passes the cup flatness gate, avoid tilting
    # into the rounded edge of the silhouette hull.
    if horizontal is not None:
        best=horizontal
    return None if best is None else (best[1],best[2])


def cup_orientation(normal, yaw=0.):
    """Tool +Y (cup axis) points into the surface."""
    y=-np.asarray(normal,dtype=float)
    x=np.array([np.cos(yaw),np.sin(yaw),0.])
    x-=y*np.dot(x,y)
    x/=np.linalg.norm(x)
    return np.column_stack((x,y,np.cross(x,y))).tolist()
