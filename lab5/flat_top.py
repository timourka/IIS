"""Simplify supported planar faces independent of their orientation."""
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from hull import Mesh


def regularize_top(mesh):
    return _fit_face(mesh)


def regularize_faces(mesh):
    fitted=[]
    # Use the same geometric test on every side, including planes suggested
    # by pairs of long adjacent wall directions on rotated parts.
    hull=ConvexHull(mesh.vertices)
    normals=hull.equations[:,:3]
    triangles=mesh.vertices[hull.simplices]
    areas=np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)
    axes=list(np.eye(3))
    dominant=normals[np.argsort(areas)[-12:]]
    for i,a in enumerate(dominant):
        for b in dominant[:i]:
            axis=np.cross(a,b)
            if np.linalg.norm(axis)<.65: continue
            axis/=np.linalg.norm(axis)
            if max(abs(axis @ v) for v in axes)<.975:
                axes.append(axis)
    # Test independently against the original mesh; an added plane must not
    # manufacture evidence for the next one.
    for axis in (*axes,*[-a for a in axes]):
        ref=np.eye(3)[np.argmin(abs(axis))]
        u=np.cross(ref,axis); u/=np.linalg.norm(u)
        basis=np.column_stack((u,np.cross(axis,u),axis))
        _,level=_fit_face(Mesh(mesh.vertices @ basis,mesh.faces))
        if level is not None:
            fitted.append((axis,level,basis))
    result=mesh
    planes=[]
    for axis,level,basis in fitted:
        rotated=Mesh(result.vertices @ basis,result.faces)
        cut=_clip_face(rotated.vertices,ConvexHull(rotated.vertices),level)
        if cut is not None:
            result=Mesh(cut.vertices @ basis.T,cut.faces)
            planes.append((axis,level))
    return result,planes


def _fit_face(mesh):
    vertices=mesh.vertices
    hull=ConvexHull(vertices)
    triangles=vertices[hull.simplices]
    area=np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)/2
    normal=hull.equations[:,2]
    base,apex=vertices[:,2].min(),vertices[:,2].max()
    span=apex-base
    upper=normal>.15
    if span<.012 or area[normal>.83].sum()<.65*area[upper].sum():
        return mesh,None
    walls=(abs(normal)<.17)&(np.ptp(triangles[:,:,2],axis=1)>.18*span)
    footprint=ConvexHull(vertices[:,:2]).volume
    if area[walls].sum()<.8*footprint or not walls.any():
        return mesh,None
    wall_top=triangles[walls,:,2].max(axis=1)
    order=np.argsort(wall_top)
    cumulative=np.cumsum(area[walls][order])
    level=wall_top[order[np.searchsorted(cumulative,.84*cumulative[-1])]]
    if not base+.64*span<=level<=apex-.002:
        return mesh,None
    clipped=_clip_face(vertices,hull,level)
    if clipped is None:
        return mesh,None
    cap=clipped.vertices[np.abs(clipped.vertices[:,2]-level)<1e-8,:2]
    try:
        if len(cap)<3 or ConvexHull(cap).volume<.72*footprint:
            return mesh,None
    except QhullError:
        return mesh,None
    return clipped,float(level)


def _clip_face(vertices,hull,level):
    cut=list(vertices[vertices[:,2]<=level])
    for a,b in sorted({tuple(sorted((int(a),int(b)))) for face in hull.simplices
                       for a,b in zip(face,np.roll(face,-1))}):
        p,q=vertices[a],vertices[b]
        if (p[2]-level)*(q[2]-level)<0:
            cut.append(p+(q-p)*((level-p[2])/(q[2]-p[2])))
    cut=np.array(cut)
    try:
        faces=ConvexHull(cut).simplices
    except (QhullError,ValueError):
        return None
    return Mesh(cut,faces)
