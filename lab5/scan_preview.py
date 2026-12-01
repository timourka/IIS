"""Tk-ready views for live contour and convex reconstruction."""
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw


def contour_overlay(rgb, mask):
    view = rgb.copy()
    if mask is not None:
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(view, contours, -1, (75, 255, 165), 1, cv2.LINE_AA)
    return view


def mesh_preview(mesh, *, angle=0.75, size=(350, 350), grip=None, outline=False):
    image = Image.new('RGB', size, '#202832')
    if mesh is None:
        return image
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    center = (vertices.max(axis=0) + vertices.min(axis=0))/2
    along = np.array([math.cos(angle), math.sin(angle), 0.])
    right = np.array([-along[1], along[0], 0.])
    up = np.array([-.48*along[0], -.48*along[1], .877])
    depth = np.cross(right, up)
    scale = .62*min(size)/max(float(np.ptp(vertices, axis=0).max()), .005)

    def xy(points):
        p = np.asarray(points)-center
        return np.column_stack((size[0]/2 + scale*(p @ right), size[1]/2 - scale*(p @ up)))

    draw = ImageDraw.Draw(image)
    pix = xy(vertices)
    tris = vertices[faces]
    if outline:
        # An outline conveys the estimated volume without inventing solid faces.
        edges=np.concatenate((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]))
        for u,v in np.unique(np.sort(edges,axis=1),axis=0):
            a,b=pix[u],pix[v]
            count=max(1,math.ceil(np.linalg.norm(b-a)/5))
            for i in range(0,count,2):
                draw.line((tuple(a+(b-a)*i/count),tuple(a+(b-a)*(i+1)/count)),fill='#6896aa')
        return image
    face_depth = tris.mean(axis=1) @ depth
    for i in np.argsort(face_depth):
        a,b,c = tris[i]
        normal = np.cross(b-a,c-a)
        norm = np.linalg.norm(normal)
        diffuse = abs(float(normal @ (depth+up*.4)/norm)) if norm else 0
        shade = min(1, .42+.54*diffuse)
        draw.polygon([tuple(p) for p in pix[faces[i]]], fill=tuple(int(v*shade) for v in (95,204,237)), outline='#436d7f')
    if grip is not None:
        point, normal = grip
        p,q = xy([point, np.asarray(point)+.018*np.asarray(normal)])
        draw.line((tuple(p),tuple(q)), fill='#ffd574',width=3)
        x,y=p
        draw.ellipse((x-4,y-4,x+4,y+4),fill='#ffd574')
    return image
