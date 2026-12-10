"""Closed-loop silhouette capture from the one wrist RGB camera."""
import json
import math
from concurrent.futures import ThreadPoolExecutor
from time import monotonic

import numpy as np
from PIL import Image

from geometry import _center, project, ray_to_plane
from flat_top import regularize_faces
from hull import reconstruct_hull, refine_hull, silhouette_preview, simplify_preview
from neural import Masker
from live_scan import scan_passes
from low_scan import clear_segment, next_camera_height, tabletop_clearance, MARGIN
from orbit import tilt_from_origin
from scan_preview import contour_overlay, mesh_preview
from scan_profile import profile_scan
from tracking import ContourTracker


def scan_bounds(floor, table):
    x,y,_ = floor
    return np.array([x-.115,y-.115,table]), np.array([x+.115,y+.115,table+.14])


def sample_separated(origin, others):
    return all(np.linalg.norm(np.asarray(origin)-p) >= .023 for p in others)


def scan(cell, prompt, table, weights=None, folder=None, progress=None, *, method='silhouettes', record=False):
    if record and method!='silhouettes':
        raise ValueError('Для записи сравнения выберите метод «Силуэты»')
    with profile_scan(folder,globals()), ThreadPoolExecutor(max_workers=1) as preview_worker:
        return _scan(cell,prompt,table,weights,folder,progress,preview_worker,method,record)


def _scan(cell, prompt, table, weights, folder, progress, preview_worker, method, record):
    rgb, cam = cell.frame()
    first = Masker(weights).segment(rgb,prompt)
    tracker = ContourTracker(rgb,first)
    tracked = tracker.find(rgb,prompt)
    if tracked is None or not tracked[prompt[1],prompt[0]]:
        raise ValueError('Не удалось выделить целиком выбранную деталь')
    ys,xs=np.nonzero(tracked)
    pixel=(xs.mean(),ys.mean())
    floor=ray_to_plane(pixel,cam,table)
    center=ray_to_plane(pixel,cam,table+.025)
    bounds=scan_bounds(floor,table)
    observations=[(cam,tracked)]
    silhouette=method=='silhouettes'
    images=[rgb.copy()] if record or method!='silhouettes' else None
    origins=[_center(cam)]
    views=[]
    primary=[]
    mesh=None
    live_mesh=None
    preview_job=None
    preview_source=None
    frames=0
    if folder:
        Image.fromarray(contour_overlay(rgb,tracked)).save(folder/'scan_start.png')
    if progress:
        if silhouette:
            live_mesh=(silhouette_preview(observations[0],bounds),True)
        progress(rgb,tracked,live_mesh[0] if live_mesh else None,'Первый кадр осмотра',None,silhouette)

    def analyze(rgb, model, aim, previous, positions, baseline, prior=None):
        prediction=project([aim],model)[0]
        if not np.isfinite(prediction).all():
            return None,None
        mask=tracker.find(rgb,prediction,gate=55)
        origin=_center(model)
        if mask is None or not all(np.linalg.norm(origin-p)>=baseline for p in positions):
            return mask,None
        if not silhouette:
            return mask,True
        try:
            if prior is not None:
                return mask,refine_hull(prior,(model,mask),bounds)
            return mask,reconstruct_hull([*previous,(model,mask)],bounds)
        except ValueError:
            return mask,None

    def publish(rgb, model, mask, candidate):
        nonlocal mesh,center,frames,live_mesh,preview_job,preview_source
        frames+=1
        origin=_center(model)
        delta=origin-center
        angle=math.degrees(math.atan2(delta[2],np.linalg.norm(delta[:2])))
        if candidate is not None:
            observations.append((model,mask))
            if images is not None:
                images.append(rgb.copy())
            origins.append(origin)
            views.append(float(angle))
            if silhouette:
                mesh=candidate
                if len(observations)>=4:
                    center=(mesh.vertices.max(0)+mesh.vertices.min(0))/2
        if progress:
            # Work on the latest mesh in parallel with the arm, including the
            # return and transition between passes. Never queue stale previews.
            if preview_job is not None and preview_job.done():
                live_mesh=(preview_job.result(),True)
                preview_job=None
            if preview_job is None and mesh is not None and len(observations)>=4 and mesh is not preview_source:
                preview_source=mesh
                preview_job=preview_worker.submit(simplify_preview,mesh)
            model,outline=live_mesh if live_mesh is not None else (None,False)
            note=' · пунктир: граница по силуэтам' if outline else ''
            progress(rgb,mask,model,f'Угол к столу: {angle:.0f}° · контуров: {len(observations)}{note}', None,outline)

    def observe(_):
        rgb,model=cell.frame()
        mask,candidate=analyze(rgb,model,center,observations,origins,.023)
        publish(rgb,model,mask,candidate)
        if folder and candidate is not None:
            Image.fromarray(contour_overlay(rgb,mask)).save(folder/f'view_{len(observations):02d}.png')

    def descend(path):
        if mesh is None:
            return dict(reason='no_mesh',samples=[],motion_ticks=0)
        dt=cell.dt/1000
        commanded=cell.joints()
        path[0]=commanded
        origin=_center(cell.frame()[1])
        aim=center.copy()
        clearance=minimum=tabletop_clearance(commanded,table)
        reason='time_limit'
        records=[]
        pending=None
        last_valid=monotonic()
        last_seen_z=origin[2]

        def consume(job, rgb, model, tick):
            mask,candidate=job.result()
            publish(rgb,model,mask,candidate)
            assert mesh is not None
            records.append(dict(tick=tick,camera_mm=1000*(_center(model)[2]-table),
                                top_mm=1000*(mesh.vertices[:,2].max()-table),
                                accepted=candidate is not None))
            return mask is not None

        with ThreadPoolExecutor(max_workers=1) as worker:
            for tick in range(math.ceil(18/dt)):
                current=cell.joints()
                clearance=tabletop_clearance(current,table)
                minimum=min(clearance,minimum)
                if clearance<MARGIN:
                    cell.set_joints(current)
                    raise RuntimeError('Фактический зазор над столом меньше допустимого')
                if pending is not None and pending[0].done():
                    if consume(*pending):
                        last_valid=monotonic()
                        last_seen_z=_center(pending[2])[2]
                    pending=None
                if monotonic()-last_valid>2.5:
                    reason='no_new_contour'
                    break
                top=float(mesh.vertices[:,2].max())
                # Slow down as the newest processed frame ages, without
                # stopping at intermediate poses or waiting on the worker.
                lag=max(0.,last_seen_z-origin[2])
                speed=.020/(1+(lag/.008)**2)
                height=next_camera_height(origin[2],top,dt,speed=speed)
                if height is None:
                    reason='level_reached'
                    break
                target_origin=origin.copy()
                target_origin[2]=height
                try:
                    target=tilt_from_origin(aim,target_origin,commanded,path[0][5],tracking=True)
                except ValueError:
                    reason='unreachable'
                    break
                if max(abs(a-b) for a,b in zip(current,target))>.045:
                    reason='motion_blocked'
                    break
                if not clear_segment(current,target,table):
                    reason='clearance'
                    break
                cell.set_joints(target)
                cell.step()
                commanded=target
                origin=target_origin
                path.append(target)
                if pending is None:
                    rgb,model=cell.frame()
                    job=worker.submit(analyze,rgb,model,center,(),tuple(origins),.002,mesh)
                    pending=(job,rgb,model,tick)
            cell.set_joints(cell.joints())
            if pending is not None:
                consume(*pending)
        return dict(reason=reason,samples=records,motion_ticks=len(path)-1,
                    final_camera_mm=1000*(_center(cell.frame()[1])[2]-table),
                    min_clearance_mm=1000*minimum,margin_mm=1000*MARGIN)

    start=cell.joints()
    passes=scan_passes(center,start)
    planned_center=center.copy()
    end_views=[]
    low_views=[]
    if len(passes)!=3:
        raise ValueError('Не удалось построить три доступных боковых прохода')
    for index,(azimuth,angles,path) in enumerate(passes):
        try:
            cell.follow(path,observe)
            rgb,model=cell.frame()
            delta=_center(model)-planned_center
            actual=math.degrees(math.atan2(delta[1],delta[0]))
            end_views.append(dict(planned_deg=azimuth,measured_deg=actual,
                                  origin_m=_center(model).tolist(),
                                  tcp_m=cell.position()))
            uv=project([center],model)[0]
            if np.isfinite(uv).all():
                mask=tracker.find(rgb,uv,gate=55)
                if mask is not None:
                    primary.append((model,mask))
            if index>0 and silhouette:
                # The first pass supplies a second azimuth before trusting the height.
                route=[path[-1]]
                low=descend(route)
                low_views.append(dict(low,azimuth=azimuth))
                for tick,previous in enumerate(reversed(route[:-1])):
                    current=cell.joints()
                    if not clear_segment(current,previous,table):
                        cell.set_joints(current)
                        raise RuntimeError('Недостаточно зазора для обратного выхода из нижней позы')
                    cell.set_joints(previous)
                    cell.step()
                    if tick%5==0:
                        observe(tick)
                if len(route)>1:
                    cell.move_joints(route[0])
            cell.follow(path[-2::-1]+[start],observe)
        except RuntimeError as exc:
            raise RuntimeError(f'Проход {azimuth}°, нижний ракурс {angles[-1]}°: {exc}') from exc
    if len(observations)<8 or sum(a<=45 for a in views)<3 or (silhouette and mesh is None):
        raise ValueError(f'Мало ракурсов для надёжной модели: {len(observations)}, углы {views}')
    planes=[]
    if silhouette:
        assert mesh is not None
        mesh,planes=regularize_faces(mesh)
    diagnostics={}
    if not silhouette:
        from rgb_refinement import reconstruct_rgb
        assert images is not None
        if progress:
            progress(images[-1],observations[-1][1],None,'Построение модели по RGB…',None,False)
        mesh,diagnostics=reconstruct_rgb(images,observations,method)
        if mesh is None:
            raise ValueError(f'Недостаточно RGB-соответствий для построения объёма: {diagnostics["supported"]}')
    assert mesh is not None
    if record and folder:
        assert images is not None
        cams,masks=zip(*observations)
        np.savez_compressed(folder/'reconstruction_input.npz',rgb=np.stack(images),masks=np.stack(masks),
                            K=np.stack([c[0] for c in cams]),r=np.stack([c[1] for c in cams]),
                            t=np.stack([c[2] for c in cams]),vertices=mesh.vertices,faces=mesh.faces)

    center=(mesh.vertices.max(0)+mesh.vertices.min(0))/2
    if folder:
        np.savez(folder/'scan.npz',vertices=mesh.vertices,faces=mesh.faces)
        (folder/'low_descent.json').write_text(json.dumps(low_views,indent=2),encoding='utf-8')
        if silhouette and len(primary)==3:
            try:
                four=reconstruct_hull([observations[0],*primary],bounds)
            except ValueError:
                pass
            else:
                np.save(folder/'four_views.npy',four.vertices)
        with (folder/'shape.ply').open('w',encoding='ascii') as f:
            f.write(f'ply\nformat ascii 1.0\nelement vertex {len(mesh.vertices)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(mesh.faces)}\nproperty list uchar int vertex_indices\nend_header\n')
            np.savetxt(f,mesh.vertices,fmt='%.6f')
            np.savetxt(f,np.column_stack((np.full(len(mesh.faces),3),mesh.faces)),fmt='%d')
        mesh_preview(mesh).save(folder/'model.png')
    return mesh, dict(method=method,rgb_reconstruction=diagnostics,observations=len(observations), frames_processed=frames, descents=len(low_views), low_angle_deg=min(views),
                      end_views=end_views, low_descent=low_views, fitted_planes=[(n.tolist(),d) for n,d in planes],
                      height_mm=float((mesh.vertices[:,2].max()-table)*1000),
                      center_m=center.tolist())
