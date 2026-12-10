"""1CamPicker operator application, launched as a Webots external controller."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from threading import Lock
import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image, ImageTk
from controller import Supervisor
from operator_link import TABLE_Z, validate_move
from arm_kinematics import inverse, inverse_orientation

HOME = (0.38, 0.00, 1.30)
JOINTS = ('shoulder_pan_joint','shoulder_lift_joint','elbow_joint','wrist_1_joint','wrist_2_joint','wrist_3_joint')


class Cell:
    def __init__(self):
        self.robot = Supervisor()
        self.dt = int(self.robot.getBasicTimeStep())
        self.rgb = self.robot.getDevice('camera')
        self.camera_node = self.robot.getFromDef('CAMERA')
        self.tcp = self.robot.getFromDef('TCP')
        self.cup = self.robot.getDevice('vacuum')
        self.motors = [self.robot.getDevice(a) for a in JOINTS]
        self.sensors = [self.robot.getDevice(a+'_sensor') for a in JOINTS]
        for device in (self.rgb, *self.sensors):
            device.enable(self.dt)
        self.cup.enablePresence(self.dt)
        for motor in self.motors:
            motor.setVelocity(1.0)
        self.step()

    def step(self):
        if self.robot.step(self.dt) == -1:
            raise EOFError('Webots отключился')

    def position(self):
        return tuple(self.tcp.getPosition())

    def move(self, xyz):
        xyz = validate_move(xyz, picking=True)
        self.move_joints(inverse(xyz, self.joints()))
        if math.dist(xyz,self.position())>.005:
            raise RuntimeError(f'TCP {self.position()} не совпал с целью {xyz}')

    def joints(self):
        return [s.getValue() for s in self.sensors]

    def set_joints(self,joints):
        if len(joints) != len(self.motors):
            raise ValueError('Неверное число углов суставов')
        for motor, coordinate in zip(self.motors, joints):
            if not motor.getMinPosition() <= coordinate <= motor.getMaxPosition():
                raise ValueError('Решение выходит за пределы суставов UR5e')
        for motor, coordinate in zip(self.motors, joints):
            motor.setPosition(coordinate)

    def move_joints(self, joints, *, progress=None):
        self.set_joints(joints)
        for index in range(650):
            self.step()
            if progress is not None and index % 12 == 0:
                progress()
            if max(abs(s.getValue()-q) for s,q in zip(self.sensors,joints)) < .002:
                for _ in range(4):
                    self.step()
                if progress is not None:
                    progress()
                return
        measured=self.joints()
        errors=[abs(a-b) for a,b in zip(measured,joints)]
        index=max(range(len(errors)),key=errors.__getitem__)
        message=f'Манипулятор не достиг позы: сустав {JOINTS[index]}, ошибка {math.degrees(errors[index]):.2f}°'
        if hasattr(self,'robot'):
            arm=self.robot.getSelf()
            contacts=[(p.getNodeId(),list(p.getPoint())) for p in arm.getContactPoints(True)]
            print(json.dumps(dict(target=list(joints),actual=measured,tcp=self.position(),contacts=contacts)),flush=True)
        raise RuntimeError(message)

    def follow(self, waypoints, observe=None, *, velocity=.8):
        from live_scan import joint_profile
        q=self.joints()
        for i,q in enumerate(joint_profile([q,*waypoints],self.dt/1000,velocity)):
            self.set_joints(q)
            self.step()
            if observe is not None and i % 5 == 0:
                observe(i)
        self.move_joints(q,progress=None if observe is None else lambda:observe(None))

    def pixels(self):
        w, h = self.rgb.getWidth(), self.rgb.getHeight()
        for _ in range(16):
            try:
                raw=self.rgb.getImage()
            except ValueError as exc:
                if 'NULL pointer' not in str(exc): raise
                raw=None
            if raw is not None and len(raw)==w*h*4:
                return np.frombuffer(raw, np.uint8).reshape(h,w,4)[:, :, [2,1,0]].copy()
            self.step()
        raise RuntimeError('Webots не передал кадр камеры')

    def frame(self):
        from geometry import camera
        rgb = self.pixels()
        h, w = rgb.shape[:2]
        pose = camera(w, h, self.rgb.getFov(), self.camera_node.getPosition(),
                      np.asarray(self.camera_node.getOrientation()).reshape(3,3))
        return rgb, pose

    def grasp(self, grip, center, target, progress=None, *, flat_top=False):
        from surface_grasp import cup_orientation
        point,normal=grip
        offset=np.asarray(target)-np.array([*center[:2],target[2]])
        # One planned approach through the uncertainty margin of the outer hull.
        margin=.003 if flat_top else (.009 if normal[2]>.99 else .0035)
        contact=point-normal*margin
        pre=point+normal*.065
        if contact[2] < TABLE_Z+.009:
            raise RuntimeError('Точка контакта слишком близко к столу')
        safe=np.array([pre[0],pre[1],max(.98,pre[2]+.14)])
        up=np.array([0.,0.,.15])
        down=np.array([0.,0.,.006])
        for yaw in (0.,math.pi/2,-math.pi/2,math.pi):
            rotation=cup_orientation(normal,yaw)
            try:
                poses=[]
                seed=self.joints()
                path=[safe,pre,pre*.5+contact*.5,contact]
                for p in path:
                    seed=inverse_orientation(p,rotation,seed)
                    poses.append(seed)
                break
            except ValueError:
                continue
        else:
            raise RuntimeError('Подход к плоской поверхности недоступен')
        def refresh(stage):
            if progress is not None:
                progress(self.pixels(),stage)

        self.follow(poses[:-1],lambda _:refresh('Подход к детали'))
        vertical=normal[2]>.99
        for motor in self.motors: motor.setVelocity(1. if vertical else .22)
        captured=False
        try:
            self.cup.turnOn()
            self.set_joints(poses[-1])
            # Never push farther than the planned pose; stop loading the joint
            # as soon as Webots reports attachment on that one approach.
            for i in range(18 if flat_top else (30 if vertical else 100)):
                self.step()
                if i%5==0: refresh('Захват')
                if (flat_top or not vertical) and self.cup.getPresence():
                    break
            captured=bool(self.cup.getPresence())
        finally:
            for motor in self.motors: motor.setVelocity(1.)
        if not captured:
            self.cup.turnOff()
            self.move_joints(poses[1])
            raise RuntimeError('Присоска не подтвердила захват в расчётной точке')
        actual=np.array(self.position())

        def line(a,b,stage,maximum_step=.032,velocity=.8):
            count=max(1,math.ceil(math.dist(a,b)/maximum_step))
            seed=self.joints()
            waypoints=[]
            for i in range(1,count+1):
                seed=inverse_orientation(a+(b-a)*i/count,rotation,seed)
                waypoints.append(seed)
            def observe(_):
                if not self.cup.getPresence():
                    self.cup.turnOff()
                    raise RuntimeError(f'Деталь потеряна: {stage}')
                refresh(stage)
            try:
                self.follow(waypoints,observe,velocity=velocity)
            except RuntimeError as exc:
                raise RuntimeError(f'{stage}: {exc}') from exc

        clearance=normal*.035
        if flat_top or not vertical:
            for motor in self.motors: motor.setVelocity(.16)
        try:
            line(actual,actual+clearance,'Отход от поверхности',.009,.14 if flat_top or not vertical else .6)
        finally:
            for motor in self.motors: motor.setVelocity(1.)
        line(actual+clearance,actual+clearance+up,'подъём')
        line(actual+clearance+up,actual+clearance+up+offset,'перенос')
        line(actual+clearance+up+offset,actual+clearance+offset+down,'опускание')
        line(actual+clearance+offset+down,actual+offset+down,'укладка',.009)
        self.cup.turnOff()
        for _ in range(30): self.step()
        self.follow([inverse_orientation(actual+up+offset,rotation,self.joints())],lambda _:refresh('Отвод присоски'))

def capture(cell, folder):
    cell.move(HOME)
    temp=folder/'preview.tmp'
    rgb, model=cell.frame()
    np.savez(folder/'camera.npz', *model)
    Image.fromarray(rgb).save(temp,format='PNG')
    temp.replace(folder/'preview.png')


def scenario(cell, prompt, goal, weights=None, export=None, progress=None):
    from geometry import ray_to_plane
    from orbital_scan import scan
    from surface_grasp import surface_grip
    _, cam = cell.frame()
    target = ray_to_plane(goal, cam, TABLE_Z)
    mesh, report = scan(cell,prompt,TABLE_Z,weights,export,progress)
    grip = surface_grip(mesh)
    if grip is None:
        raise ValueError('Не найден достаточно плоский участок под присоску')
    if export:
        from scan_preview import mesh_preview
        mesh_preview(mesh,grip=grip).save(export/'grip.png')
    display_mesh=None
    if progress:
        from hull import simplify_preview
        display_mesh=simplify_preview(mesh)
        progress(cell.frame()[0],None,display_mesh,'Площадка захвата рассчитана; начинается перенос',grip)
    def transfer_frame(rgb,stage):
        if progress:
            progress(rgb,None,display_mesh,stage,grip)
    fitted=any(np.dot(normal,grip[1])>.99 and abs(np.dot(normal,grip[0])-level)<.002
               for normal,level in report['fitted_planes'])
    cell.grasp(grip,report['center_m'],target,transfer_frame if progress else None,
               flat_top=fitted)
    cell.follow([inverse(HOME,cell.joints())],lambda _:transfer_frame(cell.pixels(),'Возврат в исходную позу'))
    if export: Image.fromarray(cell.frame()[0]).save(export/'placed_rgb.png')
    return dict(report,status='released',grip=[a.tolist() for a in grip],
                target=target.tolist(),sim_time_s=cell.robot.getTime())


class Panel:
    def __init__(self, root, cell, weights, export=None, *, method='silhouettes', record=False):
        from rgb_refinement import METHODS
        self.root=root
        self.cell=cell
        self.weights=weights
        self.export=export
        self.record=record
        self.object=None
        self.goal=None
        self.busy=False
        self.preview=None
        self.executor=ThreadPoolExecutor(max_workers=1)
        self.job=self.idle_job=self.live=None
        self.live_lock=Lock()
        self.transfer_updates=0
        self.live_mesh_updates=0
        self.max_live_faces=0
        root.title('1CamPicker – управление Webots')
        self.status=tk.StringVar(value='Клик по детали, затем по точке укладки')
        ttk.Label(root,textvariable=self.status,wraplength=640).pack(pady=8)
        views=ttk.Frame(root); views.pack()
        camera_view=ttk.Frame(views); camera_view.pack(side='left', padx=6)
        ttk.Label(camera_view,text='Камера и контур').pack()
        self.canvas=tk.Canvas(camera_view,width=640,height=480,highlightthickness=0,bg='#232b34')
        self.canvas.pack()
        model_view=ttk.Frame(views); model_view.pack(side='left', padx=6)
        ttk.Label(model_view,text='Восстановленная 3D-форма').pack()
        self.mesh_canvas=tk.Label(model_view,background='#202832')
        self.mesh_canvas.pack()
        self.mesh=None
        self.mesh_grip=None
        self.mesh_angle=.75
        self.mesh_canvas.bind('<B1-Motion>', self.rotate_mesh)
        self.show_mesh(None)
        self.canvas.bind('<Button-1>', self.select)
        actions=ttk.Frame(root); actions.pack(pady=6)
        options=ttk.Frame(root); options.pack(pady=4)
        ttk.Label(options,text='Метод осмотра:').pack(side='left',padx=5)
        self.methods={label:key for key,label in METHODS.items()}
        self.scan_method=tk.StringVar(value=METHODS[method])
        ttk.Combobox(options,textvariable=self.scan_method,values=tuple(self.methods),
                     state='readonly',width=30).pack(side='left')
        ttk.Button(actions,text='Перенести',command=self.run).pack(side='left',padx=5)
        ttk.Button(actions,text='Осмотреть',command=self.inspect).pack(side='left',padx=5)
        ttk.Button(actions,text='Сбросить выбор',command=self.clear).pack(side='left',padx=5)
        ttk.Button(actions,text='Поза осмотра',command=lambda:self.perform(lambda:self.reposition(HOME))).pack(side='left',padx=5)
        jog=ttk.Frame(root); jog.pack(pady=6)
        ttk.Label(jog,text='Ручное перемещение, X Y Z (м):').pack(side='left')
        self.xyz=ttk.Entry(jog,width=22); self.xyz.insert(0,'0.38 0 1.30'); self.xyz.pack(side='left',padx=5)
        ttk.Button(jog,text='Переместить',command=self.jog).pack(side='left')
        self.timer=root.after(0,self.tick)

    def tick(self):
        self.timer=None
        try:
            if self.busy:
                with self.live_lock:
                    event,self.live=self.live,None
                if event is not None:
                    self.show_scan(*event)
                if self.job is not None and self.job.done():
                    self.busy=False
                    self.job.result()
                    self.status.set('Готово')
            else:
                if self.idle_job is not None and self.idle_job.done():
                    self.preview=self.idle_job.result()
                    self.idle_job=None
                    if self.object is None: self.draw(self.preview)
                if self.idle_job is None:
                    self.idle_job=self.executor.submit(self.idle_frame)
        except Exception as exc:
            self.idle_job=None
            self.status.set(f'Остановлено: {exc}')
            if isinstance(exc,EOFError): return
        self.timer=self.root.after(30,self.tick)

    def idle_frame(self):
        self.cell.step()
        return self.cell.pixels()

    def publish_scan(self,*event):
        with self.live_lock:
            self.live=event

    def show_mesh(self, mesh, grip=None, outline=False):
        from scan_preview import mesh_preview
        self.mesh,self.mesh_grip=mesh,grip
        self.mesh_outline=outline
        self.shape_image=ImageTk.PhotoImage(mesh_preview(mesh,angle=self.mesh_angle,grip=grip,outline=outline))
        self.mesh_canvas.configure(image=self.shape_image)

    def rotate_mesh(self,event):
        if self.mesh is not None:
            self.mesh_angle=.75+event.x/45
            self.show_mesh(self.mesh,self.mesh_grip,self.mesh_outline)

    def show_scan(self, rgb, mask, mesh, status, grip=None, outline=False):
        from scan_preview import contour_overlay
        self.draw(contour_overlay(rgb,mask), markers=False)
        if grip is not None and status in ('Подход к детали','Захват','Отход от поверхности','подъём',
                                           'перенос','опускание','укладка','Отвод присоски'):
            self.transfer_updates+=1
        if mesh is not None and (mesh is not self.mesh or grip is not self.mesh_grip or outline!=self.mesh_outline):
            if outline or status.startswith('Угол к столу:'):
                self.live_mesh_updates+=1
                self.max_live_faces=max(self.max_live_faces,len(mesh.faces))
            self.show_mesh(mesh,grip,outline)
        self.status.set(status)

    def draw(self,rgb, *, markers=True):
        self.image=ImageTk.PhotoImage(Image.fromarray(rgb).resize((640,480)))
        self.canvas.delete('all'); self.canvas.create_image(0,0,image=self.image,anchor='nw')
        if not markers: return
        for point,color in ((self.object,'#f6b73c'),(self.goal,'#64df82')):
            if point:
                x,y=(i*2 for i in point)
                self.canvas.create_oval(x-7,y-7,x+7,y+7,outline=color,width=3)

    def select(self,event):
        if self.busy or self.preview is None: return
        p=(event.x//2,event.y//2)
        if not (0 <= p[0] < 320 and 0 <= p[1] < 240): return
        if self.object is None:
            self.object=p; self.status.set('Нажми «Осмотреть» или укажи точку укладки')
        else:
            self.goal=p; self.status.set('Можно запустить перенос')
        self.draw(self.preview)

    def clear(self):
        if not self.busy:
            self.object=self.goal=None; self.status.set('Клик по детали, затем по точке укладки')

    def reposition(self, point):
        self.cell.move(point)

    def jog(self):
        if self.busy: return
        try:
            point=validate_move(self.xyz.get().split())
        except ValueError as exc:
            self.status.set(str(exc))
            return
        self.perform(lambda:self.reposition(point))

    def perform(self, action):
        if self.busy: return
        self.object=self.goal=None
        self.show_mesh(None)
        self.idle_job=None
        self.busy=True; self.status.set('Выполняется…')
        self.job=self.executor.submit(action)

    def run(self):
        if self.busy or self.object is None or self.goal is None: return
        obj,goal=self.object,self.goal; self.object=self.goal=None
        def transfer():
            folder=self.export or Path(__file__).parent/'results'/'operator'
            folder.mkdir(exist_ok=True,parents=True)
            try:
                result=scenario(self.cell,obj,goal,self.weights,folder,self.publish_scan)
            except Exception as exc:
                write_result(folder,dict(status='failed',reason=str(exc)))
                raise
            write_result(folder,result)
        self.perform(transfer)

    def inspect(self):
        if self.busy or self.object is None: return
        pixel=self.object
        method=self.methods[self.scan_method.get()]
        self.object=self.goal=None
        def action():
            folder=self.export or Path(__file__).parent/'results'/'operator'
            folder.mkdir(exist_ok=True,parents=True)
            try:
                result=inspect_object(self.cell,pixel,self.weights,folder,self.publish_scan,
                                      method=method,record=self.record)
            except Exception as exc:
                write_result(folder,dict(status='failed',reason=str(exc)))
                raise
            write_result(folder,result)
        self.perform(action)


def write_result(folder,result):
    out=folder/'picker.json'; tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2),encoding='utf-8'); tmp.replace(out)


def inspect_object(cell,prompt,weights,folder,progress=None,*,method='silhouettes',record=False):
    from orbital_scan import scan
    from surface_grasp import surface_grip
    mesh, report=scan(cell,prompt,TABLE_Z,weights,folder,progress,method=method,record=record)
    grip=surface_grip(mesh)
    if grip is not None:
        from scan_preview import mesh_preview
        mesh_preview(mesh,grip=grip).save(folder/'grip.png')
    if progress:
        rgb,_=cell.frame()
        from hull import simplify_preview
        progress(rgb,None,simplify_preview(mesh),'Осмотр завершён',grip)
    return dict(report,status='scanned',sim_time_s=cell.robot.getTime(),
                grip=None if grip is None else [a.tolist() for a in grip])


def main():
    from rgb_refinement import METHODS
    parser=argparse.ArgumentParser()
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--capture',type=Path)
    parser.add_argument('--verify',type=Path)
    parser.add_argument('--ui-test',action='store_true')
    parser.add_argument('--scan-only',action='store_true')
    parser.add_argument('--record-reconstruction',action='store_true')
    parser.add_argument('--method',choices=tuple(METHODS),default='silhouettes')
    parser.add_argument('--prompt',nargs=2,type=int)
    parser.add_argument('--goal',nargs=2,type=int)
    args=parser.parse_args()
    cell=Cell()
    if args.capture:
        capture(cell,args.capture)
        while True: cell.step()
    if args.verify and not args.ui_test:
        try:
            cell.move(HOME)
            if args.scan_only:
                result=inspect_object(cell,args.prompt,args.weights,args.verify,method=args.method,
                                      record=args.record_reconstruction)
            else:
                result=scenario(cell,args.prompt,args.goal,args.weights,args.verify)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            result=dict(status='failed',reason=str(exc))
        write_result(args.verify,result)
        print(result,flush=True)
        while True: cell.step()
    try:
        cell.move(HOME)
        cell.frame()
    except (RuntimeError,EOFError) as exc:
        if not args.verify: raise
        write_result(args.verify,dict(status='failed',reason=str(exc)))
        while True: cell.step()
    root=tk.Tk(); panel=Panel(root,cell,args.weights,args.verify,method=args.method,record=args.record_reconstruction)
    if args.ui_test:
        root.update_idletasks()
        panel.preview=cell.pixels()
        def replay():
            for u,v in (args.prompt,) if args.scan_only else (args.prompt,args.goal):
                event=tk.Event(); event.x=2*u; event.y=2*v
                panel.select(event)
            panel.inspect() if args.scan_only else panel.run()
            ticks=0
            updates=0
            previous=None
            def heartbeat():
                nonlocal ticks,updates,previous
                if panel.busy:
                    ticks+=1
                    if previous is not panel.image:
                        updates+=1
                        previous=panel.image
                    root.after(30,heartbeat)
                else:
                    root.destroy()
                    panel.executor.shutdown(wait=True,cancel_futures=True)
                    (args.verify/'ui_live.json').write_text(json.dumps(dict(ticks=ticks,updates=updates,
                        transfer_updates=panel.transfer_updates,mesh_updates=panel.live_mesh_updates,
                        max_live_faces=panel.max_live_faces,final_mesh=panel.mesh is not None and not panel.mesh_outline)))
            root.after(30,heartbeat)
        root.after_idle(replay)
    root.mainloop()
    if args.ui_test:
        # The verifier still needs simulation steps to record the final pose.
        # Keep servicing Webots after the Tk window has been destroyed.
        try:
            while True:
                cell.step()
        except EOFError:
            pass


if __name__=='__main__': main()
