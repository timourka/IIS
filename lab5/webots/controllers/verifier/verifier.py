"""Read-only ground truth checker; controller never receives true object pose."""
import json
import math
import os
from pathlib import Path
from controller import Supervisor

robot = Supervisor()
dt = int(robot.getBasicTimeStep())
name = os.getenv('PICKER_EXPECT_PART','PART0')
nodes = {key: robot.getFromDef(key) for key in ('PART0','PART1','PART2')}
nodes = {key: node for key,node in nodes.items() if node is not None}
cube = nodes.get(name)
goal = robot.getFromDef('GOAL')


def world_vertices(node):
    geometry = node.getField('boundingObject').getSFNode()
    kind = geometry.getTypeName()
    if kind == 'Box':
        a,b,c = [v/2 for v in geometry.getField('size').getSFVec3f()]
        points = [(x,y,z) for x in (-a,a) for y in (-b,b) for z in (-c,c)]
    elif kind == 'Cylinder':
        r = geometry.getField('radius').getSFFloat()
        h = geometry.getField('height').getSFFloat()/2
        points = [(r*math.cos(t*math.tau/64),r*math.sin(t*math.tau/64),z)
                  for t in range(64) for z in (-h,h)]
    elif kind == 'IndexedFaceSet':
        f = geometry.getField('coord').getSFNode().getField('point')
        points = [f.getMFVec3f(i) for i in range(f.getCount())]
    else:
        raise ValueError(f'Unsupported verification geometry: {kind}')
    p, r = node.getPosition(), node.getOrientation()
    return [[p[i]+sum(r[3*i+j]*v[j] for j in range(3)) for i in range(3)] for v in points]


def arm_links(arm):
    links={}

    def visit(node):
        if node is None:
            return
        kind=node.getBaseTypeName()
        if kind in ('Robot','Solid','VacuumGripper'):
            field=node.getField('name') or node.getBaseNodeField('name')
            if field is not None:
                links[field.getSFString()]=node
        if kind in ('Robot','Solid','Group','Pose','Transform','VacuumGripper'):
            children=node.getField('children') or node.getBaseNodeField('children')
            if children is not None:
                for index in range(children.getCount()):
                    visit(children.getMFNode(index))
        if kind in ('HingeJoint','Hinge2Joint','SliderJoint'):
            endpoint=node.getField('endPoint') or node.getBaseNodeField('endPoint')
            if endpoint is not None:
                visit(endpoint.getSFNode())

    visit(arm)
    return links


folder = os.getenv('PICKER_RUN_DIR')
if folder:
    folder = Path(folder)
    path = folder/'picker.json'
    if cube is None or goal is None:
        raise ValueError(f'Не найден {name} или GOAL')
    for _ in range(24):
        if robot.step(dt) == -1:
            raise SystemExit(2)
    initial = {key: node.getPosition() for key,node in nodes.items()}
    truth = {key: world_vertices(node) for key,node in nodes.items()}
    (folder/'truth.json').write_text(json.dumps(truth),encoding='utf-8')
    robot.exportImage(str(folder/'start.png'),95)
    links={}
    self_contacts={}
    audit_path=folder/'self_collision_audit.json'
    if os.getenv('PICKER_CONTACT_AUDIT')=='1':
        try:
            links=arm_links(robot.getFromDef('ARM'))
            for link in links.values():
                link.enableContactPointsTracking(dt,False)
        except Exception:
            import traceback
            audit_path.write_text(traceback.format_exc(),encoding='utf-8')
            links={}
        else:
            audit_path.write_text(json.dumps(dict(links=list(links),contacts=self_contacts)),encoding='utf-8')
    tick=0
    while robot.step(dt) != -1:
        tick+=1
        if links:
            points={}
            for label,link in links.items():
                for contact in link.getContactPoints(False):
                    xyz=tuple(contact.getPoint())
                    points.setdefault(xyz,set()).add(label)
            for xyz,labels in points.items():
                if len(labels)>1:
                    key=' / '.join(sorted(labels))
                    entry=self_contacts.setdefault(key,dict(count=0,first_s=robot.getTime(),xyz=xyz))
                    entry['count']+=1
                    entry['last_s']=robot.getTime()
            if tick%64==0:
                audit_path.write_text(json.dumps(dict(links=list(links),contacts=self_contacts,last_s=robot.getTime())),encoding='utf-8')
        if os.getenv('PICKER_CAPTURE_ONLY') and (folder/'preview.png').is_file():
            robot.simulationQuit(0)
            raise SystemExit(0)

        ui_closed=not os.getenv('PICKER_WAIT_FOR_UI') or (folder/'ui_live.json').is_file()
        if (path.is_file() and ui_closed) or robot.getTime() >= 350:
            break
    picker = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {'status':'timeout'}
    for _ in range(24):
        if robot.step(dt)==-1: raise SystemExit(2)
    final = cube.getPosition()
    contacts=[]
    for point in cube.getContactPoints():
        other=robot.getFromId(point.getNodeId())
        contacts.append(dict(xyz=point.getPoint(),node=other.getDef() if other else None))
    target = goal.getPosition()
    report=dict(part=name,initial_m=initial[name],target_m=target,final_m=final,picker=picker,contacts=contacts,
                xy_error_mm=1000*math.dist(final[:2],target[:2]),
                other_displacement_mm={key:1000*math.dist(initial[key],node.getPosition()) for key,node in nodes.items() if key != name})
    if links:
        report['self_collision_audit']=dict(links=list(links),contacts=self_contacts)
        audit_path.write_text(json.dumps(dict(report['self_collision_audit'],last_s=robot.getTime())),encoding='utf-8')
    (Path(folder)/'result.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    robot.exportImage(str(Path(folder)/'final.png'),95)
    robot.simulationQuit(0)
while robot.step(dt)!=-1: pass
