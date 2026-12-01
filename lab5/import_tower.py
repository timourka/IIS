"""Copy the Webots tower cell, keeping its geometry and replacing its controller.

The seed scene's second cube is replaced by a cylinder (PART1) and a tetrahedron
(PART2). Both rest on the bench top, TABLE_Z, clear of the remaining cube and of
the placement mark. The tetrahedron is four outward triangles, base on the table.
"""
from pathlib import Path
from shutil import copy2

TABLE_Z = 0.74
CYLINDER_XY = (0.56, 0.0)
TETRA_XY = (0.50, -0.14)
CYLINDER_RADIUS = 0.016
CYLINDER_HEIGHT = 0.050
# Scalene tetrahedron, local frame, metres. Base A-B-C is z = 0; apex D is 45 mm
# up and shifted toward edge BC. Face (0, 3, 2) is 44.11 deg from +Z and its
# inradius is 22.0 mm, so an 8 mm cup lies flat on it. The other two lateral
# faces are steeper (64.4 deg and 85.2 deg).
TETRA_VERTICES = (
    (-0.042, -0.032, 0.0),
    (0.050, -0.016, 0.0),
    (-0.006, 0.040, 0.0),
    (0.02681047, 0.00183498, 0.045),
)
# Counter-clockwise when the face is viewed from outside the solid.
TETRA_FACES = ((0, 2, 1), (0, 3, 2), (0, 1, 3), (1, 2, 3))
TETRA_MASS = 0.08  # kg; volume is 45.36 cm^3
# Centroid, and inertia about it: I = m (tr(C) I - C), C = (1/20) sum (v-c)(v-c)^T.
TETRA_COM = (0.00720262, -0.00154125, 0.01125)
TETRA_INERTIA = (
    (1.75704612e-05, 2.53201622e-05, 3.07406235e-05),
    (-1.59040410e-06, -3.52941364e-06, -6.07722728e-07),
)


def _vec(values):
    return ' '.join(f'{v:.8g}' for v in values)


def _indexed_face_set():
    points = ', '.join(_vec(v) for v in TETRA_VERTICES)
    faces = ', '.join(f'{a} {b} {c} -1' for a, b, c in TETRA_FACES)
    return (
        'IndexedFaceSet { ccw TRUE convex TRUE coord Coordinate { point [ '
        + points + ' ] } coordIndex [ ' + faces + ' ] }'
    )


def _cylinder_block():
    x, y = CYLINDER_XY
    # A Webots Cylinder is centred on the node origin, so raise it by half its height.
    return (
        f'DEF PART1 Solid {{ translation {x:.8g} {y:.8g} {TABLE_Z + CYLINDER_HEIGHT / 2:.8g} '
        'name "PART1"\n'
        ' children [ Shape { appearance PBRAppearance { baseColor .06 .45 .95 roughness .55 metalness 0 } '
        f'geometry Cylinder {{ radius {CYLINDER_RADIUS:.8g} height {CYLINDER_HEIGHT:.8g} }} }} ]\n'
        f' boundingObject Cylinder {{ radius {CYLINDER_RADIUS:.8g} height {CYLINDER_HEIGHT:.8g} }} '
        'physics Physics { density -1 mass .12 } recognitionColors [ .06 .45 .95 ] }'
    )


def _tetra_block():
    x, y = TETRA_XY
    i11, i22, i33 = TETRA_INERTIA[0]
    i12, i13, i23 = TETRA_INERTIA[1]
    mesh = _indexed_face_set()
    return (
        f'DEF PART2 Solid {{ translation {x:.8g} {y:.8g} {TABLE_Z:.8g} name "PART2"\n'
        ' children [ Shape { appearance PBRAppearance { baseColor .95 .78 .08 roughness .6 metalness 0 } '
        f'geometry {mesh} }} ]\n'
        f' boundingObject {mesh} physics Physics {{ density -1 mass {TETRA_MASS:.8g} '
        f'centerOfMass [ {_vec(TETRA_COM)} ] '
        f'inertiaMatrix [ {i11:.8g} {i22:.8g} {i33:.8g}, {i12:.8g} {i13:.8g} {i23:.8g} ] }} '
        'recognitionColors [ .95 .78 .08 ] }'
    )


root = Path(__file__).resolve().parent
source = root/'industrial-robot-sim/standalone/blockly-industrial/seed_overrides/projects/arm_tower'
project = root/'webots'
world = (source/'worlds/scene.wbt').read_text(encoding='utf-8')
for name, value in [('controller "blockly_controller"','controller "<extern>"'),
                    ('UR5e — cube tower','1CamPicker – UR5e'),
                    ('DEF CAMERA Camera { translation 0 .02 -.06 rotation 0 0 1 1.57079632679','DEF CAMERA Camera { translation 0 .02 -.06 rotation 0 0 1 1.42'),
                    ('width 320 height 240 fieldOfView .8','width 320 height 240 fieldOfView 1.35'),
                    ('DEF CAMERA Camera { translation 0 .02 -.06','DEF CAMERA Camera { translation 0 .10 -.13'),
                    ('DEF PART0 Solid { translation 0.28 0.22 0.76','DEF PART0 Solid { translation 0.44 0.17 0.76')]:
    assert world.count(name)==1, name
    world=world.replace(name,value)
start=world.index('DEF PART1 Solid')
end=world.index('Pose { translation 0.4035',start)
world=world[:start]+world[end:]
# Seed PART1 (the second cube) is gone. The goal is new to this world and stays on
# the empty side of the bench at y=-0.22, clear of both solids.
world+=('\n'+_cylinder_block()+'\n'+_tetra_block()
        +'\nDEF GOAL Pose { translation .43 -.22 .7403 }\n'
        +'Robot { name "Lab 5 verifier" controller "verifier" supervisor TRUE }\n')
for name in ('assets','protos'):
    folder=project/name
    folder.mkdir(exist_ok=True)
    for path in (source/name).iterdir():
        copy2(path,folder/path.name)
(project/'worlds/pick_place.wbt').write_text(world,encoding='utf-8')
