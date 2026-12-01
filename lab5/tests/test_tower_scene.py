import ast
import math
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE_Z = 0.74


def _match(pattern, text):
    found = re.search(pattern, text)
    if found is None:
        raise AssertionError(pattern)
    return found


def _block(world, name):
    """One Solid, whether it is written on one line or several."""
    start = world.index(f'DEF {name} Solid')
    depth = 0
    for index, char in enumerate(world[start:], start):
        if char == '{':
            depth += 1
        elif char == '}':
            depth -= 1
            if depth == 0:
                return world[start:index + 1]
    raise AssertionError(name)


def _translation(block):
    found = _match(r'translation ([\d.eE+-]+) ([\d.eE+-]+) ([\d.eE+-]+)', block)
    return tuple(float(v) for v in found.groups())


def _points(block):
    body = _match(r'point \[ ([^\]]+) \]', block).group(1)
    return [tuple(float(v) for v in item.split()) for item in body.split(',')]


def _faces(block):
    body = _match(r'coordIndex \[ ([^\]]+) \]', block).group(1)
    faces, current = [], []
    for token in body.replace(',', ' ').split():
        index = int(token)
        if index == -1:
            faces.append(tuple(current))
            current = []
        else:
            current.append(index)
    if current:
        faces.append(tuple(current))
    return faces


def _normal(points, face):
    a, b, c = (points[i] for i in face)
    ux, uy, uz = (b[k] - a[k] for k in range(3))
    vx, vy, vz = (c[k] - a[k] for k in range(3))
    normal = (uy*vz - uz*vy, uz*vx - ux*vz, ux*vy - uy*vx)
    length = math.sqrt(sum(v*v for v in normal))
    return tuple(v/length for v in normal)


def _volume(points):
    a, b, c, d = points
    ux, uy, uz = (b[k] - a[k] for k in range(3))
    vx, vy, vz = (c[k] - a[k] for k in range(3))
    wx, wy, wz = (d[k] - a[k] for k in range(3))
    return abs((ux*(vy*wz - vz*wy) - uy*(vx*wz - vz*wx) + uz*(vx*wy - vy*wx)) / 6.0)


def _inradius(points, face):
    a, b, c = (points[i] for i in face)
    edges = (math.dist(a, b), math.dist(b, c), math.dist(c, a))
    ux, uy, uz = (b[k] - a[k] for k in range(3))
    vx, vy, vz = (c[k] - a[k] for k in range(3))
    cross = (uy*vz - uz*vy, uz*vx - ux*vz, ux*vy - uy*vx)
    area = 0.5 * math.sqrt(sum(v*v for v in cross))
    return area / (0.5 * sum(edges))


class TowerSceneTests(unittest.TestCase):
    def setUp(self):
        self.world = (ROOT/'webots/worlds/pick_place.wbt').read_text(encoding='utf-8')

    def test_world_uses_tower_models_and_external_robot(self):
        for token in ('DEF ARM TrainingUR5e', 'DEF BENCH Solid', 'DEF PART0 Solid', 'size 0.04 0.04 0.04', 'controller "<extern>"'):
            self.assertIn(token, self.world)
        self.assertNotIn('SliderJoint', self.world)
        self.assertNotIn('controller "blockly_controller"', self.world)

    def test_three_solids_are_separated_and_on_the_bench(self):
        parts = {name: _block(self.world, name) for name in ('PART0', 'PART1', 'PART2')}
        for name in ('PART0', 'PART1', 'PART2'):
            self.assertEqual(self.world.count(f'DEF {name} Solid'), 1)
        cube, cylinder, tetra = (_translation(parts[name]) for name in ('PART0', 'PART1', 'PART2'))
        self.assertEqual(cube, (0.44, 0.17, 0.76))
        # The cylinder node is centred, so its base is half a height below the translation.
        self.assertAlmostEqual(cylinder[2] - 0.025, TABLE_Z)
        self.assertAlmostEqual(tetra[2], TABLE_Z)
        for point in (cylinder, tetra):
            self.assertGreaterEqual(point[0], 0.45)
            self.assertLessEqual(point[0], 0.56)
        self.assertEqual(cylinder[1], 0.0)
        self.assertEqual(tetra[1], -0.14)
        # Cube half-extent 20 mm, cylinder radius 16 mm, tetra reaches about 50 mm.
        self.assertGreater(math.dist(cube[:2], cylinder[:2]), 0.020 + 0.016 + 0.01)
        self.assertGreater(math.dist(cube[:2], tetra[:2]), 0.020 + 0.050 + 0.005)
        self.assertGreater(math.dist(cylinder[:2], tetra[:2]), 0.016 + 0.050 + 0.005)
        # The placement mark at y=-0.22 stays clear of both new bodies.
        self.assertLess(abs(cylinder[1]) + 0.016, 0.12)
        self.assertLess(abs(tetra[1]) + 0.040, 0.20)
        goal = _match(r'DEF GOAL Pose \{ translation ([\d.eE+-]+) ([\d.eE+-]+)', self.world)
        self.assertAlmostEqual(float(goal.group(1)), 0.43)
        self.assertAlmostEqual(float(goal.group(2)), -0.22)

    def test_cylinder_is_a_physical_primitive(self):
        block = _block(self.world, 'PART1')
        self.assertIn('baseColor .06 .45 .95', block)
        self.assertEqual(block.count('Cylinder { radius 0.016 height 0.05 }'), 2)
        self.assertIn('boundingObject Cylinder', block)
        self.assertIn('physics Physics { density -1 mass .12 }', block)
        self.assertNotIn('PART0', block)

    def test_tetrahedron_is_four_outward_triangles(self):
        block = _block(self.world, 'PART2')
        self.assertIn('baseColor .95 .78 .08', block)
        self.assertEqual(block.count('IndexedFaceSet'), 2)
        points = _points(block)
        faces = _faces(block)
        self.assertEqual(len(points), 4)
        self.assertEqual(faces, [(0, 2, 1), (0, 3, 2), (0, 1, 3), (1, 2, 3)])
        self.assertTrue(all(abs(point[2]) < 1e-9 for point in points[:3]))
        self.assertAlmostEqual(points[3][2], 0.045)
        lengths = {round(math.dist(points[i], points[j]), 5)
                   for a, b, c in faces for i, j in ((a, b), (b, c), (c, a))}
        self.assertEqual(len(lengths), 6)  # scalene: six different edge lengths
        self.assertAlmostEqual(_volume(points) * 1e6, 45.36, places=2)
        for face in faces:
            normal = _normal(points, face)
            opposite = next(i for i in range(4) if i not in face)
            self.assertLess(sum(normal[k] * (points[opposite][k] - points[face[0]][k]) for k in range(3)), 0.0)
        angle = math.degrees(math.acos(max(-1.0, min(1.0, _normal(points, (0, 3, 2))[2]))))
        self.assertAlmostEqual(angle, 44.11, places=1)
        self.assertGreater(_inradius(points, (0, 3, 2)), 0.016)
        self.assertIn('density -1 mass 0.08', block)
        self.assertIn('centerOfMass [ 0.00720262 -0.00154125 0.01125 ]', block)
        self.assertRegex(block, r'inertiaMatrix \[ [\d.e+-]+ [\d.e+-]+ [\d.e+-]+, -[\d.e+-]+ -[\d.e+-]+ -[\d.e+-]+ \]')

    def test_importer_keeps_the_seed_edits(self):
        source = (ROOT/'import_tower.py').read_text(encoding='utf-8')
        tree = ast.parse(source)
        names = {node.targets[0].id for node in tree.body
                 if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
        self.assertIn('TABLE_Z', names)
        self.assertIn('controller "<extern>"', source)
        self.assertIn('DEF PART0 Solid { translation 0.44 0.17 0.76', source)
