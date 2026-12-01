import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arm_kinematics import DOWN, HOME, forward, inverse
from orbit import CAMERA_TRANSLATION, CAMERA_YAW, camera_pose, orbit_pose, orbit_waypoints

ROOT = Path(__file__).resolve().parents[1]
CENTER = (0.48, 0.0, 0.77)


def wrapped_delta(a, b):
    return abs((a - b) - 2 * math.pi * round((a - b) / (2 * math.pi)))


class OrbitPoseTests(unittest.TestCase):
    def test_mount_matches_the_pick_place_camera(self):
        world = (ROOT / 'webots' / 'worlds' / 'pick_place.wbt').read_text(encoding='utf-8')
        self.assertIn(
            'DEF CAMERA Camera { translation 0 .10 -.13 rotation 0 0 1 1.42',
            world)
        self.assertEqual(CAMERA_TRANSLATION, (0.0, 0.10, -0.13))
        self.assertAlmostEqual(CAMERA_YAW, 1.42)

    def test_home_camera_uses_the_tool_slot_offset(self):
        position, rotation = camera_pose(HOME)
        # Tool slot is 100 mm along wrist +Y; TCP is 120 mm. Camera sits
        # 20 mm back from the TCP and 130 mm along tool -Z, then yaws 1.42 rad.
        self.assertAlmostEqual(position[0], 0.4849, places=3)
        self.assertAlmostEqual(position[1], 0.1340, places=3)
        self.assertAlmostEqual(position[2], 0.9065, places=3)
        look = [rotation[i][0] for i in range(3)]
        self.assertLess(look[2], -0.95)
        self.assertLess(look[1], -0.1)
        # At the inspection pose the tool points down, so the camera's +Z
        # (its image up, before the yaw) lies along world +X, not world up.
        self.assertGreater(rotation[0][2], 0.9)

    def test_inverse_downward_pose_stays_in_the_teaching_zone(self):
        target = (0.50, 0.10, 0.90)
        joints = inverse(target)
        position, rotation = forward(joints)
        self.assertLess(math.dist(position, target), 1e-3)
        for row in range(3):
            for col in range(3):
                self.assertAlmostEqual(rotation[row][col], DOWN[row][col], places=3)
        again = inverse(target, joints)
        self.assertLess(max(wrapped_delta(a, b) for a, b in zip(again, joints)), 0.2)
        with self.assertRaises(ValueError):
            inverse((0.50, 0.10, 0.50))
        with self.assertRaises(ValueError):
            inverse((1.20, 0.0, 0.90))

    def test_orbit_pose_centers_the_target_on_the_optical_axis(self):
        joints = orbit_pose(CENTER, azimuth_deg=90, elevation_deg=45, radius=0.30)
        self.assertEqual(len(joints), 6)
        position, rotation = camera_pose(joints)
        offset = [CENTER[i] - position[i] for i in range(3)]
        distance = math.sqrt(sum(v * v for v in offset))
        look = [rotation[i][0] for i in range(3)]
        aim = sum(a * b for a, b in zip(look, offset)) / distance
        elevation = math.degrees(math.atan2(
            position[2] - CENTER[2], math.hypot(offset[0], offset[1])))
        azimuth = math.degrees(math.atan2(position[1] - CENTER[1], position[0] - CENTER[0]))
        self.assertGreater(aim, 0.999)
        self.assertAlmostEqual(distance, 0.30, delta=0.002)
        self.assertAlmostEqual(elevation, 45, delta=1.0)
        self.assertAlmostEqual(azimuth, 90, delta=1.0)
        self.assertGreater(rotation[2][2], 0.0)
        self.assertGreater(joints[2], 0.0)

    def test_nearby_seed_stays_on_the_same_branch(self):
        start = orbit_pose(CENTER, azimuth_deg=90, elevation_deg=60, radius=0.28)
        nxt = orbit_pose(CENTER, azimuth_deg=105, elevation_deg=60, radius=0.28, seed=start)
        self.assertLess(max(wrapped_delta(a, b) for a, b in zip(nxt, start)), 0.45)
        self.assertGreater(nxt[2] * start[2], 0.0)

    def test_unreachable_view_is_rejected(self):
        with self.assertRaises(ValueError):
            orbit_pose(CENTER, azimuth_deg=180, elevation_deg=0, radius=0.30)
        with self.assertRaises(ValueError):
            orbit_pose(CENTER, azimuth_deg=90, elevation_deg=45, radius=0)

    def test_waypoints_descend_and_sweep_without_a_branch_jump(self):
        path = orbit_waypoints(
            CENTER, azimuths_deg=(70, 110), elevations_deg=(65, 45, 35),
            radius=0.28, azimuth_step_deg=20, elevation_step_deg=5)
        self.assertGreaterEqual(len(path), 8)
        elevations, azimuths = [], []
        for previous, joints in zip(path, path[1:]):
            self.assertLess(max(wrapped_delta(a, b) for a, b in zip(joints, previous)), 0.5)
            self.assertGreater(joints[2], 0.0)
            position, rotation = camera_pose(joints)
            offset = [CENTER[i] - position[i] for i in range(3)]
            distance = math.sqrt(sum(v * v for v in offset))
            look = [rotation[i][0] for i in range(3)]
            aim = sum(a * b for a, b in zip(look, offset)) / distance
            self.assertGreater(aim, 0.999)
            self.assertAlmostEqual(distance, 0.28, delta=0.003)
            self.assertGreater(rotation[2][2], 0.0)
            elevations.append(math.degrees(math.atan2(
                position[2] - CENTER[2], math.hypot(offset[0], offset[1]))))
            azimuths.append(math.degrees(math.atan2(
                position[1] - CENTER[1], position[0] - CENTER[0])))
        self.assertLess(min(elevations), 37)
        self.assertGreater(max(elevations), 60)
        self.assertLess(min(azimuths), 75)
        self.assertGreater(max(azimuths), 105)

    def test_tabletop_targets_keep_one_branch_down_to_thirty_degrees(self):
        scenes = ((0.45, -0.15, 0.77), (0.52, 0.0, 0.77))
        for center in scenes:
            path = orbit_waypoints(
                center, azimuths_deg=(60, 120), elevations_deg=(70, 45, 30),
                radius=0.28)
            self.assertGreater(path[0][2], 0.0)
            for previous, joints in zip(path, path[1:]):
                self.assertLess(max(wrapped_delta(a, b) for a, b in zip(joints, previous)), 0.45)
                self.assertGreater(joints[2], 0.0)
                position, rotation = camera_pose(joints)
                offset = [center[i] - position[i] for i in range(3)]
                distance = math.sqrt(sum(v * v for v in offset))
                look = [rotation[i][0] for i in range(3)]
                aim = sum(a * b for a, b in zip(look, offset)) / distance
                self.assertGreater(aim, 0.999)
                self.assertAlmostEqual(distance, 0.28, delta=0.003)
                self.assertGreater(rotation[2][2], 0.0)
