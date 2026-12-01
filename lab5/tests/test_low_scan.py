import unittest
from low_scan import next_camera_height, tabletop_clearance
from arm_kinematics import inverse


class LowScanTests(unittest.TestCase):
    def test_descent_uses_velocity_per_tick_and_brakes_near_revised_top(self):
        self.assertAlmostEqual(next_camera_height(.803,.780,.02),.8026)
        self.assertAlmostEqual(next_camera_height(.803,.780,.01),.8028)
        self.assertGreater(next_camera_height(.792,.788,.02),.7916)
        self.assertIsNone(next_camera_height(.789,.788,.02))
        self.assertIsNone(next_camera_height(.784,.788,.02))

    def test_clearance_accounts_for_tool_not_only_tcp(self):
        self.assertGreater(tabletop_clearance(inverse((.38,0,1.30)),.74),.030)
        self.assertLess(tabletop_clearance(inverse((.44,0,.747)),.74),.010)
