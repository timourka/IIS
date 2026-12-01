import unittest
import numpy as np
from live_scan import joint_profile, scan_passes, nearest_joint_pose
from orbit import camera_pose
from arm_kinematics import inverse


class LiveScanTests(unittest.TestCase):
    def test_joint_profile_does_not_stop_at_an_internal_knot(self):
        q=np.array(list(joint_profile([[0.],[.25],[.5]], .016)))[:,0]
        self.assertGreater(np.diff(q)[np.argmin(abs(q-.25))], .004)
        self.assertAlmostEqual(q[-1], .5)
        self.assertLessEqual(np.diff(q).max(), .016)

    def test_periodic_pose_never_takes_a_full_turn(self):
        original=[0,-1,1,-1,-1,-6.1]
        actual=nearest_joint_pose(original,[0,-1,1,-1,-1,.1])
        self.assertLess(abs(actual[-1]-.1),.1)
        for a,b in zip(camera_pose(actual), camera_pose(original)):
            np.testing.assert_allclose(a,b,atol=1e-9)

    def test_three_descents_without_side_to_side_sweeps(self):
        seed=inverse((.38,0,1.3))
        for target in ((.44,.17,.765),(.56,0,.765),(.50,-.14,.765)):
            passes=scan_passes(target,seed)
            self.assertEqual(len(passes),3)
            azimuths=sorted(a % 360 for a,_,_ in passes)
            self.assertEqual(np.diff(azimuths+[azimuths[0]+360]).tolist(),[120,120,120])
            for azimuth, angles, joints in passes:
                self.assertTrue(all(abs(q[5]-seed[5])<1e-7 for q in joints))
                self.assertGreaterEqual(angles[0],60)
                self.assertLessEqual(angles[-1],35)
                self.assertTrue(all(a>b for a,b in zip(angles,angles[1:])))
                self.assertEqual(len(angles),len(joints))
