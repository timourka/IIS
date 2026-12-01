import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from operator_link import validate_move

class OperatorLinkTests(unittest.TestCase):
    def test_reject_invalid_or_outside_moves(self):
        for xyz in [(0.4,0,0.01),(0.8,0,0.1),(0.4,float('nan'),0.2),(0.4,0)]:
            with self.subTest(xyz=xyz), self.assertRaises(ValueError):
                validate_move(xyz)
    def test_accept_reachable_move(self):
        self.assertEqual(validate_move([0.4,0,1.0]),(0.4,0,1.0))
