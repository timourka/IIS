import importlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch


class ScanMotionTests(unittest.TestCase):
    def test_joint_motion_reports_progress_and_checks_final_pose(self):
        with patch.dict(sys.modules, {'controller': SimpleNamespace(Supervisor=object)}):
            Cell = importlib.import_module('picker_app').Cell
        motor = SimpleNamespace(getMinPosition=lambda:-1, getMaxPosition=lambda:1, setPosition=lambda q:None)
        class CellStub(Cell):
            def __init__(self):
                self.moves=0
                self.motors=[motor]
                self.sensors=[SimpleNamespace(getValue=lambda: min(.5,self.moves/20))]
            def step(self): self.moves+=1
        cell=CellStub()
        frames=[]
        cell.move_joints([.5],progress=lambda:frames.append(cell.moves))
        self.assertGreaterEqual(len(frames),2)
        self.assertGreaterEqual(cell.moves,10)
        with self.assertRaises(ValueError):
            cell.move_joints([2.])
