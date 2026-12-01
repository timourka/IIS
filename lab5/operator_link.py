"""Launch the controller separately from the Webots scene editor."""
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
HOME = Path(os.environ.get('WEBOTS_HOME', r'C:\Program Files\Webots'))
BIN = HOME / 'msys64/mingw64/bin'
ROBOT_NAME = 'UR5e'
TABLE_Z = .74


def validate_move(xyz, *, picking=False):
    try:
        point = tuple(float(v) for v in xyz)
    except (ValueError, TypeError) as exc:
        raise ValueError('Введите три числовые координаты') from exc
    limits = ((0.20, 0.72), (-0.36, 0.36), (TABLE_Z if picking else TABLE_Z+.08, 1.45))
    if len(point) != 3 or any(not math.isfinite(v) or not lo <= v <= hi for v, (lo, hi) in zip(point, limits)):
        raise ValueError('Точка вне рабочей зоны')
    return point


def launch_operator(*args, port=None, **options):
    env = dict(os.environ, WEBOTS_HOME=str(HOME),
               PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH'])
    # Windows' venv executable is called python.exe, as expected by the launcher.
    connection=[] if port is None else [f'--port={port}']
    return subprocess.Popen([str(BIN/'webots-controller.exe'), *connection, f'--robot-name={ROBOT_NAME}',
                             str(ROOT/'picker_app.py'), *args], env=env, **options)


if __name__ == '__main__':
    raise SystemExit(launch_operator(*sys.argv[1:]).wait())
