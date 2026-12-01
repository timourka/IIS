"""Camera orbit for the pick_place.wbt wrist camera.

The camera is a toolSlot child, not the TCP. Its node is translated
(0, 0.10, -0.13) in the tool frame and yawed 1.42 rad about tool +Z.
Webots cameras look along local +X, with +Y left and +Z up.
"""
import math

from arm_kinematics import forward, inverse_orientation, matmul

CAMERA_TRANSLATION = (0.0, 0.10, -0.13)
CAMERA_YAW = 1.42
# TCP is 120 mm past the tool origin along tool +Y, so the camera origin
# relative to the TCP is translation minus (0, 0.12, 0).
_FROM_TCP = (0.0, -0.02, -0.13)


def _yaw(angle):
    c, s = math.cos(angle), math.sin(angle)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


_YAW = _yaw(CAMERA_YAW)
_YAW_T = [[_YAW[j][i] for j in range(3)] for i in range(3)]


def camera_pose(q):
    """World position and rotation of the wrist camera."""
    tcp, tool = forward(q)
    position = [tcp[i] + sum(tool[i][j] * _FROM_TCP[j] for j in range(3)) for i in range(3)]
    return position, matmul(tool, _YAW)


def _unit(vector):
    length = math.sqrt(sum(v * v for v in vector))
    if length < 1e-12:
        raise ValueError('Нулевой вектор взгляда')
    return [v / length for v in vector]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _look_rotation(origin, target):
    """Camera axes with +X toward the target and +Z as close to world up as possible."""
    x_axis = _unit([target[i] - origin[i] for i in range(3)])
    up = [0.0, 0.0, 1.0]
    z_axis = [up[i] - x_axis[i] * sum(up[k] * x_axis[k] for k in range(3)) for i in range(3)]
    if math.sqrt(sum(v * v for v in z_axis)) < 1e-8:
        fallback = [0.0, 1.0, 0.0]
        z_axis = [fallback[i] - x_axis[i] * sum(fallback[k] * x_axis[k] for k in range(3))
                  for i in range(3)]
    z_axis = _unit(z_axis)
    y_axis = _cross(z_axis, x_axis)
    return [[x_axis[0], y_axis[0], z_axis[0]],
            [x_axis[1], y_axis[1], z_axis[1]],
            [x_axis[2], y_axis[2], z_axis[2]]]


def _view(center, azimuth_deg, elevation_deg, radius):
    if not all(math.isfinite(v) for v in (azimuth_deg, elevation_deg, radius, *center)):
        raise ValueError('Параметры обзора должны быть конечными числами')
    if not (0.05 <= radius <= 0.6) or not (5.0 <= elevation_deg <= 85.0):
        raise ValueError('Радиус 50–600 мм и угол возвышения 5–85°')
    azimuth, elevation = math.radians(azimuth_deg), math.radians(elevation_deg)
    horizontal = math.cos(elevation)
    return [center[0] + radius * horizontal * math.cos(azimuth),
            center[1] + radius * horizontal * math.sin(azimuth),
            center[2] + radius * math.sin(elevation)]


def _tcp_for_camera(camera, camera_rotation):
    tool = matmul(camera_rotation, _YAW_T)
    offset = [sum(tool[i][j] * _FROM_TCP[j] for j in range(3)) for i in range(3)]
    return [camera[i] - offset[i] for i in range(3)], tool


def orbit_pose(center, azimuth_deg, elevation_deg, radius, seed=None):
    """Joints that put the wrist camera on a look-at sphere around center.

    Azimuth is degrees from world +X toward +Y. Elevation is degrees above
    the horizontal. radius is the camera-to-target distance in metres.
    seed keeps the solver on the nearby inverse-kinematics branch.
    """
    if len(center) != 3:
        raise ValueError('Центр обзора — три координаты')
    camera = _view(center, azimuth_deg, elevation_deg, radius)
    tcp, tool = _tcp_for_camera(camera, _look_rotation(camera, center))
    return inverse_orientation(tcp, tool, seed)


def tilt_pose(center, azimuth, elevation, radius, seed, roll):
    """Aim the camera with five joints; hold wrist_3 at its initial angle."""
    origin=_view(center,azimuth,elevation,radius)
    try:
        alternate=orbit_pose(center,azimuth,elevation,radius,seed)
    except ValueError:
        alternate=None
    return tilt_from_origin(center,origin,seed,roll,alternate)


def tilt_from_origin(center,origin,seed,roll,alternate=None,*,tracking=False):
    import numpy as np
    from scipy.optimize import least_squares

    origin=np.asarray(origin)
    aim=np.asarray(_unit(np.asarray(center)-origin))
    def residual(q):
        p,r=camera_pose([*q,roll])
        return np.r_[np.asarray(p)-origin,.018*(np.asarray(r)[:,0]-aim)]

    limits=np.array([math.tau,math.tau,math.pi,math.tau,math.tau])-.001
    starts=[seed]
    if alternate is not None:
        starts.append(alternate)
    for start in starts:
        result=least_squares(residual,np.clip(start[:5],-limits,limits),
                             bounds=(-limits,limits),max_nfev=6 if tracking else 65)
        if np.linalg.norm(result.fun[:3])<.0015 and np.linalg.norm(result.fun[3:])<.007:
            return [*result.x,roll]
    raise ValueError('Ракурс недоступен без поворота последнего сустава')


def _samples(start, stop, step):
    if step <= 0:
        raise ValueError('Шаг обзора должен быть положительным')
    values = [start]
    if abs(stop - start) <= 1e-9:
        return values
    sign = 1.0 if stop > start else -1.0
    cursor = start
    while abs(stop - cursor) > 1e-9:
        cursor = stop if abs(stop - cursor) <= step else cursor + sign * step
        values.append(cursor)
    return values


def orbit_waypoints(center, azimuths_deg, elevations_deg, radius,
                    azimuth_step_deg=15, elevation_step_deg=5, seed=None):
    """Joint path from a steep look to lower elevations, sweeping azimuth.

    azimuths_deg and elevations_deg are endpoints, or elevations_deg is a
    sequence of levels. Elevation is visited from the first value to the
    last; each level sweeps azimuth and the next level sweeps back, so
    consecutive poses share a seed. Steps are capped at 10° and 5° so the
    damped solver stays on that branch.
    """
    if len(azimuths_deg) < 2 or len(elevations_deg) < 2:
        raise ValueError('Азимут и возвышение задаются началом и концом')
    azimuth_step = min(azimuth_step_deg, 10)
    elevation_step = min(elevation_step_deg, 5)
    azimuths = _samples(azimuths_deg[0], azimuths_deg[-1], azimuth_step)
    elevations = []
    for start, stop in zip(elevations_deg, elevations_deg[1:]):
        piece = _samples(start, stop, elevation_step)
        elevations.extend(piece if not elevations else piece[1:])
    views = []
    forward_sweep = True
    for elevation in elevations:
        sweep = azimuths if forward_sweep else list(reversed(azimuths))
        forward_sweep = not forward_sweep
        if views:
            held = views[-1][1]
            for step in _samples(views[-1][0], elevation, elevation_step)[1:]:
                views.append((step, held))
        for azimuth in sweep:
            if not views or abs(views[-1][1] - azimuth) > 1e-9 or abs(views[-1][0] - elevation) > 1e-9:
                views.append((elevation, azimuth))
    path = []
    current = seed
    for elevation, azimuth in views:
        current = orbit_pose(center, azimuth, elevation, radius, current)
        path.append(current)
    return path
