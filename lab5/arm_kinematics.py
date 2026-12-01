"""UR5e chain from Webots R2023b UR5e.proto; metres/radians, Z up.

TCP is 120 mm beyond the toolSlot along its positive Y axis. Base Z is 700 mm.
The solver is positional + fixed downward tool orientation, not collision planning.
"""
import math

OFFSETS = [(0, 0, .163), (0, .138, 0), (0, -.131, .425),
           (0, 0, .392), (0, .127, 0), (0, 0, .1)]
AXES = ['z', 'y', 'y', 'y', 'z', 'y']
FIXED = [0, math.pi / 2, 0, math.pi / 2, 0, 0]
DOWN = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
HOME = [0, -1.2, 1.6, -1.97, -math.pi / 2, 0]


def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(b)))
             for j in range(len(b[0]))] for i in range(len(a))]


def rotate(axis, q):
    c, s = math.cos(q), math.sin(q)
    return ([[c, -s, 0], [s, c, 0], [0, 0, 1]] if axis == 'z' else
            [[c, 0, s], [0, 1, 0], [-s, 0, c]])


def forward(q):
    r = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
    p = [0., 0., .7]
    for v, axis, fixed, angle in zip(OFFSETS, AXES, FIXED, q):
        p = [p[i] + sum(r[i][j] * v[j] for j in range(3)) for i in range(3)]
        r = matmul(r, rotate(axis, angle + fixed))
    p = [p[i] + .22 * r[i][1] for i in range(3)]
    return p, r


def solve_linear(a, b):
    n = len(b)
    rows = [list(row) + [value] for row, value in zip(a, b)]
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(rows[i][k]))
        rows[k], rows[pivot] = rows[pivot], rows[k]
        divisor = rows[k][k]
        if abs(divisor) < 1e-12:
            raise ValueError('Сингулярность')
        rows[k] = [v / divisor for v in rows[k]]
        for i in range(n):
            if i != k:
                scale = rows[i][k]
                rows[i] = [v - scale * t for v, t in zip(rows[i], rows[k])]
    return [row[-1] for row in rows]


def _damped_inverse(target, rotation, seed):
    def residual(q):
        p, r = forward(q)
        # Rotation-matrix entries avoid the zero residual at a 180-degree mismatch.
        return [target[i] - p[i] for i in range(3)] + [
            .25 * (rotation[i][j] - r[i][j]) for i in range(3) for j in range(3)]

    for start in [seed or HOME, HOME, [1.5, -1.5, 1.8, -1.8, -1.5, 0],
                  [-1.5, -1.5, 1.8, -1.8, -1.5, 0]]:
        q = list(start)
        for _ in range(180):
            e = residual(q)
            if sum(v * v for v in e) < 1e-7:
                if abs(q[2]) <= math.pi and all(abs(v) < 2 * math.pi for v in q):
                    return q
                break
            columns = []
            for j in range(6):
                perturbed = list(q)
                perturbed[j] += 1e-5
                columns.append([(v - b) / 1e-5 for v, b in zip(residual(perturbed), e)])
            normal = [[sum(a * b for a, b in zip(columns[i], columns[j])) + (0.0001 if i == j else 0)
                       for j in range(6)] for i in range(6)]
            rhs = [-sum(a * b for a, b in zip(column, e)) for column in columns]
            delta = solve_linear(normal, rhs)
            q = [v + max(-.2, min(.2, d)) for v, d in zip(q, delta)]
    raise ValueError('Не удалось найти конфигурацию для точки. Измените координаты или начальную позу.')


def inverse(target, seed=None):
    if len(target) != 3 or not all(math.isfinite(v) for v in target):
        raise ValueError('Координаты должны быть конечными числами')
    if not (.74 <= target[2] <= 1.65) or math.hypot(*target[:2]) > .80:
        raise ValueError('Точка вне учебной рабочей зоны: Z 740–1650 мм, радиус до 800 мм')
    return _damped_inverse(target, DOWN, seed)


def inverse_orientation(target, rotation, seed=None):
    """TCP position and tool rotation. Does not enforce the teaching-zone box."""
    if len(target) != 3 or not all(math.isfinite(v) for v in target):
        raise ValueError('Координаты должны быть конечными числами')
    if len(rotation) != 3 or any(len(row) != 3 for row in rotation):
        raise ValueError('Ориентация должна быть матрицей 3×3')
    return _damped_inverse(target, rotation, seed)
