"""Static finite specular patch. SI units. NumPy only."""
import numpy as np


def unit(v):
    v = np.asarray(v, dtype=float)
    size = np.linalg.norm(v)
    if not np.isfinite(size) or size < 1e-12:
        raise ValueError("undefined direction")
    return v / size


class Wall:
    def __init__(self, center, normal, tangent, half_width, half_height):
        self.c = np.asarray(center, float)
        self.n = unit(normal)
        self.u = unit(tangent - np.dot(tangent, self.n) * self.n)
        self.v = np.cross(self.n, self.u)
        self.M = np.eye(3) - 2 * np.outer(self.n, self.n)
        self.w, self.h = half_width, half_height
        if min(self.w, self.h) <= 0:
            raise ValueError("positive half extents required")

    def image(self, p):
        return self.c + self.M @ (np.asarray(p) - self.c)

    def hit(self, s, p):
        """Intersection only. Caller checks blockers on both physical segments."""
        s, p = np.asarray(s), np.asarray(p)
        a, b = (s-self.c) @ self.n, (p-self.c) @ self.n
        if a*b <= 0:
            return None
        q = s + a/(a+b)*(self.image(p)-s)
        if abs((q-self.c) @ self.u) > self.w or abs((q-self.c) @ self.v) > self.h:
            return None
        return q


def observation(s, p, velocity):
    delta = np.subtract(p, s)
    u = unit(delta)
    return np.r_[np.linalg.norm(delta), u @ velocity, u]


def paths(wall, s, p, velocity, clear=lambda a,b: True):
    """Path name -> [range, receding speed, ux, uy, uz]. No RF amplitudes."""
    q = wall.hit(s, p)
    legs = {}
    if clear(s, p):
        legs['D'] = observation(s, p, velocity)
    if q is not None and clear(s, q) and clear(q, p):
        legs['R'] = observation(s, wall.image(p), wall.M @ velocity)
    return {a+b: np.r_[(tx[:2]+rx[:2])/2, rx[2:]]
            for a, tx in legs.items() for b, rx in legs.items()}
