from dataclasses import dataclass, field
import math


def compute_targets(route_dx, route_dy, x0: float, y0: float, sign: float = -1.0,
                    rotation: float = 0.0):
    if len(route_dx) != len(route_dy):
        raise ValueError("route_dx and route_dy must have the same length")
    if len(route_dx) < 4:
        raise ValueError("route must contain at least 4 points (FR-4)")
    c, s = math.cos(rotation), math.sin(rotation)
    targets = []
    for dx, dy in zip(route_dx, route_dy):
        ox, oy = sign * float(dx), sign * float(dy)
        targets.append((x0 + c * ox - s * oy, y0 + s * ox + c * oy))
    return targets


@dataclass
class PointResult:
    index: int
    target: tuple
    actual: tuple
    error: float
    time_s: float


@dataclass
class MissionProgress:
    targets: list
    index: int = 0
    results: list = field(default_factory=list)

    @property
    def done(self) -> bool:
        return self.index >= len(self.targets)

    @property
    def current(self):
        return None if self.done else self.targets[self.index]

    def record_reached(self, actual, time_s: float) -> PointResult:
        target = self.targets[self.index]
        res = PointResult(self.index + 1, tuple(target), tuple(actual),
                          point_error(actual, target), float(time_s))
        self.results.append(res)
        self.index += 1
        return res


def point_error(actual, target) -> float:
    return math.hypot(actual[0] - target[0], actual[1] - target[1])
