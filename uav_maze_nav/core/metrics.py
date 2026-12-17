from dataclasses import dataclass, field, asdict
import math


class DistanceAccumulator:

    def __init__(self, min_step: float = 0.005):
        self.min_step = min_step
        self.last = None
        self.total = 0.0

    def update(self, x: float, y: float) -> float:
        if self.last is None:
            self.last = (x, y)
            return self.total
        d = math.hypot(x - self.last[0], y - self.last[1])
        if d >= self.min_step:
            self.total += d
            self.last = (x, y)
        return self.total


@dataclass
class RunSummary:
    run_name: str = ""
    studied_parameter: str = ""
    studied_value: float = 0.0
    planned_length_m: float = 0.0
    actual_distance_m: float = 0.0
    planning_time_ms: float = 0.0
    expanded_cells: int = 0
    replans: int = 0
    hv_moves: int = 0
    diagonal_moves: int = 0
    turns: int = 0
    mission_time_s: float = 0.0
    min_lidar_m: float = math.inf
    point_errors_m: list = field(default_factory=list)
    max_point_error_m: float = 0.0
    margin_violations: int = 0
    obstacles: list = field(default_factory=list)
    success: bool = False
    result: str = ""

    def to_dict(self):
        d = asdict(self)
        if not math.isfinite(d["min_lidar_m"]):
            d["min_lidar_m"] = None
        return d
