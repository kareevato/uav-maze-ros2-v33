from collections import deque
from dataclasses import dataclass, field
import heapq
import math
import time

import numpy as np

SQRT2 = math.sqrt(2.0)

NEIGHBORS_4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
NEIGHBORS_8 = NEIGHBORS_4 + [(-1, -1), (-1, 1), (1, -1), (1, 1)]


def heuristic_none(dr, dc):
    return 0.0


def heuristic_manhattan(dr, dc):
    return float(abs(dr) + abs(dc))


def heuristic_diagonal(dr, dc):
    a, b = abs(dr), abs(dc)
    return float(max(a, b) + (SQRT2 - 1.0) * min(a, b))


def heuristic_euclidean(dr, dc):
    return math.hypot(dr, dc)


HEURISTICS = {
    "none": heuristic_none,
    "manhattan": heuristic_manhattan,
    "diagonal": heuristic_diagonal,
    "euclidean": heuristic_euclidean,
}

ALGORITHMS = {
    "A": {"name": "A*", "heuristic": "manhattan", "neighbors": 4, "weight": 1.0},
    "B": {"name": "A*", "heuristic": "diagonal", "neighbors": 8, "weight": 1.0},
    "C": {"name": "Weighted A*", "heuristic": "diagonal", "neighbors": 8, "weight": 1.5},
    "D": {"name": "Dijkstra", "heuristic": "none", "neighbors": 8, "weight": 0.0},
}


@dataclass
class PlanResult:
    found: bool
    cells: list = field(default_factory=list)
    expanded: int = 0
    cost: float = math.inf
    time_ms: float = 0.0
    reason: str = ""
    start_cell: tuple = None
    start_shifted: bool = False


class GridPlanner:

    def __init__(self, neighbors: int = 8, heuristic: str = "none", weight: float = 0.0,
                 name: str = "Dijkstra"):
        if neighbors not in (4, 8):
            raise ValueError("neighbors must be 4 or 8")
        if heuristic not in HEURISTICS:
            raise ValueError(f"unknown heuristic: {heuristic}")
        self.neighbors = neighbors
        self.moves = NEIGHBORS_8 if neighbors == 8 else NEIGHBORS_4
        self.heuristic_name = heuristic
        self.heuristic = HEURISTICS[heuristic]
        self.weight = float(weight)
        self.name = name

    @classmethod
    def from_code(cls, code: str) -> "GridPlanner":
        spec = ALGORITHMS[code.upper()]
        return cls(spec["neighbors"], spec["heuristic"], spec["weight"], spec["name"])

    @staticmethod
    def nearest_free(lethal: np.ndarray, start, max_radius_cells: int = 15):
        rows, cols = lethal.shape
        seen = {start}
        queue = deque([start])
        while queue:
            r, c = queue.popleft()
            if not lethal[r, c]:
                return (r, c)
            for dr, dc in NEIGHBORS_8:
                nr, nc = r + dr, c + dc
                if (0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in seen
                        and max(abs(nr - start[0]), abs(nc - start[1])) <= max_radius_cells):
                    seen.add((nr, nc))
                    queue.append((nr, nc))
        return None

    def plan(self, costmap, start, goal, max_expansions: int = 2_000_000) -> PlanResult:
        t0 = time.perf_counter()
        lethal = costmap.lethal
        cost = costmap.cost
        rows, cols = lethal.shape

        def done(result):
            result.time_ms = (time.perf_counter() - t0) * 1000.0
            return result

        if not (0 <= start[0] < rows and 0 <= start[1] < cols):
            return done(PlanResult(False, reason="start_out_of_map"))
        if not (0 <= goal[0] < rows and 0 <= goal[1] < cols):
            return done(PlanResult(False, reason="goal_out_of_map"))
        if lethal[goal]:
            return done(PlanResult(False, reason="goal_blocked"))

        shifted = False
        if lethal[start]:
            new_start = self.nearest_free(lethal, start)
            if new_start is None:
                return done(PlanResult(False, reason="start_blocked"))
            start, shifted = new_start, True

        gr, gc = goal
        w = self.weight
        hfun = self.heuristic
        g = np.full((rows, cols), np.inf)
        closed = np.zeros((rows, cols), dtype=bool)
        parent = {}
        g[start] = 0.0
        counter = 0
        heap = [(w * hfun(start[0] - gr, start[1] - gc), counter, start)]
        expanded = 0

        while heap:
            _, _, cur = heapq.heappop(heap)
            if closed[cur]:
                continue
            closed[cur] = True
            expanded += 1
            if cur == goal:
                cells = [cur]
                while cells[-1] in parent:
                    cells.append(parent[cells[-1]])
                cells.reverse()
                return done(PlanResult(True, cells, expanded, float(g[goal]), 0.0, "ok",
                                       start, shifted))
            if expanded > max_expansions:
                return done(PlanResult(False, expanded=expanded, reason="max_expansions"))
            r, c = cur
            gcur = g[cur]
            ccur = cost[cur]
            for dr, dc in self.moves:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < rows and 0 <= nc < cols):
                    continue
                if lethal[nr, nc] or closed[nr, nc]:
                    continue
                diagonal = dr != 0 and dc != 0
                if diagonal and (lethal[r, nc] or lethal[nr, c]):
                    continue
                step = SQRT2 if diagonal else 1.0
                ng = gcur + step * 0.5 * (ccur + cost[nr, nc])
                if ng < g[nr, nc]:
                    g[nr, nc] = ng
                    parent[(nr, nc)] = cur
                    counter += 1
                    f = ng + w * hfun(nr - gr, nc - gc)
                    heapq.heappush(heap, (f, counter, (nr, nc)))

        return done(PlanResult(False, expanded=expanded, reason="no_path"))
