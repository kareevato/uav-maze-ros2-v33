from dataclasses import dataclass
import math

import numpy as np


@dataclass
class GridMap:

    data: np.ndarray
    resolution: float
    origin_x: float
    origin_y: float

    @classmethod
    def from_flat(cls, flat, width, height, resolution, origin_x, origin_y):
        arr = np.asarray(flat, dtype=np.int16).reshape(height, width)
        return cls(arr, float(resolution), float(origin_x), float(origin_y))

    @property
    def rows(self) -> int:
        return int(self.data.shape[0])

    @property
    def cols(self) -> int:
        return int(self.data.shape[1])

    def world_to_cell(self, x: float, y: float):
        col = math.floor((x - self.origin_x) / self.resolution)
        row = math.floor((y - self.origin_y) / self.resolution)
        return row, col

    def cell_to_world(self, row: int, col: int):
        x = self.origin_x + (col + 0.5) * self.resolution
        y = self.origin_y + (row + 0.5) * self.resolution
        return x, y

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.rows and 0 <= col < self.cols

    def expanded_to_include(self, points, margin: float = 1.0) -> "GridMap":
        res = self.resolution
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        x_max = self.origin_x + self.cols * res
        y_max = self.origin_y + self.rows * res
        add_left = max(0, math.ceil((self.origin_x - (min(xs) - margin)) / res))
        add_bottom = max(0, math.ceil((self.origin_y - (min(ys) - margin)) / res))
        add_right = max(0, math.ceil(((max(xs) + margin) - x_max) / res))
        add_top = max(0, math.ceil(((max(ys) + margin) - y_max) / res))
        if not (add_left or add_bottom or add_right or add_top):
            return self
        data = np.pad(self.data, ((add_bottom, add_top), (add_left, add_right)),
                      mode="constant", constant_values=-1)
        return GridMap(data, res, self.origin_x - add_left * res, self.origin_y - add_bottom * res)

    def with_obstacles(self, points, value: int = 100) -> "GridMap":
        data = self.data.copy()
        for x, y in points:
            r, c = self.world_to_cell(x, y)
            if 0 <= r < self.rows and 0 <= c < self.cols:
                data[r, c] = value
        return GridMap(data, self.resolution, self.origin_x, self.origin_y)

    def downsample(self, factor: int, occupied_threshold: int = 65) -> "GridMap":
        if factor <= 1:
            return GridMap(self.data.copy(), self.resolution, self.origin_x, self.origin_y)
        h, w = self.data.shape
        nh = -(-h // factor)
        nw = -(-w // factor)
        padded = np.full((nh * factor, nw * factor), -1, dtype=np.int16)
        padded[:h, :w] = self.data
        blocks = padded.reshape(nh, factor, nw, factor)
        occupied = (blocks >= occupied_threshold).any(axis=(1, 3))
        free = ((blocks >= 0) & (blocks < occupied_threshold)).any(axis=(1, 3))
        out = np.full((nh, nw), -1, dtype=np.int16)
        out[free] = 0
        out[occupied] = 100
        return GridMap(out, self.resolution * factor, self.origin_x, self.origin_y)


@dataclass
class CostParams:

    safe_margin: float = 0.6
    occupied_threshold: int = 65
    unknown_cost: float = 2.0
    soft_band: float = 0.3
    soft_penalty: float = 2.0
    smoothing_extra: float = 0.1


@dataclass
class CostMap:

    grid: GridMap
    lethal: np.ndarray
    lethal_smoothing: np.ndarray
    cost: np.ndarray
    clearance: np.ndarray
    unknown: np.ndarray


def clearance_map(occupied: np.ndarray, resolution: float, max_dist: float) -> np.ndarray:
    h, w = occupied.shape
    radius = int(math.ceil(max_dist / resolution)) + 1
    pad = radius
    padded = np.pad(occupied, pad, mode="constant", constant_values=False)
    dist_cells = np.full((h, w), np.inf)
    offsets = []
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            d = math.hypot(dr, dc)
            if d <= radius:
                offsets.append((d, dr, dc))
    offsets.sort()
    for d, dr, dc in offsets:
        shifted = padded[pad + dr:pad + dr + h, pad + dc:pad + dc + w]
        mask = shifted & np.isinf(dist_cells)
        dist_cells[mask] = d
    clearance = dist_cells * resolution - resolution / 2.0
    clearance[occupied] = -resolution / 2.0
    return clearance


def build_costmap(grid: GridMap, params: CostParams) -> CostMap:
    occupied = grid.data >= params.occupied_threshold
    unknown = grid.data < 0
    max_dist = params.safe_margin + max(params.soft_band, params.smoothing_extra) + grid.resolution
    clearance = clearance_map(occupied, grid.resolution, max_dist)

    lethal = clearance < params.safe_margin
    lethal_smoothing = clearance < params.safe_margin + params.smoothing_extra

    cost = np.ones(grid.data.shape, dtype=float)
    cost[unknown] *= params.unknown_cost
    if params.soft_band > 0 and params.soft_penalty > 0:
        band = (clearance >= params.safe_margin) & (clearance < params.safe_margin + params.soft_band)
        frac = (clearance[band] - params.safe_margin) / params.soft_band
        cost[band] += params.soft_penalty * (1.0 - frac)
    cost[lethal] = np.inf
    return CostMap(grid, lethal, lethal_smoothing, cost, clearance, unknown)
