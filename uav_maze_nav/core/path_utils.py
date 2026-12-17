import math

import numpy as np

SMOOTHING_MODES = ("off", "once", "until_stable")


def count_moves(cells):
    hv = diag = 0
    for (r0, c0), (r1, c1) in zip(cells, cells[1:]):
        if r0 != r1 and c0 != c1:
            diag += 1
        else:
            hv += 1
    return hv, diag


def segment_is_free(blocked: np.ndarray, a, b, step: float = 0.25) -> bool:
    (r0, c0), (r1, c1) = a, b
    dist = math.hypot(r1 - r0, c1 - c0)
    n = max(1, int(math.ceil(dist / step)))
    rows, cols = blocked.shape
    for i in range(n + 1):
        t = i / n
        r = r0 + (r1 - r0) * t
        c = c0 + (c1 - c0) * t
        for rr in {int(math.floor(r + 0.5 - 1e-9)), int(math.floor(r + 0.5 + 1e-9))}:
            for cc in {int(math.floor(c + 0.5 - 1e-9)), int(math.floor(c + 0.5 + 1e-9))}:
                if not (0 <= rr < rows and 0 <= cc < cols) or blocked[rr, cc]:
                    return False
    return True


def shortcut_once(cells, blocked):
    if len(cells) <= 2:
        return list(cells)
    out = [cells[0]]
    i = 0
    while i < len(cells) - 1:
        j = len(cells) - 1
        while j > i + 1 and not segment_is_free(blocked, cells[i], cells[j]):
            j -= 1
        out.append(cells[j])
        i = j
    return out


def remove_collinear(cells):
    if len(cells) <= 2:
        return list(cells)
    out = [cells[0]]
    for prev, cur, nxt in zip(cells, cells[1:], cells[2:]):
        d1 = (cur[0] - prev[0], cur[1] - prev[1])
        d2 = (nxt[0] - cur[0], nxt[1] - cur[1])
        if d1[0] * d2[1] - d1[1] * d2[0] != 0 or d1[0] * d2[0] + d1[1] * d2[1] < 0:
            out.append(cur)
    out.append(cells[-1])
    return out


def smooth_path(cells, blocked, mode: str = "until_stable", max_iterations: int = 50):
    if mode not in SMOOTHING_MODES:
        raise ValueError(f"unknown smoothing mode: {mode}")
    if mode == "off" or len(cells) <= 2:
        return list(cells), 0
    path = remove_collinear(cells)
    if mode == "once":
        return shortcut_once(path, blocked), 1
    iterations = 0
    while iterations < max_iterations:
        iterations += 1
        new_path = shortcut_once(path, blocked)
        if new_path == path:
            break
        path = new_path
    return path, iterations


def path_length(points) -> float:
    return float(sum(math.hypot(x1 - x0, y1 - y0)
                     for (x0, y0), (x1, y1) in zip(points, points[1:])))


def count_turns(points, angle_tol_deg: float = 1.0) -> int:
    turns = 0
    tol = math.radians(angle_tol_deg)
    for p0, p1, p2 in zip(points, points[1:], points[2:]):
        a1 = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        a2 = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
        diff = abs((a2 - a1 + math.pi) % (2 * math.pi) - math.pi)
        if diff > tol:
            turns += 1
    return turns


def first_blocked_segment(grid, lethal, points, start_index: int = 0):
    cells = [grid.world_to_cell(x, y) for x, y in points]
    for i in range(max(0, start_index), len(cells) - 1):
        a, b = cells[i], cells[i + 1]
        if not (grid.in_bounds(*a) and grid.in_bounds(*b)):
            return i
        if i == start_index and lethal[a]:
            mid = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
            if not segment_is_free(lethal, mid, b):
                return i
            continue
        if not segment_is_free(lethal, a, b):
            return i
    return None


def remaining_path(points, pos, skip: float = 0.5):
    if len(points) < 2:
        return []
    best = None
    for i, (a, b) in enumerate(zip(points, points[1:])):
        abx, aby = b[0] - a[0], b[1] - a[1]
        l2 = abx * abx + aby * aby
        t = 0.0 if l2 == 0 else max(0.0, min(1.0, ((pos[0] - a[0]) * abx + (pos[1] - a[1]) * aby) / l2))
        q = (a[0] + t * abx, a[1] + t * aby)
        d = math.hypot(pos[0] - q[0], pos[1] - q[1])
        if best is None or d < best[0]:
            best = (d, i, q)
    _, i, cur = best
    remaining = skip
    while i < len(points) - 1:
        nxt = points[i + 1]
        seg = math.hypot(nxt[0] - cur[0], nxt[1] - cur[1])
        if seg > remaining:
            t = remaining / seg
            start = (cur[0] + t * (nxt[0] - cur[0]), cur[1] + t * (nxt[1] - cur[1]))
            return [start] + [tuple(p) for p in points[i + 1:]]
        remaining -= seg
        cur = nxt
        i += 1
    return []
