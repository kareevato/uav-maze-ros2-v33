from dataclasses import dataclass
import math


@dataclass
class FollowerParams:
    max_speed: float = 0.7
    min_speed: float = 0.1
    approach_gain: float = 0.8
    lookahead: float = 0.5
    turn_slowdown_dist: float = 1.2
    turn_min_factor: float = 0.3
    max_accel: float = 0.6
    clearance_slow: float = 0.9
    clearance_critical: float = 0.4
    goal_tolerance: float = 0.2


def turn_angle(p0, p1, p2) -> float:
    a1 = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    a2 = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    return abs((a2 - a1 + math.pi) % (2 * math.pi) - math.pi)


def world_to_body(vx: float, vy: float, yaw: float):
    c, s = math.cos(yaw), math.sin(yaw)
    return c * vx + s * vy, -s * vx + c * vy


class PathFollower:

    def __init__(self, params: FollowerParams):
        self.p = params
        self.points = []
        self.segment = 0
        self.prev_v = (0.0, 0.0)

    def set_path(self, points):
        self.points = [tuple(map(float, pt)) for pt in points]
        self.segment = 0

    def reset_velocity(self):
        self.prev_v = (0.0, 0.0)

    @property
    def goal(self):
        return self.points[-1] if self.points else None

    def _project(self, pos):
        best = None
        last = len(self.points) - 2
        for i in range(self.segment, min(self.segment + 3, last) + 1):
            a, b = self.points[i], self.points[i + 1]
            abx, aby = b[0] - a[0], b[1] - a[1]
            l2 = abx * abx + aby * aby
            t = 0.0 if l2 == 0 else max(0.0, min(1.0, ((pos[0] - a[0]) * abx + (pos[1] - a[1]) * aby) / l2))
            q = (a[0] + t * abx, a[1] + t * aby)
            d = math.hypot(pos[0] - q[0], pos[1] - q[1])
            if best is None or d < best[0] - 1e-9:
                best = (d, i, q)
        _, self.segment, q = best
        return q

    def _carrot(self, q):
        remaining = self.p.lookahead
        cur = q
        for i in range(self.segment, len(self.points) - 1):
            nxt = self.points[i + 1]
            d = math.hypot(nxt[0] - cur[0], nxt[1] - cur[1])
            if d >= remaining:
                t = remaining / d if d > 0 else 0.0
                return (cur[0] + t * (nxt[0] - cur[0]), cur[1] + t * (nxt[1] - cur[1]))
            remaining -= d
            cur = nxt
        return self.points[-1]

    def remaining_length(self, q) -> float:
        total = math.hypot(self.points[self.segment + 1][0] - q[0], self.points[self.segment + 1][1] - q[1])
        for a, b in zip(self.points[self.segment + 1:], self.points[self.segment + 2:]):
            total += math.hypot(b[0] - a[0], b[1] - a[1])
        return total

    def speed_limit(self, pos, q, lidar_min) -> dict:
        p = self.p
        remaining = self.remaining_length(q)
        v_goal = p.approach_gain * remaining

        v_turn = p.max_speed
        corner_idx = self.segment + 1
        if corner_idx < len(self.points) - 1:
            corner = self.points[corner_idx]
            d_corner = math.hypot(corner[0] - pos[0], corner[1] - pos[1])
            angle = turn_angle(self.points[corner_idx - 1], corner, self.points[corner_idx + 1])
            factor = 1.0 - (1.0 - p.turn_min_factor) * min(angle, math.pi / 2) / (math.pi / 2)
            if d_corner < p.turn_slowdown_dist:
                k = d_corner / p.turn_slowdown_dist
                v_turn = p.max_speed * (factor + (1.0 - factor) * k)

        v_clear = p.max_speed
        if lidar_min is not None and math.isfinite(lidar_min) and lidar_min < p.clearance_slow:
            span = max(1e-6, p.clearance_slow - p.clearance_critical)
            k = max(0.0, min(1.0, (lidar_min - p.clearance_critical) / span))
            v_clear = p.min_speed + (p.max_speed - p.min_speed) * k

        v = min(p.max_speed, v_turn, v_clear)
        v = max(v, p.min_speed)
        v = min(v, v_goal)
        return {"v": max(0.0, v), "v_goal": v_goal, "v_turn": v_turn, "v_clear": v_clear,
                "remaining": remaining}

    def compute(self, pos, dt: float, lidar_min=None):
        if len(self.points) < 2:
            self.prev_v = (0.0, 0.0)
            return 0.0, 0.0, {"v": 0.0, "remaining": 0.0}
        q = self._project(pos)
        carrot = self._carrot(q)
        dx, dy = carrot[0] - pos[0], carrot[1] - pos[1]
        dist = math.hypot(dx, dy)
        info = self.speed_limit(pos, q, lidar_min)
        if dist < 1e-6:
            target = (0.0, 0.0)
        else:
            speed = min(info["v"], self.p.approach_gain * math.hypot(self.goal[0] - pos[0], self.goal[1] - pos[1])
                        if self.segment >= len(self.points) - 2 else info["v"])
            target = (dx / dist * speed, dy / dist * speed)
        max_dv = self.p.max_accel * max(dt, 1e-3)
        ddx, ddy = target[0] - self.prev_v[0], target[1] - self.prev_v[1]
        dv = math.hypot(ddx, ddy)
        if dv > max_dv:
            ddx, ddy = ddx / dv * max_dv, ddy / dv * max_dv
        v = (self.prev_v[0] + ddx, self.prev_v[1] + ddy)
        mag = math.hypot(*v)
        if mag > self.p.max_speed:
            v = (v[0] / mag * self.p.max_speed, v[1] / mag * self.p.max_speed)
        self.prev_v = v
        info["segment"] = self.segment
        return v[0], v[1], info

    def goal_reached(self, pos) -> bool:
        g = self.goal
        return g is not None and math.hypot(g[0] - pos[0], g[1] - pos[1]) <= self.p.goal_tolerance


def altitude_command(z: float, z_ref: float, gain: float = 0.8, limit: float = 0.5) -> float:
    return max(-limit, min(limit, gain * (z_ref - z)))
