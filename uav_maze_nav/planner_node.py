import functools
import json
import math
import time
import traceback

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from sensor_msgs.msg import LaserScan
from rclpy.time import Time
from std_msgs.msg import String
import tf2_ros

from uav_maze_nav.core.grid import CostParams, build_costmap
from uav_maze_nav.core.planners import GridPlanner
from uav_maze_nav.core import path_utils
from uav_maze_nav.ros_utils import MAP_QOS, SENSOR_QOS, grid_from_msg, json_msg, lookup_pose, yaw_from_quaternion


def guarded(method):
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except Exception as exc:
            tb = traceback.format_exc()
            self.get_logger().error(f"{method.__name__} failed: {exc}\n{tb}")
            try:
                self.events_pub.publish(json_msg({"event": "planner_error", "where": method.__name__,
                                                  "error": repr(exc), "traceback": tb}))
            except Exception:
                pass
            return None
    return wrapper


class PlannerNode(Node):
    def __init__(self):
        super().__init__("planner_node")
        dp = self.declare_parameter
        dp("algorithm", "D")
        dp("safe_margin", 0.6)
        dp("occupied_threshold", 65)
        dp("unknown_cost", 2.0)
        dp("soft_band", 0.3)
        dp("soft_penalty", 2.0)
        dp("smoothing_extra", 0.1)
        dp("smoothing", "until_stable")
        dp("planning_resolution", 0.1)
        dp("map_topic", "/map")
        dp("map_frame", "map")
        dp("base_frame", "base_link")
        dp("min_replan_interval", 1.0)
        dp("scan_topic", "/scan")
        dp("scan_fusion", True)
        dp("scan_fusion_range", 6.0)

        gp = lambda n: self.get_parameter(n).value
        self.cost_params = CostParams(
            safe_margin=float(gp("safe_margin")),
            occupied_threshold=int(gp("occupied_threshold")),
            unknown_cost=float(gp("unknown_cost")),
            soft_band=float(gp("soft_band")),
            soft_penalty=float(gp("soft_penalty")),
            smoothing_extra=float(gp("smoothing_extra")),
        )
        self.smoothing = str(gp("smoothing"))
        self.planning_resolution = float(gp("planning_resolution"))
        self.map_frame = str(gp("map_frame"))
        self.base_frame = str(gp("base_frame"))
        self.min_replan_interval = float(gp("min_replan_interval"))
        self.planner = GridPlanner.from_code(str(gp("algorithm")))

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.create_subscription(OccupancyGrid, str(gp("map_topic")), self.on_map, MAP_QOS)
        self.create_subscription(String, "/nav/goal", self.on_goal, 10)
        self.create_subscription(String, "/nav/replan_request", self.on_replan_request, 10)
        self.scan_fusion = bool(gp("scan_fusion"))
        self.scan_range = float(gp("scan_fusion_range"))
        self.scan_hits = {}
        self.new_hits = False
        if self.scan_fusion:
            self.create_subscription(LaserScan, str(gp("scan_topic")), self.on_scan, SENSOR_QOS)
            self.create_timer(0.5, self.on_scan_timer)

        self.path_pub = self.create_publisher(Path, "/nav/path", 10)
        self.info_pub = self.create_publisher(String, "/nav/plan_info", 10)
        self.blocked_pub = self.create_publisher(String, "/nav/path_blocked", 10)
        self.inflated_pub = self.create_publisher(OccupancyGrid, "/nav/inflated_map", 1)
        self.events_pub = self.create_publisher(String, "/nav/events", 50)

        self.costmap = None
        self.base_grid = None
        self.goal = None
        self.path_points = None
        self.last_replan = 0.0

        self.get_logger().info(
            f"Planner: {self.planner.name} (neighbors={self.planner.neighbors}, "
            f"heuristic={self.planner.heuristic_name}, w={self.planner.weight}), "
            f"safe_margin={self.cost_params.safe_margin} m, smoothing={self.smoothing}")

    @guarded
    def on_map(self, msg: OccupancyGrid):
        grid = grid_from_msg(msg)
        factor = max(1, int(round(self.planning_resolution / grid.resolution)))
        self.base_grid = grid.downsample(factor, self.cost_params.occupied_threshold)
        self.rebuild_costmap()
        self.publish_inflated(msg.header)
        self.check_current_path()

    def rebuild_costmap(self, extra_points=()):
        if self.base_grid is None:
            return
        points = list(extra_points)
        if self.goal is not None:
            points.append((self.goal["x"], self.goal["y"]))
        grid = self.base_grid.expanded_to_include(points, margin=1.0) if points else self.base_grid
        if self.scan_hits:
            cutoff = time.monotonic() - 30.0
            self.scan_hits = {k: v for k, v in self.scan_hits.items() if v[2] >= cutoff}
            grid = grid.with_obstacles((v[0], v[1]) for v in self.scan_hits.values())
        self.costmap = build_costmap(grid, self.cost_params)

    @guarded
    def on_scan(self, msg: LaserScan):
        now = time.monotonic()
        if now - getattr(self, "_last_scan", 0.0) < 0.25:
            return
        self._last_scan = now
        try:
            t = self.tf_buffer.lookup_transform(self.map_frame, msg.header.frame_id, Time())
        except Exception:
            return
        tx, ty = t.transform.translation.x, t.transform.translation.y
        q = t.transform.rotation
        roll = math.atan2(2.0 * (q.w * q.x + q.y * q.z), 1.0 - 2.0 * (q.x * q.x + q.y * q.y))
        pitch = math.asin(max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x))))
        if abs(roll) > 0.08 or abs(pitch) > 0.08:
            return
        yaw = yaw_from_quaternion(t.transform.rotation)
        limit = min(self.scan_range, msg.range_max * 0.98)
        added = False
        r = np.asarray(msg.ranges, dtype=float)
        a = yaw + msg.angle_min + np.arange(r.size) * msg.angle_increment
        ok = np.isfinite(r) & (r >= max(msg.range_min, 0.3)) & (r <= limit)
        xs = tx + r[ok] * np.cos(a[ok])
        ys = ty + r[ok] * np.sin(a[ok])
        for x, y in zip(xs.tolist(), ys.tolist()):
            key = (math.floor(x / 0.05), math.floor(y / 0.05))
            if key not in self.scan_hits:
                added = True
            self.scan_hits[key] = (x, y, now)
        self.new_hits = self.new_hits or added

    @guarded
    def on_scan_timer(self):
        if self.base_grid is None:
            return
        if not self.new_hits and time.monotonic() - getattr(self, "_last_purge", 0.0) < 5.0:
            return
        self._last_purge = time.monotonic()
        self.new_hits = False
        self.rebuild_costmap()
        self.check_current_path()

    def publish_inflated(self, header):
        cm = self.costmap
        out = OccupancyGrid()
        out.header = header
        out.header.frame_id = self.map_frame
        out.info.resolution = cm.grid.resolution
        out.info.width = cm.grid.cols
        out.info.height = cm.grid.rows
        out.info.origin.position.x = cm.grid.origin_x
        out.info.origin.position.y = cm.grid.origin_y
        out.info.origin.orientation.w = 1.0
        vis = np.where(cm.unknown, -1, 0).astype(np.int16)
        vis[cm.lethal] = 60
        vis[cm.grid.data >= self.cost_params.occupied_threshold] = 100
        out.data = vis.flatten().astype(int).tolist()
        self.inflated_pub.publish(out)

    def check_current_path(self):
        if self.goal is None or not self.path_points or self.costmap is None:
            return
        pose = lookup_pose(self.tf_buffer, self.map_frame, self.base_frame)
        if pose is None:
            return
        ahead = path_utils.remaining_path(self.path_points, pose[:2], skip=0.5)
        if len(ahead) < 2:
            return
        blocked = path_utils.first_blocked_segment(self.costmap.grid, self.costmap.lethal, ahead, 0)
        if blocked is None:
            return
        now = time.monotonic()
        if now - self.last_replan < self.min_replan_interval:
            return
        self.last_replan = now
        info = {"goal_id": self.goal["id"], "point_index": self.goal["index"], "segment": blocked}
        self.blocked_pub.publish(json_msg(info))
        self.events_pub.publish(json_msg({"event": "path_blocked", **info}))
        self.get_logger().warn(f"Path blocked at segment {blocked}: replanning")
        self.plan(replan=True, reason="map_changed")

    def nearest_segment(self, pos):
        best, best_i = math.inf, 0
        for i, (a, b) in enumerate(zip(self.path_points, self.path_points[1:])):
            abx, aby = b[0] - a[0], b[1] - a[1]
            l2 = abx * abx + aby * aby
            t = 0.0 if l2 == 0 else max(0.0, min(1.0, ((pos[0] - a[0]) * abx + (pos[1] - a[1]) * aby) / l2))
            d = math.hypot(pos[0] - (a[0] + t * abx), pos[1] - (a[1] + t * aby))
            if d < best:
                best, best_i = d, i
        return best_i

    @guarded
    def on_goal(self, msg: String):
        data = json.loads(msg.data)
        self.path_points = None
        if data.get("clear"):
            self.goal = None
            return
        self.goal = data
        self.plan(replan=bool(data.get("replan", False)), reason=data.get("reason", "new_goal"))

    @guarded
    def on_replan_request(self, msg: String):
        if self.goal is None:
            return
        reason = json.loads(msg.data).get("reason", "request")
        self.last_replan = time.monotonic()
        self.plan(replan=True, reason=reason)

    def plan(self, replan: bool, reason: str):
        goal = self.goal
        info = {"goal_id": goal["id"], "point_index": goal["index"], "replan": replan,
                "reason": reason, "algorithm": self.planner.name, "found": False}
        pose = lookup_pose(self.tf_buffer, self.map_frame, self.base_frame)
        if pose is None:
            info["error"] = "no_pose"
        elif self.costmap is None:
            info["error"] = "no_map"
        else:
            self.rebuild_costmap([(pose[0], pose[1])])
            grid = self.costmap.grid
            start = grid.world_to_cell(pose[0], pose[1])
            goal_cell = grid.world_to_cell(goal["x"], goal["y"])
            res = self.planner.plan(self.costmap, start, goal_cell)
            info.update({"time_ms": res.time_ms, "expanded": res.expanded,
                         "start_shifted": res.start_shifted})
            if res.found:
                hv, diag = path_utils.count_moves(res.cells)
                cells, iterations = path_utils.smooth_path(res.cells, self.costmap.lethal_smoothing,
                                                           self.smoothing)
                points = [grid.cell_to_world(r, c) for r, c in cells]
                points[0] = (pose[0], pose[1]) if not res.start_shifted else points[0]
                if res.start_shifted:
                    points.insert(0, (pose[0], pose[1]))
                points[-1] = (goal["x"], goal["y"])
                self.path_points = points
                info.update({
                    "found": True, "points": [[round(x, 3), round(y, 3)] for x, y in points],
                    "length": path_utils.path_length(points), "hv_moves": hv,
                    "diagonal_moves": diag, "turns": path_utils.count_turns(points),
                    "smoothing_iterations": iterations, "raw_cells": len(res.cells)})
                self.publish_path(points)
            else:
                info["error"] = res.reason
        text = (f"Plan {'(replan) ' if replan else ''}to point {goal['index'] + 1}: "
                f"found={info['found']} {info.get('error', '')} "
                f"expanded={info.get('expanded')} time={info.get('time_ms', 0):.1f} ms")
        if info["found"]:
            self.get_logger().info(text)
        else:
            self.get_logger().warning(text)
        self.info_pub.publish(json_msg(info))
        self.events_pub.publish(json_msg({"event": "plan", **{k: v for k, v in info.items() if k != "points"}}))

    def publish_path(self, points):
        msg = Path()
        msg.header.frame_id = self.map_frame
        msg.header.stamp = self.get_clock().now().to_msg()
        for x, y in points:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x = float(x)
            ps.pose.position.y = float(y)
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self.path_pub.publish(msg)


def main():
    rclpy.init()
    node = PlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
