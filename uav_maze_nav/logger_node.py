import csv
import json
import math
import os
from datetime import datetime
import time

import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
import tf2_ros

from uav_maze_nav.core import safety
from uav_maze_nav.core.metrics import DistanceAccumulator, RunSummary
from uav_maze_nav.ros_utils import MAP_QOS, SENSOR_QOS, grid_from_msg, lookup_pose


class LoggerNode(Node):
    def __init__(self):
        super().__init__("logger_node")
        dp = self.declare_parameter
        dp("output_dir", "~/uav_runs")
        dp("run_name", "run")
        dp("studied_parameter", "max_speed")
        dp("studied_value", 0.7)
        dp("safe_margin", 0.6)
        dp("scan_topic", "/scan")
        dp("map_topic", "/map")
        dp("map_frame", "map")
        dp("base_frame", "base_link")
        gp = lambda n: self.get_parameter(n).value
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = os.path.join(os.path.expanduser(gp("output_dir")), f"{gp('run_name')}_{stamp}")
        os.makedirs(self.run_dir, exist_ok=True)
        self.map_frame, self.base_frame = gp("map_frame"), gp("base_frame")
        self.safe_margin = float(gp("safe_margin"))

        self.summary = RunSummary(run_name=gp("run_name"), studied_parameter=gp("studied_parameter"),
                                  studied_value=float(gp("studied_value")))
        self.events_file = open(os.path.join(self.run_dir, "events.jsonl"), "w", encoding="utf-8")
        self.traj_file = open(os.path.join(self.run_dir, "trajectory.csv"), "w", newline="")
        self.traj = csv.writer(self.traj_file)
        self.traj.writerow(["t", "x", "y", "z", "lidar_min", "state_airborne"])

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.create_subscription(String, "/nav/events", self.on_event, 100)
        self.create_subscription(String, "/nav/plan_info", self.on_plan_info, 20)
        self.create_subscription(LaserScan, gp("scan_topic"), self.on_scan, SENSOR_QOS)
        self.create_subscription(OccupancyGrid, gp("map_topic"), self.on_map, MAP_QOS)
        self.create_timer(0.1, self.sample)

        self.distance = DistanceAccumulator()
        self.scan_min = math.inf
        self.airborne = False
        self.below_margin = False
        self.takeoff_t = None
        self.initial_plans = {}
        self.all_paths = []
        self.targets = []
        self.traj_points = []
        self.last_map = None
        self.written = False
        self.get_logger().info(f"Logging to {self.run_dir}")

    def on_scan(self, msg):
        self.scan_min = safety.lidar_min(msg.ranges, msg.range_min, msg.range_max)
        if self.airborne and math.isfinite(self.scan_min):
            self.summary.min_lidar_m = min(self.summary.min_lidar_m, self.scan_min)
            below = self.scan_min < self.safe_margin
            if below and not self.below_margin:
                self.summary.margin_violations += 1
                self.log_event({"event": "margin_violation", "lidar_min": self.scan_min, "t": time.time()})
            self.below_margin = below

    def on_plan_info(self, msg):
        info = json.loads(msg.data)
        if info.get("found") and info.get("points"):
            self.all_paths.append((bool(info.get("replan")), info["points"]))

    def on_map(self, msg):
        self.last_map = msg

    def sample(self):
        pose = lookup_pose(self.tf_buffer, self.map_frame, self.base_frame)
        if pose is None:
            return
        if self.airborne:
            self.summary.actual_distance_m = self.distance.update(pose[0], pose[1])
            self.traj_points.append((pose[0], pose[1]))
        lm = self.scan_min if math.isfinite(self.scan_min) else ""
        self.traj.writerow([f"{time.time():.3f}", f"{pose[0]:.3f}", f"{pose[1]:.3f}",
                            f"{pose[2]:.3f}", lm, int(self.airborne)])

    def log_event(self, data):
        self.events_file.write(json.dumps(data, ensure_ascii=False) + "\n")
        self.events_file.flush()

    def on_event(self, msg):
        data = json.loads(msg.data)
        self.log_event(data)
        ev = data.get("event")
        s = self.summary
        if ev == "takeoff_started":
            self.takeoff_t = data.get("t", time.time())
        elif ev == "takeoff_complete":
            self.airborne = True
            self.targets = data.get("targets", [])
        elif ev == "landing_started":
            self.airborne = False
        elif ev == "plan" and data.get("found"):
            if data.get("replan"):
                s.replans += 1
            idx = data.get("point_index")
            if idx not in self.initial_plans:
                self.initial_plans[idx] = data
        elif ev == "obstacle_spawned":
            s.obstacles.append({k: data.get(k) for k in ("mode", "map_xy", "distance_to_drone", "ok")})
        elif ev == "point_reached":
            s.point_errors_m.append(round(float(data["error"]), 4))
        elif ev == "mission_finished":
            s.success = bool(data.get("success"))
            s.result = data.get("reason", "")
            if self.takeoff_t is not None:
                s.mission_time_s = data.get("t", time.time()) - self.takeoff_t
            self.write_summary()

    def write_summary(self):
        s = self.summary
        plans = list(self.initial_plans.values())
        s.planned_length_m = sum(p.get("length", 0.0) for p in plans)
        s.planning_time_ms = sum(p.get("time_ms", 0.0) for p in plans)
        s.expanded_cells = sum(p.get("expanded", 0) for p in plans)
        s.hv_moves = sum(p.get("hv_moves", 0) for p in plans)
        s.diagonal_moves = sum(p.get("diagonal_moves", 0) for p in plans)
        s.turns = sum(p.get("turns", 0) for p in plans)
        s.max_point_error_m = max(s.point_errors_m, default=0.0)
        d = s.to_dict()
        d["per_point_initial_plans"] = plans
        with open(os.path.join(self.run_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=2)
        with open(os.path.join(self.run_dir, "paths.json"), "w", encoding="utf-8") as f:
            json.dump({"targets": self.targets,
                       "paths": [{"replan": r, "points": p} for r, p in self.all_paths],
                       "trajectory": [[round(x, 3), round(y, 3)] for x, y in self.traj_points]}, f)
        self.save_map_png()
        self.written = True
        self.get_logger().info(f"Summary written: {os.path.join(self.run_dir, 'summary.json')}")
        self.get_logger().info(json.dumps({k: v for k, v in d.items() if k != 'per_point_initial_plans'},
                                          ensure_ascii=False))

    def save_map_png(self):
        if self.last_map is None:
            return
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            self.get_logger().warn("matplotlib not installed: map.png skipped")
            return
        grid = grid_from_msg(self.last_map)
        img = np.full(grid.data.shape, 0.75)
        img[grid.data == 0] = 1.0
        img[grid.data >= 65] = 0.0
        ext = [grid.origin_x, grid.origin_x + grid.cols * grid.resolution,
               grid.origin_y, grid.origin_y + grid.rows * grid.resolution]
        fig, ax = plt.subplots(figsize=(8, 8), dpi=150)
        ax.imshow(img, cmap="gray", origin="lower", extent=ext, vmin=0, vmax=1)
        if self.traj_points:
            xs, ys = zip(*self.traj_points)
            ax.plot(xs, ys, "-", color="tab:red", lw=1.5, label="фактична траєкторія")
        labels = set()
        for replan, pts in self.all_paths:
            xs, ys = zip(*pts)
            label = "перебудований шлях" if replan else "запланований шлях"
            ax.plot(xs, ys, "--" if replan else "-", lw=1.0,
                    color="tab:orange" if replan else "tab:green",
                    label=None if label in labels else label)
            labels.add(label)
        for i, (x, y) in enumerate(self.targets):
            ax.plot(x, y, "o", color="tab:blue", ms=8)
            ax.annotate(f"P{i + 1}", (x, y), textcoords="offset points", xytext=(6, 6), color="tab:blue")
        ax.set_xlabel("x, м")
        ax.set_ylabel("y, м")
        ax.set_aspect("equal")
        ax.legend(loc="best")
        ax.set_title(f"{self.summary.run_name}: {self.summary.studied_parameter} = {self.summary.studied_value}")
        fig.tight_layout()
        fig.savefig(os.path.join(self.run_dir, "map.png"))
        plt.close(fig)

    def close(self):
        if not self.written:
            self.summary.result = self.summary.result or "interrupted"
            try:
                self.write_summary()
            except Exception as exc:
                self.get_logger().error(f"Could not write summary: {exc}")
        self.events_file.close()
        self.traj_file.close()


def main():
    rclpy.init()
    node = LoggerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
