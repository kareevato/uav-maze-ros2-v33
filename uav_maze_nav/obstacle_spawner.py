import glob
import json
import math
import os
import re
import subprocess
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import tf2_ros

from uav_maze_nav.ros_utils import json_msg, lookup_pose

BOX_SDF = """<sdf version="1.9"><model name="{name}"><static>true</static>
<link name="link"><collision name="c"><geometry><box><size>{s} {s} {h}</size></box></geometry></collision>
<visual name="v"><geometry><box><size>{s} {s} {h}</size></box></geometry>
<material><ambient>{color} 1</ambient><diffuse>{color} 1</diffuse></material></visual></link></model></sdf>"""


def point_along(points, start_index, start, distance):
    cur = start
    remaining = distance
    for i in range(start_index, len(points) - 1):
        nxt = points[i + 1]
        seg = math.hypot(nxt[0] - cur[0], nxt[1] - cur[1])
        if seg >= remaining:
            t = remaining / seg if seg > 0 else 0.0
            return (cur[0] + t * (nxt[0] - cur[0]), cur[1] + t * (nxt[1] - cur[1]))
        remaining -= seg
        cur = nxt
    return None


def nearest_on_path(points, pos):
    best = None
    for i, (a, b) in enumerate(zip(points, points[1:])):
        abx, aby = b[0] - a[0], b[1] - a[1]
        l2 = abx * abx + aby * aby
        t = 0.0 if l2 == 0 else max(0.0, min(1.0, ((pos[0] - a[0]) * abx + (pos[1] - a[1]) * aby) / l2))
        q = (a[0] + t * abx, a[1] + t * aby)
        d = math.hypot(pos[0] - q[0], pos[1] - q[1])
        if best is None or d < best[0]:
            best = (d, i, q)
    return best[1], best[2]


class ObstacleSpawner(Node):
    def __init__(self):
        super().__init__("obstacle_spawner")
        dp = self.declare_parameter
        dp("mode", "static")
        dp("name", "")
        dp("x", float("nan"))
        dp("y", float("nan"))
        dp("paths_json", "")
        dp("along", 2.5)
        dp("trigger_point", 1)
        dp("ahead", 2.0)
        dp("min_travel", 4.0)
        dp("size", 0.3)
        dp("height", 2.0)
        dp("lateral_offset", 0.0)
        dp("world", "")
        dp("model", "iris")
        dp("offset_x", float("nan"))
        dp("offset_y", float("nan"))
        gp = lambda n: self.get_parameter(n).value
        self.p = {n: gp(n) for n in ["mode", "name", "x", "y", "paths_json", "along", "trigger_point",
                                     "ahead", "min_travel", "size", "height", "lateral_offset",
                                     "world", "model", "offset_x", "offset_y"]}
        self.events_pub = self.create_publisher(String, "/nav/events", 10)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.world = self.p["world"] or self.detect_world()
        self.offset = self.detect_offset()
        self.done = False
        self.path = None
        self.plan_pos = None
        if self.p["mode"] == "dynamic":
            self.create_subscription(String, "/nav/plan_info", self.on_plan, 10)
            self.create_timer(0.1, self.tick_dynamic)
        self.get_logger().info(f"world={self.world} offset={self.offset} mode={self.p['mode']}")

    def detect_world(self):
        out = subprocess.run(["gz", "service", "-l"], capture_output=True, text=True, timeout=20).stdout
        m = re.search(r"^/world/([^/]+)/create$", out, re.M)
        if not m:
            raise RuntimeError("Gazebo world not found (gz service -l)")
        return m.group(1)

    def detect_offset(self):
        if not math.isnan(self.p["offset_x"]):
            return (self.p["offset_x"], self.p["offset_y"])
        out = subprocess.run(["gz", "model", "-m", self.p["model"], "-p"],
                             capture_output=True, text=True, timeout=20).stdout
        nums = re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", out.split("Pose", 1)[-1])
        if len(nums) < 2:
            self.get_logger().warn(f"Cannot read {self.p['model']} pose, using offset (0, 0):\n{out}")
            return (0.0, 0.0)
        wx, wy = float(nums[0]), float(nums[1])
        pose = None
        for _ in range(50):
            pose = lookup_pose(self.tf_buffer, "map", "base_link")
            if pose is not None:
                break
            rclpy.spin_once(self, timeout_sec=0.1)
        mx, my = (pose[0], pose[1]) if pose is not None else (0.0, 0.0)
        return (wx - mx, wy - my)

    def spawn(self, mx, my, reason, **extra):
        name = self.p["name"] or f"{self.p['mode']}_box"
        wx, wy = mx + self.offset[0], my + self.offset[1]
        sdf = BOX_SDF.format(name=name, s=self.p["size"], h=self.p["height"],
                             color="1 0 0" if self.p["mode"] == "dynamic" else "0.9 0.6 0")
        cmd = ["ros2", "run", "ros_gz_sim", "create", "-world", self.world, "-name", name,
               "-string", sdf, "-x", f"{wx:.3f}", "-y", f"{wy:.3f}", "-z", f"{self.p['height'] / 2:.2f}"]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        ok = res.returncode == 0
        self.events_pub.publish(json_msg({"event": "obstacle_spawned", "mode": self.p["mode"],
                                          "name": name, "map_xy": [mx, my], "world_xy": [wx, wy],
                                          "ok": ok, "reason": reason, "t": time.time(), **extra}))
        self.get_logger().info(f"Spawned {name} at map ({mx:.2f}, {my:.2f}) world ({wx:.2f}, {wy:.2f}) ok={ok}")
        if not ok:
            self.get_logger().error(res.stdout + res.stderr)
        self.done = True

    def run_static(self):
        if not math.isnan(self.p["x"]):
            self.spawn(self.p["x"], self.p["y"], "given_coordinates")
            return
        path_file = self.p["paths_json"]
        if not path_file:
            files = sorted(glob.glob(os.path.expanduser("~/uav_runs/T2_*/paths.json")), key=os.path.getmtime)
            if not files:
                raise RuntimeError("No ~/uav_runs/T2_*/paths.json: run T2 first or pass x, y")
            path_file = files[-1]
        with open(path_file, encoding="utf-8") as f:
            data = json.load(f)
        pts = [tuple(p) for p in data["paths"][0]["points"]]
        pt = point_along(pts, 0, pts[0], float(self.p["along"]))
        if pt is None:
            raise RuntimeError("Initial path is shorter than 'along'")
        self.spawn(*self.offset_lateral(pts, pt), "on_T2_path", source=path_file, along=self.p["along"])

    def offset_lateral(self, pts, pt):
        off = float(self.p["lateral_offset"])
        if off == 0.0:
            return pt
        i, _ = nearest_on_path(pts, pt)
        a, b = pts[i], pts[i + 1]
        ang = math.atan2(b[1] - a[1], b[0] - a[0]) + math.pi / 2
        return (pt[0] + off * math.cos(ang), pt[1] + off * math.sin(ang))

    def on_plan(self, msg):
        info = json.loads(msg.data)
        if info.get("found") and info.get("point_index") == int(self.p["trigger_point"]) - 1:
            self.path = [tuple(p) for p in info["points"]]
            if self.plan_pos is None:
                self.plan_pos = self.path[0]

    def tick_dynamic(self):
        if self.done or self.path is None:
            return
        pose = lookup_pose(self.tf_buffer, "map", "base_link")
        if pose is None:
            return
        travelled = math.hypot(pose[0] - self.plan_pos[0], pose[1] - self.plan_pos[1])
        if travelled < float(self.p["min_travel"]):
            return
        i, q = nearest_on_path(self.path, pose[:2])
        pt = point_along(self.path, i, q, float(self.p["ahead"]))
        if pt is None:
            return
        pt = self.offset_lateral(self.path, pt)
        dist = math.hypot(pt[0] - pose[0], pt[1] - pose[1])
        self.spawn(pt[0], pt[1], "ahead_of_drone", distance_to_drone=dist,
                   trigger_point=int(self.p["trigger_point"]))


def main():
    rclpy.init()
    node = ObstacleSpawner()
    try:
        if node.p["mode"] == "static":
            node.run_static()
        else:
            while rclpy.ok() and not node.done:
                rclpy.spin_once(node, timeout_sec=0.1)
        time.sleep(0.5)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
