import json
import math

from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from rclpy.time import Time
from std_msgs.msg import String

from uav_maze_nav.core.grid import GridMap

MAP_QOS = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                     reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.VOLATILE)

SENSOR_QOS = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=5,
                        reliability=ReliabilityPolicy.BEST_EFFORT,
                        durability=DurabilityPolicy.VOLATILE)


def yaw_from_quaternion(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def grid_from_msg(msg) -> GridMap:
    info = msg.info
    return GridMap.from_flat(msg.data, info.width, info.height, info.resolution,
                             info.origin.position.x, info.origin.position.y)


def lookup_pose(tf_buffer, map_frame: str, base_frame: str):
    try:
        t = tf_buffer.lookup_transform(map_frame, base_frame, Time())
    except Exception:
        return None
    tr = t.transform.translation
    return tr.x, tr.y, tr.z, yaw_from_quaternion(t.transform.rotation)


def json_msg(data: dict) -> String:
    return String(data=json.dumps(data, ensure_ascii=False))


def to_float_list(values):
    return [float(v) for v in values]
