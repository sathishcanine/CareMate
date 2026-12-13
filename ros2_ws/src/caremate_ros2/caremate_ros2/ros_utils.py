"""Conversions between ROS 2 messages and the NumPy representation used in ``core``."""
import math

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, Quaternion, TransformStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.executors import ExternalShutdownException
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

LATCHED = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                     reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)
RELIABLE = QoSProfile(depth=50, history=HistoryPolicy.KEEP_LAST,
                      reliability=ReliabilityPolicy.RELIABLE)


def yaw_to_quat(yaw: float) -> Quaternion:
    q = Quaternion()
    q.z, q.w = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
    return q


def quat_to_yaw(q: Quaternion) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def pose_msg(x: float, y: float, yaw: float) -> Pose:
    p = Pose()
    p.position.x, p.position.y = float(x), float(y)
    p.orientation = yaw_to_quat(float(yaw))
    return p


def pose_to_array(p: Pose) -> np.ndarray:
    return np.array([p.position.x, p.position.y, quat_to_yaw(p.orientation)])


def transform(parent: str, child: str, stamp, x: float, y: float, yaw: float) -> TransformStamped:
    t = TransformStamped()
    t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, parent, child
    t.transform.translation.x, t.transform.translation.y = float(x), float(y)
    t.transform.rotation = yaw_to_quat(float(yaw))
    return t


def grid_to_msg(grid: np.ndarray, res: float, frame: str, stamp) -> OccupancyGrid:
    msg = OccupancyGrid()
    msg.header.frame_id, msg.header.stamp = frame, stamp
    msg.info.resolution = float(res)
    msg.info.height, msg.info.width = grid.shape
    msg.info.origin.orientation.w = 1.0
    msg.data = (grid.astype(np.int8) * 100).ravel().tolist()
    return msg


def msg_to_grid(msg: OccupancyGrid) -> np.ndarray:
    g = np.asarray(msg.data, dtype=np.int16).reshape(msg.info.height, msg.info.width)
    return (g >= 50).astype(np.uint8)


def compose_se2(a, b):
    """a (+) b for 2-D poses (x, y, yaw)."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1],
                     math.atan2(math.sin(a[2] + b[2]), math.cos(a[2] + b[2]))])


def invert_se2(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([-c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2]])


def stamp_to_sec(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def run(node_cls):
    """Standard entry point: init, spin until Ctrl-C or launch shutdown, clean up."""
    rclpy.init()
    node = node_cls()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException, SystemExit):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
