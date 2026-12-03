#!/usr/bin/env python3
"""Drive fixed scenarios on worlds/flat.wbt and score tracking, smoothness and obstacle clearance.

Each scenario teleports the car to the start of its lane (/vesta/teleport, driver frame: GPS antenna at spawn = 0,0),
waits until the driver odometry is there and the global EKF has settled, clears both costmaps, then sends a goal
relative to the settled pose. The first /plan of the scenario is the reference for cross-track error.

Run inside the simulation container:

  python3 /vesta/ros2_ws/src/offroad_nav2/tools/controller_bench.py --out /tmp/bench.json
  python3 .../controller_bench.py --scenarios straight,turn_r5 --repeat 2 \
      --set FollowPath.PathAlignCritic.cost_weight=25 --set velocity_smoother:max_accel=[1.0,0.0,0.8]
"""
import argparse
import json
import math
import time

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav2_msgs.srv import ClearEntireCostmap
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from sensor_msgs.msg import JointState
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.action import ActionClient
from rclpy.node import Node

WHEELBASE = 2.648
FOOT_X = (-0.88, 3.68)
FOOT_Y = 0.865

# start: teleport pose (x, y, yaw); goal: relative to the settled start (dx forward, dy left, dyaw)
SCENARIOS = {
    'straight': {'start': (0.0, 0.0, 0.0), 'goal': (30.0, 0.0, 0.0), 'timeout': 45.0},
    'lane_change': {'start': (0.0, 10.0, 0.0), 'goal': (25.0, 3.5, 0.0), 'timeout': 40.0},
    'turn_r8': {'start': (0.0, 20.0, 0.0), 'goal': (14.0, 8.0, math.pi / 2), 'timeout': 40.0},
    'turn_r5': {'start': (0.0, 38.0, 0.0), 'goal': (11.0, 5.0, math.pi / 2), 'timeout': 40.0},
    'avoid': {'start': (0.0, 55.0, 0.0), 'goal': (30.0, 0.0, 0.0), 'timeout': 45.0},
}
FLAT = 'straight,lane_change,turn_r8,turn_r5,avoid'


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def pct(values, q):
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), q))


def dist_to_polyline(x, y, pts):
    a = pts[:-1]
    b = pts[1:]
    ab = b - a
    denom = np.maximum((ab ** 2).sum(axis=1), 1e-9)
    t = np.clip(((x - a[:, 0]) * ab[:, 0] + (y - a[:, 1]) * ab[:, 1]) / denom, 0.0, 1.0)
    px = a[:, 0] + t * ab[:, 0]
    py = a[:, 1] + t * ab[:, 1]
    d = np.hypot(x - px, y - py)
    i = int(np.argmin(d))
    return float(d[i]), i, float(t[i])


def path_stats(pts):
    if pts is None or len(pts) < 3:
        return {'length': None}
    seg = np.hypot(*(pts[1:] - pts[:-1]).T)
    keep = np.concatenate([[True], seg > 0.05])
    p = pts[keep]
    if len(p) < 3:
        return {'length': float(seg.sum())}
    h = np.arctan2(*(p[1:] - p[:-1])[:, ::-1].T)
    jumps = np.abs(np.angle(np.exp(1j * np.diff(h))))
    s = np.hypot(*(p[1:] - p[:-1]).T)
    curv = jumps / np.maximum(0.5 * (s[1:] + s[:-1]), 1e-3)
    return {
        'length': float(seg.sum()),
        'chord': float(np.hypot(*(pts[-1] - pts[0]))),
        'heading_jump_p95': pct(jumps.tolist(), 95),
        'min_radius': float(1.0 / max(np.percentile(curv, 98), 1e-6)),
    }


def param_value(text):
    text = text.strip()
    if text.lower() in ('true', 'false'):
        return ParameterValue(type=ParameterType.PARAMETER_BOOL, bool_value=text.lower() == 'true')
    if text.startswith('['):
        items = [float(v) for v in text.strip('[]').split(',') if v.strip()]
        return ParameterValue(type=ParameterType.PARAMETER_DOUBLE_ARRAY, double_array_value=items)
    try:
        if '.' not in text and 'e' not in text.lower():
            return ParameterValue(type=ParameterType.PARAMETER_INTEGER, integer_value=int(text))
        return ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=float(text))
    except ValueError:
        return ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=text)


class Bench(Node):
    def __init__(self):
        super().__init__('controller_bench')
        self.global_pose = None
        self.local_pose = None
        self.driver_pose = None
        self.gps_xy = None
        self.plans = []
        self.cmds = []
        self.motion = []
        self.steer = []
        self.samples = []
        self.costmap = None
        self.recording = False
        self.create_subscription(Odometry, '/odometry/global', self._global, 20)
        self.create_subscription(Odometry, '/odometry/local', self._local, 20)
        self.create_subscription(Odometry, '/odom', self._driver, 20)
        self.create_subscription(Odometry, '/odometry/gps', self._gps, 20)
        self.create_subscription(Path, '/plan', self._plan, 10)
        self.create_subscription(Twist, '/cmd_vel', self._cmd, 50)
        self.create_subscription(JointState, '/joint_states', self._joints, 50)
        self.create_subscription(OccupancyGrid, '/local_costmap/costmap', self._map, 2)
        self.teleport_pub = self.create_publisher(PoseStamped, '/vesta/teleport', 1)
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.clear = [self.create_client(ClearEntireCostmap, s) for s in
                      ('/local_costmap/clear_entirely_local_costmap', '/global_costmap/clear_entirely_global_costmap')]
        self.create_timer(0.1, self._sample)

    # ---- subscriptions
    def _global(self, m):
        p = m.pose.pose
        self.global_pose = (p.position.x, p.position.y, yaw_of(p.orientation))

    def _local(self, m):
        p = m.pose.pose
        self.local_pose = (p.position.x, p.position.y, yaw_of(p.orientation))
        if self.recording:
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            self.motion.append((t, m.twist.twist.linear.x, m.twist.twist.angular.z))

    def _joints(self, m):
        if self.recording and 'front_left_steer_joint' in m.name:
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            self.steer.append((t, m.position[m.name.index('front_left_steer_joint')]))

    def _driver(self, m):
        p = m.pose.pose
        self.driver_pose = (p.position.x, p.position.y, yaw_of(p.orientation))

    def _gps(self, m):
        self.gps_xy = (m.pose.pose.position.x, m.pose.pose.position.y)

    def _plan(self, m):
        if self.recording and m.poses:
            self.plans.append(np.array([(p.pose.position.x, p.pose.position.y) for p in m.poses]))

    def _cmd(self, m):
        if self.recording:
            self.cmds.append((self.get_clock().now().nanoseconds * 1e-9, m.linear.x, m.angular.z))

    def _map(self, m):
        self.costmap = m

    def _sample(self):
        if not self.recording or self.global_pose is None:
            return
        rec = {'xy': self.global_pose[:2], 'xt': None, 'clear': None, 'overlap': 0}
        if self.plans and len(self.plans[-1]) > 1:
            # the BT only replans when the path is blocked, so the latest plan is the one being followed
            d, i, t = dist_to_polyline(self.global_pose[0], self.global_pose[1], self.plans[-1])
            # past the end of the plan (goal missed) is not tracking error
            if not (i == len(self.plans[-1]) - 2 and t > 0.999):
                rec['xt'] = d
        grid, pose = self.costmap, self.local_pose
        if grid is not None and pose is not None:
            info = grid.info
            data = np.asarray(grid.data, dtype=np.int8).reshape(info.height, info.width)
            iy, ix = np.nonzero(data >= 100)
            if len(ix):
                wx = info.origin.position.x + (ix + 0.5) * info.resolution
                wy = info.origin.position.y + (iy + 0.5) * info.resolution
                c, s = math.cos(pose[2]), math.sin(pose[2])
                bx = c * (wx - pose[0]) + s * (wy - pose[1])
                by = -s * (wx - pose[0]) + c * (wy - pose[1])
                dx = np.maximum(np.maximum(FOOT_X[0] - bx, bx - FOOT_X[1]), 0.0)
                dy = np.maximum(np.abs(by) - FOOT_Y, 0.0)
                d = np.hypot(dx, dy)
                rec['clear'] = float(d.min())
                rec['overlap'] = int((d <= 1e-6).sum())
        self.samples.append(rec)

    # ---- helpers
    def spin_for(self, seconds, until=None):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            if until is not None and until():
                return True
        return False

    def set_params(self, assignments):
        by_node = {}
        for item in assignments:
            key, value = item.split('=', 1)
            node, _, name = key.rpartition(':')
            by_node.setdefault(node or 'controller_server', []).append(Parameter(name=name, value=param_value(value)))
        for node, params in by_node.items():
            cli = self.create_client(SetParameters, f'/{node}/set_parameters')
            if not cli.wait_for_service(timeout_sec=5.0):
                raise RuntimeError(f'/{node}/set_parameters unavailable')
            fut = cli.call_async(SetParameters.Request(parameters=params))
            rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)
            for p, r in zip(params, fut.result().results):
                if not r.successful:
                    raise RuntimeError(f'{node}:{p.name} rejected: {r.reason}')
        self.spin_for(1.0)

    def clear_costmaps(self):
        for cli in self.clear:
            if cli.wait_for_service(timeout_sec=2.0):
                fut = cli.call_async(ClearEntireCostmap.Request())
                rclpy.spin_until_future_complete(self, fut, timeout_sec=3.0)

    def teleport(self, start):
        msg = PoseStamped()
        msg.header.frame_id = 'odom'
        msg.pose.position.x, msg.pose.position.y = start[0], start[1]
        msg.pose.orientation.z, msg.pose.orientation.w = math.sin(start[2] / 2), math.cos(start[2] / 2)

        def arrived():
            if self.driver_pose is None:
                return False
            return math.hypot(self.driver_pose[0] - start[0], self.driver_pose[1] - start[1]) < 0.6 and \
                abs(wrap(self.driver_pose[2] - start[2])) < 0.1

        for _ in range(20):
            self.teleport_pub.publish(msg)
            if self.spin_for(0.5, arrived):
                break
        if not arrived():
            return False
        # The global EKF needs ~10 s (with overshoot) to follow a teleport: wait until it agrees with the GPS fix.
        agree = 0
        end = time.monotonic() + 30.0
        while time.monotonic() < end and agree < 6:
            self.spin_for(0.25)
            if self.global_pose is None or self.gps_xy is None:
                continue
            err = math.hypot(self.global_pose[0] - self.gps_xy[0], self.global_pose[1] - self.gps_xy[1])
            agree = agree + 1 if err < 0.1 else 0
        if agree < 6:
            return False
        self.clear_costmaps()
        self.spin_for(1.5)
        return True

    # ---- one scenario
    def run(self, name, spec):
        if not self.teleport(spec['start']):
            return {'name': name, 'error': 'teleport failed'}
        x, y, yaw = self.global_pose
        dx, dy, dyaw = spec['goal']
        gx, gy, gyaw = x + math.cos(yaw) * dx - math.sin(yaw) * dy, y + math.sin(yaw) * dx + math.cos(yaw) * dy, yaw + dyaw
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = gx, gy
        goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(gyaw / 2), math.cos(gyaw / 2)
        if not self.nav.wait_for_server(timeout_sec=20.0):
            return {'name': name, 'error': 'navigate_to_pose unavailable'}
        self.plans, self.cmds, self.samples, self.motion, self.steer = [], [], [], [], []
        self.recording = True
        t0 = time.monotonic()
        send = self.nav.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send, timeout_sec=10.0)
        handle = send.result()
        if handle is None or not handle.accepted:
            self.recording = False
            return {'name': name, 'error': 'goal rejected'}
        result = handle.get_result_async()
        self.spin_for(spec['timeout'], result.done)
        elapsed = time.monotonic() - t0
        self.recording = False
        status = result.result().status if result.done() and result.result() else None
        if status is None:
            cancel = handle.cancel_goal_async()
            rclpy.spin_until_future_complete(self, cancel, timeout_sec=5.0)
        self.spin_for(1.0)
        return self.score(name, status, elapsed, (gx, gy), (x, y))

    def score(self, name, status, elapsed, goal_xy, start_xy):
        cmds = np.array(self.cmds) if self.cmds else np.zeros((0, 3))
        # what the car did (sim time, resampled to 10 Hz): odometry speed and yaw rate, road-wheel angle
        act = {}
        if len(self.motion) > 5:
            m = np.array(sorted(self.motion))
            grid = np.arange(m[0, 0], m[-1, 0], 0.1)
            v = np.interp(grid, m[:, 0], m[:, 1])
            w = np.interp(grid, m[:, 0], m[:, 2])
            a = np.gradient(v, 0.1)
            lat = v * w
            act = {
                'vx_mean': float(v.mean()), 'vx_max': float(v.max()),
                'acc_p95': pct(np.clip(a, 0, None).tolist(), 95), 'brake_p95': pct(np.clip(-a, 0, None).tolist(), 95),
                'jerk_p95': pct(np.abs(np.gradient(a, 0.1)).tolist(), 95),
                'lat_acc_p95': pct(np.abs(lat).tolist(), 95),
                'lat_jerk_p95': pct(np.abs(np.gradient(lat, 0.1)).tolist(), 95),
            }
        if len(self.steer) > 5:
            s = np.array(sorted(self.steer))
            grid = np.arange(s[0, 0], s[-1, 0], 0.1)
            rate = np.gradient(np.interp(grid, s[:, 0], s[:, 1]), 0.1)
            reversals, sign = 0, 0
            for r in rate:
                if abs(r) < 0.05:
                    continue
                if sign and np.sign(r) != sign:
                    reversals += 1
                sign = np.sign(r)
            act.update({'steer_rate_p95': pct(np.abs(rate).tolist(), 95), 'steer_reversals': reversals})
        cmd_rates = []
        for (t0, v0, w0), (t1, v1, w1) in zip(cmds, cmds[1:]):
            if t1 - t0 >= 0.04 and v0 > 0.3 and v1 > 0.3:
                cmd_rates.append(abs(math.atan(WHEELBASE * w1 / v1) - math.atan(WHEELBASE * w0 / v0)) / (t1 - t0))
        xts = [s['xt'] for s in self.samples if s['xt'] is not None]
        clears = [s['clear'] for s in self.samples if s['clear'] is not None]
        end_xy = self.samples[-1]['xy'] if self.samples else start_xy
        return {
            'name': name,
            'reached': status == GoalStatus.STATUS_SUCCEEDED,
            'status': status,
            'time': round(elapsed, 1),
            'goal_err': float(math.hypot(end_xy[0] - goal_xy[0], end_xy[1] - goal_xy[1])),
            'replans': len(self.plans),
            'xt_p95': pct(xts, 95),
            'xt_max': max(xts) if xts else None,
            **act,
            'cmd_steer_rate_p95': pct(cmd_rates, 95),
            'negative_vx': int((cmds[:, 1] < -0.01).sum()) if len(cmds) else 0,
            'min_clearance': min(clears) if clears else None,
            'overlap_samples': sum(s['overlap'] > 0 for s in self.samples),
            'path': path_stats(self.plans[0]) if self.plans else {'length': None},
            'start_xy': [round(v, 2) for v in start_xy],
            'goal_xy': [round(v, 2) for v in goal_xy],
            'end_xy': [round(float(v), 2) for v in end_xy],
            'plan_ends': [[round(float(v), 2) for v in self.plans[0][0]],
                          [round(float(v), 2) for v in self.plans[0][-1]]] if self.plans else None,
        }


def fmt(v, nd=2):
    return '-' if v is None else (f'{v:.{nd}f}' if isinstance(v, float) else str(v))


def summary(report):
    cols = [('name', 11), ('reached', 5), ('time', 5), ('xt_p95', 6), ('xt_max', 6), ('vx_mean', 5), ('vx_max', 5),
            ('acc_p95', 5), ('brake_p95', 5), ('jerk_p95', 5), ('lat_acc_p95', 5), ('lat_jerk_p95', 5),
            ('steer_rate_p95', 5), ('steer_reversals', 4), ('cmd_steer_rate_p95', 5), ('min_clearance', 5),
            ('overlap_samples', 3), ('replans', 3), ('negative_vx', 3)]
    print(' '.join(n[:w].rjust(w) for n, w in cols))
    for r in report:
        if 'error' in r:
            print(r['name'].rjust(12), 'ERROR', r['error'])
            continue
        print(' '.join(fmt(r.get(n)).rjust(w) for n, w in cols))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenarios', default=FLAT)
    ap.add_argument('--repeat', type=int, default=1)
    ap.add_argument('--set', action='append', default=[], help='[node:]param=value, node defaults to controller_server')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rclpy.init()
    node = Bench()
    report = []
    try:
        node.spin_for(3.0)
        if args.set:
            node.set_params(args.set)
        for _ in range(args.repeat):
            for name in [n.strip() for n in args.scenarios.split(',') if n.strip()]:
                node.get_logger().info(f'scenario {name}')
                report.append(node.run(name, SCENARIOS[name]))
    finally:
        with open(args.out, 'w') as fh:
            json.dump({'set': args.set, 'runs': report}, fh, indent=2)
        summary(report)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
