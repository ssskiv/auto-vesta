#!/usr/bin/env python3
"""Record the steering command chain for a few seconds and print it as a table.

  python3 steer_trace.py --seconds 12 --out /tmp/trace.json

Columns: time, MPPI output (/cmd_vel_nav_raw), after smoother (/cmd_vel_smoothed), to the car (/cmd_vel)
as speed v and road-wheel angle delta = atan(L * wz / v); actual yaw rate and speed from /odometry/local.
"""
import argparse
import json
import math
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node

WHEELBASE = 2.648
TOPICS = ('/cmd_vel_nav_raw', '/cmd_vel_smoothed', '/cmd_vel')


def delta(v, w):
    return math.atan(WHEELBASE * w / v) if v > 0.2 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=float, default=12.0)
    ap.add_argument('--out', default='/tmp/steer_trace.json')
    args = ap.parse_args()
    rclpy.init()
    node = Node('steer_trace')
    rows = {t: [] for t in TOPICS + ('/odometry/local',)}

    def cmd(topic):
        return lambda m: rows[topic].append((time.monotonic(), m.linear.x, m.angular.z))

    for t in TOPICS:
        node.create_subscription(Twist, t, cmd(t), 50)
    node.create_subscription(Odometry, '/odometry/local', lambda m: rows['/odometry/local'].append(
        (time.monotonic(), m.twist.twist.linear.x, m.twist.twist.angular.z)), 50)
    end = time.monotonic() + args.seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.02)
    t0 = min(r[0][0] for r in rows.values() if r) if any(rows.values()) else 0.0
    with open(args.out, 'w') as fh:
        json.dump({k: [(round(a - t0, 3), b, c) for a, b, c in v] for k, v in rows.items()}, fh)
    # 0.2 s bins
    def at(series, t):
        best = None
        for s in series:
            if s[0] - t0 <= t:
                best = s
            else:
                break
        return best

    print(' t    raw_v raw_d  smo_v smo_d  car_v car_d  odo_v odo_d')
    k = 0.0
    while k < args.seconds:
        cells = []
        for t in TOPICS + ('/odometry/local',):
            s = at(rows[t], k)
            cells.append('    -     -' if s is None else f'{s[1]:6.2f} {delta(s[1], s[2]):+.3f}')
        print(f'{k:4.1f} ' + ' '.join(cells))
        k += 0.2
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
