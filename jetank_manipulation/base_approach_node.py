#!/usr/bin/env python3
"""
Diff-drive base-approach action server for the JeTank.

Hosts the ``/approach_target`` action (``jetank_manipulation/action/ApproachTarget``):
drive the tracked base up to a point until it is ``standoff`` metres ahead, using
a simple proportional rotate-then-drive servo.

Pipeline (per accepted goal):
  - Each control tick, TF the goal ``target`` (a ``geometry_msgs/PointStamped``,
    any frame) into the ``base_frame`` (param, default ``base_link``). If the
    point is already expressed in ``base_frame`` the lookup is the trivial
    identity.
  - From the target in base coords ``(x, y)`` compute ``dist = hypot(x, y)`` and
    ``heading = atan2(y, x)``. Feed those + the standoff/tolerance/gains into the
    pure control law ``approach_control(...)`` which returns ``(lin, ang,
    arrived)``: rotate-to-face first (angular only) until |heading| is small,
    then drive forward until ``dist <= standoff``.
  - Publish the command as a ``geometry_msgs/TwistStamped`` (header stamped with
    the node clock + ``base_frame``) on ``cmd_vel_topic`` (param, default
    ``/diff_drive_controller/cmd_vel``).
  - Publish feedback {distance, heading_error}; succeed (zero Twist) on arrival,
    abort (zero Twist) on timeout or cancel.

The pure control law is factored into the module-level ``approach_control``
function (no ROS types) so it is unit-testable; see ``test/test_base_control.py``.

Usage:
  ros2 run jetank_manipulation base_approach_node --ros-args -p use_sim_time:=true
  ros2 action send_goal /approach_target jetank_manipulation/action/ApproachTarget \
    '{target: {header: {frame_id: base_link}, point: {x: 0.5, y: 0.0, z: 0.0}}, \
      standoff: 0.18, timeout: 20.0}'
"""

import math
from copy import deepcopy
from typing import Tuple

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node
from rclpy.time import Time

from geometry_msgs.msg import TwistStamped

import tf2_ros
from tf2_ros import TransformException

# tf2_geometry_msgs registers do_transform for PointStamped on the Buffer.
import tf2_geometry_msgs  # noqa: F401

from jetank_manipulation.action import ApproachTarget


# ---------------------------------------------------------------------------
# Pure control law (no ROS) — unit-testable
# ---------------------------------------------------------------------------


def _clamp(value: float, limit: float) -> float:
    """Symmetric clamp into [-limit, +limit]; non-finite input gives 0.0."""
    if not (math.isfinite(value) and math.isfinite(limit)):
        return 0.0
    if value > limit:
        return limit
    if value < -limit:
        return -limit
    return value


def approach_control(
    dx: float,
    dy: float,
    standoff: float,
    heading_tol: float,
    k_lin: float,
    k_ang: float,
    max_lin: float,
    max_ang: float,
    arrive_tol: float = 0.03,
) -> Tuple[float, float, bool]:
    """
    Rotate-then-drive diff-drive servo toward a target in the base frame.

    Pure function — no ROS types — so it is trivially unit-testable.

    Parameters
    ----------
    dx, dy:
        Target position in the base frame (metres). ``dx`` is forward, ``dy``
        is left.
    standoff:
        Desired stopping distance: arrive once ``hypot(dx, dy) <= standoff``.
    heading_tol:
        Heading error (rad) below which we stop rotating and start driving
        forward. While |heading| > heading_tol we rotate in place (lin = 0).
    k_lin, k_ang:
        Proportional gains for the linear (distance error) and angular (heading
        error) terms.
    max_lin, max_ang:
        Symmetric saturation limits for the linear / angular commands.
    arrive_tol:
        Extra slack (metres) added to ``standoff`` for the arrival check:
        arrived once ``hypot(dx, dy) <= standoff + arrive_tol``.

    Returns
    -------
    (lin, ang, arrived)
        ``lin`` forward velocity (m/s), ``ang`` yaw rate (rad/s), and
        ``arrived`` True once within ``standoff`` (caller should stop + succeed).
        On arrival both ``lin`` and ``ang`` are 0.

    """
    # Non-finite target: command a stop and do not report arrival. The caller
    # checks for non-finite input itself and aborts.
    if not (math.isfinite(dx) and math.isfinite(dy)):
        return 0.0, 0.0, False

    dist = math.hypot(dx, dy)
    heading = math.atan2(dy, dx)

    # Arrived: within standoff (+ tolerance) -> full stop. The forward term
    # k_lin*(dist-standoff) decays to ~0 as dist approaches standoff, so the base
    # asymptotes to the standoff from above and never crosses `dist <= standoff`
    # exactly — the tolerance band is what actually trips arrival.
    if dist <= standoff + arrive_tol:
        return 0.0, 0.0, True

    # Always servo heading.
    ang = _clamp(k_ang * heading, max_ang)

    # Rotate-to-face first: only drive forward once roughly aligned.
    if abs(heading) > heading_tol:
        lin = 0.0
    else:
        # Drive toward the standoff distance (never command reverse here:
        # dist > standoff is guaranteed above, so the error is positive).
        lin = _clamp(k_lin * (dist - standoff), max_lin)

    return lin, ang, False


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------


class BaseApproachNode(Node):
    """ApproachTarget action server: proportional diff-drive servo to a point."""

    def __init__(self) -> None:
        super().__init__("base_approach_node")

        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("cmd_vel_topic", "/diff_drive_controller/cmd_vel")
        self.declare_parameter("k_lin", 0.6)
        self.declare_parameter("k_ang", 1.2)
        self.declare_parameter("max_lin", 0.15)
        self.declare_parameter("max_ang", 0.8)
        self.declare_parameter("heading_tol", 0.15)
        self.declare_parameter("arrive_tol", 0.03)
        self.declare_parameter("stable_frame", "odom")
        self.declare_parameter("control_rate", 10.0)

        self._cb_group = ReentrantCallbackGroup()

        cmd_vel_topic = self.get_parameter("cmd_vel_topic").value
        self._cmd_pub = self.create_publisher(TwistStamped, cmd_vel_topic, 10)

        # TF buffer/listener are created lazily, only for the duration of an
        # active /approach_target goal (see _execute_cb), instead of for the
        # node's whole lifetime: the Python callback ingesting every /tf
        # message (~47 Hz from robot_state_publisher + joint_state_broadcaster)
        # measured ~13% CPU idle with nothing to look up. All TF use is
        # confined to _execute_cb's call tree (_snapshot_target,
        # _target_in_base), so this changes no lookup behaviour.
        #
        # The buffer/listener are kept as LOCAL variables in _execute_cb (never
        # stored on self): _goal_cb accepts every goal unconditionally and the
        # action server runs under a MultiThreadedExecutor/ReentrantCallbackGroup,
        # so two goals can be executing concurrently. Storing them on self and
        # tearing down via `self._tf_listener`/`self._tf_buffer` in `finally`
        # used to unregister/null out whichever invocation's listener finished
        # first -- clobbering the OTHER, still-running goal's buffer (its next
        # TF lookup then hits `None.transform` -> AttributeError -> abort) while
        # the finishing goal's own listener was never actually unregistered
        # (permanent leak of the ~13% CPU this laziness was meant to remove).

        self._action_server = ActionServer(
            self,
            ApproachTarget,
            "approach_target",
            execute_callback=self._execute_cb,
            goal_callback=self._goal_cb,
            cancel_callback=self._cancel_cb,
            callback_group=self._cb_group,
        )

        self.get_logger().info(
            f"base_approach_node ready. Action /approach_target -> cmd_vel '{cmd_vel_topic}'."
        )

    # ------------------------------------------------------------------
    # Action server callbacks
    # ------------------------------------------------------------------

    def _goal_cb(self, goal_request):
        self.get_logger().info("ApproachTarget goal received.")
        return GoalResponse.ACCEPT

    def _cancel_cb(self, goal_handle):
        self.get_logger().info("ApproachTarget cancel requested.")
        return CancelResponse.ACCEPT

    async def _execute_cb(self, goal_handle):
        """
        Create the TF listener for this goal's duration, then run it.

        `tf_buffer`/`tf_listener` are local to this invocation and passed
        down explicitly (see the note in __init__) so a concurrent goal's
        teardown can never touch this goal's buffer.
        """
        tf_buffer = tf2_ros.Buffer()
        tf_listener = tf2_ros.TransformListener(
            tf_buffer, self, spin_thread=False
        )
        try:
            return await self._execute_cb_impl(goal_handle, tf_buffer)
        finally:
            tf_listener.unregister()

    async def _execute_cb_impl(self, goal_handle, tf_buffer):
        goal = goal_handle.request
        base_frame = self.get_parameter("base_frame").value
        k_lin = float(self.get_parameter("k_lin").value)
        k_ang = float(self.get_parameter("k_ang").value)
        max_lin = float(self.get_parameter("max_lin").value)
        max_ang = float(self.get_parameter("max_ang").value)
        heading_tol = float(self.get_parameter("heading_tol").value)
        arrive_tol = float(self.get_parameter("arrive_tol").value)
        control_rate = float(self.get_parameter("control_rate").value)

        standoff = float(goal.standoff)
        timeout = float(goal.timeout)
        period = 1.0 / control_rate if control_rate > 0.0 else 0.1

        stable_frame = self.get_parameter("stable_frame").value

        result = ApproachTarget.Result()

        # Snapshot the target into a STABLE frame ONCE. The control loop then
        # re-TFs stable->base each tick, so the distance shrinks as the base
        # drives. Critical when the caller passes the target in base_frame
        # (e.g. a sensed centroid): re-TFing base->base every tick is identity,
        # so the target would stay a fixed distance ahead forever. Snapshotting
        # into odom makes it a world-fixed point the base can actually reach.
        loop_target = self._snapshot_target(
            goal.target, stable_frame, base_frame, tf_buffer
        )

        self.get_logger().info(
            f"ApproachTarget: target frame='{goal.target.header.frame_id}' "
            f"-> tracking in '{loop_target.header.frame_id}' "
            f"standoff={standoff:.3f} timeout={timeout:.1f}s -> base_frame='{base_frame}'."
        )

        start_ns = self.get_clock().now().nanoseconds
        deadline_ns = start_ns + int(timeout * 1e9) if timeout > 0.0 else None

        last_dist = float("nan")

        try:
            while rclpy.ok():
                # Cancellation.
                if goal_handle.is_cancel_requested:
                    self._stop()
                    goal_handle.canceled()
                    result.success = False
                    result.final_distance = last_dist
                    result.message = "ApproachTarget canceled."
                    self.get_logger().info(result.message)
                    return result

                # Timeout.
                if deadline_ns is not None and (
                    self.get_clock().now().nanoseconds > deadline_ns
                ):
                    self._stop()
                    goal_handle.abort()
                    result.success = False
                    result.final_distance = last_dist
                    result.message = (
                        f"ApproachTarget timed out after {timeout:.1f}s "
                        f"(last distance={last_dist:.3f}m)."
                    )
                    self.get_logger().warn(result.message)
                    return result

                # TF the (stable-frame) target into the base frame for this tick.
                dx_dy = self._target_in_base(loop_target, base_frame, tf_buffer)
                if dx_dy is None:
                    # Transient TF gap: hold still, retry next tick.
                    self._stop()
                    self._sleep_period(period)
                    continue

                dx, dy = dx_dy
                if not (math.isfinite(dx) and math.isfinite(dy)):
                    # Non-finite target: zero Twist and abort.
                    self._stop()
                    goal_handle.abort()
                    result.success = False
                    result.final_distance = last_dist
                    result.message = (
                        "ApproachTarget aborted: non-finite target "
                        f"(dx={dx}, dy={dy})."
                    )
                    self.get_logger().error(result.message)
                    return result
                lin, ang, arrived = approach_control(
                    dx, dy, standoff, heading_tol,
                    k_lin, k_ang, max_lin, max_ang,
                    arrive_tol=arrive_tol,
                )
                if not (math.isfinite(lin) and math.isfinite(ang)):
                    self._stop()
                    goal_handle.abort()
                    result.success = False
                    result.final_distance = last_dist
                    result.message = "ApproachTarget aborted: non-finite command."
                    self.get_logger().error(result.message)
                    return result
                last_dist = math.hypot(dx, dy)
                heading = math.atan2(dy, dx)

                fb = ApproachTarget.Feedback()
                fb.distance = float(last_dist)
                fb.heading_error = float(heading)
                goal_handle.publish_feedback(fb)

                if arrived:
                    self._stop()
                    goal_handle.succeed()
                    result.success = True
                    result.final_distance = float(last_dist)
                    result.message = (
                        f"Arrived within standoff: distance={last_dist:.3f}m "
                        f"<= standoff={standoff:.3f}m."
                    )
                    self.get_logger().info(result.message)
                    return result

                self._publish_cmd(lin, ang, base_frame)
                self._sleep_period(period)

        finally:
            # Defensive: never leave the base creeping if we exit unexpectedly.
            self._stop()

        # rclpy shutdown mid-goal.
        self._stop()
        result.success = False
        result.final_distance = last_dist
        result.message = "ApproachTarget aborted: node shutting down."
        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _snapshot_target(self, target, stable_frame, base_frame, tf_buffer):
        """
        Transform *target* once into *stable_frame* (a world-fixed frame).

        Returns a PointStamped in stable_frame. Falls back to the original target
        if it is already in stable_frame, or if the TF is unavailable (then the
        loop tracks it in its given frame — which only converges if that frame is
        itself world-fixed, so a base-frame target would not; we warn in that case).

        Looks up the transform at the LATEST time (``Time()``), never at
        *target*'s own stamp: the lazy per-goal buffer/listener created in
        _execute_cb starts cold (no history), and the coordinator stamps
        `target` with ``now()`` right before ``send_goal``
        (mobile_grasp_coordinator.py), so every /tf message this fresh buffer
        ever receives postdates that stamp -- a stamped lookup would always
        raise ExtrapolationException ("extrapolation into the past") and could
        never succeed within the timeout, no matter how long we poll. We assume
        the base is stationary between detection (when `target` was stamped)
        and goal start, so looking up "latest" instead of the original stamp is
        equivalent in practice and converges as soon as one /tf message arrives.
        """
        if not stable_frame or target.header.frame_id == stable_frame:
            # Track at LATEST time: a world-fixed point looked up against the
            # continuously-updated odom->base TF. Using the original detection
            # stamp would age out of the TF buffer within seconds -> every tick
            # fails "extrapolation into the past" and the servo never converges.
            out = deepcopy(target)
            out.header.stamp = Time().to_msg()
            return out
        timeout = rclpy.duration.Duration(seconds=0.5)
        try:
            # Wait for the transform to exist at "latest" (see docstring)
            # rather than attempting the stamped lookup first: on a cold
            # buffer that stamped attempt is guaranteed to raise
            # ExtrapolationException every time, not just occasionally miss,
            # so there is nothing to gain from trying it before falling back.
            tf_buffer.can_transform(
                stable_frame, target.header.frame_id, Time(), timeout=timeout
            )
            snap_request = deepcopy(target)
            snap_request.header.stamp = Time().to_msg()
            snap = tf_buffer.transform(
                snap_request, stable_frame, timeout=timeout,
            )
            # Zero the stamp so per-tick lookups use the LATEST odom->base TF
            # (the point is world-fixed in stable_frame; see note above).
            snap.header.stamp = Time().to_msg()
            self.get_logger().info(
                f"Snapshotted target {target.header.frame_id} "
                f"({target.point.x:.2f},{target.point.y:.2f}) -> {stable_frame}."
            )
            return snap
        except TransformException as exc:
            level = self.get_logger().warn
            if target.header.frame_id == base_frame or not target.header.frame_id:
                level(
                    f"Cannot snapshot a {base_frame}-frame target into "
                    f"'{stable_frame}' ({exc}); approach may NOT converge."
                )
            else:
                level(
                    f"Snapshot to '{stable_frame}' failed ({exc}); "
                    f"tracking target in '{target.header.frame_id}'."
                )
            return target

    def _target_in_base(self, target, base_frame, tf_buffer):
        """Return (dx, dy) of *target* in *base_frame*, or None on TF failure."""
        if target.header.frame_id == base_frame or not target.header.frame_id:
            return float(target.point.x), float(target.point.y)
        try:
            # Latest available transform (Time() == 0).
            transformed = tf_buffer.transform(
                target,
                base_frame,
                timeout=rclpy.duration.Duration(seconds=0.1),
            )
            return float(transformed.point.x), float(transformed.point.y)
        except TransformException as exc:
            self.get_logger().warn(
                f"TF '{target.header.frame_id}' -> '{base_frame}' failed: {exc}",
                throttle_duration_sec=2.0,
            )
            return None

    def _publish_cmd(self, lin: float, ang: float, base_frame: str) -> None:
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = base_frame
        msg.twist.linear.x = float(lin)
        msg.twist.angular.z = float(ang)
        self._cmd_pub.publish(msg)

    def _stop(self) -> None:
        base_frame = self.get_parameter("base_frame").value
        self._publish_cmd(0.0, 0.0, base_frame)

    @staticmethod
    def _sleep_period(period: float) -> None:
        """
        Sleep one control period.

        Uses a plain time.sleep instead of a node Rate: Rate.sleep can deadlock
        on a single-thread spin, and create_rate attaches a real node timer that
        would keep firing (leak) for the life of the node. The
        MultiThreadedExecutor keeps servicing TF / cancel concurrently.
        """
        import time

        time.sleep(period)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(args=None):
    # Imported at call time so bare-env tests can load this module by file
    # path with only the imports above stubbed.
    from jetank_manipulation.node_runner import spin_node

    spin_node(BaseApproachNode, args)


if __name__ == "__main__":
    main()
