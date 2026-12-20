#!/usr/bin/env python3
"""
GraspObject action server for the JeTank arm.

Performs an open-loop preset grasp via MoveIt2's /move_action action server.
moveit_py is not available in this RoboStack Humble environment, so we drive
arm motion through the MoveGroup action (moveit_msgs/action/MoveGroup) directly.

Sequence:
  ready -> grasp_pre -> open gripper -> grasp_reach -> close gripper -> ready -> home

Gripper is commanded via control_msgs/action/GripperCommand, action name given
by the ``gripper_action`` parameter (default ``/gripper_controller/gripper_cmd``,
the per-controller name served in sim). On hardware the launch overrides it to
``/controller_manager/gripper_cmd`` -- see the ``_GRIPPER_ACTION`` note below for
why that is the real endpoint on the standalone-controller_manager launch path).
gripper_right_joint is mirrored by the ros2_control native mimic mechanism.

Usage:
  ros2 run jetank_manipulation grasp_server --ros-args -p use_sim_time:=true
  ros2 action send_goal /grasp_object jetank_manipulation/action/GraspObject '{}'
"""

import math
import os
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass

try:
    from ament_index_python.packages import get_package_share_directory
except ImportError:  # pragma: no cover - only in a bare test env, see _srdf_path()
    get_package_share_directory = None

from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node

from control_msgs.action import GripperCommand
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (
    BoundingVolume,
    Constraints,
    JointConstraint,
    MotionPlanRequest,
    MoveItErrorCodes,
    OrientationConstraint,
    PlanningOptions,
    PositionConstraint,
)
from geometry_msgs.msg import Pose, PoseStamped
from shape_msgs.msg import SolidPrimitive

from jetank_manipulation.action import GraspObject

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_MOVE_ACTION = "/move_action"
# GripperActionController (position_controllers/GripperActionController,
# jetank_motor_control/config/jetank_controllers.yaml) exposes its action at
# `<controller_name>/gripper_cmd`, so the "obvious" name is
# /gripper_controller/gripper_cmd (jetank_moveit_config/config/
# moveit_controllers.yaml: action_ns "gripper_cmd" under controller
# "gripper_controller"). But on THIS build's standalone-controller_manager
# launch path (jetank_moveit_config/launch/moveit_bringup.launch.py, used for
# both hardware:=mock and hardware:=serial -- i.e. the mock stack AND real
# hardware bring-up), a controller_manager 2.54 / controllers 2.53.1 version
# skew makes every controller collapse onto the `controller_manager` node
# instead of registering its own node name, so action servers come up at
# /controller_manager/<action> rather than /<controller_name>/<action>.
# moveit_bringup.launch.py works around exactly this for move_group's own
# clients (see its `_action_remaps`); grasp_server's separate GripperCommand
# client needs the same real name. Parameterised (see `gripper_action` below)
# so a future coherent ros2_control snapshot -- or the sim path
# (moveit_sim.launch.py + gz_ros2_control, which namespaces controllers
# correctly and is NOT affected) -- can override back to the per-controller
# name without a code change.
_GRIPPER_ACTION = "/gripper_controller/gripper_cmd"

ARM_GROUP = "arm"
PLANNER_ID = "RRTConnect"

# End-effector link of the 'arm' group (chain base_link -> S4_link; see
# jetank_moveit_config/config/jetank.srdf, which planning group 'arm' and its
# end_effector both use S4_link as the tip -- S5 is a torque-held hardware
# joint that stays outside the group). Pose-targeted grasps constrain THIS
# link to the requested target pose; S5_link is not part of the 'arm' group's
# kinematic chain, so MoveIt cannot resolve it as a planning-frame link.
EE_LINK = "S4_link"

# The 4-DOF arm (S1 yaw, S2/S3 pitch, S5 wrist) cannot achieve an arbitrary
# end-effector orientation. We therefore treat the requested orientation as a
# best-effort hint: position is constrained tightly, orientation loosely. These
# generous tolerances (radians) let IK/planning find a solution on the axes the
# arm cannot independently control. ~pi means "effectively unconstrained". The
# loose tolerance is used on all three axes; tighten it only if a future,
# higher-DOF arm warrants it.
_ORI_TOL_LOOSE = 3.14

# Side length of the position-constraint tolerance box around the target point.
_POSITION_BOX_SIZE_M = 0.02

# Half-extent (m) of the workspace_parameters sampling box, centred on the target
# point. move_group samples the position constraint inside this volume; a default
# (zero) WorkspaceParameters box is degenerate and can break IK sampling, so we
# give it a real, generously sized volume around the target.
_WORKSPACE_HALF_EXTENT_M = 1.0


def _moveit_error_name(val: int) -> str:
    """
    Map a moveit_msgs/MoveItErrorCodes ``.val`` to its symbolic name.

    Reflects the int constants off the generated ``MoveItErrorCodes`` message
    (e.g. ``SUCCESS=1``, ``PLANNING_FAILED=-1``, ``NO_IK_SOLUTION=-31``,
    ``FAILURE=99999`` aka the "Catastrophic failure"). This turns the bare
    integer that move_group returns into a human-readable code so the TRUE error
    is visible in the logs instead of an opaque number. Falls back to
    ``"UNKNOWN"`` for codes not present in the installed message definition.
    """
    try:
        for name, const in vars(MoveItErrorCodes).items():
            if name.isupper() and isinstance(const, int) and const == val:
                return name
    except Exception:  # pragma: no cover - defensive against stub message types
        pass
    return "UNKNOWN"


def _normalized_quaternion(q):
    """
    Return (x, y, z, w) of *q* normalized to unit length.

    move_group's orientation-constraint validator throws a *catastrophic*
    failure (error_code 99999) on a non-unit — especially an all-zero
    (0,0,0,0) — quaternion, which is the default for an unset
    ``geometry_msgs/Quaternion``. We defensively normalize here and, when the
    input is degenerate (norm ~ 0), fall back to the identity quaternion
    ``(0, 0, 0, 1)`` so the request is never malformed. Returns the components
    plus a bool flag indicating whether a fallback substitution happened.
    """
    norm = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
    if norm < 1e-6:
        # Degenerate / unset quaternion -> identity (no rotation).
        return (0.0, 0.0, 0.0, 1.0), True
    return (q.x / norm, q.y / norm, q.z / norm, q.w / norm), False


def _named_target_request(
    group_name: str,
    named_target: str,
    allowed_planning_time: float,
    num_attempts: int,
    vel_scale: float,
    acc_scale: float,
    planning_frame: str = "odom",
) -> MotionPlanRequest:
    """
    Build a MotionPlanRequest moving *group_name* to a named SRDF target.

    The MoveGroup action goal only accepts explicit joint values or Cartesian
    poses (named-target resolution lives in a separate move_group service, not
    the action). Without moveit_py we therefore read the SRDF's own
    ``group_state`` joint values (see ``_get_srdf_states()``) and embed them
    directly as per-DOF JointConstraints, keeping the node self-contained.

    *planning_frame* stamps the workspace_parameters sampling box. It must
    match the SRDF virtual_joint's parent frame (jetank_moveit_config/config/
    jetank.srdf), which is ``odom`` — the static world->odom TF was removed,
    so a stray "world" here would name a frame absent from the TF tree.
    """
    req = MotionPlanRequest()
    req.group_name = group_name
    req.planner_id = PLANNER_ID
    req.allowed_planning_time = allowed_planning_time
    req.num_planning_attempts = num_attempts
    req.max_velocity_scaling_factor = vel_scale
    req.max_acceleration_scaling_factor = acc_scale
    req.workspace_parameters.header.frame_id = planning_frame

    # Named target joint values, read straight from jetank.srdf's own
    # group_state elements (see _get_srdf_states()) instead of a
    # hand-maintained copy.
    srdf_states = _get_srdf_states()
    joint_targets = srdf_states.get(named_target)
    if joint_targets is None:
        raise ValueError(f"Unknown SRDF state: {named_target!r}. Known: {list(srdf_states)}")

    c = Constraints()
    c.name = named_target
    for jname, jval in joint_targets.items():
        jc = JointConstraint()
        jc.joint_name = jname
        jc.position = jval
        jc.tolerance_above = 0.01
        jc.tolerance_below = 0.01
        jc.weight = 1.0
        c.joint_constraints.append(jc)
    req.goal_constraints.append(c)
    return req


def _pose_target_request(
    group_name: str,
    pose_stamped: PoseStamped,
    allowed_planning_time: float,
    num_attempts: int,
    vel_scale: float,
    acc_scale: float,
    ee_link: str = EE_LINK,
    position_box_size: float = _POSITION_BOX_SIZE_M,
    include_orientation: bool = False,
    ori_tol_x: float = _ORI_TOL_LOOSE,
    ori_tol_y: float = _ORI_TOL_LOOSE,
    ori_tol_z: float = _ORI_TOL_LOOSE,
    logger=None,
) -> MotionPlanRequest:
    """
    Build a MotionPlanRequest moving *group_name*'s EE link to a Cartesian pose.

    Modular counterpart to ``_named_target_request`` for the Phase 7 pose-targeted
    grasp path. The goal is a single ``Constraints`` block carrying:

    * a ``PositionConstraint`` on *ee_link*: a small ``SolidPrimitive`` BOX
      (``position_box_size`` per side) centred on ``pose_stamped.pose.position``,
      expressed in ``pose_stamped.header.frame_id`` — **always** included; and
    * (only when ``include_orientation`` is True) an ``OrientationConstraint`` on
      *ee_link* at the (normalized) ``pose_stamped.pose.orientation`` with
      **generous** absolute tolerances.

    Why orientation is OFF by default: the ``arm`` group is **4-DOF**
    (S1/S2/S3/S5) and the SRDF uses the **KDL** IK solver. A 4-DOF arm cannot
    satisfy a full 6-DOF pose (position + orientation); KDL IK throws on the
    over-constrained problem, which surfaces as move_group's *"Catastrophic
    failure"*. Sending position only lets IK/planning pick any wrist orientation
    that reaches the point — which is all a 4-DOF arm can command anyway.
    Orientation is therefore an opt-in best-effort hint (loose tolerances), not
    a rigid target, enabled via ``include_orientation`` for a future, higher-DOF
    arm or deliberate experimentation.

    Robustness: when orientation IS included, the incoming quaternion is
    normalized, and an unset / degenerate (near-zero) quaternion is replaced with
    the identity quaternion. A non-unit (especially all-zero) quaternion is a
    classic trigger for move_group's "Catastrophic failure", since the
    orientation-constraint validator rejects it before any IK is attempted.

    Note this does NOT mutate ``pose_stamped``; it is only read. An optional
    *logger* (an rclpy logger) is used only for a one-line debug dump.
    """
    req = MotionPlanRequest()
    req.group_name = group_name
    req.planner_id = PLANNER_ID
    req.allowed_planning_time = allowed_planning_time
    req.num_planning_attempts = num_attempts
    req.max_velocity_scaling_factor = vel_scale
    req.max_acceleration_scaling_factor = acc_scale

    frame_id = pose_stamped.header.frame_id
    px = pose_stamped.pose.position.x
    py = pose_stamped.pose.position.y
    pz = pose_stamped.pose.position.z

    # Workspace must be a real (non-degenerate) volume: move_group samples the
    # position constraint inside it. The default WorkspaceParameters is a
    # zero-size box (min == max == origin) which can break IK sampling on the
    # pose path. Centre a generous box on the target. (The named-target path
    # never needs this because joint goals don't sample a workspace volume.)
    req.workspace_parameters.header.frame_id = frame_id
    he = _WORKSPACE_HALF_EXTENT_M
    req.workspace_parameters.min_corner.x = px - he
    req.workspace_parameters.min_corner.y = py - he
    req.workspace_parameters.min_corner.z = pz - he
    req.workspace_parameters.max_corner.x = px + he
    req.workspace_parameters.max_corner.y = py + he
    req.workspace_parameters.max_corner.z = pz + he

    c = Constraints()
    c.name = "pose_target"

    # --- Position: tight box around the target point on ee_link ---
    pos_c = PositionConstraint()
    pos_c.header.frame_id = frame_id
    pos_c.link_name = ee_link
    pos_c.weight = 1.0

    box = SolidPrimitive()
    box.type = SolidPrimitive.BOX
    box.dimensions = [position_box_size, position_box_size, position_box_size]

    bv = BoundingVolume()
    bv.primitives.append(box)
    # The primitive_pose places the box centre at the target position. The
    # constrained point on the link is the link origin offset by
    # target_point_offset (left zero -> the link origin itself). The box pose
    # itself must carry a valid unit quaternion (w=1) or move_group throws.
    primitive_pose = Pose()
    primitive_pose.position.x = px
    primitive_pose.position.y = py
    primitive_pose.position.z = pz
    primitive_pose.orientation.w = 1.0
    bv.primitive_poses.append(primitive_pose)
    pos_c.constraint_region = bv
    c.position_constraints.append(pos_c)

    # --- Orientation: OPT-IN best-effort hint with generous tolerances ---
    # OFF by default: the 4-DOF arm + KDL IK cannot satisfy a full 6-DOF pose,
    # and an orientation constraint on the over-constrained problem is the
    # leading cause of move_group's "Catastrophic failure". When enabled, treat
    # orientation as a loose hint, not a rigid target.
    qx = qy = qz = qw = None
    if include_orientation:
        # Normalize (and identity-fallback) the target quaternion — a non-unit
        # or all-zero quaternion is itself a catastrophic-failure trigger.
        (qx, qy, qz, qw), fellback = _normalized_quaternion(
            pose_stamped.pose.orientation
        )
        if fellback and logger is not None:
            logger.warn(
                "pose_target orientation quaternion was degenerate (near-zero "
                "norm); substituted identity (0,0,0,1)."
            )

        ori_c = OrientationConstraint()
        ori_c.header.frame_id = frame_id
        ori_c.link_name = ee_link
        ori_c.orientation.x = qx
        ori_c.orientation.y = qy
        ori_c.orientation.z = qz
        ori_c.orientation.w = qw
        ori_c.absolute_x_axis_tolerance = ori_tol_x
        ori_c.absolute_y_axis_tolerance = ori_tol_y
        ori_c.absolute_z_axis_tolerance = ori_tol_z
        # Keep the default XYZ_EULER_ANGLES parameterization. ROTATION_VECTOR is
        # not reliably supported across moveit_msgs builds and risks introducing
        # a second catastrophic trigger; with the constraint only ever used with
        # loose tolerances, the default decomposition is acceptable.
        ori_c.weight = 0.5
        c.orientation_constraints.append(ori_c)

    if logger is not None:
        ori_dump = (
            f"({qx:.4f},{qy:.4f},{qz:.4f},{qw:.4f})"
            if include_orientation
            else "OFF (position-only)"
        )
        logger.debug(
            f"pose_target req: frame='{frame_id}' link='{ee_link}' "
            f"pos=({px:.3f},{py:.3f},{pz:.3f}) "
            f"ori={ori_dump} "
            f"primitives={len(bv.primitives)} primitive_poses={len(bv.primitive_poses)}"
        )

    req.goal_constraints.append(c)
    return req


# SRDF arm group_state joint values.
#
# Previously a hand-maintained mirror of jetank_moveit_config/config/jetank.srdf
# (updated here whenever the SRDF changed) -- it had already drifted: it
# carried an S5_joint=0.0 entry in every state even though jetank.srdf's 'arm'
# group is base_link->S4_link (S1/S2/S3 only; S5 stays a hardware-only joint,
# never part of MoveIt planning). Read the SRDF itself instead, so there is
# exactly one source of truth and this can no longer silently fall out of
# sync with it. See _get_srdf_states() / _srdf_path() below.
#
# Forward grasp poses, tuned from RViz (degrees -> rad), for reference:
#   grasp_reach: S2=105deg=1.8326, S3=-15deg=-0.262 — reaches floor level.
#     S2=100deg/1.745 left the gripper ~8-10 cm ABOVE a floor sock (claws shut
#     in the air above it). S2>=107deg drives the gripper INTO the floor and
#     the trajectory controller TIMED_OUT / CONTROL_FAILED (jammed target).
#     105deg completes cleanly (swept 110->100 by 1deg; 106 also worked, 105
#     kept for margin). Re-tune in jetank.srdf if the floor height changes.
#   grasp_pre:   derived raised approach (S2=70deg=1.222, same S3)


def _srdf_path() -> str:
    """
    Return the on-disk path of jetank_moveit_config/config/jetank.srdf.

    Prefers the installed package share directory (ament_index, the normal
    runtime path); falls back to the sibling-package source path so this
    still resolves in a bare source checkout with no colcon build (that's
    how test_import.py loads this module -- see its module docstring).
    """
    if get_package_share_directory is not None:
        try:
            return os.path.join(
                get_package_share_directory('jetank_moveit_config'),
                'config', 'jetank.srdf',
            )
        except Exception:
            pass  # package not built/sourced -- fall through to the source path
    return os.path.abspath(os.path.join(
        os.path.dirname(__file__), '..', '..',
        'jetank_moveit_config', 'config', 'jetank.srdf',
    ))


_srdf_states_cache = None


def _get_srdf_states(srdf_path: str = None) -> dict:
    """
    Return the arm group's named states parsed from jetank.srdf.

    Shape: ``{state_name: {joint_name: value}}`` from the ``<group_state>``
    elements whose group is ``arm``.

    Cached after the first call (with the default path) since the SRDF does
    not change at runtime. Pass an explicit *srdf_path* (bypassing the cache)
    to parse a specific file, e.g. from a test.
    """
    global _srdf_states_cache
    if srdf_path is None and _srdf_states_cache is not None:
        return _srdf_states_cache
    path = srdf_path if srdf_path is not None else _srdf_path()
    root = ET.parse(path).getroot()
    states = {}
    for state_el in root.findall('group_state'):
        if state_el.get('group') != ARM_GROUP:
            continue
        states[state_el.get('name')] = {
            joint_el.get('name'): float(joint_el.get('value'))
            for joint_el in state_el.findall('joint')
        }
    if srdf_path is None:
        _srdf_states_cache = states
    return states


# ---------------------------------------------------------------------------
# Grasp Server Node
# ---------------------------------------------------------------------------


@dataclass
class _GraspParams:
    """Per-goal snapshot of the grasp parameters (read once per accepted goal)."""

    vel_scale: float
    acc_scale: float
    plan_time: float
    num_attempts: int
    open_width: float
    close_width: float
    max_effort: float
    dwell_open: float
    dwell_close: float
    t_approach: str
    t_pre_grasp: str
    t_grasp: str
    t_retreat: str
    t_park: str
    pose_use_orientation: bool


class GraspServer(Node):
    """Action server that executes a deterministic open-loop preset grasp."""

    def __init__(self) -> None:
        super().__init__("grasp_server")

        # Parse the SRDF named states once at start so a missing or malformed
        # SRDF fails fast here instead of escaping the first goal callback.
        try:
            if not _get_srdf_states():
                raise ValueError("no 'arm' group_state elements in the SRDF")
        except (OSError, ET.ParseError, ValueError, TypeError) as exc:
            self.get_logger().fatal(f"cannot read SRDF named states: {exc}")
            raise

        # Parameters (all tunable via grasp_poses.yaml)
        # Speed-optimised 2026-06-10 (grasp was ~60-90s; see plans/
        # grasp-speed-optimization-plan.md): faster vel/acc, and a tight planning
        # budget because the named targets are JOINT goals that solve instantly —
        # 5s x 3 attempts was the bulk of the per-move "long wait".
        self.declare_parameter("motion.velocity_scaling", 0.6)
        self.declare_parameter("motion.acceleration_scaling", 0.5)
        self.declare_parameter("motion.allowed_planning_time_s", 1.5)
        self.declare_parameter("motion.num_planning_attempts", 1)
        self.declare_parameter("gripper.open_width", 0.035)
        self.declare_parameter("gripper.close_width", 0.0)
        self.declare_parameter("gripper.max_effort", 5.0)
        self.declare_parameter("gripper.dwell_after_open_s", 0.2)
        self.declare_parameter("gripper.dwell_after_close_s", 0.8)
        # approach/retreat empty => SKIP that move. The old "ready" approach swung
        # the arm BACKWARD (S2=-45deg) before grasp_pre (+70deg) for no reason, and
        # retreat-via-ready added a second backward swing. Go home/current ->
        # grasp_pre directly, and retreat straight to home (= park).
        self.declare_parameter("arm_targets.approach", "")
        self.declare_parameter("arm_targets.pre_grasp", "grasp_pre")
        self.declare_parameter("arm_targets.grasp", "grasp_reach")
        self.declare_parameter("arm_targets.retreat", "")
        self.declare_parameter("arm_targets.park", "home")
        # Phase 7 pose-targeted grasp: default pre-grasp/retreat standoff (+Z, m)
        # above the target pose. Used when the goal's approach_height is <= 0.
        self.declare_parameter("pose_grasp.approach_height_m", 0.06)
        # Whether the pose-targeted grasp constrains end-effector ORIENTATION.
        # Default False: the 4-DOF arm + KDL IK cannot satisfy a full 6-DOF pose
        # (position + orientation), and an orientation constraint is the leading
        # cause of move_group's "Catastrophic failure". Position-only lets IK pick
        # any reachable wrist orientation. Set True only for a higher-DOF arm or
        # deliberate experimentation (then it is a loose best-effort hint).
        self.declare_parameter("pose_grasp.pose_use_orientation", False)
        # MoveIt planning frame (jetank.srdf virtual_joint parent_frame). Matches
        # mobile_grasp_coordinator's "world_frame" param default.
        self.declare_parameter("planning_frame", "odom")
        # GripperCommand action name. Default is the REAL endpoint on this
        # build's standalone-controller_manager launch path; see the
        # _GRIPPER_ACTION comment above. Override to
        # "/gripper_controller/gripper_cmd" for the sim path or once a
        # coherent ros2_control snapshot restores per-controller node names.
        self.declare_parameter("gripper_action", _GRIPPER_ACTION)

        self._cb_group = ReentrantCallbackGroup()

        # MoveGroup action client
        self._move_client = ActionClient(
            self,
            MoveGroup,
            _MOVE_ACTION,
            callback_group=self._cb_group,
        )

        # GripperCommand action client
        # Replaces Float64MultiArray publisher — sends GripperCommand goals to
        # GripperActionController at the resolved `gripper_action` name (see
        # the _GRIPPER_ACTION / parameter comments above).
        self._gripper_action = self.get_parameter("gripper_action").value
        self._gripper_client = ActionClient(
            self,
            GripperCommand,
            self._gripper_action,
            callback_group=self._cb_group,
        )
        # Gripper action-server discovery state — see _command_gripper.
        self._gripper_seen = False
        self._gripper_warned = False

        # GraspObject action server
        self._action_server = ActionServer(
            self,
            GraspObject,
            "grasp_object",
            execute_callback=self._execute_cb,
            goal_callback=self._goal_cb,
            cancel_callback=self._cancel_cb,
            callback_group=self._cb_group,
        )

        self.get_logger().info(
            f"GraspServer started. Waiting for {_MOVE_ACTION} action server..."
        )

    # ------------------------------------------------------------------
    # Action server callbacks
    # ------------------------------------------------------------------

    def _goal_cb(self, goal_request):
        self.get_logger().info("GraspObject goal received.")
        return GoalResponse.ACCEPT

    def _cancel_cb(self, goal_handle):
        self.get_logger().info("GraspObject cancel requested.")
        return CancelResponse.ACCEPT

    # ------------------------------------------------------------------
    # Shared MoveGroup plumbing (used by BOTH the preset and pose paths)
    # ------------------------------------------------------------------

    async def _execute_move_request(self, req: MotionPlanRequest, label: str) -> bool:
        """
        Send a MotionPlanRequest via the MoveGroup action and wait for the result.

        Reused by the legacy named-target path and the Phase 7 pose-target path so
        the goal-send / result-wait / error-code handling lives in exactly one
        place. Returns True iff move_group reports SUCCESS.
        """
        if not self._move_client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error(
                f"MoveGroup action server {_MOVE_ACTION} not available."
            )
            return False

        options = PlanningOptions()
        options.plan_only = False
        options.replan = False

        goal_msg = MoveGroup.Goal()
        goal_msg.request = req
        goal_msg.planning_options = options

        self.get_logger().info(f"Sending MoveGroup goal: -> {label}")
        send_goal_future = await self._move_client.send_goal_async(goal_msg)

        if not send_goal_future.accepted:
            self.get_logger().error(f"MoveGroup goal to '{label}' was rejected.")
            return False

        result_future = await send_goal_future.get_result_async()
        motion_result = result_future.result

        # Surface the REAL MoveItErrorCode. moveit_msgs/MoveItErrorCodes: SUCCESS=1.
        # "Catastrophic failure" is the symbolic name for val == 99999, which is a
        # genuine move_group code (not a grasp_server sentinel) and the symptom of
        # KDL IK throwing on an over-constrained 6-DOF goal for the 4-DOF arm.
        error_code = motion_result.error_code.val
        error_name = _moveit_error_name(error_code)
        if error_code == 1:  # MoveItErrorCodes.SUCCESS
            self.get_logger().info(
                f"Reached '{label}' (error_code={error_code} {error_name})."
            )
            return True
        self.get_logger().error(
            f"Motion to '{label}' failed "
            f"(error_code={error_code} {error_name})."
        )
        return False

    async def _execute_cb(self, goal_handle):
        """Dispatch a GraspObject goal to the pose-targeted or preset sequence."""
        self.get_logger().info("Executing GraspObject sequence...")
        result = GraspObject.Result()
        p = self._snapshot_params()

        # --- Branch: pose-targeted (Phase 7) vs legacy preset grasp ---
        target_pose = goal_handle.request.target_pose
        if target_pose.header.frame_id:
            self.get_logger().info(
                "GraspObject: pose-targeted grasp "
                f"(frame='{target_pose.header.frame_id}')."
            )
            return await self._run_pose_grasp(
                goal_handle,
                result,
                target_pose,
                self._resolve_approach_height(goal_handle),
                p,
            )

        self.get_logger().info("GraspObject: legacy preset grasp (no target_pose).")
        return await self._run_preset_grasp(goal_handle, result, p)

    # ------------------------------------------------------------------
    # Per-goal building blocks (shared by the preset and pose sequences)
    # ------------------------------------------------------------------

    def _snapshot_params(self) -> _GraspParams:
        """Read the grasp parameters once per goal into a single bundle."""
        return _GraspParams(
            vel_scale=self.get_parameter("motion.velocity_scaling").value,
            acc_scale=self.get_parameter("motion.acceleration_scaling").value,
            plan_time=self.get_parameter("motion.allowed_planning_time_s").value,
            num_attempts=int(
                self.get_parameter("motion.num_planning_attempts").value
            ),
            open_width=float(self.get_parameter("gripper.open_width").value),
            close_width=float(self.get_parameter("gripper.close_width").value),
            max_effort=float(self.get_parameter("gripper.max_effort").value),
            dwell_open=float(
                self.get_parameter("gripper.dwell_after_open_s").value
            ),
            dwell_close=float(
                self.get_parameter("gripper.dwell_after_close_s").value
            ),
            t_approach=self.get_parameter("arm_targets.approach").value,
            t_pre_grasp=self.get_parameter("arm_targets.pre_grasp").value,
            t_grasp=self.get_parameter("arm_targets.grasp").value,
            t_retreat=self.get_parameter("arm_targets.retreat").value,
            t_park=self.get_parameter("arm_targets.park").value,
            pose_use_orientation=bool(
                self.get_parameter("pose_grasp.pose_use_orientation").value
            ),
        )

    def _publish_stage(self, goal_handle, stage: str) -> None:
        """Publish action feedback for *stage* and log it."""
        feedback_msg = GraspObject.Feedback()
        feedback_msg.stage = stage
        goal_handle.publish_feedback(feedback_msg)
        self.get_logger().info(f"Stage: {stage}")

    async def _command_gripper(self, width: float, effort: float) -> bool:
        """
        Send a GripperCommand action goal.

        Returns True if the action server accepted the goal and returned a
        result (stall or success); False if the server is absent — the
        caller degrades gracefully and the grasp sequence continues.

        Once discovery has succeeded once, ``wait_for_server`` is expected to
        return near-instantly (the action is already known to the graph), so
        it keeps the full timeout as a generous margin against a transient
        blip. Until then — e.g. the controller is not yet spawned/active —
        every goal calls this twice (open + close), so a full 5 s timeout on
        each burns 10 s/goal; use a short timeout instead and retry on the
        next call rather than caching a permanent negative result. The
        "not available" warning itself is logged only once, not once per call.
        """
        timeout_s = 5.0 if self._gripper_seen else 0.2
        if not self._gripper_client.wait_for_server(timeout_sec=timeout_s):
            if not self._gripper_warned:
                self.get_logger().warn(
                    f"GripperCommand action server {self._gripper_action} not "
                    "available — skipping gripper command(s) until it appears."
                )
                self._gripper_warned = True
            return False
        self._gripper_seen = True

        gripper_goal = GripperCommand.Goal()
        gripper_goal.command.position = width
        gripper_goal.command.max_effort = effort

        self.get_logger().info(
            f"Sending GripperCommand: position={width:.4f} m, effort={effort:.1f} N"
        )
        send_future = await self._gripper_client.send_goal_async(gripper_goal)

        if not send_future.accepted:
            self.get_logger().error("GripperCommand goal rejected.")
            return False

        result_future = await send_future.get_result_async()
        gripper_result = result_future.result
        self.get_logger().info(
            f"GripperCommand done: position={gripper_result.position:.4f}, "
            f"stalled={gripper_result.stalled}, reached_goal={gripper_result.reached_goal}"
        )
        return True

    async def _move_to_named(self, target_name: str, p: _GraspParams) -> bool:
        """Plan and execute arm motion to a named SRDF target. Returns True on success."""
        try:
            req = _named_target_request(
                ARM_GROUP,
                target_name,
                p.plan_time,
                p.num_attempts,
                p.vel_scale,
                p.acc_scale,
                planning_frame=self.get_parameter("planning_frame").value,
            )
        except ValueError as exc:
            self.get_logger().error(str(exc))
            return False
        return await self._execute_move_request(req, target_name)

    async def _move_to_pose(
        self, pose_stamped: PoseStamped, label: str, p: _GraspParams
    ) -> bool:
        """
        Plan and execute arm motion so EE_LINK reaches *pose_stamped*.

        Pose-targeted counterpart to ``_move_to_named``; shares the same
        MoveGroup send/wait plumbing via ``_execute_move_request``.
        """
        req = _pose_target_request(
            ARM_GROUP,
            pose_stamped,
            p.plan_time,
            p.num_attempts,
            p.vel_scale,
            p.acc_scale,
            include_orientation=p.pose_use_orientation,
            logger=self.get_logger(),
        )
        return await self._execute_move_request(req, label)

    # ------------------------------------------------------------------
    # Preset grasp sequence
    # ------------------------------------------------------------------

    async def _run_preset_grasp(self, goal_handle, result, p: _GraspParams):
        """
        Legacy preset grasp sequence (speed-optimised SRDF named targets).

        approach? -> pre_grasp -> open gripper -> grasp -> close gripper ->
        retreat? -> park.
        """
        # Step 1: move to approach. SKIPPED when t_approach is empty (default) —
        # the old "ready" approach was a redundant backward swing.
        if p.t_approach:
            self._publish_stage(goal_handle, "moving_to_approach")
            if not await self._move_to_named(p.t_approach, p):
                await self._abort_and_retreat(goal_handle, result, p)
                return result

        # Step 2: move to pre-grasp
        self._publish_stage(goal_handle, "moving_to_pre_grasp")
        if not await self._move_to_named(p.t_pre_grasp, p):
            await self._abort_and_retreat(goal_handle, result, p)
            return result

        # Step 3: open gripper
        self._publish_stage(goal_handle, "opening_gripper")
        await self._command_gripper(p.open_width, p.max_effort)
        time.sleep(p.dwell_open)

        # Step 4: move to grasp
        self._publish_stage(goal_handle, "moving_to_grasp")
        if not await self._move_to_named(p.t_grasp, p):
            await self._abort_and_retreat(goal_handle, result, p)
            return result

        # Step 5: close gripper
        self._publish_stage(goal_handle, "closing_gripper")
        await self._command_gripper(p.close_width, p.max_effort)
        time.sleep(p.dwell_close)

        # Step 6: retreat. SKIPPED when t_retreat is empty (default) — retreat
        # straight to park (home) instead of swinging through "ready" first.
        if p.t_retreat:
            self._publish_stage(goal_handle, "retreating")
            if not await self._move_to_named(p.t_retreat, p):
                self.get_logger().warn("Retreat failed; attempting park at home.")

        # Step 7: park at home (lifts the grasped sock up)
        self._publish_stage(goal_handle, "parking")
        await self._move_to_named(p.t_park, p)

        self._publish_stage(goal_handle, "done")
        result.success = True
        result.message = "Grasp sequence completed successfully."
        goal_handle.succeed()
        self.get_logger().info("GraspObject: SUCCESS")
        return result

    async def _abort_and_retreat(self, goal_handle, result, p: _GraspParams):
        """Publish abort stage, retreat to home, and set the goal as aborted."""
        fb = GraspObject.Feedback()
        fb.stage = "aborting_retreat"
        goal_handle.publish_feedback(fb)
        self.get_logger().warn("GraspObject: plan/execute failed — retreating to home.")
        await self._move_to_named(p.t_park, p)
        result.success = False
        result.message = "Motion failed; retreated to home."
        goal_handle.abort()

    # ------------------------------------------------------------------
    # Phase 7: pose-targeted grasp (modular, separate from the preset path)
    # ------------------------------------------------------------------

    def _resolve_approach_height(self, goal_handle) -> float:
        """Pick the pre-grasp/retreat standoff (m): goal value if >0 else param default."""
        goal_h = float(goal_handle.request.approach_height)
        if goal_h > 0.0:
            return goal_h
        return float(self.get_parameter("pose_grasp.approach_height_m").value)

    @staticmethod
    def _offset_pose_z(pose_stamped: PoseStamped, dz: float) -> PoseStamped:
        """
        Return a copy of *pose_stamped* raised by *dz* in +Z of its own frame.

        Does not mutate the input. Orientation, frame_id, and stamp are preserved.
        """
        out = PoseStamped()
        out.header.frame_id = pose_stamped.header.frame_id
        out.header.stamp = pose_stamped.header.stamp
        out.pose.position.x = pose_stamped.pose.position.x
        out.pose.position.y = pose_stamped.pose.position.y
        out.pose.position.z = pose_stamped.pose.position.z + dz
        out.pose.orientation = pose_stamped.pose.orientation
        return out

    async def _run_pose_grasp(
        self,
        goal_handle,
        result,
        target_pose: PoseStamped,
        approach_height: float,
        p: _GraspParams,
    ):
        """
        Pose-targeted grasp sequence.

        ready (preset) -> pre_grasp (target + approach_height +Z) -> open gripper
        -> reach (target) -> close gripper -> retreat (back to pre_grasp) -> home.

        Position is constrained tightly; orientation is a best-effort top-down-ish
        hint (loose tolerances) because the arm is 4-DOF. Reuses the same gripper
        and MoveGroup plumbing as the preset path.
        """
        pre_grasp_pose = self._offset_pose_z(target_pose, approach_height)
        self.get_logger().info(
            f"Pose grasp: approach_height={approach_height:.3f} m, "
            f"target z={target_pose.pose.position.z:.3f} m -> "
            f"pre-grasp z={pre_grasp_pose.pose.position.z:.3f} m."
        )

        # Step 1: move to approach (preset 'ready' — known-safe starting pose).
        # SKIPPED when t_approach is empty (default, per grasp_poses.yaml), same
        # guard as the preset path (_run_preset_grasp) — unguarded, this named
        # target lookup raises ValueError on "", which _move_to_named turns into
        # a False return, aborting every pose-targeted goal under shipped defaults.
        if p.t_approach:
            self._publish_stage(goal_handle, "moving_to_approach")
            if not await self._move_to_named(p.t_approach, p):
                await self._abort_and_retreat(goal_handle, result, p)
                return result

        # Step 2: pre-grasp (target pose raised by approach_height)
        self._publish_stage(goal_handle, "pre_grasp")
        if not await self._move_to_pose(pre_grasp_pose, "pre_grasp", p):
            await self._abort_and_retreat(goal_handle, result, p)
            return result

        # Step 3: open gripper
        self._publish_stage(goal_handle, "opening_gripper")
        await self._command_gripper(p.open_width, p.max_effort)
        time.sleep(p.dwell_open)

        # Step 4: reach (the target pose itself)
        self._publish_stage(goal_handle, "reach")
        if not await self._move_to_pose(target_pose, "reach", p):
            await self._abort_and_retreat(goal_handle, result, p)
            return result

        # Step 5: close gripper
        self._publish_stage(goal_handle, "close")
        await self._command_gripper(p.close_width, p.max_effort)
        time.sleep(p.dwell_close)

        # Step 6: retreat (back up to the pre-grasp standoff)
        self._publish_stage(goal_handle, "retreat")
        if not await self._move_to_pose(pre_grasp_pose, "retreat", p):
            self.get_logger().warn(
                "Pose-grasp retreat failed; attempting park at home."
            )

        # Step 7: park at home (preset)
        self._publish_stage(goal_handle, "parking")
        await self._move_to_named(p.t_park, p)

        self._publish_stage(goal_handle, "done")
        result.success = True
        result.message = "Pose-targeted grasp sequence completed successfully."
        goal_handle.succeed()
        self.get_logger().info("GraspObject (pose): SUCCESS")
        return result


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(args=None):
    # Imported at call time so bare-env tests can load this module by file
    # path with only the imports above stubbed.
    from jetank_manipulation.node_runner import spin_node

    spin_node(GraspServer, args)


if __name__ == "__main__":
    main()
