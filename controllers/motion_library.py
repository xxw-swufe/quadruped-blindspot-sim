"""Analytical kinematic gait & posture generator for Unitree B2 (all 10 Task 3 motions).

IMPORTANT TRANSPARENCY NOTE:
  Every trajectory returned by this module explicitly carries
  `motion_source_tag = "GEOMETRIC_APPROX"` (legal joint-space kinematics/gaits clipped
  to official b2.xml limits), NOT a closed-loop RL/MPC dynamic locomotion controller.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

# Official Unitree B2 dimensions & joint limits from b2.xml
HIP_X = 0.3285
HIP_Y_BASE = 0.072
HIP_OFFSET_Y = 0.11973
L_THIGH = 0.35
L_CALF = 0.35
FOOT_RADIUS = 0.032

JNT_HIP_MIN, JNT_HIP_MAX = -0.87, 0.87
JNT_THIGH_MIN, JNT_THIGH_MAX = -0.94, 4.69
JNT_CALF_MIN, JNT_CALF_MAX = -2.82, -0.43

LEG_SIGN_X = {"FL": 1.0, "FR": 1.0, "RL": -1.0, "RR": -1.0}
LEG_SIGN_Y = {"FL": 1.0, "FR": -1.0, "RL": 1.0, "RR": -1.0}
LEG_ORDER = ("FL", "FR", "RL", "RR")


@dataclass
class MotionFrame:
    t_s: float
    base_pos_world: np.ndarray      # (3,)
    base_quat_wxyz: np.ndarray      # (4,)
    leg_joints_12: np.ndarray       # (12,) FL, FR, RL, RR
    motion_name: str
    source_tag: str = "GEOMETRIC_APPROX"


def solve_b2_leg_ik(leg_name: str, foot_rel_hip_xyz: np.ndarray) -> Tuple[float, float, float]:
    """Exact 3-DoF analytical IK for one B2 leg relative to its hip_joint origin.

    Args:
      leg_name: FL | FR | RL | RR
      foot_rel_hip_xyz: [dx, dy, dz] foot sphere center relative to hip_joint in base_link
    """
    sy = LEG_SIGN_Y[leg_name]
    dx, dy, dz = float(foot_rel_hip_xyz[0]), float(foot_rel_hip_xyz[1]), float(foot_rel_hip_xyz[2])

    # Lateral hip abduction/adduction in Y-Z plane (with thigh offset sy * HIP_OFFSET_Y)
    d_yz = float(np.hypot(dy, dz))
    d_yz = max(d_yz, HIP_OFFSET_Y + 0.05)
    l_eff_z = -float(np.sqrt(max(1e-6, d_yz * d_yz - HIP_OFFSET_Y * HIP_OFFSET_Y)))

    # Angle of foot in YZ plane: y = -l_eff_z*sin(q_hip) + sy*HIP_OFFSET_Y*cos(q_hip)
    # Using atan2 rotation decomposition:
    phi_target = np.arctan2(dy, -dz)
    phi_offset = np.arctan2(sy * HIP_OFFSET_Y, -l_eff_z)
    q_hip = float(np.clip(phi_target - phi_offset, JNT_HIP_MIN, JNT_HIP_MAX))

    # Sagittal planar 2-link IK in (dx, l_eff_z), with backward-bending knee (q_calf < 0, q_thigh > 0)
    r2 = dx * dx + l_eff_z * l_eff_z
    r = float(np.clip(np.sqrt(r2), 0.12, L_THIGH + L_CALF - 1e-4))
    cos_knee = np.clip((r * r - L_THIGH * L_THIGH - L_CALF * L_CALF) / (2.0 * L_THIGH * L_CALF), -1.0, 1.0)
    q_calf = float(-np.arccos(cos_knee))  # negative knee bend per b2.xml

    # Solve q_thigh given x = -L2*sin(q2) - L3*sin(q2+q3), z = -L2*cos(q2) - L3*cos(q2+q3)
    # Notice: -x = L2*sin(q2) + L3*sin(q2+q3), -z = L2*cos(q2) + L3*cos(q2+q3)
    # Vector angle from -Z toward -X is atan2(-dx, -l_eff_z)
    alpha = np.arctan2(-dx, -l_eff_z)
    k1 = L_THIGH + L_CALF * np.cos(q_calf)
    k2 = L_CALF * np.sin(q_calf)  # negative since q_calf < 0
    q_thigh = float(alpha - np.arctan2(k2, k1))

    q_hip = float(np.clip(q_hip, JNT_HIP_MIN, JNT_HIP_MAX))
    q_thigh = float(np.clip(q_thigh, JNT_THIGH_MIN, JNT_THIGH_MAX))
    q_calf = float(np.clip(q_calf, JNT_CALF_MIN, JNT_CALF_MAX))
    return q_hip, q_thigh, q_calf


def _trot_foot_offset(phase: float, step_x: float, step_y: float, step_z: float) -> np.ndarray:
    """Smooth cycloidal swing / linear stance foot offset around nominal standing point."""
    p = phase % 1.0
    if p < 0.5:
        # Stance phase: foot on ground moving from +0.5*step to -0.5*step
        s = p / 0.5  # 0..1
        ox = (0.5 - s) * step_x
        oy = (0.5 - s) * step_y
        oz = 0.0
    else:
        # Swing phase: foot lifts and moves from -0.5*step to +0.5*step
        s = (p - 0.5) / 0.5  # 0..1
        ox = (-0.5 + 0.5 * (1.0 - np.cos(np.pi * s))) * step_x
        oy = (-0.5 + 0.5 * (1.0 - np.cos(np.pi * s))) * step_y
        oz = step_z * np.sin(np.pi * s)
    return np.array([ox, oy, oz], dtype=np.float64)


def generate_motion_library(
    n_cycle_frames: int = 24,
    cycle_period_s: float = 0.60,
    nom_stand_h: float = 0.5807,
    q_stand_leg: Tuple[float, float, float] = (0.0, 0.67, -1.34),
) -> Dict[str, List[MotionFrame]]:
    """Generate all 10 required B2 postures and gaits for Task 3."""
    motions: Dict[str, List[MotionFrame]] = {}
    nom_foot_z_rel_hip = -(nom_stand_h - FOOT_RADIUS)  # e.g. -0.5487 or -0.4683

    def build_trot(
        name: str,
        step_x_by_leg: Dict[str, float],
        step_y_by_leg: Dict[str, float],
        step_z: float = 0.11,
        base_h: float = nom_stand_h,
    ) -> List[MotionFrame]:
        frames = []
        # Diagonal trot phases: FL & RR = 0, FR & RL = 0.5
        phase_off = {"FL": 0.0, "FR": 0.5, "RL": 0.5, "RR": 0.0}
        for i in range(n_cycle_frames):
            ph = i / n_cycle_frames
            q12 = []
            for leg in LEG_ORDER:
                sy = LEG_SIGN_Y[leg]
                off = _trot_foot_offset(ph + phase_off[leg], step_x_by_leg[leg], step_y_by_leg[leg], step_z)
                foot_rel_hip = np.array([0.0, sy * HIP_OFFSET_Y, -(base_h - FOOT_RADIUS)]) + off
                q12.extend(solve_b2_leg_ik(leg, foot_rel_hip))
            frames.append(
                MotionFrame(
                    t_s=i * (cycle_period_s / n_cycle_frames),
                    base_pos_world=np.array([0.0, 0.0, base_h]),
                    base_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
                    leg_joints_12=np.asarray(q12, dtype=np.float64),
                    motion_name=name,
                    source_tag="GEOMETRIC_APPROX",
                )
            )
        return frames

    # 1. Normal standing
    motions["normal_standing"] = [
        MotionFrame(
            t_s=0.0,
            base_pos_world=np.array([0.0, 0.0, nom_stand_h]),
            base_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
            leg_joints_12=np.array(list(q_stand_leg) * 4, dtype=np.float64),
            motion_name="normal_standing",
        )
    ]

    # 2. Low-posture standing
    motions["low_standing"] = [
        MotionFrame(
            t_s=0.0,
            base_pos_world=np.array([0.0, 0.0, 0.3950]),
            base_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
            leg_joints_12=np.array([0.0, 0.98, -2.05] * 4, dtype=np.float64),
            motion_name="low_standing",
        )
    ]

    # 3. Forward trot
    motions["walk_forward"] = build_trot(
        "walk_forward",
        step_x_by_leg={l: 0.24 for l in LEG_ORDER},
        step_y_by_leg={l: 0.0 for l in LEG_ORDER},
        step_z=0.11,
    )

    # 4. Backward trot
    motions["walk_backward"] = build_trot(
        "walk_backward",
        step_x_by_leg={l: -0.22 for l in LEG_ORDER},
        step_y_by_leg={l: 0.0 for l in LEG_ORDER},
        step_z=0.11,
    )

    # 5. Strafe left (+Y)
    motions["strafe_left"] = build_trot(
        "strafe_left",
        step_x_by_leg={l: 0.0 for l in LEG_ORDER},
        step_y_by_leg={l: 0.16 for l in LEG_ORDER},
        step_z=0.10,
    )

    # 6. Strafe right (-Y)
    motions["strafe_right"] = build_trot(
        "strafe_right",
        step_x_by_leg={l: 0.0 for l in LEG_ORDER},
        step_y_by_leg={l: -0.16 for l in LEG_ORDER},
        step_z=0.10,
    )

    # 7. Turn in place (CCW yaw -> front feet move +Y, rear feet -Y, left feet -X, right feet +X)
    motions["turn_in_place"] = build_trot(
        "turn_in_place",
        step_x_by_leg={"FL": -0.12, "FR": 0.12, "RL": -0.12, "RR": 0.12},
        step_y_by_leg={"FL": 0.14, "FR": 0.14, "RL": -0.14, "RR": -0.14},
        step_z=0.10,
    )

    # 8. Left & right turning arc (half cycle left curve, half cycle right curve)
    arc_left = build_trot(
        "turn_arc_left_right",
        step_x_by_leg={"FL": 0.14, "FR": 0.24, "RL": 0.14, "RR": 0.24},
        step_y_by_leg={"FL": 0.08, "FR": 0.08, "RL": -0.06, "RR": -0.06},
        step_z=0.10,
    )
    arc_right = build_trot(
        "turn_arc_left_right",
        step_x_by_leg={"FL": 0.24, "FR": 0.14, "RL": 0.24, "RR": 0.14},
        step_y_by_leg={"FL": -0.08, "FR": -0.08, "RL": 0.06, "RR": 0.06},
        step_z=0.10,
    )
    for k, fr in enumerate(arc_right):
        fr.t_s = (n_cycle_frames + k) * (cycle_period_s / n_cycle_frames)
    motions["turn_arc_left_right"] = arc_left + arc_right

    # 9. Lie down and stand up transition (compute exact foot z so feet never penetrate ground)
    lie_frames = []
    q_stand = np.array(list(q_stand_leg) * 4, dtype=np.float64)
    q_lie = np.array([0.0, 1.35, -2.78] * 4)
    for i in range(n_cycle_frames):
        # 0 -> 1 -> 0 smooth cosine
        alpha = 0.5 * (1.0 - np.cos(2.0 * np.pi * i / n_cycle_frames))
        q12 = (1.0 - alpha) * q_stand + alpha * q_lie
        # Exact FK foot z relative to base_link for q_thigh=q12[1], q_calf=q12[2]
        z_foot_rel = -L_THIGH * np.cos(q12[1]) - L_CALF * np.cos(q12[1] + q12[2])
        h = float(-z_foot_rel + FOOT_RADIUS)
        lie_frames.append(
            MotionFrame(
                t_s=i * (2.0 / n_cycle_frames),
                base_pos_world=np.array([0.0, 0.0, h]),
                base_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
                leg_joints_12=q12,
                motion_name="lie_down_and_stand_up",
            )
        )
    motions["lie_down_and_stand_up"] = lie_frames

    # 10. Base roll and pitch sway (feet fixed on world floor while base tilts ±10 deg roll/pitch)
    sway_frames = []
    foot_world_nom = {
        leg: np.array([LEG_SIGN_X[leg] * HIP_X, LEG_SIGN_Y[leg] * (HIP_Y_BASE + HIP_OFFSET_Y), FOOT_RADIUS])
        for leg in LEG_ORDER
    }
    hip_local = {
        leg: np.array([LEG_SIGN_X[leg] * HIP_X, LEG_SIGN_Y[leg] * HIP_Y_BASE, 0.0])
        for leg in LEG_ORDER
    }
    for i in range(n_cycle_frames):
        ph = 2.0 * np.pi * i / n_cycle_frames
        roll_deg = 10.0 * np.sin(ph)
        pitch_deg = 10.0 * np.cos(ph)
        rot = Rotation.from_euler("xy", [roll_deg, pitch_deg], degrees=True)
        R = rot.as_matrix()
        q_xyzw = rot.as_quat()
        q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
        base_pos = np.array([0.0, 0.0, nom_stand_h - 0.03])
        q12 = []
        for leg in LEG_ORDER:
            # foot relative to hip in base_link frame
            foot_base = R.T @ (foot_world_nom[leg] - base_pos)
            foot_rel_hip = foot_base - hip_local[leg]
            q12.extend(solve_b2_leg_ik(leg, foot_rel_hip))
        sway_frames.append(
            MotionFrame(
                t_s=i * (1.2 / n_cycle_frames),
                base_pos_world=base_pos,
                base_quat_wxyz=q_wxyz,
                leg_joints_12=np.asarray(q12, dtype=np.float64),
                motion_name="roll_pitch_sway",
            )
        )
    motions["roll_pitch_sway"] = sway_frames

    return motions
