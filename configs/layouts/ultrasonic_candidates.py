"""Parametric ultrasonic layout generator strictly anchored to audited Unitree B2 surfaces."""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from sensors.ultrasonic import EchoMode, GroundEchoModel, UltrasonicConfig, UltrasonicSensor


def build_layout_sensors(
    layout_type: str,
    model_name: str,
    h_fov_deg: float,
    v_fov_deg: float,
    roll_deg: float = 0.0,
    mount_z_m: float = 0.03,
    pitch_up_deg: float = 5.0,
    side_spread_deg: float = 15.0,
    rear_spread_deg: float = 20.0,
    min_range_m: float = 0.02,
    max_range_m: float = 3.0,
    sample_period_s: float = 0.050,
    output_delay_s: float = 0.012,
    echo_mode: EchoMode = EchoMode.NEAREST_VALID,
    ground_echo_model: GroundEchoModel = GroundEchoModel.SPECULAR_ANGLE_GATED,
    use_waist_cleared_x: bool = True,
    num_rays: int = 169,
    layered_z_mode: str = "auto",
    front_center_pitch_deg: Optional[float] = None,
    rear_center_pitch_deg: Optional[float] = None,
    front_cheek_pitch_deg: Optional[float] = None,
    waist_pitch_deg: Optional[float] = None,
) -> List[UltrasonicSensor]:
    """Build candidate ultrasonic layout on audited B2 side/rear panels (NEVER belly).

    Audited B2 surfaces (configs/robots/unitree_b2.yaml):
      - Left/Right side panels: y = ±0.1489 m, x in [-0.22, +0.22], z in [-0.06, +0.08]
      - Rear tail panel:        x = -0.4234 m, y in [-0.055, +0.055], z in [-0.06, +0.08]
      - Side-rear corner:       x = -0.22 m,   y = ±0.1489 m
    """
    y_side = 0.160  # 0.1489m outer panel + ~11mm transducer face protrusion (avoids zero-distance mesh boundary)
    x_rear = -0.435  # -0.4234m rear tail + ~11mm transducer face protrusion
    z = float(np.clip(mount_z_m, -0.06, 0.08))

    specs = []  # (id, xyz, yaw_deg, pitch_up_deg)

    if layout_type == "4_1L1R2B":
        # 1 Left mid-waist, 1 Right mid-waist, 2 Rear
        x_mid = -0.05 if use_waist_cleared_x else 0.0
        specs.append(("L1", [x_mid, y_side, z], 90.0, pitch_up_deg))
        specs.append(("R1", [x_mid, -y_side, z], -90.0, pitch_up_deg))
        specs.append(("B1_L", [x_rear, 0.045, z], 180.0 - rear_spread_deg, pitch_up_deg))
        specs.append(("B2_R", [x_rear, -0.045, z], 180.0 + rear_spread_deg, pitch_up_deg))

    elif layout_type == "6_2L2R2B":
        # 2 Left (front-waist, rear-waist), 2 Right, 2 Rear
        xs = [-0.20, 0.05] if use_waist_cleared_x else [-0.18, 0.16]
        specs.append(("L1_rear", [xs[0], y_side, z], 90.0 + side_spread_deg, pitch_up_deg))
        specs.append(("L2_fwd", [xs[1], y_side, z], 90.0 - side_spread_deg, pitch_up_deg))
        specs.append(("R1_rear", [xs[0], -y_side, z], -90.0 - side_spread_deg, pitch_up_deg))
        specs.append(("R2_fwd", [xs[1], -y_side, z], -90.0 + side_spread_deg, pitch_up_deg))
        specs.append(("B1_L", [x_rear, 0.045, z], 180.0 - rear_spread_deg, pitch_up_deg))
        specs.append(("B2_R", [x_rear, -0.045, z], 180.0 + rear_spread_deg, pitch_up_deg))

    elif layout_type == "6_corner_hybrid":
        # 2 Left (mid-fwd + rear-corner angled 130°), 2 Right, 2 Rear
        specs.append(("L1_corner", [-0.22, y_side, z], 130.0, pitch_up_deg))
        specs.append(("L2_fwd", [0.06, y_side, z], 80.0, pitch_up_deg))
        specs.append(("R1_corner", [-0.22, -y_side, z], -130.0, pitch_up_deg))
        specs.append(("R2_fwd", [0.06, -y_side, z], -80.0, pitch_up_deg))
        specs.append(("B1_L", [x_rear, 0.045, z], 180.0 - rear_spread_deg * 0.7, pitch_up_deg))
        specs.append(("B2_R", [x_rear, -0.045, z], 180.0 + rear_spread_deg * 0.7, pitch_up_deg))

    elif layout_type == "8_3L3R2B":
        xs = [-0.21, -0.06, 0.07] if use_waist_cleared_x else [-0.20, 0.0, 0.18]
        yaws_l = [90.0 + side_spread_deg * 1.4, 90.0, 90.0 - side_spread_deg]
        for k, (xk, yl) in enumerate(zip(xs, yaws_l)):
            specs.append((f"L{k+1}", [xk, y_side, z], yl, pitch_up_deg))
            specs.append((f"R{k+1}", [xk, -y_side, z], -yl, pitch_up_deg))
        specs.append(("B1_L", [x_rear, 0.045, z], 180.0 - rear_spread_deg, pitch_up_deg))
        specs.append(("B2_R", [x_rear, -0.045, z], 180.0 + rear_spread_deg, pitch_up_deg))

    elif layout_type == "10_4L4R2B":
        xs = [-0.22, -0.11, -0.01, 0.08] if use_waist_cleared_x else [-0.21, -0.07, 0.07, 0.20]
        yaws_l = [90.0 + side_spread_deg * 1.6, 95.0, 85.0, 90.0 - side_spread_deg * 1.2]
        for k, (xk, yl) in enumerate(zip(xs, yaws_l)):
            specs.append((f"L{k+1}", [xk, y_side, z], yl, pitch_up_deg))
            specs.append((f"R{k+1}", [xk, -y_side, z], -yl, pitch_up_deg))
        specs.append(("B1_L", [x_rear, 0.045, z], 180.0 - rear_spread_deg, pitch_up_deg))
        specs.append(("B2_R", [x_rear, -0.045, z], 180.0 + rear_spread_deg, pitch_up_deg))

    elif layout_type == "6_front_rear_pillar":
        # 2 Front-cheek diagonal (targeting M1 front pillar wedges [55,67]/[293,305] deg) + 2 mid-waist + 2 rear
        specs.append(("F1_L_pillar", [0.42, 0.140, z], 58.0, pitch_up_deg))
        specs.append(("F2_R_pillar", [0.42, -0.140, z], -58.0, pitch_up_deg))
        specs.append(("L1_mid", [-0.10, y_side, z], 95.0, pitch_up_deg))
        specs.append(("R1_mid", [-0.10, -y_side, z], -95.0, pitch_up_deg))
        specs.append(("B1_L", [x_rear, 0.045, z], 180.0 - rear_spread_deg, pitch_up_deg))
        specs.append(("B2_R", [x_rear, -0.045, z], 180.0 + rear_spread_deg, pitch_up_deg))

    elif layout_type == "8_pillar_targeted":
        # 2 Front-cheek diagonal + 4 Waist (elbow-safe x_fwd=-0.03 when z<0) + 2 Rear
        x_fwd = -0.03 if z < 0.0 else 0.05
        specs.append(("F1_L_pillar", [0.42, 0.140, z], 58.0, pitch_up_deg))
        specs.append(("F2_R_pillar", [0.42, -0.140, z], -58.0, pitch_up_deg))
        specs.append(("L1_rear", [-0.20, y_side, z], 90.0 + side_spread_deg, pitch_up_deg))
        specs.append(("L2_fwd", [x_fwd, y_side, z], 84.0, pitch_up_deg))
        specs.append(("R1_rear", [-0.20, -y_side, z], -90.0 - side_spread_deg, pitch_up_deg))
        specs.append(("R2_fwd", [x_fwd, -y_side, z], -84.0, pitch_up_deg))
        specs.append(("B1_L", [x_rear, 0.045, z], 180.0 - rear_spread_deg, pitch_up_deg))
        specs.append(("B2_R", [x_rear, -0.045, z], 180.0 + rear_spread_deg, pitch_up_deg))

    elif layout_type in ("scheme_a_8_omni", "scheme_b_8_f1_omni", "scheme_b_9_omni", "scheme_b2_9_sym", "scheme_c_10_omni"):
        # Omnidirectional anti-glass + pillar-eliminating layouts (M2 Frozen Spec & Revised Section 4).
        # Under layered_z_mode=="auto", rear-cheek (±148 deg) rises to rear deck rim z=+0.088 m (verified 0.0000
        # self-hit across 169 rays x all 24 frames of walk_forward & roll_pitch_sway).
        if layered_z_mode == "uniform":
            z_front = z_fc = z_waist = z_rc = z_rb_ctr = z_rb_pair = z
        elif layered_z_mode == "lie_safe":
            z_front, z_fc, z_waist = z, z, max(0.0, z)
            z_rc = 0.095 if pitch_up_deg < 0.0 else max(0.05, z)
            z_rb_ctr = max(0.0, z)
            z_rb_pair = max(0.02, z)
        else:  # "auto": 0.00% dynamic self-hit across all 9 locomotion/sway motions
            z_front, z_fc, z_waist = z, z, z
            z_rc = 0.088 if pitch_up_deg < 0.0 else max(0.03, z)
            z_rb_ctr = z
            z_rb_pair = max(0.0, z)

        fc_pit = (10.0 if layout_type == "scheme_b_8_f1_omni" else pitch_up_deg) if front_center_pitch_deg is None else float(front_center_pitch_deg)
        rb_pit = (0.0 if layout_type == "scheme_b_8_f1_omni" else pitch_up_deg) if rear_center_pitch_deg is None else float(rear_center_pitch_deg)

        if layout_type == "scheme_b_8_f1_omni" and layered_z_mode == "auto":
            # Verified flush body-hugging hardware mounts on audited B2 shell:
            #   - F_C:     front chin [+0.435, 0.000, -0.060], yaw=0°, pitch=+10° (gap 1.12 cm)
            #   - FC1/FC2: upper head side bezel below Helios tray [+0.400, ±0.081, +0.078], yaw=±52°, pitch=-10° (gap 1.26 cm)
            #   - W1/W2:   flat vertical mid-waist [-0.030, ±0.158, 0.000], yaw=±90°, pitch=-10° (gap 1.06 cm, leg clearance 4.4 cm)
            #   - RC1/RC2: rear upper tail bracket [-0.435, ±0.055, +0.088], yaw=±148°, pitch=-5° (+23 mm above T5 ToF)
            #   - RB_C:    lower rear tail chin [-0.427, 0.000, -0.060], yaw=180°, pitch=0° (gap 1.16 cm)
            fc_side_pit = -10.0 if front_cheek_pitch_deg is None else float(front_cheek_pitch_deg)
            w_pit = -10.0 if waist_pitch_deg is None else float(waist_pitch_deg)
            specs.append(("F_C_front", [0.435, 0.0, z_front], 0.0, fc_pit))
            specs.append(("FC1_L_pillar", [0.400, 0.081, 0.078], 52.0, fc_side_pit))
            specs.append(("FC2_R_pillar", [0.400, -0.081, 0.078], -52.0, fc_side_pit))
            specs.append(("W1_L_mid", [-0.030, 0.158, 0.000], 90.0, w_pit))
            specs.append(("W2_R_mid", [-0.030, -0.158, 0.000], -90.0, w_pit))
            specs.append(("RC1_L_pillar", [x_rear, 0.055, z_rc], 148.0, pitch_up_deg))
            specs.append(("RC2_R_pillar", [x_rear, -0.055, z_rc], -148.0, pitch_up_deg))
            specs.append(("RB_C_rear", [-0.427, 0.0, z_rb_ctr], 180.0, rb_pit))
        else:
            if layout_type in ("scheme_b_8_f1_omni", "scheme_b2_9_sym"):
                specs.append(("F_C_front", [0.435, 0.0, z_front], 0.0, fc_pit))
            else:
                specs.append(("F1_L_front", [0.435, 0.045, z_front], 15.0, fc_pit))
                specs.append(("F2_R_front", [0.435, -0.045, z_front], -15.0, fc_pit))

            specs.append(("FC1_L_pillar", [0.420, 0.140, z_fc], 58.0, pitch_up_deg))
            specs.append(("FC2_R_pillar", [0.420, -0.140, z_fc], -58.0, pitch_up_deg))
            specs.append(("W1_L_mid", [-0.030, y_side, z_waist], 90.0, pitch_up_deg))
            specs.append(("W2_R_mid", [-0.030, -y_side, z_waist], -90.0, pitch_up_deg))
            specs.append(("RC1_L_pillar", [x_rear, 0.055, z_rc], 148.0, pitch_up_deg))
            specs.append(("RC2_R_pillar", [x_rear, -0.055, z_rc], -148.0, pitch_up_deg))

            if layout_type in ("scheme_b_8_f1_omni", "scheme_b_9_omni"):
                specs.append(("RB_C_rear", [x_rear, 0.0, z_rb_ctr], 180.0, rb_pit))
            elif layout_type in ("scheme_b2_9_sym", "scheme_c_10_omni"):
                specs.append(("RB1_L_rear", [x_rear, 0.025, z_rb_pair], 180.0, rb_pit))
                specs.append(("RB2_R_rear", [x_rear, -0.025, z_rb_pair], 180.0, rb_pit))

    else:
        raise ValueError(f"Unknown layout_type: {layout_type}")

    sensors = []
    for sid, xyz, yaw, pit in specs:
        cfg = UltrasonicConfig(
            sensor_id=sid,
            model_name=model_name,
            mount_xyz_m=np.asarray(xyz, dtype=np.float64),
            yaw_deg=yaw,
            pitch_up_deg=pit,
            roll_deg=roll_deg,
            h_fov_deg=h_fov_deg,
            v_fov_deg=v_fov_deg,
            min_range_m=min_range_m,
            max_range_m=max_range_m,
            sample_period_s=sample_period_s,
            output_delay_s=output_delay_s,
            echo_mode=echo_mode,
            ground_echo_model=ground_echo_model,
            num_rays=num_rays,
        )
        sensors.append(UltrasonicSensor(cfg))
    return sensors
