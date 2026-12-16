"""Stage-2 Isaac Sim 5.1.0 Verification & USD Scene Export Script (Aligned to M1-M4 Baseline).

Run with the local Isaac Sim 5.1.0 Python environment (DO NOT modify /home/w/isaacsim):
    /home/w/isaacsim/python.sh visualization/isaac_sim_verify.py --headless
    /home/w/isaacsim/python.sh visualization/isaac_sim_verify.py   # interactive GUI

Verifies:
  1. Official Unitree B2 URDF import + calibrated 620-815mm stance (`base_z = 0.5003 m`, `q_leg = [0, 0.838, -1.676]`).
  2. Extended 4-pillar Helios 5515 guard pillars (optical origin `z_world = 0.7058 m`) in USD stage.
  3. PhysX raycast cross-check of Helios 5515 blind shadow, front-left pillar wedge,
     Frozen 8x flush `scheme_b_8_f1_omni` (`F_C +10°`, `FC [0.400,±0.081,+0.078]/±52°/-10°`, `W [-0.030,±0.158,0.0]/-10°` `h=0.30m @ CropBox+20cm -> <0.430m`, `RC1 z=+0.088m`, `RB_C x=-0.427m/0°` rear 22cm).
  4. Saves USD (`results/b2_nearfield_stage2.usd`) & JSON (`results/m4_isaac_sim_stage2_verify.json`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-2 Isaac Sim 5.1.0 verification for locked M1-M4 B2 baseline.")
    parser.add_argument("--headless", action="store_true", help="Run Isaac Sim headless and exit after verification.")
    parser.add_argument("--save-usd", action="store_true", default=True, help="Export USD scene to results/.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"headless": bool(args.headless), "width": 1280, "height": 720})

    try:
        import carb
        import numpy as np
        import omni.kit.commands
        import omni.physx
        import omni.timeline
        import omni.usd
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
        from isaacsim.core.utils.extensions import enable_extension
        from isaacsim.core.version import get_version

        enable_extension("isaacsim.asset.importer.urdf")
        simulation_app.update()

        version_tuple = get_version()
        stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")

        ground = UsdGeom.Cube.Define(stage, "/World/GroundPlane")
        ground.GetSizeAttr().Set(1.0)
        gxf = UsdGeom.Xformable(ground)
        gxf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.05))
        gxf.AddScaleOp().Set(Gf.Vec3f(20.0, 20.0, 0.10))
        UsdPhysics.CollisionAPI.Apply(ground.GetPrim())

        urdf_path = ROOT / "assets/unitree_ros/robots/b2_description/urdf/b2_description.urdf"
        status, import_config = omni.kit.commands.execute("URDFCreateImportConfig")
        import_config.fix_base = True
        import_config.merge_fixed_joints = False
        import_config.convex_decomp = False
        import_config.import_inertia_tensor = True
        import_config.make_default_prim = False
        import_config.create_physics_scene = False

        ok, prim_path = omni.kit.commands.execute(
            "URDFParseAndImportFile",
            urdf_path=str(urdf_path),
            import_config=import_config,
        )
        if not ok or not prim_path:
            raise RuntimeError(f"Failed to import official B2 URDF: {urdf_path}")

        # Elevate B2 base_link to calibrated real-robot height `base_z = 0.5003 m`
        standing_z = 0.5003
        b2_prim = stage.GetPrimAtPath(prim_path)
        xform = UsdGeom.Xformable(b2_prim)
        xform.ClearXformOpOrder()
        xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, standing_z))

        # Apply calibrated joint targets + initial state AND remove stock lidar collider wrapping 5515 origin
        joint_targets_deg = {"hip": 0.0, "thigh": float(np.rad2deg(0.838)), "calf": float(np.rad2deg(-1.676))}
        joints_configured = 0
        lidar_dummy = stage.GetPrimAtPath(f"{prim_path}/lidar_link")
        if lidar_dummy:
            lidar_dummy.SetActive(False)
        for p in stage.Traverse():
            p_str = str(p.GetPath())
            if not p_str.startswith(prim_path):
                continue
            if "lidar_link" in p_str and p.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Set(False)
            pname = p.GetName().lower()
            for key_j, ang_deg in joint_targets_deg.items():
                if pname.endswith(f"_{key_j}_joint"):
                    p.CreateAttribute("state:angular:physics:position", Sdf.ValueTypeNames.Float).Set(ang_deg)
                    drv = UsdPhysics.DriveAPI.Get(p, "angular")
                    if drv:
                        drv.GetTargetPositionAttr().Set(ang_deg)
                        drv.GetStiffnessAttr().Set(10000.0)
                        drv.GetDampingAttr().Set(500.0)
                        joints_configured += 1

        # Add measured_620_815 extended 4-pillar cage pillars + rear double-layer stepped bracket in World coords
        cage_specs = [
            ("/World/B2Cage_FL", (0.34218 + 0.044, 0.080, standing_z + 0.210), (0.016, 0.016, 0.14)),
            ("/World/B2Cage_FR", (0.34218 + 0.044, -0.080, standing_z + 0.210), (0.016, 0.016, 0.14)),
            ("/World/B2Cage_RL", (0.34218 - 0.068, 0.042, standing_z + 0.210), (0.016, 0.016, 0.14)),
            ("/World/B2Cage_RR", (0.34218 - 0.068, -0.042, standing_z + 0.210), (0.016, 0.016, 0.14)),
            ("/World/RearBracket_DeckPlate", (-0.407, 0.0, standing_z + 0.0705), (0.042, 0.124, 0.004)),
            ("/World/RearBracket_RiserL", (-0.412, 0.048, standing_z + 0.077), (0.024, 0.0036, 0.011)),
            ("/World/RearBracket_RiserR", (-0.412, -0.048, standing_z + 0.077), (0.024, 0.0036, 0.011)),
            ("/World/RearBracket_UpperShelf", (-0.414, 0.0, standing_z + 0.0825), (0.024, 0.120, 0.004)),
            ("/World/RearBracket_TofTieL", (-0.422, 0.055, standing_z + 0.068), (0.018, 0.018, 0.005)),
            ("/World/RearBracket_TofTieR", (-0.422, -0.055, standing_z + 0.068), (0.018, 0.018, 0.005)),
        ]
        for cpath, cpos, csize in cage_specs:
            cc = UsdGeom.Cube.Define(stage, cpath)
            cc.GetSizeAttr().Set(1.0)
            cxf = UsdGeom.Xformable(cc)
            cxf.AddTranslateOp().Set(Gf.Vec3d(*cpos))
            cxf.AddScaleOp().Set(Gf.Vec3f(*csize))
            cc.GetDisplayColorAttr().Set([Gf.Vec3f(0.15, 0.15, 0.18)])
            UsdPhysics.CollisionAPI.Apply(cc.GetPrim())

        # Spawn M1-M4 matched obstacles:
        obstacles_spec = [
            ("/World/ObsFrontBox", (1.20, 0.0, 0.35), (0.40, 0.50, 0.70), (0.45, 0.48, 0.50), True),
            ("/World/ObsRearLow22cm", (-1.15, 0.0, 0.11), (0.24, 0.60, 0.22), (0.85, 0.35, 0.25), True),
            ("/World/ObsSideLow30cmCB20", (0.0, 0.315 + 0.20 + 0.05, 0.15), (0.50, 0.10, 0.30), (0.25, 0.75, 0.35), True),
            ("/World/GlassWallLeft", (0.20, 0.72, 0.60), (2.60, 0.02, 1.20), (0.0, 0.75, 0.85), False),
        ]
        for path, pos, size_xyz, rgb, has_collider in obstacles_spec:
            cube = UsdGeom.Cube.Define(stage, path)
            cube.GetSizeAttr().Set(1.0)
            xf = UsdGeom.Xformable(cube)
            xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
            xf.AddScaleOp().Set(Gf.Vec3f(*size_xyz))
            cube.GetDisplayColorAttr().Set([Gf.Vec3f(*rgb)])
            if has_collider:
                UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

        timeline = omni.timeline.get_timeline_interface()
        timeline.play()
        for _ in range(30):
            simulation_app.update()

        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        b2_bbox = bbox_cache.ComputeWorldBound(b2_prim).ComputeAlignedRange()
        bmin = list(b2_bbox.GetMin())
        bmax = list(b2_bbox.GetMax())

        sq = omni.physx.get_physx_scene_query_interface()
        # 1) Helios 5515 calibrated origin (0.34218, 0.0, 0.7058 m) front, rear & FL-pillar check
        h_origin = carb.Float3(0.34218, 0.0, standing_z + 0.2055)
        ang_f = np.deg2rad(-20.0)
        hit_front = sq.raycast_closest(h_origin, carb.Float3(float(np.cos(ang_f)), 0.0, float(np.sin(ang_f))), 5.0)
        ang_r = np.deg2rad(-35.0)
        hit_5515_rear_steep = sq.raycast_closest(h_origin, carb.Float3(-float(np.cos(ang_r)), 0.0, float(np.sin(ang_r))), 5.0)
        az_fl = np.deg2rad(61.3)
        hit_fl_pillar = sq.raycast_closest(h_origin, carb.Float3(float(np.cos(az_fl)), float(np.sin(az_fl)), 0.0), 5.0)

        # 2) Frozen 8x scheme_b_8_f1_omni checks (flush body-hugging mounts):
        #    - RB_C (p=0 deg) from x=-0.427, z=0.4403m -> hits ObsRearLow22cm (-16 deg down ray hits h=0.22m box!)
        rb_origin = carb.Float3(-0.427, 0.0, standing_z - 0.060)
        ang_rb = np.deg2rad(-16.0)
        hit_us_rear_low = sq.raycast_closest(rb_origin, carb.Float3(-float(np.cos(ang_rb)), 0.0, float(np.sin(ang_rb))), 5.0)
        #    - W1 (p=-10 deg) from y=+0.158, z=standing_z -> slant ray to h=0.30m @ CropBox+20cm (y=0.515, z=0.30)
        w1_origin = carb.Float3(-0.030, 0.158, standing_z + 0.000)
        v_w1 = np.array([0.0, 0.357, -0.2003], dtype=np.float64)
        v_w1 /= np.linalg.norm(v_w1)
        hit_w1_cb20_30 = sq.raycast_closest(w1_origin, carb.Float3(float(v_w1[0]), float(v_w1[1]), float(v_w1[2])), 5.0)
        #    - RC1 (z=+0.088 m, yaw=+148 deg, p=-5 deg) rear-cheek clearance above stepped upper shelf
        rc1_origin = carb.Float3(-0.435, 0.055, standing_z + 0.088)
        yaw_rc = np.deg2rad(148.0)
        pit_rc = np.deg2rad(-5.0)
        hit_rc1_clear = sq.raycast_closest(
            rc1_origin,
            carb.Float3(float(np.cos(pit_rc) * np.cos(yaw_rc)), float(np.cos(pit_rc) * np.sin(yaw_rc)), float(np.sin(pit_rc))),
            5.0,
        )
        #    - Helios -10 deg rear center channel (passes between deck z=+0.0725 and upper shelf z=+0.0805)
        h_rear_emit = carb.Float3(0.3072, 0.0, standing_z + 0.2055)
        ang_m10 = np.deg2rad(-10.0)
        hit_helios_m10_rear_bracket = sq.raycast_closest(
            h_rear_emit,
            carb.Float3(-float(np.cos(ang_m10)), 0.0, float(np.sin(ang_m10))),
            5.0,
        )
        #    - T5 TOF_RL_cross ([-0.435, -0.055, +0.065], yaw=162 deg, pitch=-40 deg) clears stepped bracket & legs
        t5_rl_origin = carb.Float3(-0.435, -0.055, standing_z + 0.065)
        yaw_t5 = np.deg2rad(162.0)
        pit_t5 = np.deg2rad(-40.0)
        hit_t5_rl_ground = sq.raycast_closest(
            t5_rl_origin,
            carb.Float3(float(np.cos(pit_t5) * np.cos(yaw_t5)), float(np.cos(pit_t5) * np.sin(yaw_t5)), float(np.sin(pit_t5))),
            3.0,
        )

        usd_out = RESULTS_DIR / "b2_nearfield_stage2.usd"
        if args.save_usd:
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            stage.Export(str(usd_out))

        report = {
            "isaac_sim_version": ".".join(str(x) for x in version_tuple[:4]),
            "headless": bool(args.headless),
            "baseline": "measured_620_815 (base_z=0.5003m, q_leg=[0,0.838,-1.676]) + Frozen 8x scheme_b_8_f1_omni",
            "joints_configured": int(joints_configured),
            "urdf_source": str(urdf_path.relative_to(ROOT)),
            "b2_prim_path": prim_path,
            "b2_world_aabb_min_m": [round(float(v), 4) for v in bmin],
            "b2_world_aabb_max_m": [round(float(v), 4) for v in bmax],
            "b2_world_size_m": [round(float(bmax[i] - bmin[i]), 4) for i in range(3)],
            "physx_raycast_crosscheck": {
                "helios5515_front_box_hit": bool(hit_front["hit"]),
                "helios5515_front_box_dist_m": round(float(hit_front["distance"]), 4) if hit_front["hit"] else None,
                "helios5515_fl_pillar_wedge_hit": bool(hit_fl_pillar["hit"]),
                "helios5515_fl_pillar_wedge_path": str(hit_fl_pillar.get("collision", "")),
                "helios5515_rear_minus35deg_hit": bool(hit_5515_rear_steep["hit"]),
                "helios5515_rear_minus35deg_dist_m": round(float(hit_5515_rear_steep["distance"]), 4) if hit_5515_rear_steep["hit"] else None,
                "rear_rb_c_low22cm_hit": bool(hit_us_rear_low["hit"]),
                "rear_rb_c_low22cm_dist_m": round(float(hit_us_rear_low["distance"]), 4) if hit_us_rear_low["hit"] else None,
                "w1_h030_cropbox20cm_slant_hit": bool(hit_w1_cb20_30["hit"]),
                "w1_h030_cropbox20cm_slant_dist_m": round(float(hit_w1_cb20_30["distance"]), 4) if hit_w1_cb20_30["hit"] else None,
                "rc1_z0088_rear_clear_no_selfhit": bool(not hit_rc1_clear["hit"] or hit_rc1_clear["distance"] > 1.5),
                "helios5515_rear_minus10deg_stepped_bracket_clear": bool(not hit_helios_m10_rear_bracket["hit"] or hit_helios_m10_rear_bracket["distance"] > 2.5),
                "t5_rl_rear_ground_hit": bool(hit_t5_rl_ground["hit"]),
                "t5_rl_rear_ground_dist_m": round(float(hit_t5_rl_ground["distance"]), 4) if hit_t5_rl_ground["hit"] else None,
            },
            "exported_usd": str(usd_out.relative_to(ROOT)) if args.save_usd else None,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / "m4_isaac_sim_stage2_verify.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print("[Stage-2 Isaac Sim Verify] Success:", json.dumps(report, indent=2, ensure_ascii=False))

        if not args.headless:
            while simulation_app.is_running():
                simulation_app.update()
        timeline.stop()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
