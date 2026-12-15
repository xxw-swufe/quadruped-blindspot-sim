# 巡25-D 模型与新机器狗迁移指南（M1–M5 全阶段）

> **标准化总手册入口**：全流程架构梳理、资产分层、10 条实战避坑红线、跨 AI 评审规范与可直接复制的新机器狗启动 Prompt，请优先阅读 **[`docs/reusable_sop.md`](reusable_sop.md)**（桌面外层亦同步存有 [`四足盲区与防跌落仿真复用手册_SOP.md`](../../四足盲区与防跌落仿真复用手册_SOP.md)）。
>
> 当前定量结论基于官方 **Unitree B2** (`base_z = 0.5003 m`, `620–815 mm` 实测护架)。获得巡25-D 或其他新四足机器狗的 **STEP 模型、实测站高/护架尺寸、Helios 5515 外参及实机刹车数据** 后，按本文 6 步完成替换与重跑即可完整复现 M1–M5 全量评估。

---

## 步骤 1：将厂家 STEP 转换为 URDF / MJCF（严禁破坏尺度与坐标系）

1. 在 CAD / Blender / Onshape 中将厂家 STEP 导出为带规范关节树的 Mesh（`.obj` / `.stl`），确保：
   - **单位**：米（`m`），不得缩放几何尺度；
   - **坐标系**：`base_link` 严格遵循 **ROS REP-103**（**`+X` 前、`+Y` 左、`-Y` 右、`+Z` 上**）。
2. 生成 `assets/<robot>/urdf/<robot>.urdf` 与 `assets/<robot>/mjcf/<robot>.xml`，保持 `hip / thigh / calf` 连杆与 `base_link` 命名规范清晰。

---

## 步骤 2：复制并填写新机器狗配置文件

优先复制全量版模板 [`configs/robots/generic_quadruped_template.yaml`](../configs/robots/generic_quadruped_template.yaml)（或原 [`configs/robots/xun25d_template.yaml`](../configs/robots/xun25d_template.yaml)）为 `configs/robots/<robot>.yaml`，填入：
- `assets.mjcf_path` / `assets.urdf_path`
- `audited_geometry_m.kinematics_and_joint_limits`（腿长、髋偏置、关节限位）与 `measured_real_pose`（**必须用卷尺在实车默认站姿下实测，不可猜高**）
- `mountable_zones_base_link_m`（左右侧板、前脸、尾板坐标范围，以及 `forbidden_belly` 机腹禁装红线）

---

## 步骤 3：定点适配源码中 6 处机器人几何耦合点（关键检查清单）

当前核心射线引擎、传感器物理模型、过滤算法与局部规划器均已通用解耦，换新狗仅需核对并修改以下 **6 处与 B2 尺寸/连杆强绑定的模块**：

1. [`configs/robots/<robot>.yaml`](../configs/robots/generic_quadruped_template.yaml)：主几何、站高、4 套包围盒；
2. [`geometry/model_audit.py`](../geometry/model_audit.py#L228-L234)：默认审计路径与连杆名称；
3. [`geometry/scene_builder.py`](../geometry/scene_builder.py#L65-L255)：若无 B2 `620–815 mm` 改装护架，跳过 `ensure_measured_620_815_meshes`，改加载新护架 Mesh；同步确认 [`set_b2_pose`](../geometry/scene_builder.py#L416-L427) 关节索引顺序；
4. [`controllers/motion_library.py`](../controllers/motion_library.py#L17-L31)：替换 `HIP_X / HIP_Y_BASE / HIP_OFFSET_Y / L_THIGH / L_CALF / FOOT_RADIUS`、关节限位及站立高度 `nom_stand_h`；
5. [`configs/layouts/ultrasonic_candidates.py`](../configs/layouts/ultrasonic_candidates.py#L36-L43)：更新外壳表面 `y_side / x_rear / x_front`（须在外壳表面外延 ~10–11 mm 避免射线零距离起打）；
6. [`safety/dropoff_detector.py`](../safety/dropoff_detector.py#L28-L56) 与 [`configs/sensors/tofsense_ms.yaml`](../configs/sensors/tofsense_ms.yaml)：更新 `standing_base_z_m` 与 `_is_self_leg_or_body_point` 扫掠腿自滤波盒（必须验证 ToF 最近接地行在滤波盒外保留 `>= 4 cm` 裕度）。

运行几何审计验证：
```bash
PYTHONPATH=. .venv/bin/python geometry/model_audit.py
```

---

## 步骤 4：校准 Helios 5515 实测外参及四套独立包围盒

1. 在 [`configs/sensors/helios_5515.yaml`](../configs/sensors/helios_5515.yaml) 新增新机型外参（保留 `optical_origin_from_base_m: [0, 0, 0.0635]` 与 `radial_emission_offset_m: 0.03498`）。
2. 先运行任务 3（`run_task3_4_leg_and_ground.py`）扫描 10 类动作真实腿部扫掠范围，再确定 **4 套分离包围盒**：
   - `self_filter_box_body_only`
   - `self_filter_box_conservative_legs`
   - `planning_collision_footprint`
   - `tof_swept_leg_self_filter_box`（M5 防跌落专属）

---

## 步骤 5：校核 NUC 15 Pro 接口与实机刹车参数（禁用普通 USB）

参考 [`C26040_NUC15CRK_NUC15CRH_EM_V2_WEB.pdf`](../../C26040_NUC15CRK_NUC15CRH_EM_V2_WEB.pdf)：
- 正式装机禁用普通 USB 转接器直连超声波或 ToF，须配工业级 **RS485 转以太网串口服务器 / 隔离 CAN 适配器** 与 **带锁紧防水航插线束**；
- 在新狗空场地实测 `0.3–0.4 m/s`（侧/后）与 `0.8 m/s`（前）急停总延迟与减速度（主线基准 `2.0 m/s²`、湿滑极限 `1.5 m/s²`），更新 [`safety/collision_guard.py`](../safety/collision_guard.py) 与 [`configs/sensors/costs.yaml`](../configs/sensors/costs.yaml)。

---

## 步骤 6：一键复跑 M1–M5 全量仿真与单元测试

```bash
cd quadruped_blindspot_sim

# 1. 全量自动化单元测试 (须禁宿主 ROS 插件)
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -p no:cacheprovider tests/ -v

# 2. 按里程碑依次重跑 M1–M5 全量研究实验
PYTHONPATH=. .venv/bin/python experiments/run_task1_lidar_blindspot.py
PYTHONPATH=. .venv/bin/python experiments/run_task2_ultrasonic_grid.py
PYTHONPATH=. .venv/bin/python experiments/run_task3_4_leg_and_ground.py
PYTHONPATH=. .venv/bin/python experiments/run_m2_physical_limit.py
PYTHONPATH=. .venv/bin/python experiments/run_task5_6_safety_and_latency.py
PYTHONPATH=. .venv/bin/python experiments/run_task7_glass_scenarios.py
PYTHONPATH=. .venv/bin/python experiments/run_task8_avoidance_and_2d.py
PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -u experiments/run_m5_tofsense_dropoff.py

# 3. 静态 3D 视场图 & Isaac Sim Stage-2 跨引擎交叉核验
PYTHONPATH=. .venv/bin/python visualization/viewer_3d.py
PYTHONPATH=. .venv/bin/python visualization/m5_tofsense_viewer.py
/home/w/isaacsim/python.sh visualization/isaac_sim_verify.py --headless
```
