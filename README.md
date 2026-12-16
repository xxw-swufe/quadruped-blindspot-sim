# Quadruped Blind-Spot Compensation Simulation (`Unitree B2` -> `Xun25-D` / General Quadruped)

面向工业四足机器人近场防撞、透明玻璃感知、局部主动绕障与低成本补盲/防跌落传感器选型评估的完整可复现仿真工程（**M1–M5 全闭环已完成并冻结，含车尾双层台阶支架与全车实体适配座建模，全仓 `33/33 pytest` 通过**）。

> **换新机器狗复刻入口**：完整的方法论、资产分层、6 处代码耦合清单与 10 条实战避坑红线已固化于 [`docs/reusable_sop.md`](docs/reusable_sop.md)（项目外层主文件夹亦同步存有 [`四足盲区与防跌落仿真复用手册_SOP.md`](../四足盲区与防跌落仿真复用手册_SOP.md)），新机器人配置模板见 [`configs/robots/generic_quadruped_template.yaml`](configs/robots/generic_quadruped_template.yaml)。

---

## 1. 克隆与环境初始化

本仓库通过 `.gitmodules` 引用官方 `unitree_mujoco`（commit `1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d`）与 `unitree_ros`（commit `de7f712acbe0b9dde77ca4e1c35183396c2a9b82`），克隆时请同步拉取子模块：

```bash
git clone --recurse-submodules https://github.com/xxw-swufe/quadruped-blindspot-sim.git
cd quadruped-blindspot-sim
```

> 说明：由于宿主环境如存在 ROS 2 Jazzy 会向 `PYTHONPATH` 注册依赖 `lark` 的 pytest 插件，运行本项目 `.venv` 内单元测试时请附加 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`。

---

## 2. 快速启动与全量验证命令

```bash
cd quadruped_blindspot_sim

# 1. 全仓库 M1-M5 自动化回归测试 (33 项全部通过)
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -p no:cacheprovider tests/ -v

# 2. 按里程碑依次运行核心研究实验 (Stage-1 MuJoCo 4.1.0 逐射线 mj_ray)
PYTHONPATH=. .venv/bin/python geometry/model_audit.py
PYTHONPATH=. .venv/bin/python experiments/run_task1_lidar_blindspot.py
PYTHONPATH=. .venv/bin/python experiments/run_task2_ultrasonic_grid.py
PYTHONPATH=. .venv/bin/python experiments/run_task3_4_leg_and_ground.py
PYTHONPATH=. .venv/bin/python experiments/run_m2_physical_limit.py
PYTHONPATH=. .venv/bin/python experiments/run_task5_6_safety_and_latency.py
PYTHONPATH=. .venv/bin/python experiments/run_task7_glass_scenarios.py
PYTHONPATH=. .venv/bin/python experiments/run_task8_avoidance_and_2d.py
PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -u experiments/run_m5_tofsense_dropoff.py

# 3. 交互式 3D 验收窗口 & 静态叠加图
PYTHONPATH=. .venv/bin/python visualization/m1_interactive_viewer.py --scene real_5515
PYTHONPATH=. .venv/bin/python visualization/m2_interactive_viewer.py --layout scheme_b_8_f1_h70v50_fc10 --eval-height 0.30
PYTHONPATH=. .venv/bin/python visualization/m5_interactive_viewer.py --suite T5 --scene rear_corner30 --motion walk_backward --azimuth 135
PYTHONPATH=. .venv/bin/python visualization/m5_tofsense_viewer.py
PYTHONPATH=. .venv/bin/python visualization/viewer_3d.py
/home/w/isaacsim/python.sh visualization/isaac_sim_verify.py --headless
```

---

## 3. 核心结论摘要（Unitree B2 冻结方案 `T5_S1_2xTOF_Rsplay`）

- **主传感器栈**：RoboSense Helios 5515（`0.7058 m` 光心，`620–815 mm` 实测护架）+ **8 颗贴壳横装 `DYP-A21BYY4W-V1.0`**（`scheme_b_8_f1_omni`：`FC=[+0.400,±0.081,+0.078]/±52°/-10°`、`W=[-0.030,±0.158,0.000]/±90°/-10°`、`RB_C=[-0.427,0,-0.060]/180°/0°`、`RC=[-0.435,±0.055,+0.088]/±148°/-5°`、`F_C=[+0.435,0,-0.060]/0°/+10°`，实购含税 `¥93/颗`，侧腰急停斜距 `0.430 m`）+ **车尾 2 颗交叉斜装 `TOFSense-M S (IP66)`**（在 `RC1/RC2 z = +0.088 m` 下方错层 `-23 mm` 至 **`z = +0.065 m`**，`pitch = -40°`，`yaw = 162° / 198°`）。
- **ROS 右手系防呆装机（站在机器狗身后看车尾）**：
  - `TOF_RL_cross`：装于**车尾右侧 `y = -0.055 m`**（`RC2` 下方），`[-0.435, -0.055, +0.065] m`，`yaw = 162°`（跨中线瞄左后），`pitch = -40°`；
  - `TOF_RR_cross`：装于**车尾左侧 `y = +0.055 m`**（`RC1` 下方），`[-0.435, +0.055, +0.065] m`，`yaw = 198°`（跨中线瞄右后），`pitch = -40°`。
- **关键实测指标**：与 `RC1/RC2` 双向 `0` 挡光、Helios 后向自遮挡 `0.00%`、`100 klx ±8°` 晃动判据 B `2/8`（PASS）、全动作自滤波后 `0` 误悬崖/`0` 误障碍、后向正退 `D4` / `30°` 斜角月台 `D4b` / 贴崖转向 `D4c` 在 `a = 2.0` 与 `1.5 m/s²` 下 **`3/3` 全通过**、加工公差带 `z ∈ [+0.055, +0.065] m`、`pitch ∈ [-43°, -39°]`、`splay ∈ [17°, 20°]`。

---

## 4. 全部交付物索引（M1–M5）

| 编号 | 交付内容 | 核心代码 / 数据 / 图表 / 文档路径 |
|---:|---|---|
| **#1** | 模块化仿真工程与外部化配置框架 | [`configs/`](configs/robots/unitree_b2.yaml), [`sensors/`](sensors/datatypes.py), [`geometry/`](geometry/raycaster.py), [`safety/`](safety/distance_filter.py), [`navigation/`](navigation/local_costmap.py), [`tests/`](tests/test_m5_tofsense.py) |
| **#2** | Unitree B2 官方 URDF/MJCF 模型审计 | [`geometry/model_audit.py`](geometry/model_audit.py), [`results/m1_b2_model_audit.json`](results/m1_b2_model_audit.json), [`results/m1_b2_official_model_views.png`](results/m1_b2_official_model_views.png) |
| **#3** | 任务一：Helios 5515（32 线非均匀 + `RX=34.98mm`）遮挡统计与热力图 | [`results/task1_coverage_metrics.csv`](results/task1_coverage_metrics.csv), [`results/task1_heatmaps_primary_0.2deg.png`](results/task1_heatmaps_primary_0.2deg.png) |
| **#4** | 自滤框（CropBox）近身立柱误删分析数据与消融 | [`results/task1_summary.json`](results/task1_summary.json), [`results/task1_5515_self_rays_and_rings.png`](results/task1_5515_self_rays_and_rings.png) |
| **#5** | 任务二：超声波布局全量评测与帕累托图 | [`configs/sensors/ultrasonic.yaml`](configs/sensors/ultrasonic.yaml), [`results/task2_grid_all_candidates.csv`](results/task2_grid_all_candidates.csv), [`results/task2_pareto_and_ablation.png`](results/task2_pareto_and_ablation.png) |
| **#6** | 任务三：10 类动作机械腿干扰评估与动态腿部包络提取 | [`controllers/motion_library.py`](controllers/motion_library.py), [`results/task3_leg_swept_envelope.json`](results/task3_leg_swept_envelope.json), [`results/task3_10motions_leg_interference.png`](results/task3_10motions_leg_interference.png) |
| **#7** | 任务四：地面首次入束、有效回波与斜坡误报权衡表 | [`results/task4_ground_interference.csv`](results/task4_ground_interference.csv), [`results/task4_ground_vs_low_obstacle.png`](results/task4_ground_vs_low_obstacle.png) |
| **#8** | 任务五：距离过滤算法 A/B/C/D × 异常边界对照 | [`safety/distance_filter.py`](safety/distance_filter.py), [`results/task5_algorithms_9cases_matrix.png`](results/task5_algorithms_9cases_matrix.png) |
| **#9** | 任务六：延迟 × 速度 × 调度 × 转向角速度制动矩阵 | [`safety/collision_guard.py`](safety/collision_guard.py), [`results/task6_latency_speed_safety.png`](results/task6_latency_speed_safety.png) |
| **#10** | 任务七：透明玻璃门/墙/隔断与 STL-19P `±5°` 专项 | [`sensors/lidar_2d.py`](sensors/lidar_2d.py), [`results/task7_glass_detection_heatmap.png`](results/task7_glass_detection_heatmap.png) |
| **#11** | 分层局部代价地图（禁清玻璃+同距归因）与局部规划器 | [`navigation/local_costmap.py`](navigation/local_costmap.py), [`navigation/local_planner.py`](navigation/local_planner.py) |
| **#12** | 任务八：多方案 (`S0–S5`) × 场景 (`A–J`) 闭环总对比 | [`results/task8_s0_s5_scenarios_AJ.csv`](results/task8_s0_s5_scenarios_AJ.csv), [`results/task8_s0_s5_scenarios_matrix.png`](results/task8_s0_s5_scenarios_matrix.png) |
| **#13** | 多传感器 3D 融合总览与 M5 后向 3D 视场图 | [`visualization/viewer_3d.py`](visualization/viewer_3d.py), [`visualization/m5_tofsense_viewer.py`](visualization/m5_tofsense_viewer.py), [`results/m5_t5_rear_fov_3d_overlay.png`](results/m5_t5_rear_fov_3d_overlay.png) |
| **#14** | Stage-2 Isaac Sim `5.1.0-rc.19` USD 导出与交叉核验 | [`visualization/isaac_sim_verify.py`](visualization/isaac_sim_verify.py), [`results/b2_nearfield_stage2.usd`](results/b2_nearfield_stage2.usd), [`results/m4_isaac_sim_stage2_verify.json`](results/m4_isaac_sim_stage2_verify.json) |
| **#15** | **M1–M5 完整分阶段报告与总报告** | [`docs/m1_report.md`](docs/m1_report.md), [`docs/m2_report.md`](docs/m2_report.md), [`docs/m3_report.md`](docs/m3_report.md), [`docs/m4_report.md`](docs/m4_report.md), [`docs/m5_report.md`](docs/m5_report.md), [`docs/report.md`](docs/report.md) |
| **#16** | **M5 TOFSense-M S 选位、T5 收敛、公差带与防跌落矩阵** | [`experiments/run_m5_tofsense_dropoff.py`](experiments/run_m5_tofsense_dropoff.py), [`results/m5_t5_rear_mount_sweep.png`](results/m5_t5_rear_mount_sweep.png), [`results/m5_t5_tolerance_band.png`](results/m5_t5_tolerance_band.png), [`results/m5_tofsense_roi_matrix.png`](results/m5_tofsense_roi_matrix.png), [`results/m5_tofsense_summary.json`](results/m5_tofsense_summary.json) |
| **#17** | **全流程固化复用 SOP 手册与新机型模板** | [`docs/reusable_sop.md`](docs/reusable_sop.md), [`docs/xun25d_migration.md`](docs/xun25d_migration.md), [`configs/robots/generic_quadruped_template.yaml`](configs/robots/generic_quadruped_template.yaml) |
| **#18** | **环境版本、依赖锁定与参数/假设登记表** | [`docs/env_and_params.md`](docs/env_and_params.md), [`configs/sensors/costs.yaml`](configs/sensors/costs.yaml) |
