# 四足机器人近场盲区补盲与防跌落仿真全流程复用手册（SOP v1.0）

> **用途**：本手册将 **Unitree B2（M1–M5 全闭环）** 期间沉淀出的所有有效代码资产、物理不变量、6 处换狗必改耦合点、7 阶段标准作业流程、10 条实战避坑红线及跨 AI 评审打包规范彻底固化。后续更换任何四足机器人模型（如巡25-D 或厂家新构型），只需照本手册执行即可快速重建完整定量评估与工程装机方案。
>
> **核心原则**：**实测优于猜想、物理零作弊（`mj_ray` + 940 nm 穿玻璃 + 标量隔离）、最小硬件补最痛盲区、出厂先扫加工公差带。**

---

## 1. 全流程总览与目录资产地图

### 1.1 端到端闭环流程图（Stage 0 → Stage 6）

```mermaid
flowchart LR
    S0["Stage 0: STEP转URDF/MJCF + 卷尺实测站高/护架 + 几何审计"]
    M1["M1: Helios 5515 逐射线盲区测绘 + 4套独立包围盒"]
    M2["M2: 近场超声候选面 + 布局网格 + 10动作打腿 + 地面回波"]
    M3["M3: 距离滤波算法A-D + 延迟/轮询/湿滑制动矩阵 + 玻璃压测"]
    M4["M4: 分层代价地图(禁清玻璃+同距归因) + 闭环避障 + Isaac Sim复核"]
    M5["M5: 固态面阵ToF共存避挡 + 交叉外八扫盲 + 100klx晃动 + 公差带 + D4b/D4c"]
    S6["Stage 6: 全仓pytest(33项) + MuJoCo人眼核验 + 精简终审包 + 防呆装机表"]

    S0 -->|"站高/外壳/护架冻结"| M1
    M1 -->|"4立柱盲楔+脚下盲梯形"| M2
    M2 -->|"动态腿包络+75°粗糙地边界"| M3
    M3 -->|"安全急停距+玻璃保护策略"| M4
    M4 -->|"S1 8颗超声基线冻结"| M5
    M5 -->|"T5交叉+加工公差窗口冻结"| S6
```

### 1.2 工程核心目录结构速查

| 路径 | 定位与职责 | 换新狗处理方式 |
|---|---|---|
| [`configs/robots/`](../configs/robots/generic_quadruped_template.yaml) | 机器人几何、站高、护架、可装面与包围盒配置 | 复制 [`generic_quadruped_template.yaml`](../configs/robots/generic_quadruped_template.yaml) 新建 YAML |
| [`configs/sensors/`](../configs/sensors/tofsense_ms.yaml) | Helios 5515、A02/A22/A21 超声、2D 激光、TOFSense-M S 与单价表 | 按需增补新机型外参或更新实际采购单价 |
| [`geometry/`](../geometry/raycaster.py) | 逐射线 `mj_ray` 引擎、场景搭建、盲区统计与模型审计 | `raycaster.py` / `coverage.py` 复用；`model_audit.py` & `scene_builder.py` 定点适配 |
| [`sensors/`](../sensors/datatypes.py) | 传感器物理与严格标量隔离模型 | **100% 直接复用** |
| [`controllers/`](../controllers/motion_library.py) | 10 类运动学步态与摔倒/晃动动作生成器 | 替换连杆尺度与关节限位后直接生成全套测试动作 |
| [`safety/`](../safety/dropoff_detector.py) | 距离滤波（A–D）、延迟停距计算、ToF 防跌落与腿部自滤波 | `distance_filter.py` / `collision_guard.py` 复用；更新 `dropoff_detector.py` 站高与自滤波盒 |
| [`navigation/`](../navigation/local_costmap.py) | Section 18 禁清玻璃双层代价地图、同距归因、简化 DWA | **100% 直接复用**（传入新 `footprint` 即可） |
| [`experiments/`](../experiments/run_m5_tofsense_dropoff.py) | M1–M5 全部可复现科研脚本 | 按新布局与新机器人 YAML 重跑出图 |
| [`visualization/`](../visualization/m5_interactive_viewer.py) | M1/M2/M5 MuJoCo 交互查看器、3D 叠加图与 Isaac Sim 验证 | 直接支持新场景与交互验收 |
| [`tests/`](../tests/test_m5_tofsense.py) | 33 项自动化回归与物理不变量单元测试 | 全量回归并补充新机器狗边界用例 |

---

## 2. 代码资产分层：100% 直接复用 vs 换狗 6 处必改清单

### 2.1 第一层：100% 通用引擎资产（换狗无需修改逻辑，直接复用）

| 模块 | 路径 | 已固化的核心工程能力 |
|---|---|---|
| **逐射线物理引擎** | [`geometry/raycaster.py`](../geometry/raycaster.py) | 封装 `mujoco.mj_ray`（避开 `mj_multiRay` 漏检坑），严格按 5 组 `geom group`（`0` 地面、`1` 视觉壳腿、`3` 碰撞体、`4` 实体障碍/玻璃框、`5` 透明玻璃）做语义命中归因 |
| **物理隔离数据类型** | [`sensors/datatypes.py`](../sensors/datatypes.py) | `UltrasonicObservation` 仅暴露标量距离/状态，杜绝算法层偷看真值坐标；含 `TofMatrixObservation`、`SafetyCommand` |
| **主 3D 激光雷达模型** | [`sensors/helios_5515.py`](../sensors/helios_5515.py) | Helios 5515 非均匀 32 线俯仰角（`-55°~+15°`）与官方径向发射偏移 `RX = 0.03498 m` |
| **近场超声波模型** | [`sensors/ultrasonic.py`](../sensors/ultrasonic.py) | 圆锥 / 椭圆锥波束、`90°` 横装交换 HV 视场、`NEAREST_VALID / STRONGEST_ECHO / CONSERVATIVE_FAULT` 三回波模式、光滑 `55°` / 粗糙 `75°` 地面角模型 |
| **固态面阵 ToF 模型** | [`sensors/tofsense_ms.py`](../sensors/tofsense_ms.py) | 940 nm **严格穿透玻璃**、三档强光截断（`600 lx -> 4.0 m`, `60 klx -> 2.0 m`, `100 klx -> 1.2 m`）、`8×8@15Hz` / `4×4@60Hz`、`2×2` 子射线一致性 |
| **2D 单线雷达对照模型** | [`sensors/lidar_2d.py`](../sensors/lidar_2d.py) | COIN-D6 / STL-19P 建模（含 `±5°` 玻璃多回波压测对照假设） |
| **超声距离滤波与安全护盾** | [`safety/distance_filter.py`](../safety/distance_filter.py) | 算法 A/B/C/D、`3 cm` 盲区停后锁存、连续跟踪 `0` 确认帧、突发近障 `scale=0.15` 预制动 + 第 2 帧锁停 |
| **延迟/轮询/制动计算器** | [`safety/collision_guard.py`](../safety/collision_guard.py) | 计算防串扰轮询最坏延迟、原地转向外角线速度 + 制动停距（更新实测减速度即可复用） |
| **分层代价地图 & DWA 规划** | [`navigation/local_costmap.py`](../navigation/local_costmap.py)<br>[`navigation/local_planner.py`](../navigation/local_planner.py) | **Section 18 禁清玻璃不变式**、`±0.12 s` 时间快照对齐的同距实体归因（解决窄缝宽波束虚警）、`<0.85 m` 矮障记忆、有限减速度闭环 DWA |
| **3D 可视化与跨引擎核验** | [`visualization/viewer_3d.py`](../visualization/viewer_3d.py)<br>[`visualization/m5_tofsense_viewer.py`](../visualization/m5_tofsense_viewer.py)<br>[`visualization/isaac_sim_verify.py`](../visualization/isaac_sim_verify.py) | 多视角覆盖热力图、MuJoCo 实时交互窗口、ToF/超声/主雷达同场叠加与 Isaac Sim `5.1.0` USD 交叉验证 |

### 2.2 第二层：换新机器狗必须定点适配的 **6 处代码耦合清单**

> 下表均已对照当前真实源码逐行核实。换新狗时只需按此清单自上而下修改，其余通用模块不动。

| 序号 | 耦合点位置（精确到行） | 当前绑定到 B2 的具体内容 | 换新机器狗时改什么 |
|---:|---|---|---|
| **1** | [`configs/robots/generic_quadruped_template.yaml`](../configs/robots/generic_quadruped_template.yaml) | 新狗外形 AABB、连杆运动学、实测站高/护架高度、可装面、4 套包围盒、ToF 自滤波盒、制动参数 | **复制新建 YAML**：严禁猜数，全部填入新狗 CAD 审计值 + 实车卷尺实测值 |
| **2** | [`geometry/model_audit.py`](../geometry/model_audit.py#L228-L235) | 默认读取 `assets/unitree_mujoco/unitree_robots/b2/b2.xml` 与 `b2_description.urdf` | 将 MJCF/URDF 路径改为新机器狗模型路径，确认 `base_link` 与四腿连杆名被正确提取 |
| **3** | [`geometry/scene_builder.py`](../geometry/scene_builder.py#L65-L255) | `ensure_measured_620_815_meshes()` 对 B2 `base_link.obj` 做上盖 `+31 mm` 裁剪/抬升；`set_b2_pose()`（`L416-L427`）写 `qpos[0:19]` | 若新狗自带准确护架 Mesh，则跳过 `measured_620_815` 变体直接加载新模型；确认自由基座与 12 腿关节在 MJCF 中的 `qpos` 索引顺序一致 |
| **4** | [`controllers/motion_library.py`](../controllers/motion_library.py#L17-L31) | 硬编码 B2 尺度 `HIP_X=0.3285, HIP_Y_BASE=0.072, HIP_OFFSET_Y=0.11973, L_THIGH=0.35, L_CALF=0.35, FOOT_RADIUS=0.032`、关节限位与 `nom_stand_h=0.5807`（`L106`） | 从新狗 `MJCF/URDF` 替换这 6 个几何常数、3 组关节限位 `JNT_*_MIN/MAX` 及默认实测站高 |
| **5** | [`configs/layouts/ultrasonic_candidates.py`](../configs/layouts/ultrasonic_candidates.py#L36-L165) | 冻结贴壳 `scheme_b_8_f1_omni`（`FC=[+0.400,±0.081,+0.078]/±52°/-10°`、`W=[-0.030,±0.158,0.000]/-10°`、`RB_C=-0.427`、`RC=-0.435/+0.088`、`F_C=+0.435/+10°`）与历史参考外壳面 | 先对新狗各段斜面（前鼻、头部上颊、侧腰平壁、尾颊）做局部外壳采样，取外延 **`~10–13 mm`** 贴壳点（严禁仅拿全局包围盒悬空布设） |
| **6** | [`safety/dropoff_detector.py`](../safety/dropoff_detector.py#L28-L56) 与 [`configs/sensors/tofsense_ms.yaml`](../configs/sensors/tofsense_ms.yaml#L38-L87) | `standing_base_z_m = 0.5003`；`_is_self_leg_or_body_point(pb)` 硬编码 `-0.72 <= x <= 0.50, \|y\| <= 0.32, z < 0.16` | 按新狗实测站高与 M2 跑出的 `task3_leg_swept_envelope.json` 重设滤波盒，并核验 ToF 最近接地排落在滤波盒外且留 `>= 4 cm` 安全净距 |

---

## 3. 换新机器狗 7 阶段标准作业流程（Stage 0 → Stage 6）

> **执行纪律**：上一阶段没有达到【硬通过闸门】，**禁止带着未校准参数进入下一阶段**（例如 M1 站高或 M2 打腿未闭环就直接跑 M4/M5）。

### Stage 0：模型转换、卷尺校准与几何审计

- **输入资料**：厂家 STEP / URDF / MJCF 模型；真机默认站姿的卷尺实测记录（底盘离地 `base_z`、主雷达底座/光心离地高度、顶部护架/RTK 最外沿尺寸、前/侧/后可装壳面）。
- **执行步骤**：
  1. STEP 转 URDF/MJCF：单位严格为 **米 (`m`)**，坐标系严格遵循 **ROS REP-103**（**`+X` 前、`+Y` 左、`-Y` 右、`+Z` 上**）。
  2. 复制 [`generic_quadruped_template.yaml`](../configs/robots/generic_quadruped_template.yaml) 为新机器人 YAML，如实区分 `USER_MEASURED_HARDWARE` 与 `AUDITED_GEOMETRY`。
  3. 适配耦合点 #2、#3 并运行几何审计，随后开 `m1_interactive_viewer.py` 肉眼确认狗、护架、主雷达三者位置与实物完全一致。
- **核心命令**（在 `quadruped_blindspot_sim/` 根目录执行）：
  ```bash
  PYTHONPATH=. .venv/bin/python geometry/model_audit.py
  PYTHONPATH=. .venv/bin/python visualization/m1_interactive_viewer.py --scene real_5515
  ```
- **硬通过闸门**：
  - `base_link` 前/左/上轴向 100% 符合 REP-103，左右对称部件网格误差 `< 1 mm`；
  - 实车卷尺高度与仿真模型 `world_z` 偏差 `< 5 mm`；
  - 确认机腹禁用红线 `forbidden_belly`（俯卧/屈膝态不得触地）。
- **标准产出**：`configs/robots/<robot>.yaml`、模型审计 JSON 与三视图 PNG。

---

### Stage 1（M1）：主雷达盲区测绘与 4 套包围盒定型

- **输入资料**：Stage 0 冻结模型、Helios 5515 实测外参 [`configs/sensors/helios_5515.yaml`](../configs/sensors/helios_5515.yaml)。
- **执行步骤**：
  1. 在 `helios_5515.yaml` 填入新狗主雷达外参（保留 `optical_origin_from_base_m: [0,0,0.0635]` 与 `radial_emission_offset_m: 0.03498`）。
  2. 运行任务一：用 **逐射线 `mj_ray`**（`0.2°` 步进、开启自遮挡）绘制 `0–5 m` 分层盲区热力图与自遮挡射线图，量化 4 根护架立柱盲楔角度区间、正前/正后/侧向地面盲梯形尺寸，以及 `CropBox` 自滤框误删近身细柱的边界。
  3. 对照“无护架开放顶置方案”做消融。
- **核心命令**：
  ```bash
  PYTHONPATH=. .venv/bin/python experiments/run_task1_lidar_blindspot.py
  ```
- **硬通过闸门**：
  - 必须验证左右对称性（`FL` vs `FR` 差异 `~0%`，确认未混入 `mj_multiRay` 缺陷）；
  - 明确列出 `h = 0.05 / 0.15 / 0.30 / 0.50 / 0.95 m` 盲区与立柱盲楔起止方位角（B2 实测为 `55.2°–67.4° / 141.4°–154.8° / 205.2°–218.8° / 292.6°–304.8°`）；
  - 明确区分并冻结 **3+1 套分离包围盒**（Body-only / Conservative-legs / Planning-footprint，外加 `safety_margin_m`）。
- **标准产出**：`results/task1_coverage_metrics.csv`、`results/task1_heatmaps_primary_0.2deg.png`、`results/task1_5515_self_rays_and_rings.png`、`results/task1_summary.json`。

---

### Stage 2（M2）：近场超声波选型、10 动作避腿与地面回波验证

- **输入资料**：M1 盲区图、新狗可安装壳面（耦合点 #5）、新狗连杆/关节运动学（耦合点 #4）。
- **执行步骤**：
  1. 更新 [`controllers/motion_library.py`](../controllers/motion_library.py) 连杆与限位，生成 **9–10 类合成动态动作**（含 `normal_standing`, `low_standing`, `walk_forward/backward`, `strafe_left/right`, `turn_in_place`, `turn_arc_left_right`, `lie_down_and_stand_up`, `roll_pitch_sway`）。
  2. 更新 [`configs/layouts/ultrasonic_candidates.py`](../configs/layouts/ultrasonic_candidates.py) 壳面外沿偏移，网格对比传感器型号（如 A02/A22/A21）、横/竖安装方向（`roll = 0°` vs `90°`）、颗数与安装高度/俯仰角。
  3. 跑通物理极限扫掠：检验 `75°` 粗糙地（`+5°/+10°` 调节余量）vs `55°` 光滑地对地面误报与低矮障碍（`h = 0.15 m`）的权衡，提取真实腿部扫掠极值 `results/task3_leg_swept_envelope.json`。
- **核心命令**：
  ```bash
  PYTHONPATH=. .venv/bin/python experiments/run_task2_ultrasonic_grid.py
  PYTHONPATH=. .venv/bin/python experiments/run_task3_4_leg_and_ground.py
  PYTHONPATH=. .venv/bin/python experiments/run_m2_physical_limit.py
  PYTHONPATH=. .venv/bin/python visualization/m2_interactive_viewer.py --layout scheme_b_8_f1_h70v50_fc10 --eval-height 0.30
  ```
- **硬通过闸门**：
  - 行走/转向/晃动全过程中，所有选定超声探头腿部自身命中率为 **`0.0%`**（趴下态另设软件全局屏蔽）；
  - 在 `h = 0.50 m` 无主雷达辅助的透明玻璃场景下，全向超声联合覆盖率接近 **`100%`**（并封住 M1 全部 4 条立柱盲楔）；
  - 回写动态腿包络极值到 `configs/robots/<robot>.yaml` 的 `self_filter_box_conservative_legs`。
- **标准产出**：`results/task2_pareto_and_ablation.png`、`results/task3_leg_swept_envelope.json`、`results/task3_10motions_leg_interference.png`、`results/m2_physical_limit_comparison.png`。

---

### Stage 3（M3）：距离滤波、延迟/湿滑制动矩阵与透明玻璃专项

- **输入资料**：M2 冻结超声方案、新狗初步或实测急停减速度与执行死区。
- **执行步骤**：
  1. 在 [`safety/distance_filter.py`](../safety/distance_filter.py) 用 **纯标量隔离** 验证算法 A/B/C/D 对 9–10 类异常边界（单帧野值、突然遮挡、丢帧 `DROPOUT`、多径怀疑、`< 3 cm` 盲区停后锁存 `OOR`）。
  2. 在 [`safety/collision_guard.py`](../safety/collision_guard.py) 组合 **防串扰 3 组轮询延迟** + 转向外角线速度 + 减速度（主线 `2.0 m/s²` + 湿滑极限 `1.5 m/s²`），反推各方向巡逻/绕障安全速度上限与急停门限。
  3. 跑透明玻璃全矩阵压测（正对/斜向玻璃门、窄廊隔断），并与低成本 2D 单线雷达（如 STL-19P `±5°` 多回波假设）做消融反证。
- **核心命令**：
  ```bash
  PYTHONPATH=. .venv/bin/python experiments/run_task5_6_safety_and_latency.py
  PYTHONPATH=. .venv/bin/python experiments/run_task7_glass_scenarios.py
  ```
- **硬通过闸门**：
  - 严禁采用会放过疑似自遮挡误清除的策略（即算法 B 仅作危险反例），冻结 **算法 D 全护盾**；
  - 在 `1.5 m/s²` 湿滑减速度与最坏总线周期下，近场避障推荐速度（如 `0.40 m/s`）与前向巡逻速度（`0.80 m/s`）停距均小于传感器有效急停门限且留有 `>= 0.10 m` 余量。
- **标准产出**：`results/task5_algorithms_9cases_matrix.png`、`results/task6_latency_speed_safety.png`、`results/task7_glass_detection_heatmap.png`。

---

### Stage 4（M4）：分层代价地图、闭环导航回归与 Stage-2 Isaac Sim 核验

- **输入资料**：M1–M3 冻结构型与安全参数。
- **执行步骤**：
  1. 验证 [`LayeredLocalCostmap`](../navigation/local_costmap.py) **Section 18 硬不变量**：主雷达 / ToF 穿透玻璃的自由空间清场射线**绝对不许擦除**超声波层标记的玻璃占据。
  2. 跑通多场景闭环避障（`A–J` 玻璃门/走廊/低矮障碍/窄缝/后退斜角障碍）与“删减正前/正后超声改用 2D 激光（`S3/S4/S5` vs `S1`）”对照。
  3. 运行 Stage-2 Isaac Sim `5.1.0` USD 导出与跨引擎几何校验，确认两套引擎中传感器、护架与地面高度一致。
- **核心命令**：
  ```bash
  PYTHONPATH=. .venv/bin/python experiments/run_task8_avoidance_and_2d.py
  PYTHONPATH=. .venv/bin/python visualization/viewer_3d.py
  /home/w/isaacsim/python.sh visualization/isaac_sim_verify.py --headless
  ```
- **硬通过闸门**：
  - 所有透明玻璃与低矮实体场景 **`0` 碰撞**；
  - 证实超声与主雷达互补策略在性价比与玻璃防撞鲁棒性上优于拆超声换单线 2D 雷达方案（一旦去掉正前/正后超声，斜向玻璃场景即碰撞）。
- **标准产出**：`results/task8_s0_s5_scenarios_matrix.png`、`results/m4_full_3d_sensor_overlay.png`、`results/b2_nearfield_stage2.usd`、`results/m4_isaac_sim_stage2_verify.json`。

---

### Stage 5（M5）：盲区 / 防跌落 ToF 选型、共存避挡与加工公差带冻结

> **经验教训**：前向/侧向如后续已有主雷达负障碍算法，可先把全部 ToF 预算聚焦到主雷达盲区最大或风险最高的区域（如 B2 后方 `3.02 m` 大盲梯形），按以下 **5 子步**严格收口：

1. **物理安装点位与共存建盒**：在 `SceneBuilder` 中把相邻已装超声探头（如 `RC1/RC2`）与拟装 ToF 连带支架一起放进场景，逐射线测量：**ToF 互相遮挡 = `0`、对邻近超声挡光 = `0`、对主雷达最低线挡光 = `0.00%`**。
2. **角度网格扫描 + 交叉装法**：若同侧外八严重打腿（B2 上达 `21.9%–34.4%`），立即评估**交叉斜装**（右装瞄左后、左装瞄右后），扫描 `splay × pitch`，检查是否同时覆盖两条立柱盲楔并在中心 `180°` 保留正重叠（`>= +5°`）。
3. **100 klx 强光 + `±8°` 晃动联合校核**：必须同时满足最大晃动角下 **判据 B 有效观测行 `>= 2/8`**（B2 上 `z=+0.103 m` 或 `-35°` 在晃动下均跌至 `1/8` 直接淘汰！），以及趴卧/低姿离地余量。
4. **扫掠腿自滤波盒与最近接地排核验**：适配耦合点 #6（`_is_self_leg_or_body_point`），在 MuJoCo 实测全 9 类运动 `FiltErr = 0 / 0`（0 误悬崖、0 误障碍），同时确保 ToF 最近有效接地排落点（如 B2 `x = -0.766 m`）在滤波盒（`-0.72 m`）外侧留有 **`>= 4 cm`** 净距，避免误删真实悬崖。
5. **支架加工三轴公差带（Exp 1c）与极限闭环矩阵（含湿滑 `a = 1.5 m/s²`）**：
   - 扫出 `Z / pitch / splay` 的全合格上下限窗口直接交给机械结构画图；
   - 必须测齐 **正退悬崖（`D4`）、`30°` 斜角月台倒车（`D4b`）、贴崖原地转向（`D4c`）、`10°` 下坡防误触发（`D6`）、窄缝归因（`B`）、15 cm 低路沿与玻璃回归**，以及 `a = 1.5 m/s²` 湿滑复核。
- **核心命令**：
  ```bash
  PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -u experiments/run_m5_tofsense_dropoff.py
  PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 .venv/bin/python visualization/m5_tofsense_viewer.py
  PYTHONPATH=. .venv/bin/python visualization/m5_interactive_viewer.py --suite T5 --scene rear_corner30 --motion walk_backward --azimuth 135
  ```
- **标准产出**：`results/m5_t5_rear_mount_sweep.png`、`results/m5_t5_tolerance_band.png`、`results/m5_t5_rear_fov_3d_overlay.png`、`results/m5_tofsense_roi_matrix.png`、`results/m5_tofsense_summary.json`。

---

### Stage 6：全仓自动化回归、人眼验收与装机交付冻结

- **核心命令**：
  ```bash
  PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -p no:cacheprovider tests/ -v
  ```
- **硬通过闸门**：
  - 全部单元测试 **100% 通过**（当前 B2 基线为 **`33 passed`**，0 跳过、0 失败）；
  - 交互查看器逐一检查极限场景与 `a = 1.5 m/s²` 停距；
  - 所有报告（`docs/m*_report.md`、`docs/env_and_params.md`）更新完毕，且输出 **站在机器狗身后视角** 的防呆装机表。

---

## 4. 实战避坑红线 Top 10（B2 血泪经验沉淀）

| 编号 | 避坑红线 | 本次真实踩坑与定量证据 | 强制校验做法 |
|---:|---|---|---|
| **1** | **严禁猜默认站高与原装护架** | 公开 B2 文档常按 `0.5807 m` 估算，实车卷尺测量仅 `0.5003 m`（差 `8 cm`），直接让 M2 斜角方案从可行变成 `9.47%` 严重打大腿 | Stage 0 必须实测默认站姿 `base_z` 与护架裙边/顶盖高度并写入 YAML |
| **2** | **禁用 `mj_multiRay`，一律用逐射线 `mj_ray`** | MuJoCo `4.1.0` 的 `mj_multiRay` 对部分腿部网格存在非对称 BVH 漏检，造成左侧覆盖率假低 `3%–5.3%` | 全部传感射线必须经过 [`SceneRaycaster`](../geometry/raycaster.py) |
| **3** | **严格信息隔离 + 940 nm 必穿玻璃** | 若算法层读取命中实体类型或让 ToF/LiDAR 空射线清场，透明玻璃场景会“纸面全过、实车必撞” | `UltrasonicObservation` 仅传标量；`940 nm` ToF 与 LiDAR 两遍投射穿透玻璃，`local_costmap` 分层 `np.maximum` 且禁止互清 |
| **4** | **ROS 右手系交叉安装“左右命名”必写防呆表** | `+Y` 是狗**左侧**、`-Y` 是狗**右侧**；交叉瞄准时“瞄向左后（`TOF_RL`）”的传感器物理装在**车尾右侧 `y=-0.055`**，极易看名装反 | 报告与装配表必须明确写清：**视角（站狗身后看车尾）、物理侧、坐标正负号、瞄向方向** |
| **5** | **相邻探头错层“只能往下错”，且必须实测主雷达最低线高度** | Helios `-10.0°` 射线在 B2 尾端 `x=-0.435` 处高度为 `+0.0746 m`。原拟比 `RC`（`+0.088`）仅下错 `-15 mm` 到 `+0.073 m`，连支架 `14 mm` 盒直接撞线遮挡 `6` 线；上错 `+15 mm` 到 `+0.103 m` 强光判据 B 跌至 `1/8`；最终下错 **`-23 mm`（`z=+0.065 m`）** 才实现三者 `0%` 互挡 | 必须把支架包围盒 + 邻近超声盒同时建入 MuJoCo，实测 `helios_occ == 0.0%` 与双向挡光 `== 0` |
| **6** | **自滤波盒后缘与 ToF 最近接地排必须留够安全净距** | 若 ToF 自滤波盒后移太狠或 ToF 打得太近，会把真实悬崖前最后一行平地点误当成腿删掉 | 核对 `|x_row7| - |filter_xmin| >= 0.04 m`（B2 `T5` 为 `-0.766 m` vs `-0.720 m`，留有 `4.6 cm` 净距） |
| **7** | **100 klx 强光必须叠加 `±8°` 车身晃动联合判据** | 静立时 `pitch=-35°` 判据 B 尚有 `2/8` 看似够用，一旦叠加 `±8°` 抬头晃动就跌成 `1/8` 直接漏崖 | 判据 B `>= 2/8` 必须在 **最坏上仰晃动 + 100 klx（1.2 m 上限）** 联合条件下通过 |
| **8** | **防跌落不能只测正退，必测斜角月台 + 贴崖转向 + 湿滑极限** | 车尾单颗 `T_R1`（甚至 5 颗全向但尾部只放单颗的 `T4b`）在正退 `D4` 全过，却在 `D4b`（30° 斜角倒车）与 `D4c`（贴崖转向）直接坠落 | 后向防跌落必过清单：`D4 + D4b + D4c + D6(10°下坡0误停) + a=1.5 m/s²` |
| **9** | **定型必扫机械加工公差带（Exp 1c）** | 仅验证单点 `z=+0.065, pitch=-40°, splay=18°` 不足以画 CNC/钣金支架；`-38°` 会误障、`16°` 漏盲楔、`+0.067` 撞雷达 | 对定型方案扫出 `Z / pitch / splay` 全合格闭区间并在图纸标明单向或双向公差 |
| **10** | **宿主有 ROS 2 时运行 `pytest` 必须禁插件自动加载** | Ubuntu + ROS 2 Jazzy 会向环境变量注入 `launch_testing` 插件，导致 `.venv` 内 `pytest` 报缺 `lark` 崩溃 | 所有测试与 CI 命令统一固定：`PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -p no:cacheprovider tests/ -v` |

---

## 5. 跨 AI / 团队评审交付规范（“发给别人审核应该给什么”）

当一个大阶段（或换新狗全流程）跑完，需要打包给技术负责人、外部 AI 或机械结构团队评审时，按以下清单整理一个 **精简终审包文件夹（控制总大小 `< 5 MB`，大图转 JPG）**：

1. **必备文字与结构化数据（4 类）**：
   - `00_给审核方的终审总览.md`：一句话结论 + 冻结 BOM + 防呆装机表（含视角说明与三轴加工公差带）+ 尚待实车标定项；
   - 核心阶段报告：[`docs/env_and_params.md`](env_and_params.md) + 最新阶段报告（如 [`docs/m5_report.md`](m5_report.md)、[`docs/m4_report.md`](m4_report.md)）；
   - 结构化汇总 JSON：如 `results/m5_tofsense_summary.json`、`results/task8_summary.json`、`results/m4_isaac_sim_stage2_verify.json`；
   - 对应原始对比表 CSV：如 `results/m5_t5_rear_mount_sweep.csv`、`results/m5_t5_tolerance_sweep.csv`、`results/m5_tofsense_roi_matrix.csv`。
2. **必备核心图（建议压缩为 85%–88% 质量 `.jpg`，单张 `< 300 KB`）**：
   - 方案收敛热力图（如 `m5_t5_rear_mount_sweep.jpg`）；
   - 加工公差带与共存检验图（如 `m5_t5_tolerance_band.jpg`）；
   - 三维视场与盲楔填补叠加图（如 `m5_t5_rear_fov_3d_overlay.jpg`）；
   - 全矩阵闭环对比表图（如 `m5_tofsense_roi_matrix.jpg`、`task8_s0_s5_scenarios_matrix.jpg`）。

---

## 6. 下次换新机器狗：可直接复制给 AI 的任务启动 Prompt 模板

```text
请严格按照 `docs/reusable_sop.md` 的 Stage 0 → Stage 6 全流程，在本仓库 `quadruped_blindspot_sim` 上为新机器狗【填写型号名，如：巡25-D】完成全套盲区补盲与防跌落仿真适配验证。

已提供的真实输入资产与实测尺寸如下（未提供项严禁编造，先向我核实）：
1. 模型文件：【URDF / MJCF / STEP 路径】
2. 默认正常站立实测：base_z = 【xxx m】，对应关节角 q_leg = 【[...] rad】
3. 顶部工装/护架与主雷达外参（base_link）：【Helios 5515 mount_xyz/rpy、护架立柱与顶盖 world_z】
4. 实车外壳可装面约束与禁装红线：【前/侧/尾壳表面坐标范围】
5. 候选补盲/防跌落硬件预算与实购单价：【例如 8×A21 ¥93/颗 + 后交叉 2×TOFSense-M S】

强制工程纪律：
- 严格保留 `SceneRaycaster` (`mj_ray`)、传感器标量隔离、940 nm ToF 穿透玻璃、Section 18 分层代价地图禁清玻璃等全部物理防作弊不变量；
- 按 SOP 第 2.2 节逐一排查并只修改 6 处机器人几何耦合点（同时先复制 `configs/robots/generic_quadruped_template.yaml` 建档）；
- 每个阶段（Stage 0 / M1 / M2 / M3 / M4 / M5）通过硬闸门后再进入下一阶段；涉及邻近传感器共存时必须建模同场防互挡与主雷达最低线净空，输出机械加工公差带，并附“站在狗身后视角”的 ROS 右手系防呆装机表与全仓 pytest (`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`) 验证结果。
```
