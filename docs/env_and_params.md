# 仿真环境版本、依赖清单与参数溯源/假设登记表（M1–M5 统一校准版）

> 本文档完整记录本项目实际使用的本地软硬件版本、隔离 Python 依赖、官方模型提交哈希，以及全部仿真参数与假设标记的物理/工程依据。**所有实测值、审计提取值与假设值严格隔离标注，不将任何假设外参或近似模型误称为实机测量结果。**

---

## 1. 本地硬件与仿真环境实测版本

| 组件 | 实测版本 / 路径 | 用途与修改情况 |
|---|---|---|
| **操作系统** | Ubuntu 24.04.4 LTS (Linux) | 本地开发与仿真主机 |
| **GPU / 驱动** | NVIDIA GeForce RTX 5060 Ti (16311 MiB VRAM) / Driver `580.159.03` | 支持 Stage-2 Isaac Sim 5.1.0 |
| **主物理仿真引擎（Stage-1）** | **MuJoCo `4.1.0`**（逐射线 **`mujoco.mj_ray`**，`SceneRaycaster`） | 在独立 `.venv/` 中运行全部 M1–M4 实验，杜绝批量射线的非对称漏打 |
| **隔离虚拟环境** | `.venv/`（**Python `3.12.3`**，`uv` 管理） | **未修改**系统 Python、`env_isaaclab` 或 `/home/w/isaacsim` |
| **Stage-2 验证环境** | **Isaac Sim `5.1.0-rc.19+release.26219.9c81211b.gl`** (`/home/w/isaacsim`) | 通过 [`visualization/isaac_sim_verify.py`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/visualization/isaac_sim_verify.py) 对齐 `base_z = 0.5003 m` 与 PhysX 射线交叉核验 |
| **已有强化学习框架** | Isaac Lab `2.3.2` (`/home/w/IsaacLab`, Conda `env_isaaclab`) | 保留原样，未改动 |
| **ROS 2 通信栈** | ROS 2 Jazzy (`/opt/ros/jazzy`) | 作为数据结构语义对齐参考；注意运行 `pytest` 须加 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` 避免宿主 `launch_testing` 插件缺失 `lark` |

### `.venv` 核心依赖锁定清单（`uv pip freeze` 实测）

```text
mujoco==4.1.0
trimesh==5.2.2
numpy==2.5.5
scipy==1.18.1
matplotlib==3.11.2
pyyaml==6.0.4
lxml==6.2.1
rtree==1.4.1
pytest==9.2.0
contourpy==1.4.0
cycler==0.12.1
fonttools==4.69.1
glfw==2.11.0
iniconfig==2.3.1
kiwisolver==1.5.1
packaging==26.4
pillow==13.0.0
pluggy==1.7.0
pygments==2.21.0
pyopengl==3.1.10
pyparsing==3.3.3
python-dateutil==4.0.0
tzdata==2026.6
websockets==17.4
```

---

## 2. 官方几何资产与外部文档溯源

| 资产 / 文档 | 来源与版本 / Commit Hash | 本地路径 |
|---|---|---|
| **Unitree ROS 描述包** (`b2_description`) | Git commit `de7f712acbe0b9dde77ca4e1c35183396c2a9b82` | [`assets/unitree_ros/robots/b2_description/urdf/b2_description.urdf`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/assets/unitree_ros/robots/b2_description/urdf/b2_description.urdf) |
| **Unitree MuJoCo 模型** (`b2.xml` + `.obj`/`.STL`) | Git commit `1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d` | [`assets/unitree_mujoco/unitree_robots/b2/b2.xml`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/assets/unitree_mujoco/unitree_robots/b2/b2.xml) |
| **Helios 32 官方产品手册** | RoboSense《Helios 32 产品手册》V1.1 (2023-11-06) | [`Helios32.pdf`](file:///home/w/桌面/调研盲区与防跌落/Helios32.pdf) |
| **Helios 32 官方 ROS 驱动发射公式** | `RoboSense-LiDAR/rs_driver` `decoder_RSHELIOS.hpp#L139,L242-L256,L277-L279` | 外部参考链接（核实 `RX = 0.03498 m`） |
| **NUC 15 Pro 技术文档** | ASUS/NUC C26040 Spec (`NUC15CRK/NUC15CRH`) | [`C26040_NUC15CRK_NUC15CRH_EM_V2_WEB.pdf`](file:///home/w/桌面/调研盲区与防跌落/C26040_NUC15CRK_NUC15CRH_EM_V2_WEB.pdf) |
| **前期调研总结**（只读保留未改动） | V1.0 阶段文档 | [`巡25-D_近场绕障补盲_技术阶段总结_V1.0.md`](file:///home/w/桌面/调研盲区与防跌落/巡25-D_近场绕障补盲_技术阶段总结_V1.0.md) |

---

## 3. 参数分类与假设/近似登记表（已对齐 M1–M4 冻结基线）

为保证工程严密性，所有配置参数均按 **真实规格（OFFICIAL_SPEC）**、**实测/实购硬件（USER_MEASURED_HARDWARE / USER_PURCHASED_HARDWARE）**、**几何审计提取（AUDITED_GEOMETRY）**、**候选/对照（ASSUMED_CANDIDATE）**、**运动/传感器/制动近似（GEOMETRIC_APPROX / ASSUMED_BRAKING_MODEL / STRESS_TEST_ONLY）** 与 **占位估价（PLACEHOLDER_MARKET_ESTIMATE_TO_UPDATE）** 分类管理：

| 参数类别 | 核心数值 / 定义 | 真实性标记 | 配置文件 / 结果位置 | 实机落地前校验动作 |
|---|---|---|---|---|
| **B2 实测正常站立姿态与加高护架** | 关节 `q_leg=[0, 0.838, -1.676] rad`、`base_z = 0.5003 m`；加高 4 柱护架 `620–815 mm`（下托盘 `620 mm`、顶 RTK 支架 `815 mm`） | `USER_MEASURED_HARDWARE` | [`configs/robots/unitree_b2.yaml`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/configs/robots/unitree_b2.yaml#L38-L45) | 如更换工装或不同轮胎/足端垫再复尺 |
| **B2 机身外壳尺寸** | 视觉外壳 `x∈[-0.4234, +0.4310]`, `y∈[-0.1489, +0.1489]`, `z∈[-0.1050, +0.2425] m`；大腿护板 `y=±0.2291 m` | `AUDITED_GEOMETRY`（官方 Mesh） | [`configs/robots/unitree_b2.yaml`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/configs/robots/unitree_b2.yaml#L18-L33) | 收到巡25-D STEP 模型后替换重跑 [`geometry/model_audit.py`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/geometry/model_audit.py) |
| **动态腿部扫掠包络（`base_z=0.5003 m`）** | 9 类行走/转向/晃动动作实测：`x∈[-0.6939, +0.4836]`, `y∈[-0.3029, +0.3033]`, `z∈[-0.5331, +0.0908] m`（含趴下 `xmin=-0.7235 m`）；保守 `CropBox` `x∈[-0.670, +0.490]`, `y∈[-0.315, +0.315]`（注：屈膝后摆 `-0.6939 m` 超出 `CropBox` 后缘 `2.39 cm`，已在急停制动核验中硬计入） | `GEOMETRIC_APPROX`（IK 10 动作提取） | [`results/task3_leg_swept_envelope.json`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/task3_leg_swept_envelope.json) | 在巡25-D 真实控制步态下录包校验后腿最大屈膝位置 |
| **Helios 5515 光学与通道角** | 32 线非均匀俯仰角（`[-55°, +15°]`，表 34 p.57）、底座至原点 `+63.5 mm`、径向偏移 **`RX = 0.03498 m`** | `OFFICIAL_SPEC` | [`configs/sensors/helios_5515.yaml`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/configs/sensors/helios_5515.yaml#L9-L39) | —（已严格核对） |
| **Helios 5515 主基准外参（加高 4 柱护架内）** | `mount_xyz=[0.34218, 0.0, 0.1420] m`, `rpy=[0,0,0]`, 底座离地 `642.3 mm`, **光心 `z_base=0.2055 m` / 离地 `0.7058 m`**；4 立柱盲楔前左 `55.2°–67.4°`、后左 `141.4°–154.8°`、后右 `205.2°–218.8°`、前右 `292.6°–304.8°` | `USER_MEASURED_HARDWARE` | [`configs/sensors/helios_5515.yaml`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/configs/sensors/helios_5515.yaml#L65-L71) | 顶部开源支架位置（`0.8867 m`）仅保留作对照参考 |
| **冻结 8 颗贴壳超声波模型（`DYP-A21BYY4W-V1.0`）** | `scheme_b_8_f1_omni`：最小盲区 **`0.03 m`**，有效量程 `0.03–5.00 m`，物理旋转 **`90°` 横装（标称 `70°H×50°V` / 窄角对照 `65°H×40°V`）**；`F_C ([+0.435, 0, -0.060], yaw=0°, p=+10°)`（配鼻下 `+10°` 斜楔座）、`FC1/2 ([+0.400, ±0.081, +0.078], yaw=±52°, p=-10°)`（配 `620 mm` Helios 托盘下挂竖耳+双角座）、`W1/2 ([-0.030, ±0.158, 0.000], yaw=±90°, p=-10°)`（配 `-10°` 侧楔+前后防磕碰护耳，`gap 1.06 cm`）、`RC1/2 ([-0.435, ±0.055, +0.088], yaw=±148°, p=-5°)`（车尾双层台阶支架上层）、`RB_C ([-0.427, 0, -0.060], yaw=180°, p=0°)`（配 `0°` 平面薄法兰）；`3` 组防串扰轮询最坏 **`180 ms`**（含总线 `205 ms`；`2.0 m` 截断可压至 `105/130 ms`）；光滑地 `≤55°` / 粗糙地 `≤75°` | `OFFICIAL_SPEC`（盲区/周期） + `GEOMETRIC_APPROX`（波束/地面回波） | [`configs/sensors/ultrasonic.yaml`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/configs/sensors/ultrasonic.yaml) · [`configs/layouts/ultrasonic_candidates.py`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/configs/layouts/ultrasonic_candidates.py) · [`geometry/scene_builder.py`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/geometry/scene_builder.py) | 实车支架按 `roll=90° / yaw / pitch / xyz` 与实体支架结构图安装（已校验全车支架 9 动作 `0.00%` 自命中、`F_C` 留 `+5°~+10°` 槽口），在厂房水泥地实测粗糙地面临界角；非行走态全局屏蔽超声防撞 |
| **2D 雷达对照候选与玻璃假设** | COIN-D6 (`0.055–12 m`)、STL-19P (`0.03–12 m`, `±5°` 玻璃多回波假设) | `STRESS_TEST_ONLY`（±5°非保证） | [`configs/sensors/lidar_2d.yaml`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/configs/sensors/lidar_2d.yaml) | 按需购样验证真实玻璃角特性 |
| **分区安全与制动模型（任务五/六/八）** | 主减速度基线 **`a = 2.0 m/s²`** + **`1.5 m/s²`** 极限复核（执行死区 `40 ms`、最小余量 `0.10 m`）；侧/前颊 **`0.430 m`**（`<0.48 m` 截断）/ 后 **`0.460 m`**（`<0.50 m` 截断）3D 斜距急停，正前 `0.480 m` 停 + `0.80–1.20 m` 巡逻减速；**连续跟踪 `0` 额外确认帧、突发 `<0.20 m` 近障第 `1` 帧强预制动 (`scale=0.15`) + 第 `2` 帧锁停** + `<3 cm` `OOR` 停后锁存 | `ASSUMED_BRAKING_MODEL` | [`safety/collision_guard.py`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/safety/collision_guard.py) · [`safety/distance_filter.py`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/safety/distance_filter.py) | 用实机 IMU + 里程计做 `0.35–0.40 m/s` 急停与 `0.80 m/s` 减速实测校准减速度下限 |
| **透明玻璃检测模型（任务七）** | 激光穿透/无回波/稀疏噪点 vs `±5°` 假设 vs 超声波 `25°/15°` 衰减压测模型 | `STRESS_TEST_ONLY` | [`experiments/run_task7_glass_scenarios.py`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/experiments/run_task7_glass_scenarios.py) | 现场无框玻璃门/落地墙 `0°~60°` 台架盲测 |
| **传感器与配件单价** | **A21 双角度 `¥93`（实购确认）**；A22 `¥65`、A02 `¥45`、D6 `¥350`、STL-19P `¥450`、串口服务器 `¥180`、线束支架 `¥40/套`（其余占位估价） | `USER_PURCHASED_HARDWARE` (`A21 ¥93`) / `PLACEHOLDER_MARKET_ESTIMATE_TO_UPDATE` | [`configs/sensors/costs.yaml`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/configs/sensors/costs.yaml) | 其余配件按实际采购报价单更新 |
| **独立简化局部规划器** | `SimplifiedLocalPlanner` + `LayeredLocalCostmap` (含双通道隔离、`<0.85 m` 矮障记忆与有限减速度动力学) | `STANDALONE_BENCHMARK_PLANNER` | [`navigation/local_planner.py`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/navigation/local_planner.py) | 对接厂家实车导航栈前，用作多传感器布局与安全闭环对照基线 |


---

## 5. M5 扩展预研增量基线（TOFSense-M S IP66、防跌落判据与同距归因）

在严格冻结 M1–M4 基线（`measured_620_815` 护架 `0.7058 m` 光心 Helios 5515、逐射线 `mujoco.mj_ray`、8 颗 `DYP-A21BYY4W-V1.0` 横装 `S1` 方案 `¥93/颗` 实购单价、`0.8 m/s` 巡逻 / `0.4 m/s` 绕障、主制动 `2.0 m/s²` 与湿滑复核 `1.5 m/s²`）的前提下，M5 补充固态面阵 ToF 扩展建模与导航/防跌落约束（详见 [`tofsense_ms.yaml`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/configs/sensors/tofsense_ms.yaml) 与 [`costs.yaml`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/configs/sensors/costs.yaml)）：

1. **TOFSense-M S（IP66 防水固态面阵 ToF）物理参数与光学约束**：
   - 波长与外观：`940 nm` 红外面阵 dToF，外壳尺寸 `35.8 × 13.3 × 8.3 mm`，防护等级 `IP66`。
   - 视场与分辨率：`45° × 45°`（对角 `65°`）；主基线 `8×8 @ 15 Hz`（单帧 `66.7 ms`），灵敏度对照模式 `4×4 @ 60 Hz`（单帧 `16.7 ms`）；最小盲区 `0.015 m`，典型精度 `±1.5 cm`（仿真按 `noise_sigma = 0.0075 m` 高斯噪声 + `2×2` 子射线一致容差 `0.20 m` 建模）。
   - 三档环境光量程截断：室内 `600 lx -> 4.00 m`、阴天 `60 klx -> 2.00 m`、**室外强光 `100 klx -> 1.20 m`**（超量程返回无效状态位）。
   - 光学防作弊约束：`940 nm` 红外光严格穿透透明玻璃直达后方实体；代价地图 `tof_obstacle_layer` / `tof_cliff_layer` 独立存储并与 `lidar_layer`、`ultrasonic_layer` 取逐栅格 `max()` 融合，**严禁 ToF/LiDAR 自由空间清场射线擦除超声波层的玻璃占据**。
2. **最优选位与 9 类运动避腿/自滤波冻结坐标（`high_shell_z+0.08` 与后向 `T5`）**：
   - 弃用 `z=+0.18 m`（护架前缘实测遮挡 Helios 5515 前向光束 **`12.25%` / `200` 射线**）与 `z=-0.06 m`（趴卧/屈膝态壳底离地仅 **`9.8 cm`**）；冻结单颗/前向安装于 **`z = +0.08 m`（壳体上沿，离地 `0.5803 m`、`lie_ground_clear = 23.8 cm`）、下俯角 `-40°`**，实现 Helios `0.0%` 自遮挡与全 9 类运动 `0.0%` 腿部自遮挡，同时在 `100 klx` 最坏 `±8°` 晃动下保持 `2/8` 行 Criterion B（`12°` 下坡 `< 1.05 m`）有效观测、脚下盲区 `28.8 cm < 30 cm`。
   - **收敛后向 `T5` 主方案（`T5_S1_2xTOF_Rsplay`）冻结坐标（避开 `RC` 与 Helios `-10°` 通道 `+0.0746 m`）**：严格遵循 ROS 右手系（`+X` 前、`+Y` 左、`-Y` 右），在后颊超声 `RC1/RC2`（`[-0.435, ±0.055, +0.088]`）下方 **`-23 mm`** 错层采用交叉斜装：
     - **`TOF_RL_cross`（命名按视场瞄向）**：物理装于**车尾右侧 `y = -0.055 m`（`RC2` 正下方）**，坐标 **`[-0.435, -0.055, +0.065]`**，`yaw = 162°`（瞄左后）、`pitch = -40°`；
     - **`TOF_RR_cross`（命名按视场瞄向）**：物理装于**车尾左侧 `y = +0.055 m`（`RC1` 正下方）**，坐标 **`[-0.435, +0.055, +0.065]`**，`yaw = 198°`（瞄右后）、`pitch = -40°`。
     - 实测接入全车实体支架（`sensor_bracket_mode="frozen_b8_t5"`）后：与 `RC1/RC2` 共存 **双向 `0` 挡光**、`Helios` 仅被双片 `3.6 mm` 竖筋在 `-10°` 擦挡 **`2/6257`（`0.032%`）**（底座/横板/夹座均 `0` 线）、`8×A21` 9 动作 `0.00%`、完整覆盖两条后立柱盲楔（`141.4°–154.8°` 与 `205.2°–218.8°`）并保持 `180°` 中心重叠 **`9.0°`**，`100 klx ±8°` 晃动判据 B **`2/8`**，加工公差带实测为 **`z ∈ [+0.055, +0.065] m`**、**`pitch ∈ [-43.0°, -39.0°]`**、**`splay ∈ [17.0°, 20.0°]`**。全运动序列极值擦边打腿仅为 **`6.25%`**（对照：`T_R1` 车尾单颗 `[-0.435, 0.0, +0.080], 180°, -35°` 漏覆立柱盲楔；前外八 `TOF_FL/FR_splay` `[0.425, ±0.095, +0.080], ±20°, -40°`；侧向 `TOF_L/R_side` `[0.05, ±0.16, +0.080], ±90°, -40°`）。
3. **防跌落阶跃判据、扫掠腿自滤波与同距实体归因规则**：
   - 防跌落检测器（[`dropoff_detector.py`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/safety/dropoff_detector.py)）：内建 `base_link` 最外缘扫掠腿几何自滤波 `_is_self_leg_or_body_point`（`x ∈ [-0.72, 0.50], |y| ≤ 0.32, z < 0.16`），结合机身 IMU 滚转/俯仰与本体高度 `base_z_m` 校准，使 `T5` 极值角 `6.25%` 擦腿归零（全运动 `0` 误悬崖 / `0` 误障碍）；仅当有效接地像素出现连续悬空缺口或相对前序有效行突降超过物理阶跃阈值时触发跌落急停，且低矮障碍入图采用 `obstacle_min_z_m = 0.095 m` 以免疫 `10°` 下坡折线铰接误报并完整保留 `15 cm` 实体低路沿（`K_opaque_curb_15cm`）。
   - 同距实体归因与时间快照对齐（[`local_costmap.py`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/navigation/local_costmap.py)）：当 `ToF` 或 `Helios 5515` 在对应超声回波 `timestamp`（匹配 `±0.12 s` 历史实体快照、`±0.08 m` 同距容差、含 `+14°` 边缘滞后裕度）的 `±3°` 方向明确命中实体障碍时，允许收窄该笔超声宽弧只保留实体命中区，从而消除窄缝（`B` 场景）中 70° 宽波束对两侧可通行通路的冗余涂抹（无前向 ToF 的 `T5` 模式下保持稳妥 `STOP_OK`）；无同距实体命中（透明玻璃）时保留完整超声防护弧。
   - **BOM 口径声明**：除用户实购 `DYP-A21BYY4W-V1.0`（`¥93/颗`，`USER_PURCHASED_HARDWARE`）与 M 裸版淘宝参考价 `¥126` 外，`TOFSense-M S (IP66)` `¥168/颗`、`5V` 降压 `¥25`、`USB-to-CAN` 适配器 `¥120` 均标注为 `PLACEHOLDER_ESTIMATE`，单颗节点含防水线束支架 `¥40`（`¥208/颗`），增量系统首颗起装需加配 `¥145` 共用电源/CAN 配件（`T5` 双颗含配件增量 `+¥561`，总计 `¥1,805`）。
