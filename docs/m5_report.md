# M5 扩展预研交付报告：TOFSense-M S (IP66) 选位、颗数 ROI、后向 T5 收敛与防跌落/近场绕障联合仿真

**结论先行**：在严格冻结 M1–M4 底座（`measured_620_815` 护架、`0.7058 m` 光心 Helios 5515、8 颗贴壳横装 A21 `S1` 方案 `¥93/颗` 实购单价、`0.8 m/s` 巡逻 / `0.4 m/s` 绕障、主制动 `2.0 m/s²` 与湿滑极限复核 `1.5 m/s²`）下：
1. **单颗选位与俯角冻结**：前向/单颗 `TOFSense-M S` 的唯一工程甜点高度为躯壳上沿 **`z = +0.08 m`（离地 `0.5803 m`）**、下俯 **`-40°`**（`z = +0.18 m` 会遮挡 Helios 前向近场射线 **`12.25% / 200 线`**，`z = +0.08 m @ -30°` 在 `±8°` 晃动下 `100 klx` 判据 B 归零至 **`0/8` 行**）。
2. **本轮方案收敛与结构最终定型（`T5_S1_2xTOF_Rsplay` @ `z = +0.065 m` 下错 `RC1/RC2 -23 mm`）**：
   - 在实车错层干涉复核中发现：Helios 5515 的 `-10.0°` 通道激光在尾端 `x = -0.435 m` 处高度恰为 **`z = +0.0746 m`**（仅错 `-15 mm` 到 `z = +0.073 m` 会撞入 `-10°` 光束造成 `0.28% / 6` 线遮挡，而上错 `+15 mm` 到 `+0.103 m` 会使强光晃动判据 B 跌回 `1/8` 不达标）。
   - 据此定量冻结最终错层高度为 **`z = +0.065 m`（`RC1/RC2` 下方 `-23 mm`）**，按 ROS 右手系防呆装机如下（增量 BOM **`+¥561`** `PLACEHOLDER_ESTIMATE` / 总 **`¥1,805`**）：
     - **`TOF_RL_cross`（按视场瞄向命名）**：装于**车尾右侧 `y = -0.055 m`（`RC2` 正下方 `23 mm`）**，`[-0.435, -0.055, +0.065] m`，`yaw = 162°`（跨中线瞄向**左后方**）、`pitch = -40°`；
     - **`TOF_RR_cross`（按视场瞄向命名）**：装于**车尾左侧 `y = +0.055 m`（`RC1` 正下方 `23 mm`）**，`[-0.435, +0.055, +0.065] m`，`yaw = 198°`（跨中线瞄向**右后方**）、`pitch = -40°`。
   - **实测达成**：与 `RC1/RC2` 实体同场共存 **双向 `0` 挡光**、Helios 5515 后向自遮挡 **`0.00%`（`0` 线）**，完整覆盖 `3.02 m` 车尾盲梯形与两条后立柱盲楔（`141.4°–154.8°`、`205.2°–218.8°`）并在 `180°` 保有 **`9.0°`** 正重叠，`100 klx ±8°` 晃动判据 B **`2/8`（PASS）**；经 [`_is_self_leg_or_body_point`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/safety/dropoff_detector.py#L53-L55) 自滤波后，全动态步态 **`0` 误悬崖、`0` 误障碍**，后向 `D4 / D4b / D4c` 在 `a = 2.0` 与 `1.5 m/s²` 下 **`3/3` 全通过**（`1.37 s / 0.30 s / 0.23 s` 与湿滑 `1.43 s / 0.37 s / 0.23 s`），后矮障 `C` 余量 **`34.8 cm`**，玻璃回归 `100%` 安全；而车尾单颗 `T_R1` 在 `D4b / D4c` 均直接坠落。

---

## 1. 交付清单与可视化成果索引

- 仿真主脚本：[`run_m5_tofsense_dropoff.py`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/experiments/run_m5_tofsense_dropoff.py)
- 传感器模型与防跌落/自滤波检测器：[`tofsense_ms.py`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/sensors/tofsense_ms.py)、[`dropoff_detector.py`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/safety/dropoff_detector.py)
- 分层代价地图与同距实体归因：[`local_costmap.py`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/navigation/local_costmap.py)、[`local_planner.py`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/navigation/local_planner.py)
- 实验一（单颗前向）热力图 & 原始表：[`m5_tofsense_mount_sweep.png`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/m5_tofsense_mount_sweep.png)、[`m5_tofsense_mount_sweep.csv`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/m5_tofsense_mount_sweep.csv)
- 实验一 b（`T5` 后向 4 装位 × 4 外八角 × 3 俯角）热力图 & 原始表：[`m5_t5_rear_mount_sweep.png`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/m5_t5_rear_mount_sweep.png)、[`m5_t5_rear_mount_sweep.csv`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/m5_t5_rear_mount_sweep.csv)
- **实验一 c（`T5` 同场共存与机械加工公差带扫描）图 & 原始表**：[`m5_t5_tolerance_band.png`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/m5_t5_tolerance_band.png)、[`m5_t5_tolerance_sweep.csv`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/m5_t5_tolerance_sweep.csv)
- 实验二/三 ROI 矩阵图（`10` 方案 × `21` 场景）& 原始表：[`m5_tofsense_roi_matrix.png`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/m5_tofsense_roi_matrix.png)、[`m5_tofsense_roi_matrix.csv`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/m5_tofsense_roi_matrix.csv)
- 全量结构化摘要 JSON（`1056.4 s` 全跑生成）：[`m5_tofsense_summary.json`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/m5_tofsense_summary.json)
- 三维视场与盲区填补叠加图（[`m5_tofsense_viewer.py`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/visualization/m5_tofsense_viewer.py)）：[`m5_sensor_fov_3d_overlay.png`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/m5_sensor_fov_3d_overlay.png)、[`m5_t5_rear_fov_3d_overlay.png`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/m5_t5_rear_fov_3d_overlay.png)
- MuJoCo 实时交互查看器：[`m5_interactive_viewer.py`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/visualization/m5_interactive_viewer.py)
- 配置与基线：[`env_and_params.md`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/docs/env_and_params.md)、[`tofsense_ms.yaml`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/configs/sensors/tofsense_ms.yaml)、[`costs.yaml`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/configs/sensors/costs.yaml)

---

## 2. 实验一：单颗选位（`z × pitch`）与 `4×4 @ 60 Hz` 灵敏度对照

依据 [`m5_tofsense_mount_sweep.csv`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/m5_tofsense_mount_sweep.csv) 与 [`m5_tofsense_summary.json`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/m5_tofsense_summary.json)（`experiment1_mount_grid`、`experiment1_meta`）：

| 候选高度（相对基座） | 下俯角 `pitch` | Helios 5515 前向遮挡 | 9 类运动最大腿部遮挡 | 趴卧离地余量 | `100 klx` 有效接地行 | `100 klx` 判据 B 行数（名义 / `±8°` 晃动） | `CropBox +0.49 m` 前方盲区 | `30 cm` 悬崖 `100 klx` 检出距离 | 是否甜点 |
|---|---|---|---|---|---|---|---|---|---|
| `low_shell_z-0.06` (`0.440 m`) | `-40°` | `0.0%` (`0` 线) | `0.0%` | **`9.8 cm`** | `7/8` | `5/8` / `3/8` | `20.3 cm` | `48.0 cm` | 否（趴卧壳底余量偏低） |
| `high_shell_z+0.08` (`0.580 m`) | `-30°` | `0.0%` (`0` 线) | `0.0%` | `23.8 cm` | `4/8` | `1/8` / **`0/8`** | `44.1 cm` | `40.0 cm` | 否（晃动下判据 B 归零、盲区过大） |
| `high_shell_z+0.08` (`0.580 m`) | `-35°` | `0.0%` (`0` 线) | `0.0%` | `23.8 cm` | `5/8` | `2/8` / `1/8` | `36.0 cm` | `42.0 cm` | 否（脚下盲区 `> 30 cm`） |
| **`high_shell_z+0.08` (`0.580 m`)** | **`-40°`** | **`0.0%` (`0` 线)** | **`0.0%`** | **`23.8 cm`** | **`6/8`** | **`3/8` / `2/8`** | **`28.8 cm`** | **`42.0 cm`** | **唯一甜点（`PASS`）** |
| `upper_brow_z+0.18` (`0.680 m`) | `-40°` | **`12.25%` (`200` 线)** | `0.0%` | `33.8 cm` | `5/8` | `2/8` / `1/8` | `32.8 cm` | `38.0 cm` | 否（严重遮挡主雷达） |

- **`4×4 @ 60 Hz` 对照（`z = +0.08 m, pitch = -40°`）**：仅余 `3/4` 有效接地行，判据 B 名义 `2/4`、**`±8°` 最坏晃动仅 `1/4` 行**，脚下盲区扩大至 **`32.7 cm (> 30 cm)`**（`-30° / -35°` 晃动下判据 B 均跌为 `0/4`），故主基线锁死 **`8×8 @ 15 Hz`**。
- **单颗正后对照 `TOF_RB_C`（`[-0.435, 0.0, +0.080]`）**：微调俯角至 **`-35°`** 实现全 9 类运动 **`0.0%` 自遮挡**。

---

## 3. 实验一 b & c：`T5` 后向选位、同场共存核验与机械加工公差带

依据 [`m5_t5_rear_mount_sweep.csv`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/m5_t5_rear_mount_sweep.csv)、[`m5_t5_rear_mount_sweep.png`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/m5_t5_rear_mount_sweep.png)、[`m5_t5_tolerance_sweep.csv`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/m5_t5_tolerance_sweep.csv) 与 [`m5_t5_tolerance_band.png`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/m5_t5_tolerance_band.png)：

### A. 4 组后装位 × 外八角 × 俯角对比（Exp 1b）

| 候选安装构型（相对 `RC1/RC2 +0.088 m`） | `yaw / pitch` | Helios 后向遮挡 | 全运动原始打腿率（最坏动作） | 自滤波后误悬崖 / 误障碍帧 | `100 klx` 判据 B（名义 / `±8°` 晃动） | 后膝 (`-0.694 m`) 外盲区 | 后立柱盲楔覆全 + `180°` 重叠 | 综合判定 |
|---|---|---|---|---|---|---|---|---|
| 同侧外移 `outward_y100_z088` (`y=±0.100`) | `180±18° / -40°` | `0.0%` | **`34.38%`** (`turn_arc_left_right`) | `0 / 0` | `3/8` / `2/8` | `8.5 cm` | 是（`+9.0°`） | 反证淘汰（打腿超限） |
| 同侧下错 `lower_y055_z060` (`z=+0.060`) | `180±18° / -40°` | `0.0%` | **`28.12%`** (`turn_arc_left_right`) | `0 / 0` | `3/8` / `2/8` | `6.9 cm` | 是（`+9.0°`） | 反证淘汰（打腿偏高） |
| 同侧上错 `upper_y055_z112` (`z=+0.112`) | `180±18° / -40°` | **`0.28%` (`6` 线)** | **`21.88%`** (`walk_forward`) | `0 / 0` | `3/8` / **`1/8 (FAIL)`** | `9.9 cm` | 是（`+9.0°`） | 反证淘汰（遮主雷达+强光失效） |
| `cross_y055_z065`（下错 `-23 mm` 交叉） | `180±18° / -30°` | `0.0%` | `4.69%` | `0 / 2` | `2/8` / **`0/8 (FAIL)`** | `22.1 cm` | 是（`+9.0°`） | 淘汰（`-30°` 强光判据 B 归零） |
| `cross_y055_z065`（下错 `-23 mm` 交叉） | `180±18° / -35°` | `0.0%` | `6.25%` | `0 / 2` | `2/8` / **`1/8 (FAIL)`** | `14.2 cm` | 是（`+9.0°`） | 淘汰（`-35°` 晃动仅 `1/8`） |
| `cross_y055_z065`（下错 `-23 mm` 交叉） | `180±15° / -40°` | `0.0%` | `4.69%` | `0 / 0` | `3/8` / `2/8` | `7.2 cm` | **否**（缺 `141.4°` 外沿） | 淘汰（后立柱盲楔覆盖不足） |
| **`cross_y055_z065`（`T5` 终版冻结）** | **`180±18° / -40°`** | **`0.0%` (`0` 线)** | **`6.25%`** (`turn_in_place`) | **`0 / 0`** | **`3/8` / `2/8 (PASS)`** | **`7.2 cm`** | **全覆盖（`[139.5°,220.5°]`, ov=`+9.0°`）** | **冻结最优（`PASS`）** |
| `cross_y055_z065`（下错 `-23 mm` 交叉） | `180±20° / -40°` | `0.0%` | `6.25%` (`turn_in_place`) | `0 / 0` | `3/8` / `2/8` | `7.2 cm` | 是（`+5.0°`） | 公差边界可行（重叠偏小） |
| `cross_y055_z065`（下错 `-23 mm` 交叉） | `180±22° / -40°` | `0.0%` | `9.38%` (`strafe_left`) | `0 / 0` | `3/8` / `2/8` | `7.2 cm` | 是（`+1.0°`） | 备选边界（中心重叠仅 `1°`） |
| `T_R1` 车尾单颗对照 (`[-0.435, 0, +0.080]`) | `180° / -35°` | `0.0%` | `0.0%` | `0 / 0` | `2/8` / `1/8` | `15.1 cm` | **否**（`[157.5°, 202.5°]`） | 对照基线（漏后立柱楔） |

### B. 车尾双层台阶支架与全车 10 颗安装支架实体审计 + 公差带（Exp 1c）

- **为何仅车尾 `RC1/RC2` 显式加高（以及全车其余 6 颗贴壳探头需要什么支架）**：
  - 实测 [`base_link.obj`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/assets/unitree_mujoco/unitree_robots/b2/assets/base_link.obj) 车尾壳面最尖端仅到 `x = -0.4234 m`、顶部最高仅到 **`z = +0.0745 m`**（向上且向前内缩）；而 `RC1/RC2` 为同时避开 `roll_pitch_sway` 后小腿、让开下方 `T5 (+0.065 m)` 并穿行 Helios `-10° (+0.0746 m)` 与 `-8° (+0.1012 m)` 两束激光之间，必须通过**车尾双层台阶支架**悬托在 `[-0.435, ±0.055, +0.088]`（距壳 `3.80 cm`）。
  - 其余 6 颗贴壳 `A21`（实测壳隙 `1.06–1.26 cm`）按局部法线核对：仅 `RB_C` 为 `0.0°` 平面正贴（配**平面薄法兰压圈**）；`F_C` 需配**鼻下 `+10°` 调角斜楔座**（跨接 `-33.5°` 下斜倒角）；`FC1/FC2` 经 **`620 mm` Helios 托盘外沿下挂 `33 mm` 竖耳配 `±52°/-10°` 双角座**；`W1/W2` 需配 **`-10°` 贴壁斜楔座 + 前后低矮防磕碰护耳**。
- **MuJoCo 全实体支架共存实测（`sensor_bracket_mode="frozen_b8_t5"`, [`scene_builder.py`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/geometry/scene_builder.py) `full_bracket_audit`）**：
  - 在 MuJoCo 车尾与车身刚体上完整建入主底座板（`[-0.428..-0.386, ±0.062, +0.0685..+0.0725]` 锚固尾盖顶脊）、下层 `T5` `-40°` 斜槽、双片 `3.6 mm` 顺光线竖筋、上层 `RC1/RC2` 横板（`z = +0.0825 m`）与全车前/侧/后斜楔护耳后实测：
    - `Helios 5515` 全向 `0.2°` 扫描：**仅双片竖筋在 `-10.0°` 单通道擦挡 `2 / 6257` 线（`0.032%` 后向 / 每侧各 `1` 线，`rear_bk_riser_L / rear_bk_riser_R`）**，主底座板、上横板、`T5`/`RC1/2` 夹座与全车前/侧适配座均 **`0` 线遮挡**；
    - 全车 `8× A21`（`169` 射线）9 类步态自命中 **`0.00%`**（趴下最坏 `5.92%`）、`T5` 静态支架碰撞 **`0` 线**、全动作自滤波后 **`0 / 0` 误悬崖/误障碍**（同场包围盒 `TOF_RL/RR` 与 `RC1/RC2` 互挡均为 **`0`**）。
  - 视场与自滤波包络关系见 [`m5_t5_rear_fov_3d_overlay.png`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/m5_t5_rear_fov_3d_overlay.png)（最近 Row 7 地面中心落点 **`x = -0.766 m`**，位于 `-0.72 m` 自滤波盒外侧 **`4.6 cm`**，不误删真实悬崖）。
- **实车支架加工三轴全合格公差带**（见 [`m5_t5_tolerance_band.png`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/m5_t5_tolerance_band.png) 与 [`m5_t5_tolerance_sweep.csv`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/m5_t5_tolerance_sweep.csv)）：
  - **垂直安装高度 `Z`**：允许窗口 **`[+0.055, +0.065] m`**（即 **`z = +0.065 m (+0 / -10 mm)`**，紧邻 `RC1/RC2` 下方 `23–33 mm`；若加工在 `+0.067..+0.073 m` 之间会撞上 Helios `-10°` 通道遮挡 `0.28%`，若上错到 `+0.103 m` 则判据 B 跌至 `1/8` 直接失效）；
  - **下俯角度 `pitch`**：允许窗口 **`[-43.0°, -39.0°]`**（即 **`-40° +1° / -3°`** 或名义按 `-41° ± 2°` 加工；注意一旦偏平到 **`-38°`** 即出现 `1` 帧误障碍，**`-37°`** 强光晃动判据 B 跌回 `1/8`）；
  - **外八偏航半角 `splay`**：允许窗口 **`[17.0°, 20.0°]`**（即 **`18° +2° / -1°`** 或名义 `18.5° ± 1.5°`；一旦收窄到 **`16°`** 即会漏掉两条后立柱盲楔最外沿 `141.4° / 218.8°`）。

---

## 4. 实验二 & 三：全矩阵对比（`T0–T5`, `T_R1`, `T_rep` × `21` 场景）与湿滑 `a = 1.5 m/s²` 复核

依据 [`m5_tofsense_roi_matrix.csv`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/m5_tofsense_roi_matrix.csv)、[`m5_tofsense_roi_matrix.png`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/m5_tofsense_roi_matrix.png) 与 [`m5_tofsense_summary.json`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/m5_tofsense_summary.json)（`10` 组方案 × `21` 场景 = `210` 组 `a = 2.0 m/s²` 主实验）：

| 方案代号 | 硬件配置（基于 `Helios + 8×贴壳A21 S1`） | 增量 BOM vs S1 (`PLACEHOLDER_ESTIMATE`) | 正前跌落 (`D1–D3`) | 后向跌落 (`D4 / D4b / D4c`) | 全向跌落 (`x/7`) | 坡道/晃动误急停 (`D6/G/H`) | 窄缝 `B` (`1.26 m`) | 后矮障 `C` 腿余量 | `K_glass / K_opaque` | 透明玻璃回归 (`A/D/E/K_g/L`) | 总通过 (`x/21`) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `T0_S1_only` | `8×A21 + 0×ToF` | `+¥0`（总 `¥1,244`） | `0/3` | `0/3` (`全跌`) | `0/7` | `0` | `STOP_OK` (`15.4 cm`) | `30.1 cm` | `7.6 / 18.1 cm` | **100% 安全** | `14/21` |
| `T_R1_1xTOF_R` | `S1 + 后中 1 颗 (-35°)` | `+¥353`（总 `¥1,597`） | `0/3` | **`1/3`** (`D4 PASS`, **`D4b/D4c 坠落`**) | `1/7` | `0` | `STOP_OK` (`24.1 cm`) | **`34.8 cm`** | `7.6 / 18.1 cm` | **100% 安全** | `15/21` |
| **`T5_S1_2xTOF_Rsplay`** | **`S1 + 后交叉 2 颗 (-23mm, 180±18°, -40°)`** | **`+¥561`（总 `¥1,805`）** | `0/3` | **`3/3`（`D4/D4b/D4c` 全防）** | **`3/7`** | **`0`** | **`STOP_OK` (`24.1 cm`)** | **`34.8 cm`** | **`7.6 / 18.1 cm`** | **100% 安全** | **`17/21`** |
| `T1_S1_1xTOF_F` | `S1 + 前中 1 颗 (-40°)` | `+¥353`（总 `¥1,597`） | `2/3` (`D3` 坠落) | `0/3` | `2/7` | `0` | `STOP_OK` (`23.2 cm`) | `30.1 cm` | `7.6 / 18.1 cm` | **100% 安全** | `16/21` |
| `T1_4x4_60Hz` | `S1 + 前中 1 颗 4×4@60Hz` | `+¥353`（总 `¥1,597`） | `2/3` (`D3` 坠落) | `0/3` | `2/7` | `0` | `STOP_OK` (`24.3 cm`) | `29.8 cm` | `7.1 / 18.1 cm` | **100% 安全** | `16/21` |
| `T2_S1_2xTOF_FR` | `S1 + 前 1 + 后中 1` | `+¥561`（总 `¥1,805`） | `2/3` (`D3` 坠落) | `1/3` (`D4b/D4c` 坠落) | `3/7` | `0` | `STOP_OK` (`23.2 cm`) | `34.8 cm` | `7.6 / 18.1 cm` | **100% 安全** | `17/21` |
| `T3_S1_2xTOF_Fsplay` | `S1 + 前外八 2 颗 (±20°, -40°)` | `+¥561`（总 `¥1,805`） | **`3/3`** | `0/3` | `4/7` (`+D5`) | `0` | **`BYPASS` (`17.6 cm`)** | `30.1 cm` | `7.6 / 17.1 cm` | **100% 安全** | `18/21` |
| `T4a_S1_4xTOF_Omni` | `S1 + 前 1 + 后中 1 + 侧 2` | `+¥977`（总 `¥2,221`） | `2/3` (`D3` 坠落) | `1/3` (`D4b/D4c` 坠落) | `4/7` | `0` | `STOP_OK` (`23.2 cm`) | `34.8 cm` | `7.6 / 18.1 cm` | **100% 安全** | `18/21` |
| `T4b_S1_5xTOF_Omni` | `S1 + 前外八 2 + 后中 1 + 侧 2` | `+¥1,185`（总 `¥2,429`） | **`3/3`** | `1/3` (`D4b/D4c` 坠落) | `5/7` | `0` | **`BYPASS` (`17.6 cm`)** | `34.8 cm` | `7.6 / 17.1 cm` | **100% 安全** | `19/21` |
| `T_rep_6xUS_2xTOF` | `6×A21 (撤 F_C/RB_C) + 前后 2 ToF` | `+¥295`（总 `¥1,539`） | `2/3` | `1/3` | `3/7` | `0` | `BYPASS` (`24.0 cm`) | `34.8 cm` | **`COLLIDE (1.3cm)` / `18.1 cm`** | **失败（`K_glass 1.3 cm` 撞）** | `16/21` |

> **BOM 计价口径说明**：`DYP-A21BYY4W-V1.0` 按用户实购含税价 **`¥93/颗`**（`USER_PURCHASED_HARDWARE`）+ 防水线束支架 `¥40/颗` 核算；`TOFSense-M S (IP66)`（`¥168/颗`）、`5V` 稳压模块（`¥25`）、工业隔离 `USB-to-CAN` 适配器（`¥120`）均属 **`PLACEHOLDER_ESTIMATE`**（淘宝无防水壳 `M` 裸版参考价 `¥126/颗`）。

### 核心收敛机制与对照结果解读

1. **车尾 `1` 颗（`T_R1`） vs 下错交叉 `2` 颗（`T5 @ z=+0.065 m`）**：
   - **`M5_D4_rear_dock30_100klx`**：`T_R1`（`1.50 s`）与 `T5`（`1.37 s`）均安全停稳；
   - **`M5_D4b_rear_angled30_corner`（倒车 `-0.4 m/s` 遇 `30°` 斜角月台）**：`T_R1` 视场内侧窄于斜角并于 `1.30 s` 踩空坠落；`T5` 装于右尾 `RC2` 下方的 **`TOF_RL_cross`（`139.5°–184.5°` 跨中线向左后扫描）** 于 **`0.30 s`** 即提前锁停零踩空；
   - **`M5_D4c_inplace_yaw_rear_cliff`（贴崖 `0.6 rad/s` 原地转向）**：`T_R1` 漏覆左后立柱盲楔（`141.4°–154.8°`）于 `0.20 s` 坠落；`T5` **`0.23 s`** 刹停转向，且在 `C` 场景将后方矮障净距从 `30.1 cm` 提升至 **`34.8 cm`**。
2. **场景 `B`（`1.26 m` 窄缝）在 `T5` 下的如实结论**：在无前向 ToF、仅靠 `Helios 5515 + 8×贴壳 A21` 时，场景 `B` 维持安全保守停机 **`STOP_OK`（`24.1 cm`，`0` 碰撞）**。
3. **湿滑地面 `a = 1.5 m/s²` 灵敏度复核**（`wet_limit_a15_checks` 共 `40` 组）：`T5` 在 `M5_D4` (`1.43 s`)、`M5_D4b` (`0.37 s`)、`M5_D4c` (`0.23 s`)、`M5_D6` (`3.53 s`, `0` 误急停)、`K_opaque` (`18.8 cm`) 与 `L` (`25.7 cm`) 全部通过，`B` 维持 `STOP_OK` (`23.4 cm`)；`T_R1` 与同配单后 ToF 的 `T4b` 仍在 `D4b / D4c` 坠落。

---

## 5. 全仓库 `pytest` 回归验证

在完成全部代码修改与 `1056.4 s` 全量仿真及出图后，执行全仓库回归测试（[`test_m1_core.py`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/tests/test_m1_core.py) 至 [`test_m5_tofsense.py`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/tests/test_m5_tofsense.py)）：
- 命令：`PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -p no:cacheprovider tests/ -v`
- 结果：**`33 passed`**（`0` 跳过、`0` 失败，含全车实体安装支架零干扰专项回归）。
