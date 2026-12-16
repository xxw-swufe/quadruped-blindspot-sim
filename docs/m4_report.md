# M4 阶段交付报告：分层代价地图、Task 5–6 耦合避障闭环、2D 激光 ROI 对比与 Isaac Sim 5.1.0 复核

> **工程基线与边界声明**：
> 1. **对齐构型**：全套 M4 仿真（MuJoCo 闭环 + Isaac Sim Stage-2 复核）严格运行于 **M1 实测加高护架（`620–815 mm`、`base_z = 0.5003 m`、`q_leg = [0, 0.838, -1.676]`、`mj_ray` 逐射线）+ M2 冻结 8 颗贴壳横装 `DYP-A21BYY4W-V1.0` (`scheme_b_8_f1_omni`, `H70×V50`, `F_C=+10°`, `FC/W=-10°`, `W z=0.000 m`, `RC z=+0.088 m`, `RB_C=-0.427 m/0°`) + M3 耦合分区急停守卫 (`0.430 / 0.460 / 0.480 m`)**。
> 2. **规划器与真实度声明**：本阶段 [`SimplifiedLocalPlanner`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/navigation/local_planner.py) 为用于客观对比 `S0–S5` 传感器组合的独立简化 DWA 局部规划器，不声称等价于厂家实车全套导航软件。
> 3. **制动假设声明**：闭环动力学的有限减速度（主线 `a = 2.0 m/s²`，湿滑限值 `a = 1.5 m/s²`）与 `~40–50 ms`（`1 tick @ 20 Hz`）执行死区属 **`ASSUMED_BRAKING_MODEL`**，仍须以实机急停标定为准。

---

## 1. M4 核心工程架构：四项关键闭环耦合机制

### 1.1 双层严格隔离代价地图（[`navigation/local_costmap.py`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/navigation/local_costmap.py)）
- **Section 18 硬隔离不变式**：`lidar_layer` 仅接收主/辅激光雷达经斜坡自适应地面滤除与 `conservative_legs` CropBox 裁剪后的 2D 点，并用激光射线清空自由空间；`ultrasonic_layer` 完全独立维护，**激光穿透玻璃击中远墙的射线清晰永远不擦除 `ultrasonic_layer` 中的近场障碍物**，融合层按保守 `np.maximum(lidar_layer, ultrasonic_layer)` 输出。
- **粗糙 `75°` 地面反污染与低矮障碍 `<1.15 m` 记忆保护**：
  - 侧/后向下俯角探头（`-5° / -10°`）配置 `min_ground_clutter_range_m = 0.50 m`（`RB_C = 0.80 m`），在代价地图层面直接忽略粗糙地面回波区间，避免 `~0.59–1.06 m` 地面杂波在地图上涂抹幽灵障碍环；
  - 正前 `F_C (+10°)` 配置 `costmap_ingest_max_range_m = 1.25 m`，低于平地/5°下坡粗糙回波距离（`≥ 1.206 m`），既阻断前向地面回波污染，又保留近距离巡逻低障入图；
  - 对 `< 1.15 m`（`memory_protect_radius_m = 1.15 m`）近区（覆盖 `h = 0.24 m` 矮台阶钻入 `F_C -14.5°` 下沿后的 `0.77–1.10 m` 盲距），常规开放空域衰减仅作用于 `>= 1.15 m`（连续 `>= 6` 帧）；仅当 `F_C` 连续 `>= 22` 帧（`1.10 s`）无中断空域回波时，才对最窄中心视轴 `±10°` 做缓慢衰减，以兼顾绕行通道畅通与矮障持久记忆。
- **低速子栅格无粘滞累积移位（`shift_robot_motion` 修复）**：实测发现低速绕障（`≤ 0.40 m/s @ 20 Hz`，单步仅 `0.02 m < 0.025 m` 半格宽）会导致传统最近邻栅格移位永久舍入归零、障碍弧粘滞在机身前；已改用连续亚栅格残差累积 `(_shift_rem_x, _shift_rem_y, _shift_rem_yaw)` + 整格无损切片平移，彻底消除低速绕行卡滞与模糊漂移。

### 1.2 Task 5 确认延迟与 Task 6 制动余量的闭环耦合（[`safety/distance_filter.py`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/safety/distance_filter.py) · [`navigation/local_planner.py`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/navigation/local_planner.py)）
- **已追踪障碍零额外帧瞬停**：`sudden_jump_prev_window_m = 0.85 m` 窗口内已有前序回波追踪的目标，穿过 `0.430 / 0.460 m` 急停线时直接 **0 额外确认帧锁死急停**；
- **无前兆 `< 20 cm` 突跳第 1 帧强预制动**：突现近障第 1 帧虽需防单帧狗腿抖动确认（`confirm_suspect_frames = 2`），但状态机立即标记 `"D_suspect_prebrake"` 并下发 `suspect_pre_brake_scale = 0.15`；[`SimplifiedLocalPlanner`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/navigation/local_planner.py) 显式区分 `"D_suspect_prebrake"`（对 `vx/vy/wz` 全轴强压至 `0.15×`）与正前巡逻柔减速 `0.8–1.2 m`（仅限幅 `+X` 逼近速度，**不扼杀侧向 `vy` 主动绕行能力**），将突现滑行距由裸等的 `20.98 cm`（碰撞 `-0.98 / -3.37 cm`）压回 **`13.84 cm (a=2.0)` / `15.11 cm (a=1.5)`（全零碰撞）**。

---

## 2. Task 8 闭环对比试验：`S0–S5` × 12 工业场景 A–L（132 回合 MuJoCo 物理闭环）

实验脚本：[`experiments/run_task8_avoidance_and_2d.py`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/experiments/run_task8_avoidance_and_2d.py) · 汇总矩阵图：[`task8_s0_s5_scenarios_matrix.png`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/task8_s0_s5_scenarios_matrix.png) · 明细表：[`task8_s0_s5_scenarios_AJ.csv`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/task8_s0_s5_scenarios_AJ.csv) · JSON：[`task8_summary.json`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/task8_summary.json)

> 全局闭环条件：`base_z = 0.5003 m`、`75°` 粗糙漫反射地面、`200 ms` 传感轮询延迟（`2mFast` 为 `100 ms`）、`1 tick`（`50 ms`）执行死区、有限制动 `a = 2.0 m/s²`（及 `S1` 全 12 场景 `a = 1.5 m/s²` 湿滑复核），同时校核规划足端盒与 M2 实测动态扫掠腿包络（含 `-0.6939 m` 后屈膝外探）。

### 2.1 10 组传感器组合汇总对比与成本 ROI（BOM 依据 [`costs.yaml`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/configs/sensors/costs.yaml)，A21 单价已对齐实购 `¥93`）

| 传感器套件（BOM 口径对齐） | 新增传感器数 | 新增 BOM (RMB) | 碰撞次数 (/12) | **防撞成功 (/12)** | **主动绕行 (/6)** | G/H 误急停 | 最坏扫掠腿余量 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S0_5515_only`（仅主雷达基线） | `0` | `¥0` | `8` | `4 / 12` | `2 / 6` | `0` | `0.000 m` (碰撞) |
| **`S1_5515_8xA21_B8F1`（冻结 8 颗贴壳标准 `H70×V50`）** | **`8`** | **`¥1,244`** | **`0`** | **`12 / 12`** | **`5 / 6`** | **`0`** | **`0.042 m`** |
| `S1n_5515_8xA21_H65V40`（窄角 `H65×V40, Fc=+5°` 对照） | `8` | `¥1,244` | **`0`** | **`12 / 12`** | **`6 / 6`** | `0` | `0.042 m` |
| `S1f_5515_8xA21_2mFast`（`2.0 m` 超时 `100 ms` 延迟） | `8` | `¥1,244` | **`0`** | **`12 / 12`** | **`6 / 6`** | `0` | `0.026 m` |
| `S2_5515_1xD6`（仅加 1 颗后单线 `COIN-D6`） | `1` | `¥510` | `8` | `4 / 12` | `2 / 6` | `0` | `0.000 m` (碰撞) |
| `S2_5515_1xSTL19P`（加 1 颗后单线 `STL-19P`） | `1` | `¥610` | `5` | `7 / 12` | `3 / 6` | `0` | `0.000 m` (碰撞) |
| `S3_5515_2xD6`（加 2 颗侧后 `COIN-D6`） | `2` | `¥900` | `8` | `4 / 12` | `2 / 6` | `0` | `0.000 m` (碰撞) |
| `S3_5515_2xSTL19P`（加 2 颗侧后 `STL-19P`） | `2` | `¥1,100` | `5` | `7 / 12` | `3 / 6` | `0` | `0.000 m` (碰撞) |
| `S4_5515_8xA21_1xD6`（8 颗超声 + 1 颗 `COIN-D6`） | `9` | `¥1,754` | `0` | `12 / 12` | `5 / 6` | `0` | `0.042 m` |
| `S5_5515_8xA21_2xD6`（8 颗超声 + 2 颗 `COIN-D6`） | `10` | `¥2,144` | `0` | `12 / 12` | `5 / 6` | `0` | `0.042 m` |

### 2.2 关键机制对照分析（为什么 2D 激光无法替代 8 颗横装 A21）

1. **普通 2D 单线激光 `COIN-D6`（`S2 / S3`）与无额外传感器 `S0` 同为 `8/12` 碰撞**：
   - `C/F/J`（`h = 0.22 m` 后方/侧后低矮障碍）在 `base_z = 0.5003 m` 下虽落入后腰单线安装面（`~0.56 m`）以下，`2D` 水平扫描面完全从障碍上方掠过；
   - `A/D/E/K/L` 全部包含透明玻璃或低矮亚克力路沿，标准 2D 激光直接穿透并被误清除，与 `S0` 无差异。
2. **抗玻璃 2D 单线 `STL-19P`（`S2 / S3 STL-19P`）仍出现 `5/12` 碰撞**：
   - 在正入射或小斜角无框玻璃（`A, D, E`）下，`±5°` 垂直反射模型帮助拦截了 3 项玻璃碰撞（升至 `7/12`）；
   - 但对 **`C / F / J`（`h = 0.22 m` 矮障）、`K`（`h = 0.24 m` 透明路沿）与 `L`（`0.80 m/s` 高速巡逻遇 `45°` 斜向玻璃门）仍然 `100%` 碰撞**——核心原因是单线激光既无垂直张角覆盖低矮近身盲区，也无法在 `45°` 玻璃墙上获得镜面回波。
3. **冻结 8 颗方案 `S1`（`¥1,244`）与选型定论**：
   - **全向防撞 `12/12`（`0` 碰撞、`0` 误急停）**：覆盖 `A`（前箱+左玻璃墙绕行 `22.6 cm`）、`C/J`（后向 `0.22 m` 矮障含故障退化 `28.6–36.9 cm`）、`D/E`（窄廊侧移 `26.9 cm` 与 `0.60 rad/s` 原地转玻璃角 `13.2 cm`）、`F`（侧后 `0.22 m` 矮障绕行 `13.3 cm`）、`G/H`（粗糙坡道/晃动零误停 `PASS`）、`I`（侧前方突发动态入侵耦合预制动绕行 `4.2 cm`）、`K`（低障钻入 `F_C +10°` 盲角后由 `<1.15 m` 记忆层保护成功绕行 `7.7 cm`）、`L`（`0.80 m/s` 巡逻下先提前减速再经前向 `F_C+FC1/2` 联合绕过 `45°` 玻璃门 **`31.1 cm`**）。
   - **场景 `B` 的真实保守行为（`STOP_OK, 24.2 cm`）**：`B` 中前箱 (`y = -0.28 m`) 与右侧细柱 (`y = -1.54 m`) 实距 `1.26 m`，由于 `70°` 超声波存在合理角向不确定弧，保守安全外扩后局部剩余自由廊宽低于 `0.86 m`（车宽 `0.64 m + 2×0.11 m`），规划器选择在距障 `24.2 cm` 处安全停机而不冒险挤过；当改用窄角 `H65×V40` (`S1n`) 或 `2.0 m` 快速截断 (`S1f`) 时，`B` 升级为主动绕过（`6/6`, 余量 `19.2 / 19.1 cm`），但代价是后向巡逻/低矮绕行余量缩水（`S1n L=16.7 cm`、`S1f I=2.6 cm, K=3.4 cm`）。
   - **标准 `H70×V50 (S1)` vs 窄角 `H65×V40 (S1n)`**：二者均通过 `12/12`，`S1` 在高速斜向玻璃门场景 `L` 保有 **`31.1 cm`** 显著大于窄角 `S1n` 的 **`16.7 cm`**（`I` 为突发 `20 cm` 入侵均保有 `4.2 cm`）。
   - **`S4 / S5`（再叠加 `1–2` 颗 `COIN-D6`）性价比否决**：在已有 `Helios 5515 + 8×A21` 基础上再增加单线 2D 激光（`+¥510` / `+¥900`）未带来任何额外防撞或绕行收益（同为 `12/12` 与 `5/6`），故工程选型**直接冻结 `S1`（仅 `Helios 5515 + 8×DYP-A21`，省去冗余 2D 激光）**。

### 2.3 湿滑路面极限减速度 `a = 1.5 m/s²` 敏感性全测（`S1` × 12 场景）

依据 [`task8_summary.json`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/task8_summary.json) `wet_limit_a15_s1_results`：将全闭环执行制动减速度下调至 **`a = 1.5 m/s²`** 重跑 `S1` 全部 12 个场景后，仍保持 **`12/12` 零碰撞、`G/H` `0` 误停、`5/6` 主动绕行（`B` `STOP_OK 21.9 cm`）**，各动态场景最小扫掠腿间隙为：`A = 20.6 cm`、`C = 27.6 cm`、`D = 25.9 cm`、`E = 13.2 cm`、`F = 13.5 cm`、`I = 4.4 cm`、`J = 35.9 cm`、`K = 8.6 cm`、`L = 26.3 cm`。

---

## 3. 第二阶段 Isaac Sim 5.1.0 (`PhysX`) 高保真模型与射线交叉复核

执行脚本：[`visualization/isaac_sim_verify.py`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/visualization/isaac_sim_verify.py)（`/home/w/isaacsim/python.sh visualization/isaac_sim_verify.py --headless`） · 结果 JSON：[`m4_isaac_sim_stage2_verify.json`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/m4_isaac_sim_stage2_verify.json) · USD 导出：[`b2_nearfield_stage2.usd`](file:///home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim/results/b2_nearfield_stage2.usd)

1. **URDF 实机姿态精确对齐**：基于官方 `b2_description.urdf` 导入 Isaac Sim 5.1.0 (`5.1.0.rc.19.5.1`)，配置全部 `12` 个腿关节至 `q_leg = [0, 0.838, -1.676]`、机高 `base_z = 0.5003 m`，测得 PhysX 世界系包围盒 **`[-0.6527, -0.2291, -0.0175] ~ [0.4310, 0.2291, 0.7428] m`**（总尺寸 `1.0838 × 0.4582 × 0.7603 m`）。
2. **`measured_620_815` 加高护架与 8 颗 `scheme_b_8_f1_omni` PhysX 射线实测交叉校验**：
   - Helios 5515（光心 `z = 0.7058 m`）正前 `x = 1.077 m` 测试箱命中 `0.7000 m`；
   - 前左护架盲楔角度射线精确命中 `/World/B2Cage_FL`（与 M1 MuJoCo `mj_ray` 柱楔一致）；
   - Helios 5515 `-35°` 向后俯视射线被机身背部拦截于 `0.2275 m`（复现 M1 后盲阴影机理）；
   - 后中探头 `RB_C` 对准后方 `h = 0.22 m` 低矮障碍准确命中 **`0.7992 m`**；
   - 贴壳侧腰探头 `W1 ([-0.030, +0.158, 0.000], pitch=-10°)` 对准 `CropBox + 20 cm` 处 `h = 0.30 m` 矮障，PhysX 3D 斜距测得 **`0.4094 m`**（与 MuJoCo 实测 `0.414 m` 偏差 `< 5 mm`，严格 **`< 0.430 m`** 对齐急停线）；
   - 后颊抬高探头 `RC1 (z = +0.088 m, yaw = +148°)` 对后向全束扫掠 **`rc1_z0088_rear_clear_no_selfhit = true`**（零自碰）；
   - 加入车尾双层台阶支架（`/World/RearBracket_*`）后实测：`Helios -10°` 穿行下层 `T5 (+0.0725 m)` 与上层 `RC (+0.0805 m)` 之间 **`helios5515_rear_minus10deg_stepped_bracket_clear = true`**，且 `T5 TOF_RL_cross (-40°)` 精准命中后向场景 **`0.8167 m`**（`t5_rl_rear_ground_hit = true`，无支架或后腿自挡）。

---

## 4. M4 自动化回归测试验收

全仓库回归命令：`PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -p no:cacheprovider tests/ -v`
- 覆盖 M1（`mj_ray` 对称与 `620–815 mm` 净空）、M2（横装 `A21` 与 `8` 颗冻结避腿/延迟）、M3（分区门限、`<3 cm OOR` 锁存、Task 5–6 预制动耦合、3 探头防玻璃）及 M4（代价地图激光/超声隔离、低速亚栅格无粘滞移位、粗糙地防污染与 `<1.15 m` 记忆保护、规划器 pre-brake vs patrol slowdown 区分）。
