# AgileKinematics

中文 | [English](README_EN.md)

基于 NumPy 的 Agile Diana 7 七自由度机械臂运动学库，提供解析正运动学、三种闭式逆解和带数值校正的逆运动学。机器人参数来自 [Diana 7 URDF](Agile/Diana_7/Diana_7.urdf)。

| 固定 TCP · 调节 J7 | TCP 圆轨迹 · 半径 55 mm |
|:---:|:---:|
| ![固定 TCP · 调节 J7](docs/swivel.gif) | ![TCP 圆轨迹 · 半径 55 mm](docs/circle.gif) |

## 功能

- 单组和批量正运动学，支持逐连杆位姿、基座和 TCP 变换。
- 固定 J4、J5 或 J7 的几何逆解、连续跟踪和全局采样搜索。
- 周期限位映射、加权最近解选择和 FK 回代校验。
- 解析几何雅可比、零空间方向和速度投影。
- Viser 交互仿真，使用随仓库提供的 GLB 模型。

## 安装

需要 Python 3.10 或更新版本。第一条命令仅安装核心库，第二条包含测试和可视化依赖。

```bash
python -m pip install -e .
python -m pip install -e '.[test,visualization]'
```

## 快速开始

```python
import numpy as np
from diana_7_solver import Diana7Solver

solver = Diana7Solver()
q = np.array([0.3, -0.5, 0.7, 1.0, -0.4, 0.8, -0.2])
target = solver.get_fk(q)
seed = np.zeros(7)
ok, joints = solver.get_ik(target, seed)
if ok:
    print(joints)
    print(solver.get_fk(joints))
    print(solver.get_jacobian(joints))

# 指定第七关节的物理角度，求其余六个关节
ok, fixed = solver.solve_q7(target, q[6], seed)
```

需要比较不同 J7 角度的候选解时，使用全局搜索。

```python
ok, joints = solver.get_ik(target, seed, num_samples=73, search_mode="global")
```

## 不采样的闭式逆解

如果已知一个关节角，可以分别固定 J4、J5 或 J7，求出其余六轴。三种公式都不需要关节角网格或雅可比迭代。下例用已知关节角生成目标并做回代验证。

```python
pose = solver.get_fk(q)
ok4, fixed4 = solver.solve_q4(pose, q[3], seed)
ok5, fixed5 = solver.solve_q5(pose, q[4], seed)
ok7, fixed7 = solver.solve_q7(pose, q[6], seed, analytical=True)
ok, tracked = solver.get_ik(pose, q + 0.001, search_mode="closed_form")
```

- 跟踪轨迹时，给 `closed_form` 传入上一帧关节角。它分别固定限位内 seed 的 J4、J5 或 J7，汇总三组分支并按权重选择通过限位和 FK 校验的最近候选。它不会自动切换到采样或迭代。三组分支都失败时会返回 `(False, None)`，即使目标在其他冗余角下可达。初始姿态离目标较远时可使用 `analytical` 扩大搜索范围。
- 三个 URDF 的关节固定旋转均使用双精度 π 和 ±π/2。默认 `geometry="urdf"` 直接读取文件，`geometry="nominal"` 将旋转矩阵元素取整以消除三角函数的浮点舍入误差。两者的连杆尺寸和关节限位相同。
- `solve_q7` 默认允许数值校正和迭代回退。指定 `analytical=True` 可仅使用闭式求解和 FK 校验。
- 自由 J7 的 `search_mode="analytical"` 逐样本使用闭式公式，采样与选解方式同 `global`。它不能保证在连续冗余区间上找到最近解。重根和退化位形可能导致候选缺失。

## 类似 SRS 的单参数构型求解

Diana 7 采用 J4 物理角作为连续参数。三个符号分别指定肩部、二次方程根和腕部，共有最多八种离散构型。J4 与参考库的肘平面臂角含义不同。指定构型后可直接求解，无需采样或迭代。

```python
config = solver.get_configuration(q)
ok, recovered = solver.solve_configuration(target, config, seed)
intervals = solver.get_q4_intervals(target)
```

`get_q4_intervals` 只考虑几何可达性与 J4 限位，其他六轴限位由 `solve_configuration` 检查。详见[几何推导与奇异情形](docs/closed_form.md)。运行 `python examples/closed_form_branches.py` 可验证同一目标的八组解。

### 七轴限位下的 J4 可行区间

![固定 TCP 下八个分支的 J4 可行区间](docs/limits.gif)

色条表示各分支通过七轴角度限位检查的区间。绿色对应当前分支，橙线为当前 J4。下例只使用构型的三个符号，搜索整个 J4 几何区间。

```python
ranges = solver.get_feasible_q4_intervals(target, config, tolerance=1e-6)
print(ranges.feasible, ranges.uncertain)
```

算法从几何区间出发，估算每个关节在整段上的角度变化范围，递归细分无法判定的区段。`feasible` 是数值保守估计的可行内区间。`uncertain` 包含触限边界、奇异点和超出计算预算的待确认区段，可能含孤立解。`tolerance` 控制单次细分的停止宽度，合并后的待确认区段可能更宽。结果按周期等价角逐点检查，实际轨迹还需检查绕圈连续性、速度和碰撞。

## 接口与数值约定

角度单位为弧度，长度单位为米。关节顺序为 Joint1 至 Joint7。齐次矩阵按列向量约定，将局部坐标转换到父坐标系。默认世界系与 `base_link` 重合，TCP 与 `ee_link` 重合。可为 `solver.world_to_base` 赋值基座在世界系下的位姿，用 `solver.set_tcp(T)` 设置 TCP 在 `ee_link` 下的位姿。

| 接口 | 返回值 |
| --- | --- |
| `get_fk(q, index=-1)` | 世界系下的 TCP 位姿，传入 0 至 6 可取 Link1 至 Link7 的位姿。单组返回 (4, 4)，批量返回 (N, 4, 4)。 |
| `get_all_fk_mat(q)` | 按 Link1 至 Link7、TCP 排列的 8 个位姿。单组返回列表，批量返回 (N, 8, 4, 4)。 |
| `get_jacobian(q)` | 世界系下的 (6, 7) 雅可比，前三行是 TCP 线速度，后三行是角速度。也支持 (N, 7) 输入。 |
| `get_null_space_velocity(q, v)` | 将关节速度投影到雅可比零空间。仅保证瞬时 TCP 速度为零。 |
| `get_null_space_direction(q)` | 通过 SVD 求得的一个单位零空间方向，符号可能随姿态变化。 |
| `get_ik(target_pose, joint_seed, num_samples=73, search_mode="continuous")` | 成功返回 `(True, joints)`，失败返回 `(False, None)`。 |
| `solve_q4(target_pose, q4, joint_seed)` | 固定 J4，解二次方程。 |
| `solve_q5(target_pose, q5, joint_seed)` | 固定 J5，解四次方程。 |
| `solve_q7(target_pose, q7, joint_seed)` | 固定 J7 的逆解，返回格式同上。 |

- `continuous` 先从 seed 做局部阻尼最小二乘迭代，失败后进入全局搜索。跟踪轨迹时建议将上次成功的解作为下一次 seed。
- `global` 在 J7 限位内均匀采样并加入裁剪到限位内的 seed 角度。首次无解时再检查相邻采样点的中点。按 `||(q - seed) * weight||₂` 选择可行候选，权重通过 `set_ik_nearst_weight(weight)` 设置。有限采样可能漏掉窄区间，奇异位形也可能求解失败，返回失败不能证明目标不可达。
- 默认读取 `Diana_7.urdf`。`Diana7Solver(limit_mode="safe")` 和 `Diana7Solver(limit_mode="soft")` 分别读取对应的限位文件。可用 `get_position_limits()` 查看，或用 `set_position_limits(lower, upper)` 覆盖。FK 直接计算输入角度，IK 校验限位。求解器不检查碰撞、关节速度或路径安全性。

## Viser 仿真

安装 `.[visualization]` 后，运行 `agile-viser-lab` 并打开 [本地页面](http://127.0.0.1:8081)。也可以在仓库根目录任选一条命令启动。

```bash
python examples/viser_demo.py --demo interactive --port 8081
python examples/viser_demo.py --demo j7 --analytical --port 8082
python examples/viser_demo.py --demo trajectory --closed-form --port 8083
```

![Diana 7 交互界面](docs/viser.png)

通过 **Experiment** 切换模式，用 **Reset pose** 恢复初始姿态。面板中的关节角以度显示，TCP 位置以毫米显示。

| 启动参数 | 界面模式 | 操作 |
|:--|:--|:--|
| `interactive` | FK / IK | 调节七个关节滑块查看 FK，拖动末端箭头或旋转环求 IK。 |
| `j4` | Fixed TCP · J4 | 拖动 J4，查看二次方程逆解。 |
| `j5` | Fixed TCP · J5 | 拖动 J5，保持末端位姿。 |
| `j7` | Fixed TCP · J7 | 固定切换时的 TCP 位姿，拖动 J7 查看其他六轴的补偿运动。 |
| `trajectory` | TCP circle | 点击 Play，在世界 XY 平面跟踪半径 55 mm 的圆，保持末端姿态。 |

可加 `--limits safe` 或 `--limits soft` 选择限位。面板显示实际 TCP 和回代误差。无解时保留上一次有效姿态并停止播放。仿真只演示运动学。

## 测试

```bash
python -m pytest -q
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python tools/benchmark_ik.py
```

测试用 SciPy 独立遍历 URDF 对照连杆位姿，并验证雅可比有限差分、零空间、逆解回代和关节限位。安装可视化依赖后还会检查交互状态和圆轨迹。

## 算法与参考资料

Diana 7 的肘部和腕部存在横向偏移。例如 Joint6 和 Joint7 的原点在各自父坐标系的 X 方向分别偏移 −12.2 mm 和 87 mm。参考库的球肩、球腕构型和臂角定义不直接适用。本库支持选用 J4、J5 或 J7 作为冗余参数。

给定 J7，从法兰位姿反推 Link6 位姿。利用肩中心到 Joint6 的距离及该向量在第六轴上的投影消去 J5，得到关于 tan(J4/2) 的四次方程。由实根恢复 J5、J6 和两组肩部角度。四次方程采用 Ferrari 分解，先用三次方程的根式或三角公式求出分解系数，再求两个二次方程的实根。在 J2 为零时，按权重和限位分配 J1 与 J3 的角度和。最终用对应模型的 FK 校验 TCP 位置与旋转，默认容差分别为 1e-8 m 和 1e-8 rad。

固定 J4 时，令肩到法兰的向量在法兰系内为 $(x,y,z)$，其横向分量经 J7 旋转后为 $(U,V)$。设 $A$ 为肩到 J5 的向量在 J5 转动前坐标系的 X 分量，$X=A\cos q_5$。由距离约束得 $U=C-kX$，其中 $k=-0.0122/0.087$，$C$ 由目标和 J4 确定。联立 $V^2=A^2-X^2$ 及 $U^2+V^2=x^2+y^2$ 即可解出 $X$。改为固定 J5 时，$U,V$ 都是 $1,\cos q_4,\sin q_4$ 的线性组合，半角代换后得到四次方程。

模型与资源见 [Agile/Diana_7](Agile/Diana_7/)，推导和数值校正见 [求解器源码](src/diana_7_solver.py)。接口参考同工作区的 `7DofSRSKinematics`。

[旧版 URDF 的肩部消元推导与两阶段实验](docs/shoulder_closure.md)
