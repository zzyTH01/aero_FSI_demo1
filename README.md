# aero_FSI_demo1

二维翼型流固耦合（FSI）仿真工具。

基于 **Hess-Smith 面元法**（势流理论）求解气动力，耦合 **欧拉-伯努利悬臂梁模型** 计算结构挠度，通过迭代收敛得到翼型在气动载荷下的最终平衡形态。

## 项目结构

```
aero_FSI_demo1/
├── aerodynamics.py          # 气动求解：NACA 4位翼型生成 + 面元法求解 Cp/Cl
├── structure.py             # 结构求解：基于 Cp 分布的悬臂梁挠度计算
├── aero_structure.py        # FSI 耦合层：气动-结构迭代 + 结果可视化
├── fsi_frontend.py          # Streamlit 交互式前端
├── main_run.py              # CLI 命令行入口，运行单次 FSI 分析
├── parameter_study.py       # 参数扫描：不同速度 × 攻角下的气弹特性
├── different_attack_angle.py # 收敛性分析：不同攻角下 Cl 迭代历史
├── different_V.py           # 收敛性分析：不同速度下 Cl 迭代历史
├── different_Y.py           # 收敛性分析：不同杨氏模量下 Cl 迭代历史
├── pyproject.toml           # 项目配置与依赖
└── uv.lock                  # 依赖锁定文件
```

## 快速开始

### 环境要求

- Python >= 3.14
- 包管理器：[uv](https://docs.astral.sh/uv/)

### 安装

```bash
git clone https://github.com/zzyTH01/aero_FSI_demo1.git
cd aero_FSI_demo1
uv sync
```

### 运行

**1. 命令行模式** — 运行单次 FSI 分析：

```bash
uv run python main_run.py
```

默认使用 NACA 2412 翼型，攻角 -15°，来流速度 80 m/s。修改 `main_run.py` 中的参数即可调整工况。

**2. Web 交互模式** — 启动 Streamlit 前端：

```bash
uv run streamlit run fsi_frontend.py
```

在浏览器中打开后，可通过侧边栏实时调整所有参数：
- NACA 四位数翼型代码
- 攻角 α、来流速度 U、弦长 c
- 空气密度 ρ、杨氏模量 E、截面惯性矩 I
- 最大迭代步数、收敛容差

前端展示：最终 Cl / 最大挠度指标、逐帧形变动画、初始 vs 最终几何对比、Cp 压力分布曲线、Cl 收敛历史。

**3. 参数化研究脚本**：

```bash
uv run python parameter_study.py       # 速度 × 攻角参数扫描
uv run python different_attack_angle.py # Cl 收敛 vs 攻角
uv run python different_V.py            # Cl 收敛 vs 速度
uv run python different_Y.py            # Cl 收敛 vs 杨氏模量
```

每个脚本会弹出 matplotlib 图表窗口展示分析结果。

## 理论基础

### 气动模型 — Hess-Smith 面元法

- 使用源汇面元 + 常值涡面元对翼型表面进行离散
- 在每个面元控制点上施加法向不可穿透边界条件
- 在后缘施加 Kutta 条件以确定环量
- 求解线性方程组得到各面元上的奇点强度（σ, γ）
- 计算切向速度分布与压力系数 Cp，通过压力积分得到升力系数 Cl

### 结构模型 — 欧拉-伯努利悬臂梁

- 将翼型视为悬臂梁（前缘固支，后缘自由）
- 从上下表面 Cp 差提取分布式载荷 q(x) = q∞ × ΔCp
- 对 q(x) 进行四次数值积分：**剪力 V(x)** → **弯矩 M(x)** → **转角 θ(x)** → **挠度 w(x)**
- 边界条件：w(0) = 0，w'(0) = 0（前缘固支）；V(L) = 0，M(L) = 0（后缘自由）

### FSI 耦合迭代

1. 在当前翼型几何上运行面元法，得到 Cp 与 Cl
2. 将 Cp 分布传递给结构求解器，计算挠度 w(x)
3. 以**不动点格式**更新几何：y = 未变形基准 + 当前总挠度 w(x)（引入欠松弛因子保证强耦合下的稳定性）
4. 重复步骤 1-3，直到 Cl 相对变化小于收敛容差

## 关键约定

- 翼型几何坐标使用**归一化坐标系**（弦长 = 1），仅在结构计算时转换为物理坐标
- 面元排序：前半部分为下表面（后缘→前缘），后半部分为上表面（前缘→后缘）
- 挠度符号：向下为负，向上为正。报告中使用绝对值（mm）
- FSI 收敛判据为 Cl 的相对变化量

## 已知限制 ⚠️

**底层气动求解器 `solve_potential_flow` 存在未修复的数值 bug,绝对 Cl/Cp 数值不可信。** Cl 的积分公式本身是正确的(标准压力积分),问题出在求解环节。

- **现象**:NACA 0012 升力线斜率 = 8.07/rad(理论 2π = 6.28,偏高约 28%);Cp 分布定性错误(Cp_min ≈ −5000,应为 ~−2.5);源强爆炸至 ~50。
- **根因(已诊断、未修复)**:① 面元法向指向内部(应指向外部),导致源强/Cp 爆炸;② 单涡 + Kutta 条件未能建立环量——对称翼的无环量解天然满足 Kutta,正确系数列式反而给出 Cl≈0;现版的非零 Cl 来自源项爆炸,非真实环量。
- **可信部分**:下压力方向(真实物理);定性趋势(气弹卸载、发散临界、网格收敛);结构求解器(独立且正确);不同构型间的相对比较。
- **不可信部分**:绝对 Cl/Cp 数值;定量幅值与敏感度。
- **修复方向**:用经过验证的求解器(如 XFOIL)替换 `solve_potential_flow`,保持返回签名 `(cl, cp, xc, yc, dx)` 不变。

引用本项目的 Cl/Cp 数值时请附带上述说明。`grid_convergence.py` 的网格收敛研究作为"离散收敛性检查"仍然有效(只是收敛到的值本身有误)。

## 依赖

| 包 | 用途 |
|---|---|
| `numpy` | 数值计算、线性代数 |
| `matplotlib` | 结果可视化 |
| `streamlit` | Web 交互前端 |

## 许可证

本项目仅用于学术研究与教学演示目的。
