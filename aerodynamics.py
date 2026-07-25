import numpy as np


def generate_naca4_coordinates(naca_code, n_panels, deflected=False, X_deflected=None, Y_deflected=None):
    """
    生成翼型坐标 (c=1)。
    """
    if deflected and X_deflected is not None:
        return X_deflected, Y_deflected

    # 解析 NACA 4位代码
    m = int(naca_code[0]) / 100.0
    p = int(naca_code[1]) / 10.0
    t = int(naca_code[2:]) / 100.0

    # 使用余弦分布以在前后缘获得更高分辨率
    beta = np.linspace(0, np.pi, n_panels // 2 + 1)
    x = (1 - np.cos(beta)) / 2

    # 计算厚度分布 yt
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1015 * x ** 4)

    # 计算中弧线 yc 和斜率 dyc_dx
    yc = np.zeros_like(x)
    dyc_dx = np.zeros_like(x)
    for i in range(len(x)):
        if x[i] <= p:
            if p > 0:
                yc[i] = (m / p ** 2) * (2 * p * x[i] - x[i] ** 2)
                dyc_dx[i] = (2 * m / p ** 2) * (p - x[i])
        else:
            if p < 1:
                yc[i] = (m / (1 - p) ** 2) * ((1 - 2 * p) + 2 * p * x[i] - x[i] ** 2)
                dyc_dx[i] = (2 * m / (1 - p) ** 2) * (p - x[i])

    # 计算当地中弧线倾角
    theta = np.arctan(dyc_dx)

    # 生成上下表面坐标
    xu = x - yt * np.sin(theta)
    yu = yc + yt * np.cos(theta)
    xl = x + yt * np.sin(theta)
    yl = yc - yt * np.cos(theta)

    # 拼接坐标：从下表面后缘绕向前缘，再到上表面后缘
    x_coords = np.concatenate([xl[::-1], xu[1:]])
    y_coords = np.concatenate([yl[::-1], yu[1:]])

    # 调整为下压力翼型设定 (反转Y轴)
    y_coords = -y_coords

    return x_coords, y_coords


def compute_area_moment_of_inertia(naca_code, chord, n=2000):
    """
    由翼型几何积分计算「实心截面」面积惯性矩 I (关于平行弦的形心轴)，单位 m⁴。

    定义 I = ∬(y - ȳ)² dA，对翼型上下表面 y_u(x)、y_l(x) 围成的封闭区域积分：
        A     = ∫₀¹ (y_u - y_l) dx
        ȳ     = (1/A) ∫₀¹ (y_u² - y_l²)/2 dx
        I     = ∫₀¹ [(y_u-ȳ)³ - (y_l-ȳ)³]/3 dx      (归一化，c=1)
        I物理 = I · chord⁴

    厚度 yt 与中弧线 yc 采用与 generate_naca4_coordinates 相同的 NACA 4 位公式。

    注意：这是把整个翼型剖面视为**实体材料**的 I（偏刚的上界参考）。真实薄壁
    机翼的有效 I 远小于此（取决于翼梁/蒙皮布置），可在外层用 solidity 系数 (<1)
    从该值折减来近似薄壁结构。
    """
    m = int(naca_code[0]) / 100.0
    p = int(naca_code[1]) / 10.0
    t = int(naca_code[2:]) / 100.0

    x = np.linspace(0.0, 1.0, n)
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2
                  + 0.2843 * x ** 3 - 0.1015 * x ** 4)

    yc = np.zeros_like(x)
    if p > 0:
        mask = x <= p
        yc[mask] = (m / p ** 2) * (2 * p * x[mask] - x[mask] ** 2)
    if p < 1:
        mask = x > p
        yc[mask] = (m / (1 - p) ** 2) * ((1 - 2 * p) + 2 * p * x[mask] - x[mask] ** 2)

    yu = yc + yt
    yl = yc - yt

    A = np.trapezoid(yu - yl, x)
    ybar = np.trapezoid((yu ** 2 - yl ** 2) / 2.0, x) / A
    I_norm = np.trapezoid(((yu - ybar) ** 3 - (yl - ybar) ** 3) / 3.0, x)
    return float(I_norm * chord ** 4)


def solve_potential_flow(X, Y, alpha, naca_code, chord_real):
    """
    Hess-Smith 面元法求解核心 (向量化实现)。
    返回 Cl, Cp, 面板中心x坐标, 面板y坐标, 面板dx

    算法保持不变 (源 + 涡面元、不穿透边界条件、Kutta 条件)，
    仅把原来标量三重循环替换为 (N,N) 的 NumPy 广播矩阵：
      - An_s / An_v : 源 / 涡面元诱导速度在控制点法向的投影  -> 法向 BC
      - At_s / At_v : 源 / 涡面元诱导速度在控制点切向的投影  -> Kutta 行 + Vt 计算
    三处用途复用同一组矩阵，整体复杂度仍为 O(N^2) 但常数项远小，且无 Python 层循环。
    """
    N = len(X) - 1
    xc = (X[:-1] + X[1:]) / 2
    yc = (Y[:-1] + Y[1:]) / 2
    dx = X[1:] - X[:-1]
    dy = Y[1:] - Y[:-1]
    length = np.sqrt(dx ** 2 + dy ** 2)

    # 面元单位矢量
    tx = dx / length  # 切向 x
    ty = dy / length  # 切向 y
    nx = -ty          # 法向 x
    ny = tx           # 法向 y

    alpha_rad = np.radians(alpha)
    u_inf = np.array([np.cos(alpha_rad), np.sin(alpha_rad)])

    # ---- 构建 (N, N) 诱导矩阵：行=控制点 i，列=面元 j ----
    xi = xc[:, None]
    yi = yc[:, None]
    xj = X[:-1][None, :]   # 面元 j 的起始节点
    yj = Y[:-1][None, :]
    cj = tx[None, :]       # 面元 j 切向 x (=cos_theta)
    sj = ty[None, :]       # 面元 j 切向 y (=sin_theta)
    Lj = length[None, :]

    dxg = xi - xj
    dyg = yi - yj
    # 转到面元 j 的局部坐标系
    dx_loc = dxg * cj + dyg * sj
    dy_loc = -dxg * sj + dyg * cj

    r1_sq = dx_loc ** 2 + dy_loc ** 2
    r2_sq = (dx_loc - Lj) ** 2 + dy_loc ** 2
    theta1 = np.arctan2(dy_loc, dx_loc)
    theta2 = np.arctan2(dy_loc, dx_loc - Lj)

    # 源项与涡项诱导速度 (局部坐标系)
    us_loc = -0.5 / np.pi * np.log(r2_sq / r1_sq)
    vs_loc = (theta2 - theta1) / np.pi
    uv_loc = vs_loc
    vv_loc = -us_loc

    # 奇点处理：控制点落在面元上 (主要是对角线自诱导) —— 与原标量实现保持一致
    self_mask = (np.abs(dy_loc) < 1e-8) & (dx_loc >= 0) & (dx_loc <= Lj)
    us_loc[self_mask] = 0.0
    vs_loc[self_mask] = 0.5
    uv_loc[self_mask] = 0.5
    vv_loc[self_mask] = 0.0

    # 转回全局坐标：面元 j 在控制点 i 处诱导的速度
    vx_s = us_loc * cj - vs_loc * sj
    vy_s = us_loc * sj + vs_loc * cj
    vx_v = uv_loc * cj - vv_loc * sj
    vy_v = uv_loc * sj + vv_loc * cj

    # 投影到控制点 i 的法向 / 切向
    nxi, nyi = nx[:, None], ny[:, None]
    txi, tyi = tx[:, None], ty[:, None]
    An_s = vx_s * nxi + vy_s * nyi   # 源 -> 法向
    An_v = vx_v * nxi + vy_v * nyi   # 涡 -> 法向
    At_s = vx_s * txi + vy_s * tyi   # 源 -> 切向
    At_v = vx_v * txi + vy_v * tyi   # 涡 -> 切向

    # ---- 组装线性方程组 (N 个不穿透方程 + 1 个 Kutta 方程) ----
    A = np.zeros((N + 1, N + 1))
    rhs = np.zeros(N + 1)

    A[:N, :N] = An_s
    A[:N, N] = An_v.sum(axis=1)      # 单一涡强 gamma 对所有面元求和
    rhs[:N] = -(u_inf[0] * nx + u_inf[1] * ny)

    # Kutta 条件：后缘相邻面元 (0 与 N-1) 处切向速度之和 = 0
    A[N, :N] = At_s[0, :] + At_s[N - 1, :]
    A[N, N] = (At_v[0, :] + At_v[N - 1, :]).sum()
    rhs[N] = -((u_inf[0] * tx[0] + u_inf[1] * ty[0]) +
               (u_inf[0] * tx[N - 1] + u_inf[1] * ty[N - 1]))

    # ---- 求解 ----
    solution = np.linalg.solve(A, rhs)
    sigma = solution[:-1]
    gamma = solution[-1]

    # ---- 切向速度 Vt 与压力系数 Cp ----
    v_inf_t = u_inf[0] * tx + u_inf[1] * ty
    Vt = v_inf_t + At_s @ sigma + gamma * At_v.sum(axis=1)
    cp = 1.0 - Vt ** 2

    # ---- 升力系数 Cl (沿用原压力积分公式，保持数值一致) ----
    cl = -np.sum(cp * dx) * np.cos(alpha_rad) - np.sum(cp * dy) * np.sin(alpha_rad)

    return cl, cp, xc, yc, dx
