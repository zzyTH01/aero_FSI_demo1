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


def compute_influence(xi, yi, X, Y, length, sin_theta, cos_theta, j_idx):
    """
    计算面元 j 对控制点 i 的诱导速度（局部坐标系）。
    """
    xj, yj = X[j_idx], Y[j_idx]
    cj = cos_theta[j_idx]
    sj = sin_theta[j_idx]
    L = length[j_idx]

    # 转换到面元 j 的局部坐标系
    dx_loc = (xi - xj) * cj + (yi - yj) * sj
    dy_loc = -(xi - xj) * sj + (yi - yj) * cj

    # 奇点处理：如果控制点非常接近面元，赋予一个理论极限值
    if abs(dy_loc) < 1e-8 and (0 <= dx_loc <= L):
        return 0, 0.5, 0.5, 0

    r1_sq = dx_loc ** 2 + dy_loc ** 2
    r2_sq = (dx_loc - L) ** 2 + dy_loc ** 2
    theta1 = np.arctan2(dy_loc, dx_loc)
    theta2 = np.arctan2(dy_loc, dx_loc - L)

    # 源项与涡项诱导速度
    us_loc = -0.5 / np.pi * np.log(r2_sq / r1_sq)
    vs_loc = (theta2 - theta1) / np.pi
    uv_loc = vs_loc
    vv_loc = -us_loc

    return us_loc, vs_loc, uv_loc, vv_loc

def solve_potential_flow(X, Y, alpha, naca_code, chord_real):
    """
    Hess-Smith 面元法求解核心。
    返回 Cl, Cp, 面板中心x坐标, 面板y坐标, 面板dx
    """
    N = len(X) - 1
    xc = (X[:-1] + X[1:]) / 2
    yc = (Y[:-1] + Y[1:]) / 2
    dx = X[1:] - X[:-1]
    dy = Y[1:] - Y[:-1]
    length = np.sqrt(dx ** 2 + dy ** 2)

    # 定义面元单位矢量
    tx = dx / length  # 切向 x
    ty = dy / length  # 切向 y
    nx = -ty  # 法向 x
    ny = tx  # 法向 y

    A = np.zeros((N + 1, N + 1))
    rhs = np.zeros(N + 1)
    alpha_rad = np.radians(alpha)
    u_inf = [np.cos(alpha_rad), np.sin(alpha_rad)]

    # 组装法向不穿透边界条件 (N 个方程)
    for i in range(N):
        rhs[i] = -(u_inf[0] * nx[i] + u_inf[1] * ny[i])

        for j in range(N):
            us, vs, uv, vv = compute_influence(xc[i], yc[i], X, Y, length, ty, tx, j)

            # 转换到全局坐标
            vx_s = us * tx[j] - vs * ty[j]
            vy_s = us * ty[j] + vs * tx[j]
            vx_v = uv * tx[j] - vv * ty[j]
            vy_v = uv * ty[j] + vv * tx[j]

            # 投影到面元 i 的法向 n_i
            A[i, j] = vx_s * nx[i] + vy_s * ny[i]
            A[i, N] += vx_v * nx[i] + vy_v * ny[i]

    # 组装 Kutta 条件 (第 N+1 个方程)
    for j in range(N):
        for idx_te in [0, N - 1]:
            us, vs, uv, vv = compute_influence(xc[idx_te], yc[idx_te], X, Y, length, ty, tx, j)
            vx_s = us * tx[j] - vs * ty[j]
            vy_s = us * ty[j] + vs * tx[j]
            vx_v = uv * tx[j] - vv * ty[j]
            vy_v = uv * ty[j] + vv * tx[j]

            # 累加后缘切向贡献
            A[N, j] += (vx_s * tx[idx_te] + vy_s * ty[idx_te])
            A[N, N] += (vx_v * tx[idx_te] + vy_v * ty[idx_te])

    rhs[N] = -((u_inf[0] * tx[0] + u_inf[1] * ty[0]) +
               (u_inf[0] * tx[N - 1] + u_inf[1] * ty[N - 1]))

    # 3. 求解线性方程组
    solution = np.linalg.solve(A, rhs)
    sigma = solution[:-1]
    gamma = solution[-1]

    # 4. 计算所有面元的切向速度 Vt 和压力系数 Cp
    Vt = np.zeros(N)
    for i in range(N):
        v_inf_t = u_inf[0] * tx[i] + u_inf[1] * ty[i]
        v_sigma_t = 0
        v_gamma_t = 0
        for j in range(N):
            us, vs, uv, vv = compute_influence(xc[i], yc[i], X, Y, length, ty, tx, j)
            v_s_glob = [us * tx[j] - vs * ty[j], us * ty[j] + vs * tx[j]]
            v_v_glob = [uv * tx[j] - vv * ty[j], uv * ty[j] + vv * tx[j]]

            v_sigma_t += sigma[j] * (v_s_glob[0] * tx[i] + v_s_glob[1] * ty[i])
            v_gamma_t += gamma * (v_v_glob[0] * tx[i] + v_v_glob[1] * ty[i])

        Vt[i] = v_inf_t + v_sigma_t + v_gamma_t

    cp = 1 - Vt ** 2

    # 5. 计算升力系数 Cl
    # 使用压力分布进行物面积分
    cn = -np.sum(cp * (length * (nx * -np.sin(alpha_rad) + ny * np.cos(alpha_rad))))  # 垂直于自由流方向的投影
    # 简化的 Cl 计算：基于法向力投影
    cl = -np.sum(cp * dx) * np.cos(alpha_rad) - np.sum(cp * dy) * np.sin(alpha_rad)

    return cl, cp, xc, yc, dx