import numpy as np


def calculate_deflection(cp, X_panels_norm, q_inf, L, E, I, X_geom_all_norm):
    """
    【改进后的结构求解器】
    基于真实的压力分布 Cp，使用数值积分求解欧拉-伯努利悬臂梁挠度 w(x)。

    参数:
    cp: 压力系数数组 (面元法结果)
    X_panels_norm: 归一化的面板中心 x 坐标 (xc/c)
    q_inf: 动压 (1/2 * rho * U^2)
    L: 弦长 (c)
    E: 杨氏模量
    I: 截面惯性矩
    X_geom_all_norm: 所有的归一化几何点 x 坐标 (用于最终插值)

    返回:
    w_interp: 在所有几何点 X_geom_all_norm 上的物理垂直位移 w (m)
    """
    EI = E * I

    N_panels = len(cp)
    N_half = N_panels // 2

    # 1. 提取上下表面数据点并配对 (LE->TE 顺序)
    # 假设面板顺序为：下表面 (TE->LE) + 上表面 (LE->TE)
    X_L_norm = X_panels_norm[N_half - 1::-1]  # 下表面 x 坐标 (LE->TE)
    Cp_L = cp[N_half - 1::-1]  # 下表面 Cp (LE->TE)

    X_U_norm = X_panels_norm[N_half:]  # 上表面 x 坐标 (LE->TE)
    Cp_U = cp[N_half:]  # 上表面 Cp (LE->TE)

    # 选取上表面 x 坐标作为公共积分点 (X_common_norm)
    X_common_norm = X_U_norm

    # 将下表面 Cp 插值到 X_common_norm 上，以对齐上下表面压力
    Cp_L_interp = np.interp(X_common_norm, X_L_norm, Cp_L,
                            left=Cp_L[0], right=Cp_L[-1])

    # 2. 计算分布式载荷 q(x)
    # Delta_Cp = C_p_lower - C_p_upper (向上为正载荷)
    Delta_Cp = Cp_L_interp - Cp_U
    q_x = q_inf * Delta_Cp

    # 3. 欧拉-伯努利梁四次积分 (数值求解)

    x_phys = X_common_norm * L

    # --- 第一次积分: 剪力 V(x) ---
    # C1 (积分常数) 确保 V(L)=0
    C1 = -np.trapezoid(q_x, x_phys)
    V_phys = np.zeros_like(x_phys)
    for i in range(len(x_phys)):
        # V(x) = C1 + integral[q(xi) dxi]
        V_phys[i] = C1 + np.trapezoid(q_x[:i + 1], x_phys[:i + 1])

    # --- 第二次积分: 弯矩 M(x) ---
    # C2 (积分常数) 确保 M(L)=0
    C2 = -np.trapezoid(V_phys, x_phys)
    M_phys = np.zeros_like(x_phys)
    for i in range(len(x_phys)):
        # M(x) = C2 + integral[V(xi) dxi]
        M_phys[i] = C2 + np.trapezoid(V_phys[:i + 1], x_phys[:i + 1])

    # --- 第三次积分: 斜率 theta(x) ---
    # C3 = 0 确保 w'(0)=0
    M_over_EI = M_phys / EI
    theta_phys = np.zeros_like(x_phys)
    for i in range(len(x_phys)):
        # theta(x) = integral[M(xi)/EI dxi]
        theta_phys[i] = np.trapezoid(M_over_EI[:i + 1], x_phys[:i + 1])

    # --- 第四次积分: 挠度 w(x) ---
    # C4 = 0 确保 w(0)=0
    w_phys = np.zeros_like(x_phys)
    for i in range(len(x_phys)):
        # w(x) = integral[theta(xi) dxi]
        w_phys[i] = np.trapezoid(theta_phys[:i + 1], x_phys[:i + 1])

    # 4. 将 w_phys 插值回所有原始几何点
    # 假设挠度 w 仅取决于 x 坐标
    X_geom_all_phys = X_geom_all_norm * L

    # 使用 np.interp 进行线性插值
    w_interp = np.interp(X_geom_all_phys, x_phys, w_phys)

    return w_interp

#