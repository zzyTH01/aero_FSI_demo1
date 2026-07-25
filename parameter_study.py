import numpy as np
import matplotlib.pyplot as plt
from aero_structure import AeroelasticAirfoil


def study_velocity_effects():
    # --- 1. 设定固定参数 ---
    # 结构参数保持一致，以观察速度（动压）带来的气弹性影响
    naca = "2412"
    E_val = 200e9  # 200 GPa (钢材级别)
    I_val = 5e-7  # 较小的惯性矩以增强变形可视性
    chord_val = 0.5

    # --- 2. 设定变量参数 ---
    velocities = [20, 40, 60, 80, 100]  # 来流速度梯度 (m/s)
    alphas = np.linspace(-15, 10, 8)  # 攻角扫描范围

    # --- 3. 初始化绘图 ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 12), sharex=True)

    # 使用渐变色区分速度
    colors = plt.cm.plasma(np.linspace(0, 0.8, len(velocities)))

    print(f"开始参数化扫描: NACA {naca}, E={E_val / 1e9}GPa")
    print("-" * 50)

    for i, u in enumerate(velocities):
        cl_list = []
        deflection_list = []

        print(f"正在计算速度: U = {u} m/s ...")

        for alpha in alphas:
            # 创建仿真实例
            sim = AeroelasticAirfoil(
                naca_code=naca,
                n_panels=800,
                alpha_deg=alpha,
                u_inf=u,
                chord=chord_val,
                E=E_val,
                I=I_val
            )

            # 运行流固耦合迭代 (复用统一入口，不弹窗、不刷屏)
            sim.run_fsi_simulation(max_iter=5, tol=1e-3, plot=False, verbose=False)

            # 记录最终收敛的 Cl 和最大挠度绝对值 (mm)
            cl_list.append(sim.cl)
            max_w_mm = np.max(np.abs(sim.w)) * 1000
            deflection_list.append(max_w_mm)

        # --- 4. 绘制结果 ---
        label_str = f'U = {u} m/s'

        # 升力系数曲线
        ax1.plot(alphas, cl_list, 'o-', color=colors[i], linewidth=2, label=label_str)

        # 形变曲线
        ax2.plot(alphas, deflection_list, 's--', color=colors[i], linewidth=1.5, label=label_str)

    # 图表装饰
    ax1.set_ylabel('Lift Coefficient ($C_l$)', fontsize=12)
    ax1.set_title(f'Effect of Flow Velocity on Aerodynamic Performance (NACA {naca})', fontsize=14)
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend()

    ax2.set_xlabel('Angle of Attack (deg)', fontsize=12)
    ax2.set_ylabel('Max Deflection (mm)', fontsize=12)
    ax2.set_title('Structural Response: Max Deflection vs Alpha', fontsize=14)
    ax2.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    study_velocity_effects()