import numpy as np
import matplotlib.pyplot as plt
from aero_structure import AeroelasticAirfoil


def plot_cl_modulus_convergence():
    # --- 1. 基础参数设置 ---
    naca = "2412"
    fixed_u_inf = 80.0  # 固定速度 (m/s)
    fixed_alpha = -15.0  # 固定攻角 (deg)
    chord_val = 0.5
    I_val = 1e-6  # 固定截面惯性矩

    # 定义杨氏模量扫描范围 (单位: Pa)
    # 从极柔材料 (70 GPa, 铝) 到 高刚度材料 (500 GPa, 特种碳纤维)
    moduli = [70e9, 150e9, 300e9, 600e9]

    # 创建唯一画布
    plt.figure(figsize=(10, 6))
    # 使用渐变色（由柔到刚）
    colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(moduli)))

    print(f"开始 FSI 杨氏模量收敛性分析: U={fixed_u_inf}m/s, Alpha={fixed_alpha}°")
    print("-" * 65)

    for i, e_val in enumerate(moduli):
        # 初始化仿真实例
        sim = AeroelasticAirfoil(
            naca_code=naca,
            n_panels=100,
            alpha_deg=fixed_alpha,
            u_inf=fixed_u_inf,
            chord=chord_val,
            E=e_val,
            I=I_val
        )

        # 手动执行迭代循环，避免触发 sim 内部的 plot_results
        sim.cl_history = []
        num_iters = 200  # 固定迭代步数以观察收敛过程

        for iteration in range(1, num_iters + 1):
            is_deflected = (iteration > 1)
            sim.solve_aerodynamics(deflected=is_deflected)
            sim.cl_history.append(sim.cl)

            # 结构反馈
            w_phys = sim.solve_structure()
            sim.apply_deflection_and_update(w_phys)

        # 绘制收敛曲线
        label_str = f'E = {e_val / 1e9:.0f} GPa'
        plt.plot(range(1, len(sim.cl_history) + 1), sim.cl_history,
                 'o-', color=colors[i], linewidth=2, markersize=5,
                 label=label_str)

    # --- 2. 图表美化 ---
    plt.title(f'FSI $C_l$ Convergence for Different Young\'s Modulus (U = {fixed_u_inf} m/s)', fontsize=14)
    plt.xlabel('Iteration Step', fontsize=12)
    plt.ylabel('Lift Coefficient ($C_l$)', fontsize=12)

    plt.xticks(np.arange(1, num_iters + 1))
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(title="Young's Modulus", loc='best')

    # 物理现象标注
    plt.annotate('Rigid Initial State', xy=(1, sim.cl_history[0]), xytext=(2.5, sim.cl_history[0] + 0.1),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=1))

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_cl_modulus_convergence()