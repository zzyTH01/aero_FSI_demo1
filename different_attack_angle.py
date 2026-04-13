import numpy as np
import matplotlib.pyplot as plt
from aero_structure import AeroelasticAirfoil


def plot_cl_alpha_convergence():
    # --- 1. 基础参数设置 ---
    naca = "2412"
    fixed_u_inf = 80.0  # 固定来流速度 (m/s)
    chord_val = 0.5  # 弦长
    E_val = 300e9  # 杨氏模量
    I_val = 1e-6  # 截面惯性矩

    # 定义攻角扫描范围：从 -20 到 0 度
    alphas = [-20, -15, -10, -5, 0]

    # 创建唯一画布
    plt.figure(figsize=(11, 7))
    # 使用冷暖色调区分攻角
    colors = plt.cm.RdYlBu(np.linspace(0, 1, len(alphas)))

    print(f"开始 FSI 攻角收敛性分析: 速度={fixed_u_inf} m/s, NACA {naca}")
    print("-" * 65)

    max_actual_iters = 0

    for i, alpha in enumerate(alphas):
        # 初始化仿真实例
        sim = AeroelasticAirfoil(
            naca_code=naca,
            n_panels=100,
            alpha_deg=alpha,
            u_inf=fixed_u_inf,
            chord=chord_val,
            E=E_val,
            I=I_val
        )

        # 手动执行迭代循环，确保数据记录在 sim.cl_history 中且不触发外部弹窗
        sim.cl_history = []
        num_iters = 200  # 设定固定迭代步数以便观察

        for iteration in range(1, num_iters + 1):
            # 第一步计算刚性，后续计算带变形
            is_deflected = (iteration > 1)
            sim.solve_aerodynamics(deflected=is_deflected)
            sim.cl_history.append(sim.cl)

            # 计算结构反馈
            w_phys = sim.solve_structure()
            sim.apply_deflection_and_update(w_phys)

        # 记录最大迭代步用于设置坐标轴
        max_actual_iters = max(max_actual_iters, len(sim.cl_history))

        # 绘制当前攻角的收敛曲线
        plt.plot(range(1, len(sim.cl_history) + 1), sim.cl_history,
                 'o-', color=colors[i], linewidth=1, markersize=6,
                 label=f'Alpha = {alpha}°')

    # --- 2. 图表美化 ---
    plt.title(f'FSI $C_l$ Convergence for Different Alphas (Fixed U = {fixed_u_inf} m/s)', fontsize=14)
    plt.xlabel('Iteration Step (1=Rigid, >1=FSI)', fontsize=12)
    plt.ylabel('Lift Coefficient ($C_l$)', fontsize=12)

    plt.xticks(np.arange(1, max_actual_iters + 1))
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(title="Angle of Attack", loc='center right', bbox_to_anchor=(1.15, 0.5))

    # 物理意义标注
    plt.axvline(x=1, color='gray', linestyle='--', alpha=0.5)
    plt.text(1.1, plt.ylim()[0], 'Rigid State', rotation=90, verticalalignment='bottom', color='gray')

    plt.tight_layout()

    # 最终统一显示
    plt.show()


if __name__ == "__main__":
    plot_cl_alpha_convergence()