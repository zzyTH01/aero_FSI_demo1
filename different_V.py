import numpy as np
import matplotlib.pyplot as plt
from aero_structure import AeroelasticAirfoil


def plot_cl_convergence_comparison():
    # --- 1. 基础参数设置 ---
    naca = "2412"
    fixed_alpha = -15.0
    chord_val = 0.5
    E_val = 300e9
    I_val = 1e-6

    # 定义要对比的速度
    velocities = [20.0, 40.0,60.0, 80.0, 100.0]

    # 在循环外创建唯一的画布
    plt.figure(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0, 0.8, len(velocities)))

    print(f"开始 FSI 收敛性分析: Alpha={fixed_alpha}°, NACA {naca}")

    for i, u in enumerate(velocities):
        # 初始化实例
        sim = AeroelasticAirfoil(
            naca_code=naca,
            n_panels=100,
            alpha_deg=fixed_alpha,
            u_inf=u,
            chord=chord_val,
            E=E_val,
            I=I_val
        )

        # 【核心修改点】：
        # 1. 运行仿真，但我们只关心它的计算过程
        # 如果你的 aero_structure.py 里的 run_fsi_simulation 结尾有 plt.show()
        # 它依然会弹窗。最彻底的方法是手动调用内部计算流程，绕开最后的绘图代码。

        sim.cl_history = []
        for iteration in range(1, 200):  # 手动运行 200 次迭代以确保不触发 sim 内部的 plot
            is_deflected = (iteration > 1)
            sim.solve_aerodynamics(deflected=is_deflected)
            sim.cl_history.append(sim.cl)
            w_phys = sim.solve_structure()
            sim.apply_deflection_and_update(w_phys)

        # 2. 将当前速度的收敛历史绘制到全局画布上
        history = sim.cl_history
        plt.plot(range(1, len(history) + 1), history, 'o-',
                 color=colors[i], label=f'U = {u} m/s', linewidth=1)

    # --- 3. 统一修饰图表 ---
    plt.title(f'FSI Cl Convergence Comparison (Fixed Alpha = {fixed_alpha}°)')
    plt.xlabel('Iteration Number')
    plt.ylabel('Lift Coefficient ($C_l$)')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()

    # 【最后一步】：在所有速度计算完成后，只调用一次展示
    plt.show()


if __name__ == "__main__":
    plot_cl_convergence_comparison()