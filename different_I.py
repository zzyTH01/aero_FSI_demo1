import numpy as np
import matplotlib.pyplot as plt
from aero_structure import AeroelasticAirfoil


def plot_cl_reduction_vs_inertia():
    """
    扫描截面惯性矩 I (弯曲刚度 EI=E·I)，考察气弹卸载效应随柔度的变化，
    并标出气动弹性发散临界点 I*。
    """
    # --- 基础工况 ---
    naca = "2412"
    alpha = -15.0
    u_inf = 80.0
    chord = 0.35
    E_val = 70e9  # 铝

    # I 扫描 (对数分布，跨越 收敛 -> 发散 临界点)
    I_values = [1e-6, 3e-7, 1e-7, 3e-8, 1e-8, 3e-9, 1e-9]

    conv_I, conv_pct = [], []   # 收敛 (稳定平衡) 工况
    div_I = []                  # 发散 (越过临界点) 工况

    print(f"扫描截面惯性矩 I: NACA {naca}, α={alpha}°, U={u_inf} m/s, E={E_val/1e9:.0f} GPa")
    print("-" * 70)

    for I in I_values:
        sim = AeroelasticAirfoil(
            naca_code=naca, n_panels=800, alpha_deg=alpha,
            u_inf=u_inf, chord=chord, E=E_val, I=I,
        )
        try:
            sim.run_fsi_simulation(max_iter=500, tol=1e-5, plot=False,
                                   relax=0.5, verbose=False)
        except Exception as e:
            sim.converged_iter = None
            print(f"I={I:.0e}  求解异常，计为发散: {e}")

        cl0 = sim.cl_history[0]  # 刚性 (未变形) Cl
        if sim.converged_iter is not None and np.isfinite(sim.cl):
            pct = (abs(cl0) - abs(sim.cl)) / abs(cl0) * 100.0
            conv_I.append(I)
            conv_pct.append(pct)
            print(f"I={I:.0e}  收敛@{sim.converged_iter:>3}步  Cl {cl0:.3f} -> {sim.cl:.3f}   |Cl| 降 {pct:5.1f}%")
        else:
            div_I.append(I)
            print(f"I={I:.0e}  发散 (500 步未收敛)")

    # --- 绘图 ---
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.semilogx(conv_I, conv_pct, 'o-', color='#1f77b4', linewidth=2, markersize=8,
                label='Converged (stable equilibrium)')
    if div_I:
        ax.scatter(div_I, [0] * len(div_I), marker='x', color='red', s=130,
                   linewidths=2.5, zorder=5, label='Diverged (beyond critical point)')

    # 发散临界点：取最后一个收敛 I 与第一个发散 I 的几何中值作估计
    if conv_I and div_I:
        I_crit = np.sqrt(conv_I[-1] * div_I[0])
        peak = max(conv_pct)
        ax.axvline(I_crit, color='gray', linestyle='--', alpha=0.7)
        ax.annotate(f'Divergence critical point\n$I^*$ ≈ {I_crit:.1e} m⁴',
                    xy=(I_crit, peak * 0.5), xytext=(I_crit * 5, peak * 0.55),
                    arrowprops=dict(arrowstyle='->', color='gray'),
                    fontsize=11, color='gray')

    ax.set_xlabel('Second moment of area $I$ (m⁴)', fontsize=12)
    ax.set_ylabel('$|C_l|$ reduction (%)', fontsize=12)
    ax.set_title(
        f'Aeroelastic Load Alleviation vs Bending Stiffness\n'
        f'(NACA {naca}, $\\alpha$={alpha}°, U={u_inf} m/s, E={E_val/1e9:.0f} GPa)',
        fontsize=13,
    )
    ax.grid(True, which='both', linestyle=':', alpha=0.6)
    ax.legend(loc='upper right')
    ax.set_ylim(bottom=-5)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_cl_reduction_vs_inertia()
