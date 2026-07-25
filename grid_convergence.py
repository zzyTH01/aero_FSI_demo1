"""
网格无关性 (grid independence) 验证。

对 Hess-Smith 面元法随面元数 n_panels 的收敛性做三网格 Richardson 外推
(Celik et al. 2008 标准)：计算观测阶数 p、外推渐近值 Cl_exact 与网格收敛
指数 GCI，判断解是否进入网格无关区，并给出推荐面元数与误差带。
"""
import numpy as np
import matplotlib.pyplot as plt

from aerodynamics import generate_naca4_coordinates, solve_potential_flow
from aero_structure import AeroelasticAirfoil


def rigid_cl(naca, n_panels, alpha, chord):
    X, Y = generate_naca4_coordinates(naca, n_panels)
    cl, *_ = solve_potential_flow(X, Y, alpha=alpha, naca_code=naca, chord_real=chord)
    return cl


def richardson(phi_fine, phi_med, phi_coarse, r=2.0):
    """
    三网格 Richardson 外推。phi_fine=最细, phi_med=中, phi_coarse=最粗, 细比 r。
    返回 (p, phi_exact, ratio, ok) ；解单调时 ok=True，否则 (None,None,ratio,False)。
    """
    e21 = phi_med - phi_fine      # 中 - 细
    e32 = phi_coarse - phi_med    # 粗 - 中
    if abs(e21) < 1e-14:
        return None, None, 0.0, False
    ratio = e32 / e21
    if ratio <= 0:                 # 振荡 → 不在渐近域
        return None, None, ratio, False
    p = np.log(ratio) / np.log(r)
    phi_exact = phi_fine + (phi_fine - phi_med) / (r ** p - 1.0)
    return p, phi_exact, ratio, True


def gci_fine(phi_fine, phi_med, p, r=2.0, Fs=1.25):
    """细网格网格收敛指数 (数值不确定性带)。"""
    e21 = abs((phi_fine - phi_med) / phi_fine)
    return Fs * e21 / (r ** p - 1.0)


def study(alpha_deg, naca="2412", chord=0.35, u_inf=80.0, E=70e9, solidity=0.01,
          panels=(100, 200, 400, 800, 1600), do_fsi=True):
    panels = list(panels)
    cl_rigid = [rigid_cl(naca, n, alpha_deg, chord) for n in panels]

    cl_fsi, wmax = [], []
    if do_fsi:
        for n in panels:
            sim = AeroelasticAirfoil(naca_code=naca, n_panels=n, alpha_deg=alpha_deg,
                                     u_inf=u_inf, chord=chord, E=E, solidity=solidity)
            sim.run_fsi_simulation(max_iter=500, tol=1e-5, plot=False,
                                   relax=0.5, verbose=False)
            cl_fsi.append(sim.cl)
            wmax.append(max(sim.wmax_mm_history))

    # ---- 输出表格 ----
    print(f"\n{'='*70}")
    print(f"网格收敛研究: NACA {naca}, α={alpha_deg}°, c={chord} m, U={u_inf} m/s")
    print('='*70)
    hdr = f"{'n_panels':>9} {'Cl_rigid':>11}" + ("    Cl_FSI   |w|max(mm)" if do_fsi else "")
    print(hdr); print('-'*len(hdr))
    for i, n in enumerate(panels):
        line = f"{n:>9} {cl_rigid[i]:>11.4f}"
        if do_fsi:
            line += f" {cl_fsi[i]:>10.4f} {wmax[i]:>10.2f}"
        print(line)

    # ---- Richardson 外推 (刚性 Cl, 最细 3 套网格) ----
    pf, pm, pc = cl_rigid[-1], cl_rigid[-2], cl_rigid[-3]
    p, ext, ratio, ok = richardson(pf, pm, pc, r=2.0)
    print("\nRichardson 外推 (刚性 Cl, 最细 3 网格 r=2):")
    ext_str = None
    if not ok:
        print(f"  解非单调 (ratio={ratio:+.3f}) → 不在渐近域, Richardson 不适用")
    else:
        gci = gci_fine(pf, pm, p)
        err_finest = abs(pf - ext) / abs(ext) * 100
        err_200 = abs(cl_rigid[1] - ext) / abs(ext) * 100 if len(cl_rigid) > 1 else float('nan')
        print(f"  观测收敛阶数 p = {p:.2f}  (单调比 ratio={ratio:.3f})")
        print(f"  外推 Cl_exact    ≈ {ext:.4f}")
        print(f"  最细网格({panels[-1]}) Cl={pf:.4f}  距渐近值 {err_finest:.2f}%   GCI_fine≈{gci*100:.2f}%")
        print(f"  200 面元 Cl={cl_rigid[1]:.4f}  距渐近值 {err_200:.2f}%   ← 演示默认")
        ext_str = ext

    return dict(panels=panels, cl_rigid=cl_rigid, cl_fsi=cl_fsi, p=p, ext=ext_str)


def plot_result(res, alpha_deg, save=None):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(res["panels"], res["cl_rigid"], 'o-', lw=2, ms=7, label='Rigid $C_l$')
    if res["cl_fsi"]:
        ax.plot(res["panels"], res["cl_fsi"], 's--', lw=1.5, ms=7, label='FSI-converged $C_l$')
    if res["ext"] is not None:
        ax.axhline(res["ext"], color='gray', ls=':', lw=1.5,
                   label=f"Richardson $C_l^{{ext}}$={res['ext']:.3f} (p={res['p']:.2f})")
    ax.set_xscale('log')
    ax.set_xlabel('Number of panels')
    ax.set_ylabel('$C_l$')
    ax.set_title(f'Grid convergence — NACA 2412, $\\alpha$={alpha_deg}°')
    ax.grid(True, which='both', ls=':', alpha=0.6)
    ax.legend()
    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=120)
    plt.show()


if __name__ == "__main__":
    import os
    os.makedirs("figures", exist_ok=True)
    for a in [-15.0, -5.0]:           # 主工况 (-15°) 与中等攻角 (-5°) 对比
        res = study(a)
        plot_result(res, a, save=f"figures/grid_convergence_alpha{int(a)}.png")
