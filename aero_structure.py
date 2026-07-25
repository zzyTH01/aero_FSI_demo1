import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from aerodynamics import generate_naca4_coordinates, solve_potential_flow, compute_area_moment_of_inertia
from structure import calculate_deflection


class AeroelasticAirfoil:
    def __init__(self, naca_code="2412", n_panels=100, alpha_deg=0,
                 u_inf=30.0, chord=1.0, nu=1.4607e-5, rho_air=1.225,
                 E=70e9, I=2e-7, solidity=None):
        """
        初始化参数

        solidity: 若不为 None，则忽略显式参数 I，改由翼型几何积分得到「实心截面」
                  I_solid，再按 solidity 折减：I = solidity × I_solid。
                  solidity=1.0 为实心翼型（偏刚）；<1 模拟薄壁/柔性结构。
                  为 None 时使用显式 I（默认，真实机翼通常需要显式给定有效 I）。
        """
        self.naca = naca_code
        self.n_panels = n_panels
        self.alpha_deg = alpha_deg
        self.alpha = np.radians(alpha_deg)

        # 物理参数
        self.u_inf_real = u_inf
        self.chord_real = chord
        self.nu_real = nu
        self.rho_air = rho_air
        self.E = E
        self.solidity = solidity
        if solidity is not None:
            # 由翼型几何积分得到实心截面 I，再按 solidity 折减模拟薄壁结构
            self.I_solid = compute_area_moment_of_inertia(self.naca, self.chord_real)
            self.I = solidity * self.I_solid
        else:
            self.I_solid = None
            self.I = I

        # 派生参数
        self.Re = (self.u_inf_real * self.chord_real) / self.nu_real
        self.q_inf = 0.5 * self.rho_air * self.u_inf_real ** 2  # 动压

        # 结果存储
        self.cp = None
        self.cl = 0
        self.w = None

        # 迭代历史 (run_fsi_simulation 填充)
        self.cl_history = []
        self.geom_x_history = []
        self.geom_y_history = []
        self.wmax_mm_history = []
        self.error_history = []
        self.converged_iter = None

        # 几何坐标 (归一化/物理尺寸)
        X_init, Y_init = generate_naca4_coordinates(self.naca, self.n_panels)
        self.X_geom_norm = X_init
        self.Y_geom_norm = Y_init
        self.X_geom_deflected_norm = X_init.copy()
        self.Y_geom_deflected_norm = Y_init.copy()

        # 面元中心坐标和长度（在 solve_potential_flow 中计算）
        self.X_panels_norm = None
        self.Y_panels_norm = None
        self.dx_norm = None

    def solve_aerodynamics(self, deflected=False):
        """
        调用外部气动求解器 (面元法)。
        """
        if deflected:
            X = self.X_geom_deflected_norm
            Y = self.Y_geom_deflected_norm
        else:
            X = self.X_geom_norm
            Y = self.Y_geom_norm

        cl, cp, xc, yc, dx = solve_potential_flow(
            X=X,
            Y=Y,
            alpha=self.alpha_deg,
            naca_code=self.naca,
            chord_real=self.chord_real
        )

        self.cl = cl
        self.cp = cp
        self.X_panels_norm = xc
        self.Y_panels_norm = yc
        self.dx_norm = dx

        return cl

    def solve_structure(self):
        """
        调用外部结构求解器 (悬臂梁)，使用真实载荷 q(x) 求解挠度。
        """
        # 将气动求解结果和结构参数传递给新的求解器
        self.w = calculate_deflection(
            cp=self.cp,
            X_panels_norm=self.X_panels_norm,
            q_inf=self.q_inf,
            L=self.chord_real,
            E=self.E,
            I=self.I,
            # X_geom_deflected_norm 是所有几何点的当前 x 坐标，用于最终插值
            X_geom_all_norm=self.X_geom_deflected_norm
        )
        return self.w

    def apply_deflection_and_update(self, w_phys, relax=1.0):
        """
        将结构挠度 w_phys 应用到归一化翼型坐标。

        【FSI 迭代格式】
        w(x) 是悬臂梁在当前载荷下的总挠度 (相对未变形基准)，因此正确的更新是
            Y_deflected = Y_base + w_norm           (不动点：几何 = 基准 + 总挠度)
        而非原来的累加式 Y_deflected += w_norm (那是显式增量步进，收敛极慢)。
        引入欠松弛因子 relax∈(0,1] 以提升强耦合/高动压下的稳定性：
            Y_deflected = (1-relax)*Y_deflected_old + relax*(Y_base + w_norm)
        """
        w_norm = w_phys / self.chord_real
        Y_target = self.Y_geom_norm + w_norm
        if relax >= 1.0:
            self.Y_geom_deflected_norm = Y_target
        else:
            self.Y_geom_deflected_norm = (1.0 - relax) * self.Y_geom_deflected_norm + relax * Y_target

        # 返回最大挠度幅值 (mm)，由调用方决定是否打印
        return float(np.max(np.abs(w_phys)) * 1000)

    def run_fsi_simulation(self, max_iter=100, tol=1e-5, plot=False, relax=0.5,
                           verbose=True, record_history=True):
        """
        执行完整的流固耦合迭代过程。

        参数:
            max_iter      : 最大迭代步
            tol           : Cl 相对变化收敛容差
            plot          : 是否在结束时弹出 matplotlib 结果图 (默认 False，计算与绘图解耦)
            relax         : 欠松弛因子 (0,1]，越小越稳定但越慢；1.0 为纯不动点
            verbose       : 是否打印每步信息
            record_history: 是否记录几何/Cl/挠度/误差历史 (供前端与参数扫描复用)

        收敛后历史字段 (self.*) 与 cl_history 等长对齐：
            geom_x_history[i] / geom_y_history[i] 对应 cl_history[i] 所用的几何。
        """
        self.cl_history = []
        self.converged_iter = None
        if record_history:
            self.geom_x_history = [self.X_geom_deflected_norm.copy()]
            self.geom_y_history = [self.Y_geom_deflected_norm.copy()]
            self.wmax_mm_history = [0.0]
            self.error_history = [np.nan]

        iteration = 0
        max_abs_w_mm = 0.0  # 当前迭代开始时的最大挠度 (iter 1 为刚性，尚未求解结构)

        if verbose:
            print("=" * 50)
            print(f"启动 FSI 分析: NACA {self.naca}, Re={self.Re:.2e}")
            print(f"U={self.u_inf_real:.1f} m/s, EI={self.E * self.I:.2e} Nm², relax={relax}")
            if self.solidity is not None:
                print(f"I = solidity({self.solidity:g}) × I_solid({self.I_solid:.3e}) = {self.I:.3e} m⁴ (几何积分)")
            else:
                print(f"I = {self.I:.3e} m⁴ (显式给定)")
            print("=" * 50)

        for iteration in range(1, max_iter + 1):
            is_deflected = (iteration > 1)

            # 1. 气动求解 (基于当前几何)
            cl_new = self.solve_aerodynamics(deflected=is_deflected)
            self.cl_history.append(cl_new)

            if iteration > 1:
                cl_old = self.cl_history[-2]
                error = abs(cl_new - cl_old) / max(abs(cl_new), 1e-12)
                if record_history:
                    self.error_history.append(error)
                if verbose:
                    print(f"--- 迭代 {iteration}: Cl={cl_new:.4f} (误差: {error:.2e}) |w|max={max_abs_w_mm:.2f}mm ---")

                if error < tol:
                    self.converged_iter = iteration
                    if verbose:
                        print(f"\n[收敛] 在 {iteration} 次迭代后 Cl 达到收敛 (误差 < {tol:.0e})。")
                    break
            else:
                if verbose:
                    print(f"--- 迭代 {iteration} (初始): Cl={cl_new:.4f} |w|max={max_abs_w_mm:.2f}mm ---")

            # 2. 结构求解 (计算总挠度 w) + 3. 几何修正
            w_deflection_phys = self.solve_structure()
            max_abs_w_mm = self.apply_deflection_and_update(w_deflection_phys, relax=relax)

            if record_history:
                self.geom_x_history.append(self.X_geom_deflected_norm.copy())
                self.geom_y_history.append(self.Y_geom_deflected_norm.copy())
                self.wmax_mm_history.append(max_abs_w_mm)

        if plot and self.cl != 0:
            self.plot_results(iteration)

    def plot_results(self, final_iteration):
        """
        绘制初始/最终状态对比、Cl 历史趋势和 Cp 曲线。
        """
        fig = plt.figure(figsize=(15, 12))
        L = self.chord_real

        # 物理坐标转换
        X_initial = self.X_geom_norm * L
        Y_initial = self.Y_geom_norm * L
        X_final = self.X_geom_deflected_norm * L
        Y_final = self.Y_geom_deflected_norm * L

        # ----------------------------------------------------
        # --- 子图 1: 几何形变对比 (仅显示形状) ---
        # ----------------------------------------------------
        ax1 = fig.add_subplot(2, 2, 1)
        ax1.plot(X_initial, Y_initial, 'k--', linewidth=1.5, label='Undeformed (Initial)')
        ax1.plot(X_final, Y_final, 'r-', linewidth=2.0, label='Deflected (Final)')
        ax1.set_title(f'Airfoil Geometry Comparison (FSI)')
        ax1.set_xlabel('x (m)')
        ax1.set_ylabel('y (m)')
        ax1.axis('equal')
        ax1.grid(True, linestyle='--', alpha=0.6)
        ax1.legend()

        # ----------------------------------------------------
        # --- 子图 2: Cl 变化趋势 ---
        # ----------------------------------------------------
        ax2 = fig.add_subplot(2, 2, 2)
        iters = np.arange(1, len(self.cl_history) + 1)
        ax2.plot(iters, self.cl_history, 'm-o', markersize=5, label='$C_l$ per Iteration')
        ax2.set_xlabel('FSI Iteration Number')
        ax2.set_ylabel('Lift Coefficient ($C_l$)')
        ax2.set_title(f'$C_l$ Convergence History (Final $C_l={self.cl:.4f}$)')
        ax2.grid(True, linestyle=':', alpha=0.7)
        ax2.legend()

        # ----------------------------------------------------
        # --- 子图 3: 压力系数 Cp 曲线 ---
        # ----------------------------------------------------
        ax3 = fig.add_subplot(2, 2, 3)
        ax3.plot(self.X_panels_norm, self.cp, 'b.-', label=f'Cp (Final Iteration)')
        ax3.invert_yaxis()
        ax3.set_xlabel('x/c')
        ax3.set_ylabel('$C_p$')
        ax3.set_title('Pressure Distribution Curve after FSI')
        ax3.grid(True)
        ax3.legend()

        # ----------------------------------------------------
        # --- 子图 4: 结果总结 ---
        # ----------------------------------------------------
        ax4 = fig.add_subplot(2, 2, 4)
        ax4.axis('off')
        F_total = self.cl * self.q_inf * L

        extreme_w_phys = np.min(self.w)
        max_w_magnitude_mm = np.max(np.abs(self.w)) * 1000
        deflection_direction = "Downward" if extreme_w_phys < 0 else " Upward"

        summary_text = (
            f"FSI Final Results:\n"
            f"  Iterations: {final_iteration}\n"
            f"  Flow Speed (U): {self.u_inf_real:.1f} m/s\n"
            f"  Chord (c): {L:.1f} m\n"
            f"  Structural EI: {self.E * self.I:.2e} Nm²\n"
            f"\nAerodynamic Coefficients:\n"
            f"  Lift Coeff ($C_l$): {self.cl:.4f}\n"
            f"  Total Lift ($F$): {F_total:.1f} N/m\n"
            f"\nStructural Response:\n"
            f"  Max Deflection Magnitude: {max_w_magnitude_mm:.2f} mm\n"
            f"  Deflection Direction: {deflection_direction}"
        )
        ax4.text(0.1, 0.95, summary_text, transform=ax4.transAxes,
                 fontsize=10, verticalalignment='top', family='monospace')

        plt.tight_layout()
        plt.show()
