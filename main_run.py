# main_run.py
from aero_structure import AeroelasticAirfoil

if __name__ == "__main__":
    analysis = AeroelasticAirfoil(
        naca_code="2412",  # 翼型代码
        n_panels=800,  # 面元数量 (≥800 进入网格无关区，见 grid_convergence.py)
        alpha_deg=-15,  # 攻角
        u_inf=80.0,  # 高速 (m/s)
        chord=0.35,  # 弦长 0.35 m
        rho_air=1.225,  # 空气密度
        E=70e9,  # 杨氏模量 (铝)
        I=1e-8  # 柔性截面惯性矩，气弹效应显著 (收敛 Cl 较刚性下降约 28%)
    )
    # 运行 FSI 模拟，设置收敛容差和最大迭代次数 (plot=True 弹出结果图)
    analysis.run_fsi_simulation(max_iter=10000, tol=1e-5, plot=True)
