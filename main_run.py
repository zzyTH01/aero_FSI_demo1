# main_run.py
from aero_structure import AeroelasticAirfoil

if __name__ == "__main__":
    analysis = AeroelasticAirfoil(
        naca_code="2412",  # 翼型代码
        n_panels=200,  # 面元数量
        alpha_deg=-15,  # 攻角
        u_inf=80.0,  # 高速 (m/s)
        chord=0.35,  # 弦长 0.35 m
        rho_air=1.225,  # 空气密度
        E=300e9,  # 杨氏模量 (碳纤维）
        I=1e-6  # 较小的截面惯性矩 (更柔性)
    )
    # 运行 FSI 模拟，设置收敛容差和最大迭代次数 (plot=True 弹出结果图)
    analysis.run_fsi_simulation(max_iter=10000, tol=1e-5, plot=True)
