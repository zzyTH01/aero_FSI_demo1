import time
from dataclasses import dataclass
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from aero_structure import AeroelasticAirfoil


@dataclass
class FSIResult:
    sim: AeroelasticAirfoil
    x_hist: list[np.ndarray]
    y_hist: list[np.ndarray]
    cl_hist: list[float]
    wmax_mm_hist: list[float]
    converged_iter: Optional[int]
    error_hist: list[float]


def run_fsi_with_history(
    naca_code: str,
    n_panels: int,
    alpha_deg: float,
    u_inf: float,
    chord: float,
    rho_air: float,
    E: float,
    I: float,
    max_iter: int,
    tol: float,
) -> FSIResult:
    sim = AeroelasticAirfoil(
        naca_code=naca_code,
        n_panels=n_panels,
        alpha_deg=alpha_deg,
        u_inf=u_inf,
        chord=chord,
        rho_air=rho_air,
        E=E,
        I=I,
    )

    # 复用统一的 FSI 入口：plot=False 不弹窗、verbose=False 不刷屏，
    # 历史已记录在实例上 (geom_*/cl/wmax_mm/error_history, converged_iter)。
    sim.run_fsi_simulation(
        max_iter=max_iter,
        tol=tol,
        plot=False,
        relax=0.5,
        verbose=False,
        record_history=True,
    )

    return FSIResult(
        sim=sim,
        x_hist=sim.geom_x_history,
        y_hist=sim.geom_y_history,
        cl_hist=sim.cl_history,
        wmax_mm_hist=sim.wmax_mm_history,
        converged_iter=sim.converged_iter,
        error_hist=sim.error_history,
    )


def fig_geometry(x0, y0, xk, yk, chord, title: str):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x0 * chord, y0 * chord, "k--", lw=1.5, label="Initial")
    ax.plot(xk * chord, yk * chord, "r-", lw=2.0, label="Current/Final")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(title)
    ax.grid(True, ls="--", alpha=0.5)
    ax.axis("equal")
    ax.legend()
    return fig


def fig_curve(x, y, title: str, xlabel: str, ylabel: str, invert_y=False):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x, y, "o-", lw=1.5, ms=4)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, ls=":", alpha=0.6)
    if invert_y:
        ax.invert_yaxis()
    return fig


def main():
    st.set_page_config(page_title="FSI Airfoil Demo", layout="wide")
    st.title("二维翼型 FSI 前端展示")
    st.caption("可调参数 + 形变过程查看 + 初始/最终结果对比")

    with st.sidebar:
        st.header("输入参数")
        naca_code = st.text_input("NACA 四位数", "2412")
        n_panels = st.slider("面元数量 (≥800 为网格无关)", 100, 1600, 800, 100)
        alpha_deg = st.slider("攻角 α (deg)", -20.0, 20.0, -10.0, 0.5)
        u_inf = st.slider("来流速度 U (m/s)", 5.0, 150.0, 80.0, 1.0)
        chord = st.number_input("弦长 c (m)", 0.05, 5.0, 0.35, 0.01)
        rho_air = st.number_input("空气密度 ρ (kg/m³)", 0.1, 2.0, 1.225, 0.001)
        E = st.number_input("杨氏模量 E (Pa)", 1e8, 1e12, 3e11, format="%.3e")
        I = st.number_input("截面惯性矩 I (m⁴)", 1e-10, 1e-3, 1e-6, format="%.3e")

        st.header("迭代设置")
        max_iter = st.slider("最大迭代步", 2, 500, 80, 1)
        tol = st.number_input("收敛容差", 1e-8, 1e-1, 1e-4, format="%.1e")
        run_btn = st.button("运行 FSI", type="primary")

    if run_btn:
        with st.spinner("正在计算，请稍候..."):
            result = run_fsi_with_history(
                naca_code=naca_code,
                n_panels=n_panels,
                alpha_deg=alpha_deg,
                u_inf=u_inf,
                chord=chord,
                rho_air=rho_air,
                E=E,
                I=I,
                max_iter=max_iter,
                tol=tol,
            )
        st.session_state["fsi_result"] = result

    if "fsi_result" not in st.session_state:
        st.info("请先在左侧设置参数并点击“运行 FSI”。")
        return

    result: FSIResult = st.session_state["fsi_result"]
    sim = result.sim

    final_cl = result.cl_hist[-1] if result.cl_hist else np.nan
    final_w_mm = result.wmax_mm_hist[-1] if result.wmax_mm_hist else 0.0
    iters = len(result.cl_hist)

    c1, c2, c3 = st.columns(3)
    c1.metric("最终 Cl", f"{final_cl:.4f}")
    c2.metric("最大挠度 |w|max (mm)", f"{final_w_mm:.3f}")
    c3.metric(
        "迭代步数",
        f"{iters}" if result.converged_iter is None else f"{iters} (收敛@{result.converged_iter})",
    )

    st.subheader("形变过程")
    k = st.slider("查看第 k 帧（0=初始）", 0, len(result.x_hist) - 1, len(result.x_hist) - 1, 1)
    fig1 = fig_geometry(
        result.x_hist[0],
        result.y_hist[0],
        result.x_hist[k],
        result.y_hist[k],
        sim.chord_real,
        title=f"形变过程 - 第 {k} 帧",
    )
    st.pyplot(fig1)

    play = st.checkbox("播放动画")
    if play:
        fps = st.slider("播放速度 FPS", 1, 20, 6, 1)
        holder = st.empty()
        for i in range(len(result.x_hist)):
            fig_anim = fig_geometry(
                result.x_hist[0],
                result.y_hist[0],
                result.x_hist[i],
                result.y_hist[i],
                sim.chord_real,
                title=f"形变动画 - 第 {i} 帧",
            )
            holder.pyplot(fig_anim)
            time.sleep(1.0 / fps)

    st.subheader("结果对比")
    col_l, col_r = st.columns(2)

    with col_l:
        fig_compare = fig_geometry(
            result.x_hist[0],
            result.y_hist[0],
            result.x_hist[-1],
            result.y_hist[-1],
            sim.chord_real,
            title="初始 vs 最终几何",
        )
        st.pyplot(fig_compare)

    with col_r:
        if sim.cp is not None and sim.X_panels_norm is not None:
            fig_cp = fig_curve(
                sim.X_panels_norm,
                sim.cp,
                title="最终压力分布 Cp(x/c)",
                xlabel="x/c",
                ylabel="Cp",
                invert_y=True,
            )
            st.pyplot(fig_cp)
        else:
            st.warning("当前无 Cp 数据。")

    st.subheader("收敛与结构响应")
    c4, c5 = st.columns(2)
    with c4:
        fig_cl = fig_curve(
            np.arange(1, len(result.cl_hist) + 1),
            np.array(result.cl_hist),
            title="Cl 收敛历史",
            xlabel="Iteration",
            ylabel="Cl",
        )
        st.pyplot(fig_cl)
    with c5:
        fig_w = fig_curve(
            np.arange(0, len(result.wmax_mm_hist)),
            np.array(result.wmax_mm_hist),
            title="最大挠度历史",
            xlabel="Frame",
            ylabel="|w|max (mm)",
        )
        st.pyplot(fig_w)


if __name__ == "__main__":
    main()
