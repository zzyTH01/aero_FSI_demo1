# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A 2D airfoil Fluid-Structure Interaction (FSI) simulation tool. It couples a Hess-Smith panel method (potential flow aerodynamics) with an Euler-Bernoulli cantilever beam model (structural deflection) and iterates to convergence. Includes both a CLI and a Streamlit web frontend.

Python >= 3.14. Package manager: `uv`.

## Commands

```bash
# Install dependencies
uv sync

# Run CLI single-case FSI analysis (NACA 2412, -15° AoA, 80 m/s)
uv run python main_run.py

# Launch Streamlit interactive frontend
uv run streamlit run fsi_frontend.py

# Run parameter studies / convergence analysis
uv run python parameter_study.py      # velocity vs alpha sweep
uv run python different_attack_angle.py  # Cl convergence vs alpha
uv run python different_V.py             # Cl convergence vs velocity
uv run python different_Y.py             # Cl convergence vs Young's modulus
```

## Architecture

Three-layer design with a clear dependency chain:

**`aerodynamics.py`** — Geometry + solver (no internal dependencies).
- `generate_naca4_coordinates(naca_code, n_panels)` — produces normalized (c=1) NACA 4-digit airfoil coordinates using cosine spacing.
- `solve_potential_flow(X, Y, alpha, naca_code, chord_real)` — Hess-Smith panel method. Builds the source + vortex influence matrices **fully vectorized** in one NumPy-broadcasting pass (`An_s/An_v` for normal projection, `At_s/At_v` for tangential — these three uses share the same matrices: no-penetration BC, Kutta row, Vt computation), enforces no-penetration + Kutta condition, solves for singularity strengths, then computes tangential velocity, `Cp`, and `Cl` via pressure integration. ~2 ms for 200 panels (was seconds with the old scalar `compute_influence` triple loop, now removed).
- `compute_area_moment_of_inertia(naca_code, chord)` — solid-airfoil area moment of inertia `I` (m⁴) by integrating the enclosed area (`I = ∬(y−ȳ)² dA` over the region between upper/lower surfaces). This is an **upper-bound reference** (assumes a solid profile); real thin-walled wings have smaller effective `I`, approximated via a `solidity` factor.

**`structure.py`** — Structural solver (no internal dependencies).
- `calculate_deflection(cp, X_panels_norm, q_inf, L, E, I, X_geom_all_norm)` — takes pressure coefficient distribution `Cp`, computes ΔCp between lower/upper surfaces, derives distributed load q(x), then performs four successive numerical integrations (trapezoidal rule with boundary-condition constants) to get shear → moment → slope → deflection w(x) for a cantilever beam (fixed at LE, free at TE). Returns w interpolated to all geometry points.

**`aero_structure.py`** — FSI coupling layer (depends on both above).
- `AeroelasticAirfoil` class orchestrates the coupled iteration:
  - Construction: `AeroelasticAirfoil(..., E, I, solidity=None)`. Pass `solidity=s∈(0,1]` to derive `I` from the airfoil geometry instead of explicitly: `I = s × I_solid` where `I_solid = compute_area_moment_of_inertia(naca, chord)` (solid reference; `s<1` models a thin-walled/flexible structure). Default `solidity=None` uses the explicit `I`.
  1. `solve_aerodynamics(deflected)` — calls `solve_potential_flow` on current geometry.
  2. `solve_structure()` — calls `calculate_deflection` using current Cp.
  3. `apply_deflection_and_update(w_phys, relax)` — **fixed-point** update: `Y = Y_base + w_norm` (total deflection from the undeformed base), with under-relaxation `relax∈(0,1]` for stability. Returns max |w| in mm. (Replaces the old cumulative `Y += w` scheme, which drifted and needed thousands of iterations.)
  4. `run_fsi_simulation(max_iter, tol, plot=False, relax=0.5, verbose=True, record_history=True)` — loops the above until Cl converges. Plotting is **decoupled** (off by default); callers pass `plot=True` to show the figure. When `record_history=True`, collects per-iteration state on the instance: `cl_history`, `geom_x_history`/`geom_y_history`, `wmax_mm_history`, `error_history`, `converged_iter` (geom frame `i` aligns with `cl_history[i]`).
  5. `plot_results()` — 4-panel matplotlib figure (geometry comparison, Cl history, Cp curve, summary); reachable via `run_fsi_simulation(plot=True)` or directly.

**`fsi_frontend.py`** — Streamlit app (depends on `aero_structure`).
- `FSIResult` dataclass holds full iteration history (geometry snapshots, Cl, max deflection per frame).
- `run_fsi_with_history()` — delegates to `run_fsi_simulation(record_history=True)` and maps the instance history into `FSIResult` for the frontend (no duplicated loop).
- Sidebar exposes all physical parameters (NACA code, panels, AoA, velocity, chord, ρ, E, I) and convergence settings.
- Output: metrics dashboard, frame-by-frame deformation viewer with animation playback, initial-vs-final geometry comparison, final Cp distribution, Cl/w convergence plots.

**`main_run.py`** — Minimal CLI entry point. Instantiates `AeroelasticAirfoil` with hardcoded parameters and calls `run_fsi_simulation`.

**`parameter_study.py`, `different_attack_angle.py`, `different_V.py`, `different_Y.py`, `different_I.py`** — Standalone analysis scripts that run parameter sweeps (velocity, angle of attack, Young's modulus, second moment of area) and plot comparative convergence curves. Each calls `run_fsi_simulation(plot=False, verbose=False)` and reads `sim.cl_history` / `sim.cl` / `sim.w` (the duplicated manual loop was removed once plotting was decoupled). `different_I.py` additionally marks the aeroelastic divergence critical point in inertia.

**`grid_convergence.py`** — Mesh-independence (grid-convergence) study. Sweeps `n_panels` over refinement ratio r=2, runs rigid + FSI Cl at each, and applies **Richardson extrapolation** on the finest 3 grids (observed order p, extrapolated `Cl_exact`, Grid Convergence Index GCI). Saves plots to `figures/`. Used to justify the `n_panels=800` default.

## Key conventions

- All airfoil geometry is stored in **normalized coordinates** (chord = 1). Physical coordinates are computed by multiplying by `chord_real` only when needed for structural calculations.
- Panel ordering convention: panels 0..N/2-1 are lower surface (TE→LE), panels N/2..N-1 are upper surface (LE→TE). `structure.py` relies on this when extracting upper/lower Cp.
- The FSI loop converges on **Cl** (relative change < tol). Max deflection is tracked but not used as a convergence criterion.
- FSI update is a **fixed-point iteration with under-relaxation** (`relax`, default 0.5): geometry = undeformed base + current total deflection `w`. The earlier cumulative `Y += w` scheme drifted (thousands of iterations) and is no longer used.
- Deflection sign convention: downward is negative. Reports use absolute magnitude in mm.
- **Mesh independence** (`grid_convergence.py`): Cl converges monotonically with `n_panels` (Richardson observed order p≈1.3). The convergence *study* is valid as a discretization-convergence check, but the converged value itself is wrong due to the solver bug (see Known limitations). `n_panels≥800` is the mesh-independent regime; all demos default to 800. Below ~100 panels the solution is under-resolved.

## Known limitations

**`solve_potential_flow` (aerodynamics.py) has an unfixed solver bug — absolute `Cl`/`Cp` values are NOT trustworthy.** The Cl *integration formula* itself is correct (standard pressure integration $C_l = C_n\cos\alpha - C_a\sin\alpha$ via the straight-panel identity $n_y\,dl = dx$); the error is in the *solve*.

- **Symptom**: NACA 0012 lift-curve slope = 8.07/rad vs correct $2\pi$ = 6.28 (~1.28× too high); `Cp` distribution qualitatively wrong (`Cp_min` ≈ −5000, should be ~−2.5); source strengths blow up to ~50 (should be O(1)).
- **Root cause (diagnosed, not fixed)**:
  1. Panel normal points **inward** (`nx=-ty, ny=tx`; should be outward `nx=ty, ny=-tx`) — verified: every panel has `n·(mid−centroid) < 0`. This causes the source/Cp blow-up.
  2. The single vortex + Kutta condition does **not establish circulation**: for a symmetric airfoil the no-circulation solution already satisfies the Kutta condition (degenerate), so a correct-coefficient formulation yields `Cl ≈ 0`. The current code's nonzero Cl comes from the spurious source blow-up, not real circulation — forcing γ to its analytic value still gives `Cl ≈ 0`.
- **What IS reliable**: downforce *direction* (real physics); *qualitative* trends (aeroelastic load alleviation, divergence onset, mesh convergence); the structural solver (`structure.py`, independent and correct); relative comparisons across configurations.
- **What is NOT reliable**: absolute `Cl`/`Cp` values; quantitative magnitudes and sensitivities.
- **Fix path**: replace `solve_potential_flow` with a vetted solver (e.g. XFOIL via subprocess), keeping the `(cl, cp, xc, yc, dx)` return signature so all callers (`aero_structure.py`, study scripts, frontend) are unchanged. Multiple standard panel-method reformulations (single-vortex Hess-Smith, constant-strength vortex-panel, fixed-γ, coefficient/sign variants) were tried in throwaway scripts and **all failed** to recover $2\pi$ — do not re-attempt blind; bind a vetted solver instead.

Do not cite absolute `Cl`/`Cp` numbers from this code without the caveat above.
