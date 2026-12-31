# Computer Modelling in Physics — Draft Syllabus

> **Status:** Working draft for later consideration. This syllabus will be revised after deciding on course technologies (lecture delivery, lab format, compute stack) and locking in specific lab designs.

---

## Course Overview

- **Target audience:** Undergraduate physics students (2nd–3rd year: calculus, ODEs, introductory programming)
- **Schedule:** 1 × 90-minute session per week (15 weeks; easily compresses to 14 or expands to 16)
- **Scope:** Broad survey rather than deep specialization — expose students to the major paradigms of computational physics
- **Programming stack:** Python (`NumPy`, `SciPy`, `Matplotlib`) + compiled acceleration (`Numba`, `Cython`, `C++`)

### Recommended 90-Minute Session Format

- **0–25 min:** Physical model, numerical scheme, and failure modes (stability, conservation, scaling)
- **25–80 min:** Guided coding lab (core physics/numerics, experiments, verification against analytical limits)
- **80–90 min:** Discussion of physical results + optional/homework extension

---

## 15-Week Draft Syllabus

### Module 1: Numerical Foundations & Classical Dynamics (Weeks 1–3)
*Goal: Establish scientific Python habits and teach students to distrust naive solvers.*

1. **Scientific Python, Floating-Point Pitfalls & Numerical Calculus**
   - Vectorized `NumPy` vs. loops, IEEE-754 rounding vs. truncation error, finite differences, quadrature (`scipy.integrate`).
   - *Draft Lab:* Exact pendulum period $T(\theta_0)$ via numerical quadrature + error-scaling log-log plots.
2. **ODEs, Symplectic Integrators & Conservation Laws**
   - Euler vs. RK4 vs. Velocity Verlet / Leapfrog; why energy drifts in non-symplectic integrators.
   - *Draft Lab:* Planetary orbits (Kepler problem + $1/r^{2+\epsilon}$ perihelion precession; tracking energy & angular momentum drift).
3. **Nonlinear Dynamics & Chaos**
   - Phase space, Poincaré sections, bifurcations, Lyapunov exponents.
   - *Draft Lab:* Double pendulum or driven damped pendulum — visualizing sensitivity to initial conditions and a bifurcation diagram.

### Module 2: Compiled Acceleration for Physicists (Week 4)
*Goal: Introduce speedups early so Weeks 5–10 don't choke on Python loops.*

4. **Breaking the Python Speed Limit (Numba, Cython & C++)**
   - Profiling (`%timeit`, `cProfile`), memory layout, `@njit(parallel=True)` in **Numba** (primary course workhorse), plus a guided comparison with **Cython** and calling a small **C++** kernel (`pybind11` or `ctypes`).
   - *Draft Lab:* Accelerating a 2D electrostatic field or Mandelbrot/orbit-sweep kernel by 50–200× and benchmarking Python vs. NumPy vs. Numba vs. C++.

### Module 3: Fields, Waves & PDEs (Weeks 5–7)
*Goal: Cover the three canonical PDE classes and the three main discretization families (FDM, spectral, FEM).*

5. **Elliptic & Parabolic PDEs (Finite Difference Method)**
   - Laplace/Poisson (electrostatics: Jacobi, SOR) and Heat/Diffusion (FTCS stability / CFL condition, implicit Crank-Nicolson).
   - *Draft Lab:* 2D capacitor fringe fields + thermal diffusion equilibration.
6. **Waves & Spectral Methods (FFT)**
   - 1D/2D wave equation with FDM vs. pseudo-spectral FFT methods (`np.fft`); aliasing and boundary conditions.
   - *Draft Lab:* Wave interference / diffraction or nonlinear wave propagation using FFTs.
7. **Electromagnetism (FDTD) & Intro to Finite Elements (FEM)**
   - 1D/2D Yee grid (FDTD) for Maxwell's equations; conceptual intro + turnkey demo of FEM (`scikit-fem`) for irregular geometries.
   - *Draft Lab:* 1D electromagnetic pulse hitting a dielectric slab (observing Fresnel reflection and transmission).

### Module 4: Stochastic Methods & Many-Body Physics (Weeks 8–10)
*Goal: Bridge microscopic rules to macroscopic statistical behavior.*

8. **Random Walks, Diffusion & Monte Carlo Integration**
   - PRNGs, Brownian motion ($\langle r^2 \rangle \propto t$), importance sampling in high dimensions.
   - *Draft Lab:* 2D random walk / diffusion + photon scattering or polymer chain simulation.
9. **Statistical Mechanics & Phase Transitions (Metropolis-Hastings)**
   - Markov Chain Monte Carlo, detailed balance, 2D Ising model accelerated with Numba.
   - *Draft Lab:* Measuring magnetization, heat capacity, and domain coarsening across $T_c \approx 2.269$.
10. **Molecular Dynamics & N-Body Systems**
    - Lennard-Jones fluid (Velocity Verlet, periodic boundary conditions, temperature, radial distribution function $g(r)$) and gravitational N-body dynamics.
    - *Draft Lab:* Melting a 2D Lennard-Jones crystal *or* colliding two 2D star clusters (see GPU workaround notes below).

### Module 5: Computational Quantum Mechanics (Weeks 11–12)
*Goal: Turn abstract Hilbert-space operators into concrete matrices and time-evolving wave packets.*

11. **Time-Independent Schrödinger Equation (Matrix Diagonalization)**
    - Discretizing $\hat{H}$ into sparse matrices (`scipy.sparse.linalg.eigsh`); eigenstates of arbitrary 1D potentials.
    - *Draft Lab:* Tunnel splitting in a double-well potential and/or Kronig-Penney band structure.
12. **Time-Dependent Quantum Dynamics & Scattering**
    - Split-operator FFT method (reusing Week 6 FFTs) for evolving $\psi(x, t)$.
    - *Draft Lab:* Gaussian wave packet scattering off a barrier and computing transmission probability $T(E)$.

### Module 6: Data-Driven Physics & Scientific ML (Weeks 13–14)
*Goal: Connect simulation with experimental data and modern ML tools.*

13. **Inverse Problems, Fitting & Bayesian Parameter Estimation**
    - Nonlinear least squares (`scipy.optimize`), regularization, MCMC posterior sampling (`emcee` or a 20-line Numba Metropolis sampler).
    - *Draft Lab:* Recovering physical parameters and credible intervals from noisy damped-oscillator or transit data.
14. **Physics-Informed Neural Networks (PINNs) & Differentiable Physics**
    - Automatic differentiation in `PyTorch` or `JAX` (run on Google Colab), PDE residuals in the loss function, and an honest discussion of where PINNs help vs. where classical solvers win.
    - *Draft Lab:* Solving a damped oscillator or 1D Burgers/heat equation with a lightweight PINN in Colab.

### Capstone (Week 15)
15. **Mini-Project Showcase**
    - Each student picks **one** topic and goes deeper (e.g., 3D Ising model, 2D fluid CFD / Lattice Boltzmann, 2D quantum scattering, galaxy merger, or C++/GPU speedup of a weekly lab).

---

## Notes: N-Body / MD GPU Workarounds

1. **CPU-first speedups (no GPU required):**
   - **Lennard-Jones MD with Numba + cutoff/cell lists:** `@njit(parallel=True)` with neighbor cutoff ($r_c = 2.5\sigma$) runs $N = 1{,}000\text{–}3{,}000$ particles smoothly on a laptop CPU.
   - **2D Particle-Mesh (FFT) Gravity:** Deposit mass onto a $128 \times 128$ grid, solve $\nabla^2 \Phi = 4\pi G \rho$ via `np.fft.rfft2`, and interpolate forces back ($O(N + M \log M)$). Runs $N = 10{,}000+$ stars in colliding galaxies on a CPU and reinforces Week 6 FFTs.
2. **Google Colab T4 GPU options:**
   - **Batch-compute → smooth playback:** Run vectorized `PyTorch`/`JAX` all-pairs gravity ($N = 3{,}000\text{–}5{,}000$, ~500 steps in 1–2 s on T4), then render to MP4 (`imageio` + `IPython.display.Video`) or interactive WebGL (`plotly`) instead of laggy live `matplotlib` streaming.
   - **Live interactive lecture demo via Gradio:** Wrap the Colab GPU simulator with Gradio (`demo.launch(share=True)`) to expose sliders/buttons over a public URL for classroom exploration.

