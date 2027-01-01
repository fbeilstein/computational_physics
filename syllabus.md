# Computational Physics — 16-Week Syllabus

> **Status:** Locked-in technology stack and 16-week lab roster (ready for Step 4: lecture structure & repository stubs).

---

## Course Overview

- **Target audience:** Undergraduate physics students (2nd–3rd year: calculus, ODEs, introductory programming), studying online on their own laptops.
- **Schedule:** 16 weeks, 1 × 90-minute session per week.
- **Philosophy:** Broad survey exposing students to all major paradigms of computational physics — from ODEs and compiled acceleration to 3D PDEs, fluids, statistical mechanics, molecular dynamics, quantum mechanics, and Scientific ML.

### Recommended 90-Minute Session Format
- **0–25 min:** Physical model, numerical scheme, failure modes (stability, conservation, scaling), and interactive JS lecture demo.
- **25–80 min:** Guided Google Colab lab (CPU-debuggable `%%submit` subproblems + self-tests + reward visualization).
- **80–90 min:** Discussion of physical results and homework reflection questions.

---

## Locked-In Technology & Delivery Stack

### Lectures
- **Slides:** `presentation_engine` ([`engine/`](engine/) submodule — kept untouched for course content).
- **Interactive Demos:** Dedicated pure-JS / Canvas / Three.js HTML simulations stored inside each lecture's own folder (`lecture_XX_<topic>/demo/*.html`), matching the `bioinformatics` repo convention.

### Practice & Homework (Google Colab)
- Student-ready `.ipynb` notebooks committed directly to GitHub and opened via one-click **"Open in Colab"** links in `README.md` (zero local Python/CUDA/VTK installation; no build/strip release pipeline).
- **Standard Notebook Structure:**
  1. **Setup Cell (hidden by default):** `#@title` + `"cellView": "form"` fetches the shared `colab_utils/` helpers and registers the `%%submit <section>` cell magic.
  2. **Subproblem Blocks (CPU-debuggable):**
     - Short theoretical reminder and task description.
     - Student code cell starting with `%%submit task_k` (students may add extra helper cells using `%%submit <name>`).
     - Test / diagnostic cell (hidden or visible depending on size) running unit checks, printing stats, or plotting with Matplotlib.
  3. **Reward Visualization Cell (hidden by default):** Powered by `colab_utils/` using **YouTube-style buffered chunk streaming** (computes a batch of frames per Colab call → smooth local playback + 60 FPS 3D orbit; drags flush stale buffer cleanly).
  4. **Pre-Submission & Reflection:**
     - Runs a scorecard over all submitted sections, writes a standalone `lab_XX_submission.py`, re-imports it in a clean namespace to catch hidden global dependencies, runs public checks, and triggers a one-click download for local `unittest` grading.
     - Ends with 2–3 experimentation/reflection questions nudging students to explore the simulation.

### Shared `colab_utils/` Modules (To Build in Step 4)
- `submit.py` — `%%submit <name>` magic, pre-submission scorecard, isolated re-import verification, and `.py` download helper.
- `particle_viewer_3d.py` — Buffered Three.js `InstancedMesh` spheres/voxels with live sliders (supports spin-up/down opacity sliders for Week 10 Ising and Volume/Temp/Gravity sliders for Week 11 Van der Waals).
- `surface_viewer_3d.py` — Buffered Three.js 3D heightmap and orthogonal 3D slice-plane viewer (Week 5 potential, Week 6 ripple tank, Week 7 dipole antenna, Week 12 billiard modes).
- `grid_viewer_2d.py` — Buffered HTML5 Canvas heatmap/pixel player + interactive "draw-your-own-obstacle" mask brush (Week 4 lensing, Week 5 heat, Week 8 LBM fluids, Week 13 quantum packet).

---

## 16-Week Curriculum

### Module 1: Foundations, Classical Dynamics & Chaos (Weeks 1–3)

1. **Numerical Foundations, Floating-Point Pitfalls & Lab Workflow**
   - *Topics:* Vectorized `NumPy`, IEEE-754 rounding vs. truncation error, finite differences, numerical quadrature, and the Colab + `%%submit` workflow.
   - *Lab:* **Exact Pendulum Period $T(\theta_0)$ & Error Scaling** — numerical quadrature vs. small-angle approximation and log-log error convergence.
   - *JS Lecture Demo:* Interactive truncation vs. rounding error and quadrature explorer.

2. **ODEs, Symplectic Integrators & Conservation Laws**
   - *Topics:* Euler vs. RK4 vs. Velocity Verlet / Leapfrog; phase-space volume preservation and energy drift.
   - *Lab:* **Gravity Slingshot & Symplectic Orbits** — `euler_step`, `rk4_step`, `verlet_step`, `gravity_accel` (Sun–Jupiter–probe slingshot and $1/r^{2+\epsilon}$ perihelion precession; $|\Delta E(t)/E_0|$ diagnostics).
   - *JS Lecture Demo:* Drag-to-launch planet sandbox comparing Euler vs. Verlet side-by-side at 60 FPS.

3. **Nonlinear Dynamics & Chaos**
   - *Topics:* Sensitive dependence on initial conditions, phase portraits, Poincaré sections, Lyapunov exponents.
   - *Lab:* **100-Twin Double Pendulums** — RK4 integrator + Lyapunov divergence estimator; reward launches 100 rainbow pendulums separated by $10^{-6}$ rad diverging into chaos.
   - *JS Lecture Demo:* Live double pendulum with phase-space trail and "Spawn 20 twins" button.

### Module 2: High-Performance Computing for Physicists (Week 4)

4. **Breaking the Python Speed Limit (Python → NumPy → Numba → C++/GPU)**
   - *Topics:* Profiling, memory layout, vectorization, `@njit(parallel=True)` in Numba, and brief comparison with `g++ -O3`/`ctypes` and PyTorch GPU execution.
   - *Lab:* **Black Hole Gravitational Lensing** — ray-trace photon deflection near a Schwarzschild black hole across progressively faster backends, verified for numerical agreement and benchmarked (`1× → 20× → 150×+`) → Einstein ring & warped starfield in `grid_viewer_2d`.
   - *JS Lecture Demo:* Drag-the-black-hole over a starry sky in 60 FPS WebGL/Canvas.

### Module 3: Fields, Waves, Electromagnetism & Fluids (Weeks 5–8)

5. **Elliptic & Parabolic PDEs (Finite Differences)**
   - *Topics:* Laplace/Poisson (Jacobi, SOR), boundary masks, FTCS heat diffusion and the CFL stability condition, implicit Crank-Nicolson.
   - *Lab:* **3D Electrostatics & Thermal Diffusion** — movable 3D point charges & primitive electrodes (plates, spheres, hollow Faraday cube) solved with 3D SOR (`surface_viewer_3d`), plus 2D thermal equilibration showing CFL blow-up vs. Crank-Nicolson (`grid_viewer_2d`).
   - *JS Lecture Demo:* 2D paint-your-own electrodes / heat sources and 3D draggable charges.

6. **Hyperbolic PDEs & Spectral Methods (FFT)**
   - *Topics:* 2D wave equation FDM, absorbing sponge layers, obstacle masks, and pseudo-spectral FFT methods (`np.fft`).
   - *Lab:* **3D Ripple Tank & Solitons** — `wave_2d_step` with double-slit/lens obstacle masks visualized in buffered Three.js `surface_viewer_3d`, plus a 1D FFT soliton step.
   - *JS Lecture Demo:* Click-to-drop-water ripple tank with drawable slits and lenses.

7. **Computational Electromagnetism (3D FDTD & FEM Overview)**
   - *Topics:* Yee staggered grid for Maxwell's equations, spatially varying permittivity/conductivity, radiation patterns, and conceptual FEM overview (`scikit-fem`).
   - *Lab:* **3D FDTD Dipole Antenna** — 1D Yee CPU debug (analytical Fresnel reflection) → 3D Yee grid with **live-tunable antenna size ($L/\lambda$)** revealing Hertzian → half-wave → multi-lobe radiation patterns on orthogonal glowing Three.js slice planes (`surface_viewer_3d`).
   - *JS Lecture Demo:* Live dipole antenna radiation explorer with $L/\lambda$ slider.

8. **Computational Fluid Dynamics (Lattice Boltzmann Method)**
   - *Topics:* D2Q9 Lattice Boltzmann collision-streaming loop, Reynolds number, and bounce-back boolean obstacle masks.
   - *Lab:* **Draw-Any-Obstacle 2D Wind Tunnel** — students sketch arbitrary shapes (cylinders, airfoils, Tesla valves, mazes) using an HTML5 Canvas brush and watch von Kármán vortex streets shed in `grid_viewer_2d`.
   - *JS Lecture Demo:* Live paint-any-obstacle 60 FPS LBM wind tunnel.

### Module 4: Stochastic Physics, Statistical Mechanics & Many-Body (Weeks 9–11)

9. **Random Walks, Diffusion & Monte Carlo Integration**
   - *Topics:* PRNGs, Brownian motion ($\langle r^2 \rangle \propto t$), high-dimensional importance sampling, and variance reduction.
   - *Lab:* **3D Brownian Swarms & Photon Escape from the Sun** — verify log-log MSD slope $= 1.0$, importance-sampling speedup, and visualize 3D photon random walks escaping a translucent stellar core (`particle_viewer_3d`).
   - *JS Lecture Demo:* Live 2D Diffusion-Limited Aggregation (DLA fractal growth).

10. **Statistical Mechanics & Phase Transitions (Metropolis-Hastings + Numba)**
    - *Topics:* Markov Chain Monte Carlo, detailed balance, spontaneous symmetry breaking, heat capacity & susceptibility spikes.
    - *Lab:* **3D Ising Model** — Numba Metropolis sweep (2D Onsager $T_c \approx 2.269$ sanity check → 3D lattice transition near $T_c^{\text{3D}} \approx 4.51$) rendered in `particle_viewer_3d` with **Spin-Up (`+1`) and Spin-Down (`-1`) opacity sliders** to see internal 3D domains grow and coalesce.
    - *JS Lecture Demo:* 60 FPS 2D Ising grid with live Temperature $T$ and external field $h$ hysteresis sliders.

11. **Molecular Dynamics**
    - *Topics:* Lennard-Jones potential, Velocity Verlet, Berendsen thermostat, wall pressure, and radial distribution function $g(r)$.
    - *Lab:* **3D Van der Waals / Lennard-Jones Fluid** — buffered Three.js `particle_viewer_3d` with live **Box Size (Volume)**, **Target Temperature**, and **Gravity** sliders, real-time Wall Pressure $P$ readout, and gas/liquid/crystal $g(r)$ comparison.
    - *JS Lecture Demo:* 60 FPS 2D Lennard-Jones melting/boiling sandbox.

### Module 5: Computational Quantum Mechanics (Weeks 12–13)

12. **Time-Independent Schrödinger Equation (Sparse Matrix Diagonalization)**
    - *Topics:* Discretizing $\hat{H}$ into sparse matrices (`scipy.sparse.linalg.eigsh`), orthonormality, tunnel splitting, and Bloch/band structure.
    - *Lab:* **Arbitrary 1D Potentials & Crystal Bands** — harmonic oscillator verification, double-well tunnel splitting, Kronig-Penney energy bands/bandgaps, and 2D quantum billiard modes (`surface_viewer_3d`).
    - *JS Lecture Demo:* Draw-your-own 1D potential $V(x)$ with live eigenstates.

13. **Time-Dependent Quantum Dynamics (Split-Operator FFT)**
    - *Topics:* Unitary split-operator propagation ($\hat{T}$ in momentum space, $\hat{V}$ in position space), absorbing masks, and scattering/tunneling.
    - *Lab:* **Quantum Tunneling & Resonant Double-Barrier Scattering** — norm conservation, wave-packet dispersion, resonant transmission peak ($T \approx 1$), and phase-colored $|\psi|^2$ animation (`grid_viewer_2d`).
    - *JS Lecture Demo:* Live 1D barrier tunneling sandbox with draggable barrier height and width.

### Module 6: Scientific Machine Learning / PhysicsML (Weeks 14–15)

14. **Sparse Equation Discovery from Data**
    - *Topics:* Symbolic regression via candidate nonlinear function libraries and Sequentially Thresholded Least Squares (STLSQ).
    - *Lab:* **SINDy (Sparse Identification of Nonlinear Dynamics)** — rediscover exact symbolic differential equations for pendulum and Lorenz systems directly from noisy trajectory data, exploring noise sensitivity vs. sparsity threshold.
    - *JS Lecture Demo:* Interactive noise vs. sparsity-threshold equation discovery explorer.

15. **Physics-Informed Neural Networks (PINNs)**
    - *Topics:* Automatic differentiation (`torch.autograd.grad`), PDE residual losses, boundary/initial-condition weighting, inverse parameter identification, and PINNs vs. classical solvers.
    - *Lab:* **Inverse PINNs in PyTorch** — solve a damped oscillator or 1D heat/Burgers PDE while treating unknown damping $\gamma$ or diffusivity $D$ as a learnable `nn.Parameter` recovered from sparse noisy measurements.
    - *JS Lecture Demo:* Interactive loss-landscape and residual fitting visual.

### Capstone (Week 16)

16. **Mini-Project Showcase & Peer Discussion**
    - Each student extends one course paradigm (or tackles an optional lab below) into a short working Colab simulation + 5-minute demo.

---

## Optional / Bonus Labs & Capstone Pool

- **3D Magnetic Bottle / Tokamak (Boris Pusher):** Symplectic $\mathbf{v} \times \mathbf{B}$ particle integrator with helical 3D trajectories bouncing between magnetic mirrors (`particle_viewer_3d`).
- **3D Colliding Galaxies (N-Body):** Direct PyTorch GPU all-pairs gravity vs. Particle-Mesh FFT ($10{,}000+$ stars on CPU) with tidal tails and energy-drift tracking.
- **Hamiltonian Neural Networks (HNNs):** Learning a scalar Hamiltonian $H_\theta(q, p)$ from trajectory data so the network naturally conserves energy.
- **Differentiable Physics & Inverse Optical Design:** Backpropagating through a differentiable wave/ray simulator to sculpt a focusing lens or mirror profile.
