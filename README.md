# Computational Physics

Schedule: TBA

A broad 16-week undergraduate survey of computational physics. Lectures use interactive HTML/JS/Three.js slides; practice and homework run directly in Google Colab with zero local setup (CPU-debuggable `%%submit` subproblems, buffered 2D/3D reward viewers, and standalone `.py` submission export).

> Full curriculum details and tech notes: [`syllabus.md`](syllabus.md)

## Curriculum

### Module 1: Foundations, Classical Dynamics & Chaos

**1. Numerical Foundations, Floating-Point Pitfalls & Lab Workflow**
   * Lecture: *(Phase 2)*
   * [Practice & Homework — Exact Pendulum Period & Error Scaling](https://colab.research.google.com/github/fbeilstein/computational_physics/blob/master/practice_01_numerical_foundations.ipynb)

**2. ODEs, Symplectic Integrators & Conservation Laws**
   * Lecture: *(Phase 2)*
   * Practice & Homework: *Gravity Slingshot & Symplectic Orbits (in progress)*

**3. Nonlinear Dynamics & Chaos**
   * Lecture: *(Phase 2)*
   * Practice & Homework: *100-Twin Double Pendulums (in progress)*

### Module 2: High-Performance Computing for Physicists

**4. Breaking the Python Speed Limit (Python → NumPy → Numba → C++/GPU)**
   * Lecture: *(Phase 2)*
   * Practice & Homework: *Black Hole Gravitational Lensing (in progress)*

### Module 3: Fields, Waves, Electromagnetism & Fluids

**5. Elliptic & Parabolic PDEs (Finite Differences)**
   * Lecture: *(Phase 2)*
   * Practice & Homework: *3D Electrostatics & Thermal Diffusion (in progress)*

**6. Hyperbolic PDEs & Spectral Methods (FFT)**
   * Lecture: *(Phase 2)*
   * Practice & Homework: *3D Ripple Tank & Solitons (in progress)*

**7. Computational Electromagnetism (3D FDTD & FEM Overview)**
   * Lecture: *(Phase 2)*
   * Practice & Homework: *3D FDTD Dipole Antenna (in progress)*

**8. Computational Fluid Dynamics (Lattice Boltzmann Method)**
   * Lecture: *(Phase 2)*
   * Practice & Homework: *Draw-Any-Obstacle 2D Wind Tunnel (in progress)*

### Module 4: Stochastic Physics, Statistical Mechanics & Many-Body

**9. Random Walks, Diffusion & Monte Carlo Integration**
   * Lecture: *(Phase 2)*
   * Practice & Homework: *3D Brownian Swarms & Photon Escape (in progress)*

**10. Statistical Mechanics & Phase Transitions (Metropolis-Hastings + Numba)**
   * Lecture: *(Phase 2)*
   * Practice & Homework: *3D Ising Model with Up/Down Opacity Sliders (in progress)*

**11. Molecular Dynamics**
   * Lecture: *(Phase 2)*
   * [Practice & Homework — 3D Van der Waals / Lennard-Jones Fluid](https://colab.research.google.com/github/fbeilstein/computational_physics/blob/master/practice_11_van_der_waals_3d.ipynb)

### Module 5: Computational Quantum Mechanics

**12. Time-Independent Schrödinger Equation (Sparse Matrix Diagonalization)**
   * Lecture: *(Phase 2)*
   * Practice & Homework: *Arbitrary 1D Potentials & Crystal Bands (in progress)*

**13. Time-Dependent Quantum Dynamics (Split-Operator FFT)**
   * Lecture: *(Phase 2)*
   * Practice & Homework: *Quantum Tunneling & Resonant Double-Barrier (in progress)*

### Module 6: Scientific Machine Learning / PhysicsML

**14. Sparse Equation Discovery from Data**
   * Lecture: *(Phase 2)*
   * Practice & Homework: *SINDy — Rediscovering Differential Equations (in progress)*

**15. Physics-Informed Neural Networks (PINNs)**
   * Lecture: *(Phase 2)*
   * Practice & Homework: *Inverse PINNs in PyTorch (in progress)*

### Capstone

**16. Mini-Project Showcase & Peer Discussion**

## Optional / Bonus Labs
- **3D Magnetic Bottle / Tokamak (Boris Pusher)** *(planned)*
- **3D Colliding Galaxies (Direct GPU vs. Particle-Mesh FFT)** *(planned)*
- **Hamiltonian Neural Networks (HNNs)** *(planned)*
- **Differentiable Physics & Inverse Optical Design** *(planned)*

## Repository Notes
- `colab_utils/` — Shared `%%submit` magic, standalone `.py` submission exporter, and buffered 2D/3D viewers fetched automatically by Cell 1 of each Colab notebook.
- `engine/` — `presentation_engine` git submodule (untouched; used for Phase 2 lectures).
- `prototypes/` — Early technology evaluation prototypes kept for reference.

