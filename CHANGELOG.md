# Changelog

## Unreleased

- `so.brownian`: quantum Brownian motion. `CaldeiraLeggett` propagates the
  Caldeira–Leggett master equation (friction $\gamma$ and a heat bath at
  $k_BT$) for the Wigner function by a symmetric split step: free motion as
  a phase after a Fourier transform in $x$, the quantum force
  $V(x + r/2) - V(x - r/2)$ in the mixed representation, and friction with
  noise as an exactly solved Ornstein–Uhlenbeck step. Time-dependent
  potentials, pure states, density matrices and Wigner functions as start
  states, the minimal Lindblad correction (`lindblad=True`), the classical
  Kramers equation (`classical=True`), and purity, negativity and moments.
  `animate_wigner` animates Wigner functions with marginals, or several side
  by side; `thermal_wigner` gives the thermal oscillator state. Notebook 61:
  a cat state that decoheres in bursts long before it thermalizes, and a
  driven double well whose chaos a weak bath makes classical, with embedded
  animations.
- `so.embed_animation(anim)`: shows any Matplotlib animation in a notebook
  as an embedded H.264 video that loops by itself (muted, with controls,
  sized for phones), or as the JavaScript player where ffmpeg is missing.
  The eight notebooks with animations use it, with two to four times as
  many frames as before: their animations shrink from 3 to 9 MB each to
  50 to 400 kB, the notebooks folder from 114 MB to 62 MB (with the new
  animations below), and their pages in the documentation load that much
  faster (notebook 1: 6.1 MB to 0.3 MB).
  Notebooks 62 and 63 use it as well (9.8 MB to 1.8 MB, 12.2 MB to 3.1 MB).
  New animations in six notebooks: the Wigner function against the
  classical ensemble in the quartic oscillator (11), a Bloch oscillation in
  position and momentum (15), the Airy packet that accelerates without a
  force (16), the snake instability of a dark soliton breaking into
  vortices (22), conical diffraction on the honeycomb lattice (47) and
  vortex shedding behind an obstacle in a superfluid (57).
- `so.cavities.fresnel_rays`: rays in a dielectric cavity followed in
  time, split at every hit by Fresnel's laws (the time-resolved version
  of `ray_far_field`). It returns a `RaySplitting` with the rays inside
  at given frame times, with their Birkhoff coordinates, and every
  refracted ray with the time it left; `emitted(t)`, `inside` and
  `far_field(t_min, t_max)` give animations, decay curves and far fields.
  Ray speeds are a parameter, so the rays can run on the clock of a
  Schrödinger wave (group velocities `n k` and `k`).
- Notebook 62, light leaking from the limaçon: a movie of one colour of
  light (prepared by energy filtering, since a short Schrödinger pulse
  spans energies from bound states to far above the design energy)
  leaving the cavity, with rays started from the boundary Husimi function
  on top and wave and rays side by side in boundary phase space; far
  fields agree, lifetimes differ by about a factor two.
- Notebook 63, a wave that becomes a picture: a blob in a harmonic trap
  whose phase, found by the Gerchberg–Saxton algorithm run with the split
  operator forward and backward, turns it into the Schrödinger equation
  and back every half period; a grey-scale portrait with MRAF, optical
  vortices, and a lens in free space.

- `so.nep`: nonlinear eigenvalue problems $A(\lambda)x = 0$ for any
  analytic matrix function, by Beyn's contour integral method.
  `general_nep(A, contour)` returns all eigenvalues inside a circle or an
  `Ellipse` with their eigenvectors, from LU solves at the quadrature nodes
  alone: a random probing block, higher moments when the block is too
  small (or the matrix smaller than the eigenvalue count), Newton polishing
  and residual and location checks; degenerate eigenvalues come out with
  all their vectors. `DielectricCavity.resonances(..., method="beyn")`
  tiles a range with ellipses and keeps the shared polishing and
  spurious-root test; it reproduces the stored limaçon resonances to
  1e-14 at about half the cost of the AAA fits at kR = 10, and a fraction
  of it at kR = 20. Notebook 60: Beyn's method on a delay equation with
  exact eigenvalues, the dielectric disk (degenerate pairs and a spurious
  real root that no eigensolver removes) and the limaçon.
- Documentation: the README, the docs landing page and the package
  description now present the package as a whole, not only as a
  time-dependent Schrödinger solver: an overview of what goes beyond time
  propagation, a new section "Chaos, periodic orbits and resonances" for
  `so.disks`, `so.traces`, `so.maps` and `so.cavities`, matching groups in
  the API reference and on the examples page, and a note in the course on
  the notebooks that leave time propagation behind.
- `so.cavities`: dielectric microcavities by the boundary element method.
  `Curve` (circle, ellipse, limaçon, any polar or parametric smooth curve,
  with the bounce map of its billiard), `DielectricCavity` (TM and TE; the
  boundary integral equations discretized with Kress's quadrature, even and
  odd classes for mirror-symmetric shapes, resonances by AAA fits of the
  determinant or by contour counting, mode fields and far fields),
  `fresnel_reflectivity`, `fresnel_repeller` and `box_dimensions` (the
  repeller weighted by Fresnel's laws and its generalized dimensions),
  `ray_far_field`, and stored resonances of the limaçon (ε = 0.43, n = 3.3)
  up to kR = 25. Notebook 59: the dielectric limaçon, from the BEM to
  directional emission and the fractal Weyl law.
- `LimaconPotential2d`: the docstring said the limaçon has a dimple for
  ε > 1/4; it is convex up to ε = 1/2.
- `so.maps`: the classical and quantum standard map on a torus
  (`StandardMap`, `QuantumStandardMap`, with ħ = 2π/N), Lyapunov exponents,
  coherent states, Husimi functions, and out-of-time-order correlators,
  quantum (`QuantumStandardMap.otoc`) and classical (`classical_otoc`).
  Notebook 58: the Ehrenfest time, from Husimi galleries against the classical
  flow to t_E ∝ ln(1/ħ)/λ, with regular motion for contrast.
- `SplitOperator(order=4)` and `order=6` with `ManolopoulosAbsorber1d` gave NaN:
  the backward substeps amplify in the absorber, which overflowed. The
  amplification is now limited.
- A negative real time step decreases `grid.t`. Before, the clock ran forward,
  so backward propagation with a time-dependent potential was wrong.
- `propagators.Lanczos` and `Magnus4` ignored absorbers without notice; they
  now raise an error, as does `Chebyshev` for absorbers too strong for the
  expansion.
- `billiards.trace_rays` no longer runs through the wall of shapes with an
  approximate distance function, such as `Shape.polar`.
- `Recorder(stride=...)` on multi-component grids dropped components instead
  of grid points.
- `floquet_states` rejects multi-component grids with an interaction matrix
  (`is_nonlinear` is now true for them).
- `wkb.bohr_sommerfeld` raises an error if a barrier divides the well, instead
  of integrating across it.
- `so.traces`: Gutzwiller's trace formula. Length spectra of levels and
  resonances (`length_spectrum`), trace-formula amplitudes of periodic orbits
  (`gutzwiller_terms`) and the peaks they predict (`windowed_trace`), the
  periodic orbit signal (`orbit_signal`) and harmonic inversion
  (`harmonic_inversion`, filter diagonalization via pyharminv if installed,
  else the matrix pencil method). Notebook 56: length spectra of the circle
  and the three disks, and semiclassical quantization by harmonic inversion.
- `DiskScatterer.resonance_state`: the wavefunction of a resonance from the
  null vector of the wave-matching matrix (outside the disks, and inside
  dielectric ones), with Hankel functions by upward recurrence.
- `ThreeDisk`: Newton steps that leave the search box are stopped before the
  determinant is built (a runaway step could ask for a huge matrix).
- `so.wkb`: WKB in 1d: turning points, phase integrals and classical
  periods, Bohr-Sommerfeld levels with Maslov indices for smooth turning
  points and hard walls, primitive and uniform (Airy) WKB eigenstates,
  Gamow and Kemble transmission, tunneling splittings (Landau-Lifshitz,
  with Garg's correction). Notebook 54 (WKB, Bohr-Sommerfeld quantization
  and the Maslov index, the Gouy phase of a wave packet).
- `so.disks`: scattering from hard or dielectric disks. The wave-matching
  (KKR) determinant of any set of disks (`DiskScatterer`) and, reduced to the
  irreducible representations of C3v, of three disks (`ThreeDisk`); resonances
  from contour integrals (`analytic_zeros`) or from AAA rational
  approximations on lines parallel to the real axis (`real_axis_zeros`,
  `rational_poles`, using pyharminv when installed); periodic orbits, ray
  tracing, the prime cycles of the three-disk system and cycle expansions.
  The A1 resonances of three disks with R = 6 up to k = 800 come with the
  package (`ThreeDisk.stored_resonances`).
- Notebook 55: the three-disk system and the fractal Weyl law.
- `MorsePotential1d` with its exact levels (`levels`, `n_bound`, `omega`, `chi`).
- `so.dvr`: sinc (Colbert-Miller), Fourier and Gauss-Hermite discrete
  variable representations with their kinetic matrices, eigenstates and
  basis functions.
- `propagators.Magnus4`: the fourth order commutator-free Magnus integrator
  for time-dependent Hamiltonians, with Lanczos exponentials.
- `so.tdh.Hartree`: time-dependent Hartree propagation of a product state on
  a 2d grid.
- `so.semiclassical`: Heller's thawed Gaussians (`ThawedGaussian`) and the
  Herman-Kluk propagator (`HermanKluk`, with frozen Gaussians as an option).
- `so.scattering`: S-matrix elements from wave packet cross-correlations
  (`CrossCorrelation`), collinear atom-diatom reactions in mass-scaled Jacobi
  coordinates (`CollinearReaction`) and the LEPS surface (`LEPSPotential`).
- `so.spectroscopy`: line shapes, absorption spectra and resonance Raman
  amplitudes and cross sections from wave packet correlations.
  `CrossCorrelation.projection`: overlaps with the scattering states of
  incoming boundary conditions (photodissociation amplitudes).
- Notebooks 52 (absorption, emission and resonance Raman spectra of a
  diatomic from wave packets, short-time envelope, non-Condon effects) and 53
  (photodissociation: Møller operators, partial cross sections and their sum
  rule, the reflection principle, product state distributions).
- Notebooks 49 (S-matrices from cross-correlations, the collinear H + H2
  reaction, cumulative reaction probability against transition state
  theory), 50 (thawed Gaussians and Herman-Kluk against exact propagation,
  semiclassical spectra) and 51 (DVRs, Magnus integrators, time-dependent
  Hartree and entanglement). These close gaps against Tannor, *Introduction
  to Quantum Mechanics: A Time-Dependent Perspective*.

- `so.floquet`: quasienergies and Floquet states from the one-period
  propagator (`floquet_states`), `floquet_populations` and
  `fold_quasienergy`.
- Notebooks 28 (time-dependent perturbation theory and Fermi's golden rule),
  29 (adiabatic theorem, shortcuts to adiabaticity and the Berry phase) and
  30 (Floquet states and coherent destruction of tunneling).
- Notebooks 31 (Kapitza–Dirac and Bragg diffraction, an atom
  interferometer measuring gravity), 32 (Thouless pump in a sliding
  superlattice), 33 (quantum Hall edge states) and 34 (coherent
  backscattering in a 2d random potential).
- `Grid2d(rotation=..., magnetic_field=...)` accept functions of time: a
  frame that spins up, or a field switched on with its induced electric
  field; the splitting stays second order. `SplitOperator(damping=gamma)`
  propagates the dissipative Gross-Pitaevskii equation. Notebook 35 (the
  Faraday kick of a switched-on field, and a stirred condensate that
  nucleates a vortex lattice).
- `so.bohm`: Bohmian velocity field, quantum potential and force, and the
  `BohmTrajectories` analyzer that follows trajectories during a
  propagation. Notebook 36 (Bohmian trajectories in an oscillator, in
  interference and tunneling, and the balance of quantum and Coulomb or
  Lorentz forces in stationary states).
- Notebook 37 (paraxial optics: Gaussian beams and the Gouy phase,
  graded-index fibres, directional couplers and discrete diffraction in
  waveguide arrays, fibre solitons and the self-focusing collapse).
- `laser.photoelectron_spectrum`: energy spectra of 1d wavefunctions with
  the window operator method. Notebook 38 (above-threshold ionization, the
  2 Up and 10 Up cutoffs and the simple-man model).
- `MultiGrid1d`/`MultiGrid2d(g=...)`: an interaction matrix g_ij for
  condensate mixtures and pseudo-spin-1/2 condensates. Notebook 39
  (miscibility, the spin-mode instability and domain formation, internal
  Josephson oscillations and self-trapping).
- `MultiGrid1d`/`MultiGrid2d(kinetic=...)`: a kinetic energy that is a
  Hermitian matrix in k, with `spin_orbit_kinetic` (Raman spin-orbit
  coupling) and `dirac_kinetic` (the Dirac equation in 1d and 2d); the
  kinetic step stays exact, and `diagonalize` and `energy` use it. Fixed
  `diagonalize` dropping the imaginary part of a real potential matrix
  applied to complex vectors. Notebook 40 (spin-momentum locking,
  Zitterbewegung of atoms and of a Dirac particle, Klein tunneling).
- `so.dipolar`: the dipole-dipole interaction (3d with a spherical cutoff,
  or a quasi-2d pancake) and the Lee-Huang-Yang correction as mean-field
  terms, `Grid1d/2d/3d(mean_field=[...])`; `lhy_coefficient` and the
  quasi-2d `dipolar_dispersion`. The propagator, `ground_state`, `energy`
  and `chemical_potential` include them. Notebook 41 (magnetostriction
  against Thomas-Fermi theory, the roton instability, mean-field collapse
  against a crystal of quantum droplets).
- `so.control`: state-to-state optimal control with `ControlProblem` (the
  exact gradient of the discretized propagator from one forward and one
  backward propagation) and `grape` (L-BFGS with bounds and a fluence
  penalty). Notebook 42 (the 1/e limit of a linearly driven oscillator,
  transfer between the wells of a double well and its speed limit).
- `so.propagators`: `CrankNicolson` (1d, finite differences), `Chebyshev`
  and `Lanczos` (short iterative Lanczos) with the `propagate` call of
  `SplitOperator` and a count of Hamiltonian applications. Notebook 43
  (work against precision on exact solutions, the spatial error of the
  three-point Laplacian, time-dependent Hamiltonians).
- Notebook 44 (Ramsauer-Townsend resonances, the Hartman effect and the
  Larmor clock, each against exact stationary scattering; the Goos–Hänchen
  shift of a 2d packet against Artmann's formula).
- Notebook 45 (the Morse spectrum, a pumped vibrational packet with its
  half and full revivals and a pump-probe signal, time of flight).
- Notebook 46 (squeezing by frequency jumps and parametric driving, quantum
  and classical Fermi acceleration on a vibrating mirror, the spin echo of a
  moving particle with one and two pulses).
- Notebook 47 (honeycomb bands and conical diffraction at a Dirac point,
  compared with the 2d Dirac equation; Rydberg wave packets with Kepler
  period and revivals; the Stark map and field ionization at 1/(9n^4)).
- `so.bohm` on `MultiGrid1d`/`MultiGrid2d`: the velocity field and
  `BohmTrajectories` use the current summed over the components and the
  total density (the guidance law of a particle with internal states).
  Notebook 48 (Bohmian mechanics beyond the basics: quantum potential
  landscapes, trajectories in a Talbot carpet, arrival times and times
  spent in a barrier, empty waves in an interferometer and a which-way
  pointer, the surrealistic trajectories of ESSW, chaos and Lyapunov
  exponents in an oscillator superposition, quantum relaxation with the
  coarse-grained H-function, Bohmian and classical ensembles in a stadium).
- Teaching template for all notebooks, 01–30: learning goals,
  prerequisites, links to the API reference, numerics notes, exercises with
  solutions and a summary; a "Course" page in the documentation that maps
  the notebooks onto a 14-week course.
- Potential algebra: `V1 + V2`, `V1 - V2`, `c * V`, `f(t) * V` for a
  modulated potential (`ScaledPotential`), `V.shifted(s)` with a constant or
  time-dependent displacement (`ShiftedPotential`), and `sum()` of
  potentials.
- `LinearPotential1d`: a constant force, e.g. gravity or a static field;
  `CosinePotential1d`: a lattice; `FunctionPotential`: a potential from any
  function, in any dimension.
- `AiryPacket1d`: the non-spreading, self-accelerating Airy wavepacket.
- `TransmissionSpectrum` analyzer: T(E) for all energies from one run.
- `so.twoparticles`: two particles in 1d on a `Grid2d`, with
  `TwoParticlePotential`, `contact()`, `ProductState`, `bosons`/`fermions`
  projectors, one-body density, pair correlation, Schmidt coefficients and
  entanglement entropy; notebook with fermionization of hard-core bosons and
  Hong–Ou–Mandel bunching.
- `ground_state()` and `lowest_eigenstates()` take a `projector` to find
  states of a given symmetry.
- `so.Shape` and `ShapePotential2d`: billiards and cavities of any shape
  from circles, rectangles, polygons, polar curves, masks and images,
  combined with `|`, `&` and `-`; notebook with a billiard zoo, the mixed
  phase space of the mushroom and the Loschmidt echo.
- `so.diagonalize()`: hundreds of eigenstates of the grid Hamiltonian at
  once by the Lanczos method.
- `so.billiards`: classical rays in a `Shape` (`trace_rays`), Birkhoff
  coordinates and boundary Husimi functions (`Boundary`); notebook comparing
  the Poincaré section of the mushroom with its eigenstates, and the level
  statistics of chaotic and integrable billiards.
- `so.laser`: `Pulse` (sin², flat-top and Gaussian envelopes from a vector
  potential), `LaserField` (dipole coupling in 1d and 2d), `DipoleResponse`
  (dipole, velocity, acceleration) and `harmonic_spectrum`; `SoftCoulomb`
  model atom; notebook with Rabi oscillations, ionization and high harmonic
  generation.
- Gross–Pitaevskii equation: grids take a nonlinearity `g`, propagated
  exactly in the potential step; `grid.expectation_interaction()` and
  `grid.chemical_potential()`; `ground_state(..., start=psi)` to start from a
  guess. `so.bec`: `thomas_fermi`, `healing_length`, `imprint_dark_soliton`
  and `BrightSoliton1d`; notebook with solitons, the breathing mode and
  vortices from the snake instability.
- `so.multicomponent`: `MatrixPotential` (with `spin_half`), `MultiGrid1d`
  and `MultiGrid2d` for wavefunctions with internal states, with component
  and adiabatic populations; works with `SplitOperator`, `ground_state` and
  `diagonalize`. Notebook with Landau–Zener transitions, Stern–Gerlach
  splitting and the geometric phase at a conical intersection.
- `Grid2d(..., magnetic_field=B, rotation=Omega)`: a uniform magnetic field
  (symmetric gauge) or a rotating frame, with an alternating x/y splitting
  of the $L_z$ term; `grid.expectation_lz()` and `grid.apply_lz()`;
  `diagonalize` and imaginary time support both. Notebook with cyclotron
  orbits, Fock–Darwin and Landau levels, flux through a ring and vortex
  lattices.
- `so.jumps`: Monte Carlo wavefunction trajectories (`trajectory`) with
  `RegionMeasurement`, `Localization` and `PositionMonitor`, and an exact
  1d Lindblad solver (`master_equation`). Notebook with the quantum Zeno
  effect in a double well and the decoherence of a cat state.
- `Grid3d`, `Gaussian3d` and `HarmOscPot3d`; `SoftCoulomb` and
  `LaserField` work in 3d. `grid.to_device(xp)` / `grid.to_host()` switch
  the array module of the propagation, e.g. to CuPy for GPUs (not tested on
  a GPU here). Notebook with oscillator shells and the Poisson spot.
- `so.Playground2d`: an interactive 2d sandbox; drag to launch a wavepacket,
  shift-drag to draw walls. Notebook 27 shows it in Jupyter (with ipympl,
  also in JupyterLite).
- Documentation moved from MkDocs to Sphinx with the Furo theme: the
  notebooks are rendered as pages, grouped by topic on an examples page with
  a card (thumbnail, summary, JupyterLite and Colab links) for each, and the
  API reference has one page per module.
- New notebooks: transmission spectra from a single run with resonant
  tunneling; Bloch oscillations, Wannier–Stark ladder and Landau–Zener
  tunneling; the quantum bouncer and Airy packets; the quantum Kapitza
  pendulum.
- `so.units`: eV, nm, fs and other units in atomic units, and conversions
  for laser wavelength, intensity and ponderomotive energy.
- `grid.save_state()` / `grid.load_state()` to checkpoint and resume runs,
  and a working `Recorder` that records ψ(t) as an analyzer, saves it to
  `.npz` and loads it again (the former stub `RecorderFromData` is gone).
- Phase space: `so.wigner()` and `so.husimi()` for 1d grids, the analyzers
  `Wigner` and `Husimi`, `so.plotting.plot_phase_space()`, and a phase space
  notebook comparing quantum and classical flow.
- Absorbers: `ManolopoulosAbsorber1d` (transmission-free), `PowerAbsorber1d`
  and `MaskAbsorber1d` (cos^(1/8) mask), and a notebook that measures
  reflection and transmission of the absorbers versus energy.
- `LimaconPotential2d`: billiard or dielectric cavity shaped like Pascal's
  limaçon, with `LimaconPotential2d.dielectric(R, eps, n, E)` for the optical
  analogy.
- `FarField` analyzer: the far field of a cavity or scatterer, from the time
  integrated momentum distribution of the wave in a ring around it. It is an
  `IntegratedDensity`, which subclasses can now reuse for other densities.
- Limaçon notebook: a dielectric microcavity (ε = 0.43, n = 3.3) with
  whispering gallery modes, their Q factors and directional far field.

- New notebooks: double slit in 2d; double well with Rabi oscillations and
  coherent destruction of tunneling; dynamical localization in the kicked rotor.

- Fixed: assigning `grid.psi = array` now stores a copy. Before, the grid
  used the array itself and the next potential step changed it in place, so
  e.g. an eigenstate, another grid's `psi` or a frame restored with
  `Recorder.restore()` was altered by the propagation.
- Fixed: `EckartPotential1d` is now the Eckart barrier
  V₀ sech²(α(x − x₀)) of the literature; it computed V₀ sech(α(x − x₀)²)
  before.
- Rotation and magnetic fields with `SplitOperator(order=4)` or `order=6`
  keep the kinetic factors of all substeps cached, which makes them about
  twice as fast.
- Course and teaching material: each week of the course now has a core lab
  of one to three notebooks and a list of further notebooks, and every
  notebook is listed in the weeks its header names. Notebook 36 has a
  close-up of the trajectories at the barrier, coloured by whether they are
  transmitted. The lecture notes and slides point to notebooks 49 to 53,
  list the new modules in appendix C, and describe notebooks 25, 29 and 18
  as they are. The README lists all 53 notebooks and all modules.
- Notebook 57: superfluid flow past an obstacle. Landau's criterion, the
  drag on an obstacle dragged through a uniform 2d condensate, the critical
  velocity near 0.35 c where vortex pairs are shed, and the local flow at the
  obstacle's flanks that explains it.
- Every notebook links its chapters of the lecture notes (the template test
  checks it), and the notebooks of the core labs ask students to predict the
  outcome before the key runs, with folded answers.
- Slides: every deck now has a recap of where the course stands, two
  derivation or worked-example frames, check-yourself questions and a
  summary. The lecture notes describe Landau's criterion in practice and
  point to notebooks 54 to 57.

## 0.5.0

First release on PyPI.

- Speed: FFTs through `scipy.fft` on all cores (pluggable, e.g. pyFFTW), and
  merged potential half steps in `propagate()`; about 3× faster in 2d.
- `SplitOperator(order=4)` and `order=6`: higher-order splittings by
  composing Strang steps (Yoshida's triple jump).
- `dtype=np.complex64` for grids: single precision, half the memory.
- Time-dependent potentials are propagated to second order (V(t) and
  V(t+dt) in the two half steps).
- Energy `<H>` on grids and in `Observables`; `ground_state()` and
  `lowest_eigenstates()` from imaginary time evolution.
- `so.plotting`: one-line plots of wavefunctions, potentials, momentum
  distributions and eigenstates.
- Live mode for the animations (`live=True`), which steps while drawing.
- New notebooks: Talbot carpet, Anderson localization; sliders in the
  tunneling notebook; splitting orders in the harmonic oscillator notebook.
- Notebooks run on Binder, Colab and in the browser with JupyterLite.
- API documentation with MkDocs, a benchmark script, and a PyPI release
  workflow.

## 0.4.0

The analyzers take the grid instead of `(psi, V, t)`, no longer plot, and
return arrays.

## 0.3.0

The former camelCase API was renamed to PEP 8 names, e.g. `psiNorm` →
`psi_norm`, `expectationX()` → `expectation_x()`, `nSteps` → `n_steps`,
`nFrames`/`stepsPerFrame` → `n_frames`/`steps_per_frame`.
