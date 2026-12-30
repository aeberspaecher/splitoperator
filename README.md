# so_schroedinger

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/aeberspaecher/splitoperator/main?urlpath=lab/tree/notebooks)
[![JupyterLite](https://jupyterlite.rtfd.io/en/latest/_static/badge.svg)](https://aeberspaecher.github.io/splitoperator/lite/lab/index.html)
[![Docs](https://img.shields.io/badge/docs-API-blue)](https://aeberspaecher.github.io/splitoperator/)

<!-- docs:start -->
Quantum and wave dynamics in pure Python on top of NumPy and SciPy. At its
heart is a split operator propagator for the time-dependent Schrödinger
equation; around it the package has grown into a toolbox for the questions
that come with wave dynamics but are not time propagation:

- **Time-dependent quantum mechanics** on 1d, 2d and 3d grids: wavepackets,
  tunneling, laser-driven atoms, internal states and spin, magnetic fields,
  two particles, molecules and reactive scattering.
- **Stationary states and spectra**: ground and excited states from
  imaginary time, hundreds of levels by Lanczos diagonalization, discrete
  variable representations, Floquet quasienergies.
- **Nonlinear and open systems**: the Gross–Pitaevskii equation for
  Bose–Einstein condensates (dipolar ones included), quantum jumps and the
  Lindblad master equation.
- **Classical and semiclassical mechanics**: rays in billiards and their
  Poincaré–Birkhoff sections, Bohmian trajectories, thawed Gaussians and the
  Herman–Kluk propagator, WKB and Bohr–Sommerfeld quantization with Maslov
  indices.
- **Chaos, periodic orbits and resonances without a grid**: three-disk
  scattering from the wave-matching (KKR) determinant, cycle expansions and
  the fractal Weyl law, Gutzwiller's trace formula and harmonic inversion,
  the quantum standard map and the Ehrenfest time, and light in dielectric
  microcavities from the boundary element method (the Helmholtz equation
  rather than the Schrödinger equation).

The example notebooks, the course and its lecture notes use all of these. Quantum calculations are in atomic units (ħ = m = 1).

## The split operator propagator

The split operator step uses the symmetrized (Strang) splitting

    exp(-i H dt) ≈ exp(-i V dt/2) · exp(-i T dt) · exp(-i V dt/2)

where the kinetic part is applied in momentum space. Time-dependent
potentials enter as V(t) in the first and V(t+dt) in the second half step,
which keeps the scheme second order. `SplitOperator(order=4)` or `order=6`
composes 3 or 9 Strang steps (Yoshida's triple jump) into a fourth or sixth
order step for real time steps. Complex time steps
`dt = -i τ` give imaginary time evolution, which relaxes to the ground state.

## Installation

```bash
pip install git+https://github.com/aeberspaecher/splitoperator
```

or from a checkout, `pip install .` (`pip install -e ".[test]"` for
development). Requires Python ≥ 3.10, NumPy, SciPy and Matplotlib. The API
documentation is at https://aeberspaecher.github.io/splitoperator/.

## Example

```python
import numpy as np
import so_schroedinger as so

psi0 = so.Gaussian1d(x0=-10.0, sigma=2.0, p0=2.0)
barrier = so.GaussBarrier1d(x0=0.0, V0=2.0, sigma=0.5)
grid = so.Grid1d(size=(-50.0, 50.0), grid_samples=2**11, potential=barrier, psi0=psi0)

prop = so.SplitOperator()
prop.propagate(grid, dt=0.01, n_steps=1000)

print(grid.t, grid.psi_norm, grid.expectation_x())
```

## Speed

The FFTs use `scipy.fft` on all CPU cores; `SplitOperator(workers=1)` limits
them to one thread. Other FFT libraries plug in through SciPy's backend
mechanism, e.g. pyFFTW:

```python
import pyfftw.interfaces.scipy_fft
import scipy.fft

scipy.fft.set_global_backend(pyfftw.interfaces.scipy_fft)
```

For time-independent potentials, `propagate()` merges the potential half
steps of consecutive steps, which is exact and saves one array multiplication
per step. On a 4-core machine a step on a 512×512 grid takes about 3.4 ms
(11.5 ms in version 0.4.0) and a step on 2048 points in 1d about 48 µs (86 µs).

Grids take `dtype=np.complex64` for single precision, which halves the memory
of the wavefunction, the potential and recorded frames, and makes the 512×512
step about 1.5 times faster (2.7 ms against 4.2 ms here). Results then agree
with double precision to a few parts in 10⁶, but the norm drifts by about
5·10⁻⁸ per step from rounding (3·10⁻⁴ after 6000 steps), so long runs that
need it exact should use `SplitOperator(renormalize_every=...)` or stay in
double precision.

```python
grid = so.Grid2d(((-20, 20), (-20, 20)), 1024, pot, psi0, dtype=np.complex64)
```

`python benchmarks/benchmark.py` times steps for 1d and 2d grids in both
precisions and at orders 2 and 4 (`--quick` for the smaller grids only,
`--pyfftw` to use pyFFTW, `--help` for the rest).

## Two dimensions

`Grid2d` works like `Grid1d`; potentials and wavepackets are evaluated with
`r = (X, Y)`:

```python
size = ((-4.5, 4.5), (-2.5, 2.5))
stadium = so.StadiumPotential2d(a=2.0, R=2.0, V0=400.0, w=0.04)
psi0 = so.Gaussian2d(x0=0.0, y0=0.0, sigma_x=0.4, px=8.0)
grid = so.Grid2d(size, (192, 108), stadium, psi0)
so.SplitOperator().propagate(grid, dt=0.004, n_steps=1000)
anim = so.animate2d(grid, so.SplitOperator(), dt=0.004, n_frames=50, steps_per_frame=20)
```

Billiards and cavities of any shape come from `so.Shape`, which combines
circles, rectangles, polygons, polar curves, masks and images with `|`, `&`
and `-`:

```python
sinai = so.Shape.rectangle(-2, 2, -2, 2) - so.Shape.circle(0.9)
mushroom = (so.Shape.circle(2.2) & so.Shape.half_plane(0, 1)) | so.Shape.rectangle(-0.6, 0.6, -2.2, 0.5)
logo = so.Shape.from_image("logo.png", extent=(-3, 3, -3, 3))  # dark pixels inside
pot = so.ShapePotential2d(sinai, V_out=600.0, w=0.04)
```

`so.billiards` follows classical rays in a shape and compares them with
the quantum states in the Poincaré–Birkhoff section:

```python
from so_schroedinger.billiards import Boundary, trace_rays

boundary = Boundary(mushroom)
s, p = boundary.birkhoff(*trace_rays(mushroom, (0.0, 1.0), 0.1, n_bounces=500))
s, p, H = boundary.husimi(grid, states[n], k=np.sqrt(2 * energies[n]))  # boundary Husimi function
```

A uniform magnetic field or a rotating frame adds an $L_z$ term, which is
split into two exactly solvable parts:

```python
dot = so.Grid2d(((-10, 10), (-10, 10)), 96, so.HarmOscPot2d(1.0), psi0, magnetic_field=2.0)
so.diagonalize(dot, 8)  # Fock-Darwin levels
stirred = so.Grid2d(((-10, 10), (-10, 10)), 128, so.HarmOscPot2d(1.0), psi0, g=1000.0, rotation=0.8)
so.ground_state(stirred, start=...)  # a vortex lattice
```

2d potentials: `ShapePotential2d`, `HarmOscPot2d`, `GaussBump2d`, `StadiumPotential2d`,
`RandomPotential2d` (Gaussian random field with a given correlation
function) and `BoundaryAbsorber2d`.

## Eigenstates

Imaginary time evolution relaxes any state to the ground state; projecting
out the states found before gives the excited ones:

```python
grid = so.Grid1d((-15.0, 15.0), 2**9, so.HarmOscPot(1.0), psi0)
E0 = so.ground_state(grid)  # grid.psi is now the ground state
energies, states = so.lowest_eigenstates(grid, 5)  # 0.5, 1.5, 2.5, ...
```

For many states at once, e.g. hundreds of billiard levels, `so.diagonalize`
finds the lowest eigenvalues of the grid Hamiltonian by the Lanczos method,
in seconds:

```python
energies, states = so.diagonalize(grid, 200)
```

`grid.energy()` gives ⟨H⟩, split into `grid.expectation_kinetic()` and
`grid.expectation_potential()`.

## Building potentials

Potentials add, subtract and scale, also with a function of time, and can be
moved:

```python
lattice = so.HarmOscPot(0.1) + 0.5 * so.GaussBarrier1d(0.0, 2.0, 0.5)
driven = lattice + (lambda t: 0.05 * np.sin(0.3 * t)) * so.LinearPotential1d(1.0)
moving = so.GaussBarrier1d(0.0, 1.0, 0.5).shifted(lambda t: 0.2 * t)
```

`sum([...])` of potentials works too. `so.FunctionPotential(lambda x: ...)`
turns any function into a potential (`time_dependent=True` for `f(r, t)`),
and `CosinePotential1d` (a lattice) and `LinearPotential1d` (a constant
force) cover common cases. In 2d, `shifted((dx, dy))` takes a
displacement in both directions.

## Units

Everything is in atomic units. `so.units` holds the size of common units in
atomic units, so multiplying converts to atomic units and dividing converts
back:

```python
from so_schroedinger import units

E = 1.5 * units.eV  # Hartree
x = 2.0 * units.nm  # Bohr radii
t_fs = grid.t / units.fs  # femtoseconds
omega = units.omega_from_wavelength(800.0)  # photon energy of 800 nm light
E0 = units.field_from_intensity(1e14)  # peak field at 1e14 W/cm²
```

## Saving and resuming runs

`grid.save_state("run.npz")` saves ψ and t, and `grid.load_state("run.npz")`
puts them back into a grid with the same bounds and points, e.g. to resume a
long run. A `Recorder` keeps ψ(t) at every call, like an analyzer, and saves
the whole recording:

```python
rec = so.Recorder(stride=2)  # every second point in each direction
prop.propagate(grid, dt, n_steps, callback=rec, every=50)
rec.save("frames.npz")

rec = so.Recorder.load("frames.npz")
rec.t, rec.frames  # times and wavefunctions
```

`rec.restore(grid, i)` loads frame `i` into a grid to continue from there
(only for `stride=1`).

## Atoms in laser pulses

`so.laser` has pulses with $\sin^2$, flat-top or Gaussian envelopes, the
dipole coupling $V = E(t)\,x$, and an analyzer for the dipole acceleration
that gives high harmonic spectra. `so.SoftCoulomb` is the usual model atom,
with the ionization potential of hydrogen:

```python
from so_schroedinger import laser, units

pulse = laser.Pulse(
    units.field_from_intensity(1e14), units.omega_from_wavelength(800), n_cycles=10, envelope="trapezoid"
)
grid = so.Grid1d(
    (-200, 200),
    4096,
    so.SoftCoulomb() + laser.LaserField(pulse),
    psi0,
    absorber=so.ManolopoulosAbsorber1d(0.02, -200, 200),
)
response = laser.DipoleResponse()
so.SplitOperator().propagate(grid, 0.05, int(pulse.duration / 0.05), callback=response)
order, power = laser.harmonic_spectrum(response.t, response.acceleration, omega0=pulse.omega)
pulse.cutoff(Ip=0.5) / pulse.omega  # the plateau ends near harmonic 21
```

## Bose–Einstein condensates

A grid with a nonlinearity `g` propagates the Gross–Pitaevskii equation,
$i\partial_t\psi = (T + V + g|\psi|^2)\psi$, with $\psi$ normalized to 1.
`so.ground_state` finds the condensate ground state, and `so.bec` has the
Thomas–Fermi approximation and solitons:

```python
from so_schroedinger import bec

grid = so.Grid1d((-12, 12), 512, so.HarmOscPot(1.0), psi0, g=200.0)
mu_tf, psi_tf = bec.thomas_fermi(grid)
so.ground_state(grid, start=psi_tf)  # grid.chemical_potential() is close to mu_tf
bec.imprint_dark_soliton(grid, x0=2.0)  # oscillates at omega / sqrt(2)
so.SplitOperator().propagate(grid, 1e-3, 30_000)  # stable for dt < 2 pi / k_max^2
```

`bec.BrightSoliton1d(x0, g, norm, p0, phase)` gives solitons of the
attractive ($g < 0$) condensate.

## Internal states and spin

`so.multicomponent` handles wavefunctions with several components, e.g. a
spin or the electronic states of a molecule, with a Hermitian matrix
potential; the potential step applies $e^{-iV\Delta t}$ exactly at each point:

```python
mc = so.multicomponent
crossing = mc.MatrixPotential([[so.LinearPotential1d(-0.01), 0.06], [None, so.LinearPotential1d(0.01)]])
grid = mc.MultiGrid1d((-200, 200), 4096, crossing, [so.Gaussian1d(-30, 15, 1.0), None])
so.SplitOperator().propagate(grid, 0.05, 1600)
grid.populations()  # Landau-Zener: probability in each component
spin = mc.MatrixPotential.spin_half((None, None, so.FunctionPotential(lambda r: 0.5 * r[0])))  # B . sigma
```

`so.ground_state`, `so.diagonalize` and `Observables` work on these grids too.

## Periodic driving

`so.floquet` computes quasienergies and Floquet states of a time-periodic
Hamiltonian from the one-period propagator, in a basis such as the lowest
eigenstates of the undriven system:

```python
from so_schroedinger.floquet import floquet_populations, floquet_states

_, basis = so.diagonalize(undriven_grid, 8)
eps, states = floquet_states(driven_grid, period, n_steps=300, basis=basis)
floquet_populations(driven_grid, states, basis[0])  # weights of a state in the Floquet states
```

## Measurement and decoherence

`so.jumps` follows single runs of a watched or disturbed system as quantum
jump trajectories (Monte Carlo wavefunctions), and solves the Lindblad
master equation on 1d grids for comparison:

```python
monitor = so.jumps.RegionMeasurement.left_right(grid, rate=0.1, width=0.5)  # which side?
clicks = so.jumps.trajectory(grid, monitor, dt, n_steps, rng=1, callback=obs)
rho = so.jumps.master_equation(grid, so.jumps.Localization(rate=0.3, width=0.5), rho0, dt, n_steps)
```

`so.brownian` adds friction and temperature: the Caldeira–Leggett master
equation of a particle in a heat bath, propagated as a Wigner function by a
split step of free motion, the quantum force and an exactly solved
Ornstein–Uhlenbeck step, with the classical Kramers equation for comparison
and an animation of phase space:

```python
from so_schroedinger.brownian import CaldeiraLeggett, animate_wigner

bath = CaldeiraLeggett((-12, 12), 256, 8.0, 256, potential=lambda x: x**2 / 2, gamma=0.05, temperature=1.0)
bath.set_wavefunction(lambda x: np.exp(-((x - 4) ** 2) / 2) + np.exp(-((x + 4) ** 2) / 2))  # a cat state
times, frames = bath.evolve(dt=0.02, n_steps=3000, every=25)
anim = animate_wigner(bath.x, bath.p, frames, times)  # fringes vanish first, then the cat thermalizes
```

## Three dimensions and GPUs

`so.Grid3d` works like the 2d grid, with `r = (X, Y, Z)`, and
`grid.to_device(cupy)` propagates on a GPU (any NumPy-like array module
with `exp` and `fft` works; `grid.to_host()` brings the arrays back):

```python
grid = so.Grid3d(((-8, 8),) * 3, 64, so.HarmOscPot3d(1.0), so.Gaussian3d((1, 0, 0), 1.0), dtype=np.complex64)
so.diagonalize(grid, 4)  # 1.5, 2.5, 2.5, 2.5
```

## Playground

`so.Playground2d` is a sandbox for trying things out: drag in the window to
launch a wavepacket (the drag sets its momentum), shift-drag or drag with the
right button to draw a wall, `space` pauses, `c` clears the walls and `r` the
wave. Run it in a script or with `%matplotlib widget` in Jupyter:

```python
pg = so.Playground2d()
pg.add_wall((0, -5), (0, -0.6))
pg.add_wall((0, 0.6), (0, 5))
pg.launch((-3, 0), (6, 0))
pg.show()
```

## Trajectories and semiclassics

`so.bohm` follows Bohmian trajectories along with the wavefunction; called
like an analyzer, it moves its points with the velocity field at every call.
Starting points at the quantiles of $|\psi|^2$ keep that distribution for
all times, so the fraction of points beyond a barrier is the transmission:

```python
from so_schroedinger.bohm import BohmTrajectories

grid = so.Grid1d((-80, 80), 2048, so.GaussBarrier1d(0.0, 1.2, 0.7), so.Gaussian1d(-15, 3.0, 1.5))
traj = BohmTrajectories.from_quantiles(grid, 60)
traj(grid)
so.SplitOperator().propagate(grid, 0.01, 2000, callback=traj, every=5)
(traj.positions[-1] > 0).mean()  # about 0.53, the transmission
```

`so.semiclassical` propagates Heller's thawed Gaussians and the Herman–Kluk
propagator from classical trajectories alone, for comparison with the exact
wavefunction.
`so.wkb` does semiclassics the old way, from phase integrals
$\oint p\,\mathrm{d}x$: Bohr–Sommerfeld levels with the Maslov index counted
from the turning points and walls, Langer's uniform WKB eigenstates, barrier
transmission and double well tunneling splittings:

```python
from so_schroedinger import wkb

wkb.bohr_sommerfeld(lambda x: x, 3, (0, 40), walls=(True, False))  # bouncer, mu = 3: 1.842, 3.240, 4.379
```

## Chaos, periodic orbits and resonances

These modules leave the grid and the time step behind. They compute
spectra and resonances from boundary or wave-matching determinants, connect
them to the periodic orbits of the classical dynamics, and follow classical
and quantum maps, so the semiclassical limit can be pushed much further
than a grid allows.

`so.disks` treats scattering from hard or dielectric disks without a grid:
the wave-matching (KKR) determinant, reduced by symmetry, gives the
resonances, and the periodic orbits of the classical repeller give escape
rate, fractal dimension and the semiclassical zeta function. For the
three-disk system the A1 resonances up to k = 800 come with the package.

```python
from so_schroedinger.disks import ThreeDisk

three = ThreeDisk(6.0)  # disks of radius 1, centers 6 apart
three.resonances((20, 25), 0.5, "A1", method="aaa")  # zeros of det M below the real axis
cycles = three.cycles(6)  # prime cycles: lengths, stabilities
```

The resonance search uses [pyharminv](https://github.com/aeberspaecher/pyharminv)'s
AAA rational approximation when it is installed, and a built-in one otherwise.

`so.traces` connects spectra and periodic orbits through Gutzwiller's trace
formula: the length spectrum of a list of levels or resonances, the
trace-formula amplitudes of a set of cycles, and semiclassical quantization
by harmonic inversion of the periodic orbit signal (with pyharminv's filter
diagonalization if installed, the matrix pencil method otherwise).

```python
import numpy as np
from so_schroedinger.traces import gutzwiller_terms, harmonic_inversion, length_spectrum, orbit_signal

L = np.arange(3, 17, 0.002)
S = length_spectrum(three.stored_resonances(), L)  # peaks at the periodic orbit lengths
lengths, amplitudes = gutzwiller_terms(cycles, 25.0)
grid = np.arange(0.5, 25.0, 0.02)
k, a = harmonic_inversion(orbit_signal(lengths, amplitudes, grid, 0.04), 0.02, (5, 40), t0=0.5)
```

`so.maps` puts the kicked rotor on a torus, where ħ = 2π/N can be made as
small as memory allows: the classical and quantum standard map, Lyapunov
exponents, Husimi functions and the out-of-time-order correlator, whose
quantum value follows the classical ħ²e^{2λn} up to the Ehrenfest time
ln(1/ħ)/λ.

```python
from so_schroedinger.maps import QuantumStandardMap, StandardMap, classical_otoc

qmap = QuantumStandardMap(4096, 5.0)  # hbar = 2 pi / 4096
C = qmap.otoc(16)  # saturates after about ln(1/hbar)/lambda kicks
C_classical = classical_otoc(5.0, qmap.hbar, 16)  # grows forever
lam = StandardMap(5.0).lyapunov()
```

`so.cavities` takes the same ideas to optics: light in a thin dielectric
cavity obeys the Helmholtz equation, which is a Schrödinger equation with a
potential that depends on the energy, and leaks out where rays hit the
boundary below the critical angle. The module computes the resonances of
such microcavities with the boundary element method (Kress quadrature,
exponentially convergent for smooth boundaries, with the mirror symmetry
used to halve the matrices), their modes and far fields, and the ray
dynamics with Fresnel's laws behind directional emission and the fractal
Weyl law.

```python
from so_schroedinger.cavities import Curve, DielectricCavity, ray_far_field

cavity = DielectricCavity(Curve.limacon(0.43), 3.3)  # n = 3.3, TM
k = cavity.resonances((10, 10.5), 0.13, "even", shift=(0.03, 0.10))  # zeros of the BEM determinant
intensity = cavity.far_field(k[0], np.linspace(-np.pi, np.pi, 361), "even")
```

For BEM-style nonlinear eigenvalue problems in general, `so.nep.general_nep(A, contour)`
finds all eigenvalues and eigenvectors of an analytic matrix function
`A(z)` inside a contour by Beyn's contour integral method, from linear
solves alone; `DielectricCavity.resonances(..., method="beyn")` uses it.
`fresnel_rays` follows rays in time, split at every hit by Fresnel's laws,
for animations and decay curves next to a wave.

Notebooks 55, 56, 58, 59, 60 and 62 use them.

## Molecules and chemistry

- `so.MorsePotential1d` and `so.dvr` (sinc, Fourier and Gauss–Hermite
  discrete variable representations) for molecular vibrations
- `so.propagators.Magnus4`, a fourth order Magnus integrator for
  time-dependent Hamiltonians, next to Crank–Nicolson, Chebyshev and Lanczos
- `so.tdh.Hartree`: the time-dependent Hartree (mean field) approximation for
  two coupled degrees of freedom
- `so.scattering`: S-matrices from wavepacket cross-correlations
  (`CrossCorrelation`, whose `projection` also gives photodissociation
  amplitudes), collinear reactions A + BC in Jacobi coordinates
  (`CollinearReaction`) and LEPS surfaces such as H + H₂
- `so.spectroscopy`: absorption, emission and resonance Raman spectra from
  correlation functions

Notebooks 45 and 49–53 use them.

## Two particles

Two particles on a line are one particle in the plane (x₁, x₂), so a square
`Grid2d` propagates them exactly, interactions and correlations included.
`so.twoparticles` provides the potential V(x₁) + V(x₂) + W(x₁ − x₂),
product states, bosonic and fermionic symmetry, and the one-body density,
pair correlation and entanglement entropy:

```python
from so_schroedinger import twoparticles as tp

pot = tp.TwoParticlePotential(so.HarmOscPot(1.0), tp.contact(g=4.0, width=0.08))
start = tp.ProductState(so.Gaussian1d(-1, 1, 0), so.Gaussian1d(1, 1, 0), exchange=+1)
grid = so.Grid2d(((-6, 6), (-6, 6)), 128, pot, start)
E0 = so.ground_state(grid, projector=tp.bosons)  # lowest symmetric state
tp.one_body_density(grid), tp.entanglement_entropy(grid)
```

`projector=` works for any symmetry: imaginary time evolution then only
finds states of that symmetry.

## Absorbing boundaries

The grid is periodic, so a wave that leaves on one side comes back on the
other. An absorber passed as `absorber=` to the grid removes it near the edges:

```python
size = (-50.0, 50.0)
absorber = so.ManolopoulosAbsorber1d(E_min=0.5, x0=size[0], x1=size[1])
grid = so.Grid1d(size, 2**11, potential, psi0, absorber=absorber)
```

- `ManolopoulosAbsorber1d`: transmission-free absorber that reflects less
  than 1% of all waves above `E_min`, which also sets its width; the default
  choice
- `PowerAbsorber1d`: −iη uⁿ in a layer of given width (quadratic by default)
- `ExpAbsorber1d`: exponential imaginary part, optionally with a real part
- `MaskAbsorber1d`: multiplies ψ by cos^(1/8) in the layer once per time step
- `BoundaryAbsorber2d`: quadratic layer along the edges of a 2d grid

Notebook 12 measures their reflection and transmission versus energy.

## Analyzers

`so_schroedinger.analyzers` collects data during the propagation. Each
analyzer is called with the grid, `analyzer(grid)`, so it can be passed as
`callback` (or in a list of callbacks) to `propagate()` or in the `analyzers` list of `animate1d()` and
`animate2d()`. All of them work in 1d and 2d and do not plot anything.

```python
obs = so.analyzers.Observables()
corr = so.analyzers.AutoCorrelation()
obs(grid)  # record the initial state
corr(grid)
prop.propagate(grid, dt=0.01, n_steps=4096, callback=[obs, corr])

obs.t, obs.norm, obs.position, obs.momentum, obs.width  # arrays
E, spectrum = corr.spectrum()  # peaks at the eigenenergies
```

- `Observables`: norm, ⟨x⟩, ⟨p⟩, Δx and ⟨H⟩ versus time
- `AutoCorrelation`: C(t) = ⟨ψ₀|ψ(t)⟩ and the spectrum from it
- `EigenstateFilter`: eigenstates for given energies, filtered on the fly
- `EigenfunctionBuilder`: stores ψ(t) to build eigenstates for energies
  chosen afterwards
- `IntegratedDensity`: ∫|ψ|² dt
- `Flux`: probability flux through a point (1d) or line (2d), and its time
  integral, e.g. the transmission through a barrier
- `TransmissionSpectrum`: the transmission probability T(E) for all energies
  of a wavepacket from a single run (1d)
- `Wigner`, `Husimi`: snapshots of the phase space functions below (1d)

## Phase space

`so.wigner(grid)` and `so.husimi(grid, sigma=...)` return the Wigner
function W(x, p) and the Husimi function Q(x, p) of a 1d wavefunction as
`x, p, W` with `W[i, j]` at `(x[i], p[j])`. Both are normalized to
∫∫ W dx dp = 1; W can be negative where parts of the wavefunction
interfere, Q is the Wigner function smoothed over a coherent state and never
negative.

```python
x, p, W = so.wigner(grid, x_lim=(-6, 6), p_lim=(-5, 5))
so.plotting.plot_phase_space(x, p, W)  # diverging colors if W < 0 somewhere
```

## Plotting

`so_schroedinger.plotting` turns the usual pictures into one-liners. Each
function draws into `ax` (default: the current axes), labels the axes and
returns what it drew:

```python
so.plotting.plot1d(grid)  # |ψ|² over the scaled potential
so.plotting.plot2d(grid, kind="phase", potential_levels=3)  # also "density", "abs", "real"
so.plotting.plot_momentum(grid)  # |ψ(k)|², 1d or 2d
so.plotting.plot_eigenstates(grid, states, energies)  # |φₙ|² + Eₙ over V
so.plotting.plot_phase_space(*so.wigner(grid))  # W(x, p) or Q(x, p)
```

## Animations

```python
anim = so.animate1d(grid, so.SplitOperator(), dt=0.02, n_frames=150, steps_per_frame=10)
so.embed_animation(anim)  # in a Jupyter notebook
anim.save("barrier.gif")  # or .mp4 (needs ffmpeg)
```

`so.embed_animation` works for any Matplotlib animation. It embeds a looping
H.264 video, typically 20 to 100 times smaller than the JavaScript player of
`anim.to_jshtml()`, which stores every frame as an image; without ffmpeg (as
in JupyterLite) it falls back to that player.

The propagation is done before the animation is drawn, so an animation can be
rendered or saved several times. See `examples/animate_barrier.py` for a
standalone script.

For long runs on large grids, `live=True` propagates frame by frame while the
animation is drawn instead. An interactive window (`plt.show()` in a script,
`%matplotlib widget` in Jupyter) then starts at once, and no frames are kept
in memory; such an animation can be drawn only once. See
`examples/live_stadium.py`.

<!-- docs:end -->

## Notebooks

The `notebooks/` folder contains illustrated examples. They run in the
browser without installing anything: on Binder (all notebooks, with the
package preinstalled; the first start takes a few minutes), on Google
Colab (one notebook at a time; its first cell installs the package) or in
JupyterLite, where Python itself runs in the browser (Pyodide). JupyterLite
starts in seconds and needs no server, but it is slower than native Python
and the animation cells take a while.

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/aeberspaecher/splitoperator/main?urlpath=lab/tree/notebooks)
[![JupyterLite](https://jupyterlite.rtfd.io/en/latest/_static/badge.svg)](https://aeberspaecher.github.io/splitoperator/lite/lab/index.html)

| Notebook | Content | |
|---|---|---|
| `01_free_wavepacket.ipynb` | spreading of a free Gaussian, compared with the analytic solution | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/01_free_wavepacket.ipynb) |
| `02_tunneling.ipynb` | tunneling through a rectangular barrier, transmission versus energy compared with the plane wave formula, and sliders for barrier height, width and packet energy | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/02_tunneling.ipynb) |
| `03_harmonic_oscillator.ipynb` | coherent states, ground state from imaginary time evolution (ground and excited states), spectrum and eigenstates from the autocorrelation function, error versus time step for splittings of order 2, 4 and 6 | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/03_harmonic_oscillator.ipynb) |
| `04_branched_flow.ipynb` | a wave in a weak, smooth random potential splits into branches; quantum density compared with classical rays | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/04_branched_flow.ipynb) |
| `05_stadium_billiard.ipynb` | chaotic dynamics in the Bunimovich stadium versus the circle, spectrum and eigenstates scarred by a periodic orbit | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/05_stadium_billiard.ipynb) |
| `06_talbot_carpet.ipynb` | quantum carpet and exact and fractional revivals in an infinite well, and how finite walls spoil the revival | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/06_talbot_carpet.ipynb) |
| `07_anderson_localization.ipynb` | a wavepacket stops spreading in a weak 1d random potential; exponential tails and the localization length versus energy compared with the Born approximation | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/07_anderson_localization.ipynb) |
| `08_double_slit.ipynb` | a wavepacket passes a double slit in 2d; the pattern on a screen compared with the Huygens–Fresnel and Fraunhofer predictions, and one slit at a time | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/08_double_slit.ipynb) |
| `09_double_well.ipynb` | tunneling between the wells of a double well: the splitting from eigenstates, the tunneling oscillation and the spectrum, Rabi oscillations, and coherent destruction of tunneling by a fast drive | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/09_double_well.ipynb) |
| `10_kicked_rotor.ipynb` | the kicked rotor as a split operator step: classical chaos in the standard map, dynamical localization against classical diffusion, the exponential momentum distribution, and noise that destroys localization | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/10_kicked_rotor.ipynb) |
| `11_phase_space.ipynb` | Wigner and Husimi functions of coherent, squeezed, excited and cat states; in the harmonic oscillator the Wigner function moves like a classical ensemble, in a quartic oscillator it filaments, interferes and partly revives, unlike the classical one | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/11_phase_space.ipynb) |
| `12_absorbers.ipynb` | reflection and transmission of absorbing boundaries versus energy: the transmission-free Manolopoulos absorber, quadratic and exponential absorbers, and a cos^(1/8) mask | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/12_absorbers.ipynb) |
| `13_limacon_cavity.ipynb` | a dielectric microcavity shaped like a limaçon (ε = 0.43, n = 3.3) as a Schrödinger well: whispering gallery modes from the autocorrelation spectrum, their quality factors, and their directional far field measured with `FarField` and checked against a Hankel extrapolation | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/13_limacon_cavity.ipynb) |
| `14_transmission_spectrum.ipynb` | transmission probability T(E) for all energies from one wavepacket run with `TransmissionSpectrum`, checked against the exact Pöschl–Teller result, and resonant tunneling through a double barrier | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/14_transmission_spectrum.ipynb) |
| `15_bloch_oscillations.ipynb` | Bloch oscillations in a tilted lattice: band structure, oscillation amplitude W/F, the quasimomentum sweeping the Brillouin zone, the Wannier–Stark ladder, and Landau–Zener tunneling between bands | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/15_bloch_oscillations.ipynb) |
| `16_quantum_bouncer.ipynb` | a ball bouncing on a floor under gravity: Airy energies, collapse and revival of the bounces, an Airy packet that accelerates without a force and does not spread, and one that hovers in gravity | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/16_quantum_bouncer.ipynb) |
| `17_kapitza_pendulum.ipynb` | the inverted pendulum stabilized by a shaken pivot: falling versus balancing, oscillation frequencies against the effective potential and a classical pendulum, and the micromotion of the stabilized state | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/17_kapitza_pendulum.ipynb) |
| `18_two_particles.ipynb` | two particles as one wavefunction ψ(x₁, x₂): bosons with contact repulsion turn into fermions (checked against the relative coordinate and the Busch formula), pair correlations and entanglement, and Hong–Ou–Mandel bunching and antibunching at a 50/50 barrier | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/18_two_particles.ipynb) |
| `19_billiard_shapes.ipynb` | billiards from `so.Shape`: Sinai, cardioid, mushroom, a star and a ψ drawn from an image; regular and chaotic orbits in the mushroom; the Loschmidt echo (fidelity) in a stadium and a rectangle, and a time-reversed wave that refocuses | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/19_billiard_shapes.ipynb) |
| `20_billiard_phase_space.ipynb` | the Poincaré–Birkhoff section of the mushroom billiard from classical rays next to boundary Husimi functions of regular and chaotic eigenstates; level spacing statistics of a quarter stadium (Wigner) and a rectangle (Poisson) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/20_billiard_phase_space.ipynb) |
| `21_atom_in_laser_pulse.ipynb` | a soft-core Coulomb atom in an 800 nm laser pulse: Rabi oscillations, ionization versus intensity, high harmonic spectra with plateau and cutoff at Iₚ + 3.17 Uₚ, and a Gabor transform compared with the classical three step model | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/21_atom_in_laser_pulse.ipynb) |
| `22_bose_einstein_condensates.ipynb` | Gross–Pitaevskii ground states and the Thomas–Fermi limit, a dark soliton oscillating at ω/√2, bright soliton collisions in and out of phase, the 2D breathing mode at exactly 2ω, and the snake instability of a dark line into vortices | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/22_bose_einstein_condensates.ipynb) |
| `23_internal_states.ipynb` | two-component wavefunctions: Landau–Zener transitions at an avoided crossing compared with the LZ formula, Stern–Gerlach splitting of a spin-1/2, and the geometric phase at a conical intersection, which puts a node where a plain Mexican hat has a maximum | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/23_internal_states.ipynb) |
| `24_magnetic_fields_rotation.ipynb` | a charged particle in a magnetic field: cyclotron orbits, the Fock–Darwin spectrum turning into Landau levels, levels of a ring versus enclosed flux; vortex lattices in a rotating condensate compared with Feynman's rule | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/24_magnetic_fields_rotation.ipynb) |
| `25_quantum_jumps.ipynb` | quantum jump trajectories of a particle in a double well watched by a which-side detector, their average against the exact master equation, the quantum Zeno effect and its breakdown by measurement-induced heating; decoherence of a cat state by collisions | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/25_quantum_jumps.ipynb) |
| `26_three_dimensions.ipynb` | 3D grids: oscillator shells from diagonalization, the Poisson (Arago) spot in the shadow of a sphere, and the speed of single and double precision | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/26_three_dimensions.ipynb) |
| `27_playground.ipynb` | An interactive sandbox: launch wavepackets with the mouse and draw walls | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/27_playground.ipynb) |
| `28_perturbation_theory.ipynb` | a driven oscillator against first-order perturbation theory, the resonance line and its width, and Fermi's golden rule for ionizing a model atom | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/28_perturbation_theory.ipynb) |
| `29_adiabatic_berry_phase.ipynb` | moving a trap slowly and fast, a shortcut to adiabaticity that ends without excitation, and the Berry phase of a spin as a solid angle | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/29_adiabatic_berry_phase.ipynb) |
| `30_floquet_states.ipynb` | quasienergies from the one-period propagator and coherent destruction of tunneling in a driven double well | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/30_floquet_states.ipynb) |
| `31_atom_optics.ipynb` | Kapitza–Dirac and Bragg diffraction of atoms from pulsed light, a Mach–Zehnder atom interferometer, and measuring gravity with it | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/31_atom_optics.ipynb) |
| `32_thouless_pump.ipynb` | quantized transport in a sliding superlattice: a filled band moves by exactly one unit cell per cycle, robust against disorder in the cycle | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/32_thouless_pump.ipynb) |
| `33_quantum_hall_edges.ipynb` | Landau levels in a strip, cyclotron and skipping orbits, and edge states that drift one way around an obstacle | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/33_quantum_hall_edges.ipynb) |
| `34_coherent_backscattering.ipynb` | weak localization in momentum space: the coherent backscattering peak on a diffusive ring, and its destruction by a magnetic field | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/34_coherent_backscattering.ipynb) |
| `35_time_dependent_fields.ipynb` | Faraday's kick when a magnetic field is switched on, and a damped condensate stirred into a vortex lattice | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/35_time_dependent_fields.ipynb) |
| `36_bohmian_trajectories.ipynb` | the velocity field and the quantum potential, trajectories that never cross, a close-up of which part of a packet tunnels, and the forces in a model atom | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/36_bohmian_trajectories.ipynb) |
| `37_paraxial_optics.ipynb` | the paraxial wave equation as a Schrödinger equation: Gaussian beams, a graded-index fibre, coupled waveguides, fibre solitons and self-focusing | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/37_paraxial_optics.ipynb) |
| `38_photoelectron_spectra.ipynb` | photoelectron spectra with the window operator: above-threshold ionization peaks, and the 2Uₚ and 10Uₚ cutoffs from classical trajectories | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/38_photoelectron_spectra.ipynb) |
| `39_condensate_mixtures.ipynb` | two-component condensates: mixing or separating, domain formation through the spin mode, and an internal Josephson junction | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/39_condensate_mixtures.ipynb) |
| `40_spin_orbit_and_dirac.ipynb` | spin–orbit coupled atoms: shifted parabolas, spin–momentum locking and Zitterbewegung; the 1d Dirac equation with Zitterbewegung and Klein tunneling | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/40_spin_orbit_and_dirac.ipynb) |
| `41_dipolar_condensates.ipynb` | dipolar condensates: magnetostriction, rotons in a pancake trap, and collapse or quantum droplets | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/41_dipolar_condensates.ipynb) |
| `42_optimal_control.ipynb` | optimal control by gradient ascent: a problem no field can solve, moving a particle between two wells, and the quantum speed limit | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/42_optimal_control.ipynb) |
| `43_comparing_propagators.ipynb` | split operator, Crank–Nicolson, Chebyshev and Lanczos compared by error per unit of work, for time-independent and time-dependent Hamiltonians | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/43_comparing_propagators.ipynb) |
| `44_scattering_times.ipynb` | Ramsauer–Townsend resonances, the Hartman effect, the Larmor clock and the Goos–Hänchen shift of a totally reflected 2d packet | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/44_scattering_times.ipynb) |
| `45_molecular_wavepackets.ipynb` | the Morse oscillator: a molecular wave packet that dephases and revives, a pump–probe signal, and time-of-flight momentum measurement | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/45_molecular_wavepackets.ipynb) |
| `46_squeezing_fermi_echo.ipynb` | squeezing by frequency jumps and parametric driving, Fermi acceleration on a vibrating mirror, and a spin echo for a moving particle | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/46_squeezing_fermi_echo.ipynb) |
| `47_dirac_cones_rydberg_atoms.ipynb` | conical diffraction at the Dirac point of a honeycomb lattice; 1d Rydberg states, a Kepler wave packet, the Stark map and field ionization | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/47_dirac_cones_rydberg_atoms.ipynb) |
| `48_bohmian_mechanics_beyond_basics.ipynb` | trajectories in a Talbot carpet, arrival and dwell times, empty waves, surrealistic trajectories, Bohmian chaos and quantum relaxation to |ψ|² | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/48_bohmian_mechanics_beyond_basics.ipynb) |
| `49_reactive_scattering.ipynb` | S-matrices from wavepacket cross-correlations, checked against an exact result, and the collinear H + H₂ reaction on a LEPS surface with microscopic reversibility | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/49_reactive_scattering.ipynb) |
| `50_semiclassical_propagation.ipynb` | Heller's thawed Gaussians and the Herman–Kluk propagator, built from classical trajectories, against the exact wavefunction and spectrum | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/50_semiclassical_propagation.ipynb) |
| `51_dvr_magnus_hartree.ipynb` | sinc, Fourier and Gauss–Hermite DVRs, fourth-order Magnus integrators for a laser-driven molecule, and time-dependent Hartree for two coupled vibrations | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/51_dvr_magnus_hartree.ipynb) |
| `52_electronic_spectroscopy.ipynb` | absorption, emission and resonance Raman spectra of a two-state molecule from wavepacket correlation functions | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/52_electronic_spectroscopy.ipynb) |
| `53_photodissociation.ipynb` | a dissociating molecule: Møller operators, partial cross sections and the reflection principle | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/53_photodissociation.ipynb) |
| `54_wkb_maslov.ipynb` | WKB in one dimension: Bohr–Sommerfeld levels with the right Maslov index against exact ones, uniform (Airy) eigenstates, barrier transmission and tunneling splittings from the tunneling integral, and the Maslov phase as the Gouy phase of a wave packet | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/54_wkb_maslov.ipynb) |
| `55_three_disk_fractal_weyl.ipynb` | three-disk scattering: the fractal repeller and its cycle expansions, resonances from the symmetry-reduced wave-matching determinant, a decaying wave packet, and the fractal Weyl law | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/55_three_disk_fractal_weyl.ipynb) |
| `56_trace_formula_length_spectra.ipynb` | Gutzwiller's trace formula both ways: length spectra of the circle (Berry–Tabor) and of the three disks, checked orbit by orbit, and resonances from periodic orbits by harmonic inversion | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/56_trace_formula_length_spectra.ipynb) |
| `57_superfluid_flow_obstacle.ipynb` | an obstacle dragged through a uniform 2d condensate: Landau's criterion from the Bogoliubov dispersion, no drag below about 0.35 c, vortex pairs and drag above, and why the flow at the obstacle's flanks breaks superfluidity first | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/57_superfluid_flow_obstacle.ipynb) |
| `58_ehrenfest_time.ipynb` | the Ehrenfest time in the quantum standard map: Husimi functions following the classical filaments and then breaking up, the out-of-time-order correlator against its classical limit, t_E growing like ln(1/ħ)/λ, and the algebraic contrast of regular motion | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/58_ehrenfest_time.ipynb) |
| `59_dielectric_limacon_bem.ipynb` | light in a dielectric limaçon from the boundary element method: Kress quadrature and symmetry folding, a check against the disk, modes with directional emission and their ray-model far field, and the fractal Weyl law against the Fresnel-weighted multifractal repeller | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/59_dielectric_limacon_bem.ipynb) |
| `60_nonlinear_eigenvalue_problems.ipynb` | nonlinear eigenvalue problems by Beyn's contour integral method: Keldysh's theorem, a delay equation with exact eigenvalues, degenerate pairs and a spurious real root of the dielectric disk, and the limaçon resonances against AAA | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/60_nonlinear_eigenvalue_problems.ipynb) |
| `61_quantum_brownian_motion.ipynb` | quantum friction in phase space: the Caldeira–Leggett equation as a Wigner-function split step, checked against the damped oscillator; animations of a cat state that loses its fringes in bursts long before it thermalizes, and of a chaotic driven double well whose Wigner function a weak bath keeps classical | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/61_quantum_brownian_motion.ipynb) |
| `62_limacon_light_leaking.ipynb` | a movie of light leaking from the limaçon: one colour of light by energy filtering, rays started from the boundary Husimi function and split by Fresnel's laws in time, wave and rays side by side in real and phase space, far fields that agree and lifetimes that do not | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/62_limacon_light_leaking.ipynb) |
| `63_wave_becomes_picture.ipynb` | a featureless blob in a harmonic trap that turns into the Schrödinger equation and a portrait: a quarter period as a Fourier transform, the Gerchberg–Saxton algorithm run with the propagator, optical vortices and MRAF, and a lens in free space | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aeberspaecher/splitoperator/blob/main/notebooks/63_wave_becomes_picture.ipynb) |

To run them locally, install the extras with `pip install ".[notebooks]"` and
start `jupyter lab notebooks/`. The [examples page](https://aeberspaecher.github.io/splitoperator/examples.html)
of the documentation shows all of them, grouped by topic.

## Contents

- `so_schroedinger.grid`: periodic 1d, 2d and 3d grids holding ψ and V
- `so_schroedinger.potentials`: barriers, wells, ramps, oscillators, random
  potentials with a prescribed correlation function, absorbing boundaries
- `so_schroedinger.wavepackets`: Gaussian wavepackets (1d, 2d) and coherent states
- `so_schroedinger.timeprop`: the split operator propagator
- `so_schroedinger.propagators`: Crank–Nicolson, Chebyshev, Lanczos and
  fourth order Magnus propagators for comparison
- `so_schroedinger.dvr`: sinc, Fourier and Gauss–Hermite discrete variable
  representations
- `so_schroedinger.recorder`: ψ(t) during a run, saved and restored
- `so_schroedinger.units`: atomic units and conversions
- `so_schroedinger.eigenstates`: ground and excited states from imaginary time
  evolution, and many states at once by Lanczos diagonalization
- `so_schroedinger.shapes`: billiards of any shape from signed distance functions
- `so_schroedinger.billiards`: classical rays, Birkhoff coordinates and boundary
  Husimi functions
- `so_schroedinger.analyzers`: expectation values, autocorrelation spectra,
  eigenstates, time integrated density, flux, Wigner and Husimi snapshots
- `so_schroedinger.laser`: laser pulses, dipole coupling, dipole response and
  harmonic spectra
- `so_schroedinger.bec`: Thomas–Fermi profiles, dark and bright solitons for
  the Gross–Pitaevskii equation
- `so_schroedinger.multicomponent`: spinors and internal states with matrix
  potentials
- `so_schroedinger.jumps`: quantum jump trajectories and the Lindblad master
  equation for measurement and decoherence
- `so_schroedinger.brownian`: quantum Brownian motion, the Caldeira–Leggett
  equation for the Wigner function (friction, thermal noise, decoherence),
  and phase space animations
- `so_schroedinger.floquet`: quasienergies and Floquet states
- `so_schroedinger.control`: optimal control of pulses by gradient ascent
- `so_schroedinger.dipolar`: dipolar interactions in condensates
- `so_schroedinger.twoparticles`: two particles in 1d as one wavefunction in
  2d: symmetry, correlations, entanglement
- `so_schroedinger.bohm`: velocity fields, the quantum potential and Bohmian
  trajectories
- `so_schroedinger.semiclassical`: thawed Gaussians and the Herman–Kluk
  propagator
- `so_schroedinger.wkb`: WKB in 1d: Bohr–Sommerfeld levels with Maslov
  indices, uniform eigenstates, transmission and tunneling splittings
- `so_schroedinger.disks`: resonances of hard and dielectric disks from the
  wave-matching determinant, periodic orbits and cycle expansions
- `so_schroedinger.traces`: length spectra, trace-formula amplitudes and
  harmonic inversion
- `so_schroedinger.cavities`: dielectric microcavities by the boundary
  element method (resonances, modes, far fields) and ray dynamics with
  Fresnel's laws
- `so_schroedinger.nep`: nonlinear eigenvalue problems $A(\lambda)x = 0$
  by Beyn's contour integral method (`general_nep`), for BEM matrices and
  any other analytic matrix function
- `so_schroedinger.maps`: the classical and quantum standard map on a torus,
  Lyapunov exponents, Husimi functions and out-of-time-order correlators
- `so_schroedinger.scattering`: S-matrices from wavepacket cross-correlations,
  collinear reactions and LEPS surfaces
- `so_schroedinger.spectroscopy`: absorption, emission and Raman spectra and
  photodissociation amplitudes from correlation functions
- `so_schroedinger.tdh`: the time-dependent Hartree approximation for two
  degrees of freedom
- `so_schroedinger.phasespace`: Wigner and Husimi functions in 1d
- `so_schroedinger.animation`: Matplotlib animations of the propagation
- `so_schroedinger.playground`: an interactive 2d sandbox
- `so_schroedinger.plotting`: one-line plots of wavefunctions, momentum
  distributions and eigenstates

## Tests

```bash
pytest
```

The tests check the propagators and every module against analytic or
independent results (norm conservation, free spreading, coherent states,
oscillator and Morse spectra, exactly solvable transmission and
reaction probabilities, and more). `tests/test_notebook_structure.py`
checks that every notebook follows the teaching template and that its API
links resolve; `tests/test_notebooks.py` executes all notebooks, which takes
a while (deselect it with `--ignore=tests/test_notebooks.py`).

## Documentation

The documentation is built with Sphinx and the Furo theme, with the API
pages generated from the docstrings and the notebooks rendered with their
stored outputs:

```bash
pip install -e ".[docs]"
sphinx-build -b html docs docs/_build/html
```

On every push to `main`, the `pages` workflow publishes it on GitHub Pages
together with the JupyterLite notebooks (under `lite/`).

## Releases

The changes are listed in [CHANGELOG.md](https://github.com/aeberspaecher/splitoperator/blob/main/CHANGELOG.md).
To release, bump the version in `pyproject.toml` and
`so_schroedinger/__init__.py`, add the changelog entry, and publish a GitHub
release with a tag `vX.Y.Z`; the `release` workflow then uploads the sdist
and wheel to PyPI with trusted publishing.

## Code style

The code follows PEP 8: `snake_case` for functions, methods, arguments and
variables, `CapWords` for classes. Physics symbols keep their usual capitals
(`V0`, `E0`, `R`, `delta_E`, ...). Linting and formatting use
[ruff](https://docs.astral.sh/ruff/), configured in `pyproject.toml`:

```bash
ruff check .
ruff format .
```

## License

BSD 2-Clause, see [LICENSE](https://github.com/aeberspaecher/splitoperator/blob/main/LICENSE).
