# A course on time-dependent quantum mechanics

The example notebooks cover a one-semester course (14 weeks, a lecture and
a computer lab each week) that teaches quantum mechanics as dynamics:
wavepackets that move, spread, tunnel, are driven, measured and interact.
Each week lists one to three notebooks for its lab, sized for a two-hour
session, and further notebooks for students who finish early, for
homework or as the start of a project; a notebook that touches several
topics is listed in every week it fits. All of them run in the browser
([JupyterLite](lite/lab/index.html)), so the lab needs no installation.

The course is aimed at Master's students and strong final-year Bachelor's
students in physics or physical chemistry who have taken a first course in
quantum mechanics and know some Python and NumPy.

The course stays with dynamics, but several notebooks in its "going
further" column leave time propagation behind: WKB and the Maslov index
(54), resonances of three disks and the fractal Weyl law (55), Gutzwiller's
trace formula (56), the Ehrenfest time in the quantum standard map (58) and
light in a dielectric microcavity from the boundary element method (59), and
nonlinear eigenvalue problems by contour integrals (60).
They suit a follow-up course on semiclassics and quantum chaos, or a
project, and part V of the lecture notes treats them: semiclassical
quantization (chapter 15), chaotic scattering and resonances (chapter 16),
and light in dielectric cavities, with the Helmholtz equation as a
Schrödinger equation (chapter 17).

Every notebook follows the same teaching template: it starts with learning
goals, prerequisites and the API it uses, explains its numerical choices,
links its chapter of the lecture notes, and ends with exercises
(solutions folded) and a summary. The notebooks of the core labs also ask
students to predict the outcome before the key runs, with the answer
folded.

The [lecture notes and slides](lecture_notes.md) follow the same 14
weeks, plus a part beyond them on stationary waves: *Quantum Mechanics in Motion*
({download}`PDF <../lecture-notes/qm-in-motion.pdf>`), one chapter per
week with references and problems, and a slide deck for each lecture.

## Foundations

| Week | Topic | Lab | Going further |
| --- | --- | --- | --- |
| 1 | The time-dependent Schrödinger equation: propagator, free spreading, Ehrenfest theorem | [01 Free wavepacket](notebooks/01_free_wavepacket.ipynb) | [27 Playground](notebooks/27_playground.ipynb) (a live demo for any week) |
| 2 | Solving it on a computer: grids, aliasing, Strang splitting and higher orders, absorbing boundaries; Crank–Nicolson, Chebyshev and Lanczos propagators | [43 Comparing propagators](notebooks/43_comparing_propagators.ipynb), [12 Absorbers](notebooks/12_absorbers.ipynb) | [03 Harmonic oscillator](notebooks/03_harmonic_oscillator.ipynb) (last section: order of the splitting), [51 DVR, Magnus and Hartree](notebooks/51_dvr_magnus_hartree.ipynb) (discrete variable representations, Magnus integrators), [26 Three dimensions](notebooks/26_three_dimensions.ipynb) (single and double precision in 3D), `benchmarks/benchmark.py` |
| 3 | From dynamics to spectra: autocorrelation, imaginary time, tunneling splittings | [03 Harmonic oscillator](notebooks/03_harmonic_oscillator.ipynb), [09 Double well](notebooks/09_double_well.ipynb) | [45 Molecular wave packets](notebooks/45_molecular_wavepackets.ipynb) (Morse levels, pump–probe revivals, time of flight), [52 Electronic spectroscopy](notebooks/52_electronic_spectroscopy.ipynb) (absorption, emission and resonance Raman from wave packet correlations) |
| 4 | Scattering and tunneling: flux, transmission spectra, resonances, Ramsauer–Townsend, tunneling times (Hartman effect, Larmor clock), the Goos–Hänchen shift | [02 Tunneling](notebooks/02_tunneling.ipynb), [14 Transmission spectrum](notebooks/14_transmission_spectrum.ipynb) | [44 Scattering times](notebooks/44_scattering_times.ipynb), [49 Reactive scattering](notebooks/49_reactive_scattering.ipynb) (S-matrices from cross-correlations, the collinear H + H₂ reaction), [53 Photodissociation](notebooks/53_photodissociation.ipynb) (Møller operators, partial cross sections, the reflection principle), [40 Spin–orbit coupling and Dirac](notebooks/40_spin_orbit_and_dirac.ipynb) (Klein tunneling) |

## Quantum and classical

| Week | Topic | Lab | Going further |
| --- | --- | --- | --- |
| 5 | Interference, revivals and carpets; the optical analogue: paraxial beams, waveguide arrays, fibre solitons | [06 Talbot carpet](notebooks/06_talbot_carpet.ipynb), [08 Double slit](notebooks/08_double_slit.ipynb) | [16 Quantum bouncer](notebooks/16_quantum_bouncer.ipynb), [37 Paraxial optics](notebooks/37_paraxial_optics.ipynb), [26 Three dimensions](notebooks/26_three_dimensions.ipynb) (the Poisson spot), [63 A wave that becomes a picture](notebooks/63_wave_becomes_picture.ipynb) (holography with the Gerchberg–Saxton algorithm), [45 Molecular wave packets](notebooks/45_molecular_wavepackets.ipynb) (revivals of a molecule) |
| 6 | Phase space: coherent states, Wigner and Husimi functions, Ehrenfest time; the Bohmian picture: velocity field, quantum potential, trajectories; semiclassical propagation | [11 Phase space](notebooks/11_phase_space.ipynb), [36 Bohmian trajectories](notebooks/36_bohmian_trajectories.ipynb) | [48 Bohmian mechanics beyond the basics](notebooks/48_bohmian_mechanics_beyond_basics.ipynb) (carpets, tunneling times, empty waves, surrealistic trajectories, chaos and quantum relaxation), [50 Semiclassical propagation](notebooks/50_semiclassical_propagation.ipynb) (thawed Gaussians, Herman–Kluk), [54 WKB and the Maslov index](notebooks/54_wkb_maslov.ipynb) (Bohr–Sommerfeld levels, uniform Airy states, tunneling, the Gouy phase) |
| 7 | Waves in disorder and chaos: branched flow, localization, coherent backscattering, billiards, scars, level statistics | [07 Anderson localization](notebooks/07_anderson_localization.ipynb), [05 Stadium](notebooks/05_stadium_billiard.ipynb) | [04 Branched flow](notebooks/04_branched_flow.ipynb), [34 Coherent backscattering](notebooks/34_coherent_backscattering.ipynb), [19 Billiard shapes](notebooks/19_billiard_shapes.ipynb), [20 Billiard phase space](notebooks/20_billiard_phase_space.ipynb), [13 Limaçon](notebooks/13_limacon_cavity.ipynb), [55 Three disks](notebooks/55_three_disk_fractal_weyl.ipynb) (an open chaotic system: resonances, escape and the fractal Weyl law), [56 Trace formula](notebooks/56_trace_formula_length_spectra.ipynb) (periodic orbits in spectra and back), [58 Ehrenfest time](notebooks/58_ehrenfest_time.ipynb) (how long a chaotic wave packet stays a particle), [59 Dielectric limaçon](notebooks/59_dielectric_limacon_bem.ipynb) (boundary elements, directional emission, the fractal Weyl law with Fresnel's laws), [60 Nonlinear eigenvalue problems](notebooks/60_nonlinear_eigenvalue_problems.ipynb) (Beyn's contour integral method for resonances), [62 Light leaking from the limaçon](notebooks/62_limacon_light_leaking.ipynb) (a movie of waves and rays leaving a cavity) |

## Time-dependent Hamiltonians

| Week | Topic | Lab | Going further |
| --- | --- | --- | --- |
| 8 | Time-dependent perturbation theory, line shapes, Fermi's golden rule, Rabi oscillations | [28 Perturbation theory](notebooks/28_perturbation_theory.ipynb), [09 Double well](notebooks/09_double_well.ipynb) (Rabi part) | [21 Atom in a laser pulse](notebooks/21_atom_in_laser_pulse.ipynb) (Rabi oscillations of an atom), [52 Electronic spectroscopy](notebooks/52_electronic_spectroscopy.ipynb) (spectra as Fourier transforms), [53 Photodissociation](notebooks/53_photodissociation.ipynb) (photodissociation by a weak pulse) |
| 9 | Adiabatic theorem, shortcuts to adiabaticity, Landau–Zener, Berry and Aharonov–Bohm phases, quantum Hall edge states; spin–orbit coupling, Zitterbewegung and Klein tunneling, Dirac cones of a honeycomb lattice | [29 Adiabatic theorem and Berry phase](notebooks/29_adiabatic_berry_phase.ipynb), [23 Internal states](notebooks/23_internal_states.ipynb) | [24 Magnetic fields and rotation](notebooks/24_magnetic_fields_rotation.ipynb) (flux through a ring), [33 Quantum Hall edges](notebooks/33_quantum_hall_edges.ipynb), [40 Spin–orbit coupling and Dirac](notebooks/40_spin_orbit_and_dirac.ipynb), [47 Dirac cones and Rydberg atoms](notebooks/47_dirac_cones_rydberg_atoms.ipynb) (honeycomb lattice), [35 Time-dependent fields](notebooks/35_time_dependent_fields.ipynb) (Faraday's kick) |
| 10 | Periodic driving: Floquet states, coherent destruction of tunneling, Kapitza pendulum, Bloch oscillations, dynamical localization and Fermi acceleration, squeezing, spin echo, Bragg pulses and atom interferometry, the Thouless pump | [30 Floquet states](notebooks/30_floquet_states.ipynb), [15 Bloch oscillations](notebooks/15_bloch_oscillations.ipynb), [10 Kicked rotor](notebooks/10_kicked_rotor.ipynb) | [17 Kapitza pendulum](notebooks/17_kapitza_pendulum.ipynb), [46 Squeezing, Fermi acceleration and spin echo](notebooks/46_squeezing_fermi_echo.ipynb), [31 Atom optics](notebooks/31_atom_optics.ipynb), [32 Thouless pump](notebooks/32_thouless_pump.ipynb) |
| 11 | Atoms in strong laser fields: ionization, three-step model, high harmonics, above-threshold ionization and the rescattering plateau; Rydberg wave packets, the Stark map and field ionization | [21 Atom in a laser pulse](notebooks/21_atom_in_laser_pulse.ipynb), [38 Photoelectron spectra](notebooks/38_photoelectron_spectra.ipynb) | [47 Dirac cones and Rydberg atoms](notebooks/47_dirac_cones_rydberg_atoms.ipynb) (Rydberg atoms) |

## Open and many-body systems

| Week | Topic | Lab | Going further |
| --- | --- | --- | --- |
| 12 | Measurement and decoherence: Lindblad equation, quantum jumps, Zeno effect; dephasing and echoes | [25 Quantum jumps](notebooks/25_quantum_jumps.ipynb) | [46 Squeezing, Fermi acceleration and spin echo](notebooks/46_squeezing_fermi_echo.ipynb) (spin echo: dephasing is reversible, decoherence is not), [48 Bohmian mechanics beyond the basics](notebooks/48_bohmian_mechanics_beyond_basics.ipynb) (empty waves and decoherence in the Bohmian picture), [12 Absorbers](notebooks/12_absorbers.ipynb) (absorbing potentials as a loss channel), [61 Quantum Brownian motion](notebooks/61_quantum_brownian_motion.ipynb) (friction, temperature and decoherence in phase space; a bath makes chaos classical) |
| 13 | Two particles: exchange symmetry, correlations, entanglement; mean-field (Hartree) dynamics and where it fails | [18 Two particles](notebooks/18_two_particles.ipynb) | [51 DVR, Magnus and Hartree](notebooks/51_dvr_magnus_hartree.ipynb) (time-dependent Hartree for two coupled vibrations: its error grows with the entanglement), [49 Reactive scattering](notebooks/49_reactive_scattering.ipynb) (a collinear reaction: two coupled coordinates on one grid) |
| 14 | Nonlinear dynamics: Gross–Pitaevskii equation, solitons, vortices, vortex nucleation in a damped, stirred condensate, mixtures and internal Josephson junctions, dipolar condensates, rotons and quantum droplets | [22 Bose–Einstein condensates](notebooks/22_bose_einstein_condensates.ipynb) | [24 Magnetic fields and rotation](notebooks/24_magnetic_fields_rotation.ipynb) (vortex lattices), [35 Time-dependent fields](notebooks/35_time_dependent_fields.ipynb) (a stirred condensate), [39 Condensate mixtures](notebooks/39_condensate_mixtures.ipynb), [41 Dipolar condensates](notebooks/41_dipolar_condensates.ipynb), [57 Superfluid flow past an obstacle](notebooks/57_superfluid_flow_obstacle.ipynb) (the critical velocity, drag and vortex shedding), [37 Paraxial optics](notebooks/37_paraxial_optics.ipynb) (fibre solitons) |

## Projects

A four-week project in pairs fits well at the end of the course. Ideas,
each starting from a notebook:

- Optimal control: shape a pulse that moves a particle from one well of
  [09](notebooks/09_double_well.ipynb) to the other with the highest fidelity;
  [42 Optimal control](notebooks/42_optimal_control.ipynb) has the tools and a
  first solution, to extend to robust pulses, other targets or a Morse molecule.
- Scars and periodic orbits in a billiard of your own design, from
  `Shape.from_image` ([19](notebooks/19_billiard_shapes.ipynb), [20](notebooks/20_billiard_phase_space.ipynb)).
- Dynamical localization in the kicked rotor with noise, and how decoherence
  restores diffusion ([10](notebooks/10_kicked_rotor.ipynb), [25](notebooks/25_quantum_jumps.ipynb)).
- High harmonics of a 2D model atom in elliptically polarized light, on a GPU
  ([21](notebooks/21_atom_in_laser_pulse.ipynb), [26](notebooks/26_three_dimensions.ipynb)).
- The snake instability of a dark soliton in a 2D condensate
  ([22](notebooks/22_bose_einstein_condensates.ipynb)).
- Directional emission from a microcavity of your own shape: resonances
  and far fields from the boundary element method against the ray model
  ([59](notebooks/59_dielectric_limacon_bem.ipynb), [13](notebooks/13_limacon_cavity.ipynb)).
