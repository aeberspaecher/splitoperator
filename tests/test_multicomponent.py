import numpy as np
import pytest
from scipy.linalg import expm

import so_schroedinger as so

mc = so.multicomponent
MatrixPotential, MultiGrid1d = mc.MatrixPotential, mc.MultiGrid1d


def test_potential_propagator_is_matrix_exponential():
    V = mc.MatrixPotential([[0.3, 0.2 - 0.1j], [None, -0.1]])
    grid = mc.MultiGrid1d((-10, 10), 64, V, [so.Gaussian1d(0, 1, 0), None])
    matrix = np.array([[0.3, 0.2 - 0.1j], [0.2 + 0.1j, -0.1]])
    assert np.allclose(grid.V[:, :, 3], matrix)
    assert np.allclose(grid.potential_propagator(0.7)[5], expm(-0.7j * matrix))
    with pytest.raises(TypeError):
        mc.MultiGrid1d((-10, 10), 64, so.HarmOscPot(1.0), [None])
    with pytest.raises(ValueError):
        mc.MultiGrid1d((-10, 10), 64, V, [None])


def test_uncoupled_components_match_scalar_propagation():
    V = mc.MatrixPotential([[so.HarmOscPot(1.0), None], [None, so.HarmOscPot(1.0, x0=1.0)]])
    packet = so.Gaussian1d(-2.0, 1.0, 0.5)
    multi = mc.MultiGrid1d((-15, 15), 256, V, [packet, packet])
    single = [so.Grid1d((-15, 15), 256, so.HarmOscPot(1.0, x0=x0), packet) for x0 in (0.0, 1.0)]
    prop = so.SplitOperator()
    prop.propagate(multi, 0.01, 300)
    for i, grid in enumerate(single):
        so.SplitOperator().propagate(grid, 0.01, 300)
        assert np.allclose(multi.psi[i], grid.psi, atol=1e-10)
    assert multi.populations() == pytest.approx([1.0, 1.0])


def test_spin_half_spectrum_from_diagonalize_and_imaginary_time():
    for field in [(0.2, None, None), (None, 0.2, None)]:  # real and complex Hermitian coupling
        V = mc.MatrixPotential.spin_half(field, scalar=so.HarmOscPot(1.0))
        grid = mc.MultiGrid1d((-10, 10), 128, V, [so.Gaussian1d(0, 1, 0), None])
        energies, states = so.diagonalize(grid, 4)
        assert np.allclose(energies, [0.3, 0.7, 1.3, 1.7], atol=1e-8)
        assert states.shape == (4, 2, 128)
    assert so.ground_state(grid) == pytest.approx(0.3, abs=1e-6)
    assert grid.energy() == pytest.approx(0.3, abs=1e-6)
    assert grid.populations() == pytest.approx([0.5, 0.5], abs=1e-3)
    assert grid.adiabatic_populations() == pytest.approx([1.0, 0.0], abs=1e-6)


def test_landau_zener_probability():
    alpha, delta, x0, p0 = 0.02, 0.03, -60.0, 1.0
    V = mc.MatrixPotential([[so.LinearPotential1d(-alpha), delta], [None, so.LinearPotential1d(alpha)]])
    grid = mc.MultiGrid1d((-200, 200), 4096, V, [so.Gaussian1d(x0, 10.0, p0), None])
    v = np.sqrt(p0**2 - 2 * alpha * x0)
    so.SplitOperator().propagate(grid, 0.05, int(130 / v / 0.05))
    assert grid.populations()[0] == pytest.approx(np.exp(-2 * np.pi * delta**2 / (v * 2 * alpha)), abs=2e-3)
    assert grid.populations().sum() == pytest.approx(1.0)


def test_multigrid_2d_and_absorber():
    V = mc.MatrixPotential.spin_half((None, None, so.FunctionPotential(lambda r: 0.5 * r[0])))
    packet = so.Gaussian2d(0.0, 0.0, 1.0)
    grid = mc.MultiGrid2d(
        ((-8, 8), (-8, 8)), 64, V, [packet, packet], absorber=so.BoundaryAbsorber2d(((-8, 8), (-8, 8)), 2.0, 1.0)
    )
    obs = so.analyzers.Observables()
    obs(grid)
    so.SplitOperator().propagate(grid, 0.02, 100, callback=obs, every=50)
    up, down = grid.component_density(0), grid.component_density(1)
    assert np.sum(grid.X * up) < 0 < np.sum(grid.X * down)  # spin up goes to -x
    assert obs.norm[-1] <= obs.norm[0]


def _mixture(g, potential=None, coupling=0.0, n=256, size=10):
    trap = so.HarmOscPot(1.0) if potential is None else potential
    V = MatrixPotential([[trap, coupling], [None, trap]])
    return MultiGrid1d((-size, size), n, V, [so.Gaussian1d(0, 1, 0), so.Gaussian1d(0, 1, 0)], g=g)


def test_symmetric_mixture_equals_a_single_condensate():
    single = so.Grid1d((-10, 10), 256, so.HarmOscPot(1.0), so.Gaussian1d(0, 1, 0), g=20.0)
    E1 = so.ground_state(single)
    mixture = _mixture(20.0)
    E2 = so.ground_state(mixture, start=mixture.psi.copy())
    assert E2 == pytest.approx(E1, abs=1e-8)
    assert mixture.chemical_potential() == pytest.approx(single.chemical_potential(), abs=1e-5)
    assert np.allclose(np.abs(mixture.psi[0]) * np.sqrt(2), np.abs(single.psi), atol=1e-5)


def test_immiscible_components_separate():
    miscible, immiscible = (
        _mixture(100 * np.array([[1, 0.5], [0.5, 1]])),
        _mixture(100 * np.array([[1, 1.5], [1.5, 1]])),
    )
    for grid in (miscible, immiscible):
        grid.psi = np.array([so.Gaussian1d(-1, 2, 0).psi(grid.x_vals), so.Gaussian1d(1, 2, 0).psi(grid.x_vals)])
        so.ground_state(grid, start=grid.psi.copy())

    def overlap(grid):
        rho = np.abs(grid.psi) ** 2
        return np.sum(rho[0] * rho[1]) / np.sqrt(np.sum(rho[0] ** 2) * np.sum(rho[1] ** 2))

    assert overlap(miscible) > 0.999 and overlap(immiscible) < 0.1


def test_spin_mode_instability_grows_at_the_bogoliubov_rate():
    # uniform mixture with g12 > g: the spin mode at k grows as sqrt(e_k (2 n (g12 - g) - e_k)), e_k = k^2 / 2
    L, N, n = 100.0, 512, 0.005
    zero = so.ConstantPotential(0.0)
    grid = MultiGrid1d(
        (-L / 2, L / 2), N, MatrixPotential([[zero, 0], [None, zero]]), [None, None], g=[[200.0, 300.0], [300.0, 200.0]]
    )
    k = 2 * np.pi * 15 / L
    x = grid.x_vals
    grid.psi = np.sqrt(n) * np.array([1 + 1e-5 * np.cos(k * x), 1 - 1e-5 * np.cos(k * x)]) + 0j
    amplitude, times = [], []
    for _ in range(40):
        so.SplitOperator().propagate(grid, 0.02, 25)
        spin = grid.component_density(0) - grid.component_density(1)
        amplitude.append(abs(np.sum(spin * np.cos(k * x))))
        times.append(grid.t)
    times, amplitude = np.array(times), np.array(amplitude)
    late = times > 8
    rate = np.polyfit(times[late], np.log(amplitude[late]), 1)[0]
    e_k = k**2 / 2
    assert rate == pytest.approx(np.sqrt(e_k * (2 * n * 100.0 - e_k)), rel=2e-3)


def test_mixture_conserves_populations_and_energy():
    grid = _mixture(np.array([[30.0, 10.0], [10.0, 20.0]]))
    grid.psi = np.array([so.Gaussian1d(-1, 1, 0.5).psi(grid.x_vals), 0.5 * so.Gaussian1d(2, 1.5, 0).psi(grid.x_vals)])
    grid.renormalize_psi()
    p0, e0 = grid.populations(), grid.energy()
    so.SplitOperator().propagate(grid, 0.002, 1000)
    assert np.allclose(grid.populations(), p0, atol=1e-12)
    assert grid.energy() == pytest.approx(e0, rel=1e-5)


def test_interaction_checks():
    with pytest.raises(ValueError):
        _mixture([[1.0, 2.0], [3.0, 1.0]])
    grid = _mixture(5.0)
    with pytest.raises(ValueError):
        so.diagonalize(grid, 2)


def soc_grid(k_recoil=1.0, omega=0.5, n=256, size=40.0, packet=None):
    V = MatrixPotential([[0.0, omega / 2], [None, 0.0]])
    packet = packet or so.Gaussian1d(0, 5, 0)
    return MultiGrid1d((-size, size), n, V, [packet, packet], kinetic=mc.spin_orbit_kinetic(k_recoil))


def test_spin_orbit_kinetic_matrix_and_band_minimum():
    T = mc.spin_orbit_kinetic(1.0)(np.array([0.0, 1.0, -2.0]))
    assert T.shape == (2, 2, 3)
    assert np.allclose(T[0, 0], [0.5, 2.0, 0.5]) and np.allclose(T[1, 1], [0.5, 0.0, 4.5])
    assert np.allclose(T[0, 1], 0)
    grid = soc_grid()
    k = grid.k_vals
    band = (k**2 + 1) / 2 - np.sqrt(k**2 + 0.25**2)
    energies = so.diagonalize(grid, 2, return_states=False)
    assert energies == pytest.approx([band.min()] * 2, abs=1e-8)  # two degenerate minima at +-k_min


def test_kinetic_matrix_propagation_matches_band_phases():
    grid = soc_grid(n=256, size=20.0)
    k = grid.k_vals[3]
    plane = np.exp(1j * k * grid.x_vals)
    w, vecs = np.linalg.eigh(grid.kinetic_matrix[:, :, 3] + grid.V[:, :, 0])
    grid.psi = vecs[:, 0][:, None] * plane
    energy = grid.energy()
    assert energy == pytest.approx(w[0])
    psi0 = grid.psi.copy()
    so.SplitOperator().propagate(grid, 0.05, 40)
    # T and the Raman coupling do not commute: only O(dt^2) splitting errors remain
    assert np.allclose(grid.psi, psi0 * np.exp(-1j * w[0] * 2.0), atol=2e-3)
    assert grid.energy() == pytest.approx(energy, abs=1e-6)


def test_dirac_zitterbewegung_frequency():
    c, mass, k0 = 1.0, 1.0, 1.0
    V = MatrixPotential([[0.0, None], [None, 0.0]])
    grid = MultiGrid1d((-200, 200), 2048, V, [so.Gaussian1d(0, 20, k0), None], kinetic=mc.dirac_kinetic(c, mass))
    prop, dt, times, sx = so.SplitOperator(), 0.05, [], []
    for i in range(400):
        psi = grid.psi
        sx.append(2 * np.real(np.sum(np.conj(psi[0]) * psi[1])) / np.sum(np.abs(psi) ** 2))
        times.append(i * dt)
        prop.propagate(grid, dt, 1)
    sx = np.array(sx) - np.mean(sx)
    spectrum = np.abs(np.fft.rfft(sx * np.hanning(len(sx)), 16 * len(sx)))
    omega = 2 * np.pi * np.fft.rfftfreq(16 * len(sx), dt)[np.argmax(spectrum)]
    assert omega == pytest.approx(2 * np.sqrt(c**2 * k0**2 + mass**2 * c**4), rel=0.01)


def test_kinetic_matrix_must_be_hermitian():
    def bad(k):
        return np.array([[k**2 / 2, k], [np.zeros_like(k), k**2 / 2]], dtype=complex)

    with pytest.raises(ValueError):
        soc_grid().__class__((-10, 10), 64, MatrixPotential([[0.0, None], [None, 0.0]]), [None, None], kinetic=bad)
    assert mc.dirac_kinetic()((np.zeros(3), np.ones(3))).shape == (2, 2, 3)


def test_dirac_kinetic_in_2d_conserves_norm_and_energy():
    V = MatrixPotential([[so.HarmOscPot2d(0.5), None], [None, so.HarmOscPot2d(0.5)]])
    grid = mc.MultiGrid2d(((-8, 8), (-8, 8)), (64, 64), V, [so.Gaussian2d(0.5, 0, 1), None], kinetic=mc.dirac_kinetic())
    assert grid.kinetic_matrix.shape == (2, 2, 64, 64)
    energy = grid.energy()
    so.SplitOperator().propagate(grid, 0.01, 100)
    assert np.sum(np.abs(grid.psi) ** 2) * grid.dV == pytest.approx(1.0)
    assert grid.energy() == pytest.approx(energy, rel=1e-3)


def test_recorder_stride_and_floquet_on_multi_component_grids():
    potential = MatrixPotential([[0.0, 0.1], [None, 0.0]])
    packets = [so.Gaussian1d(0, 1, 0), so.Gaussian1d(1, 1, 0)]
    grid = MultiGrid1d((-10, 10), 64, potential, packets)
    rec = so.Recorder(stride=2)
    rec(grid)
    assert np.array_equal(rec.frames[0], grid.psi[:, ::2])
    grid = MultiGrid1d((-10, 10), 64, potential, packets, g=1.0)
    with pytest.raises(ValueError):
        so.floquet.floquet_states(grid, 1.0, 10)


def test_higher_order_with_a_diverging_absorber():
    absorber = so.ManolopoulosAbsorber1d(2.0, -40, 40)
    potential = MatrixPotential([[0.0, 0.1], [None, 0.0]])
    grid = MultiGrid1d((-40, 40), 512, potential, [so.Gaussian1d(0, 2, 4), None], absorber=absorber)
    so.SplitOperator(order=4).propagate(grid, 0.01, 1500)
    assert np.sum(grid.populations()) < 1e-3
