import numpy as np
import pytest

import so_schroedinger as so


def make_grid(potential, psi0, size=(-40.0, 40.0), samples=2**11, absorber=None):
    return so.Grid1d(size, samples, potential, psi0, absorber=absorber)


def test_norm_is_conserved():
    grid = make_grid(so.GaussBarrier1d(5.0, 2.0, 1.0), so.Gaussian1d(-10.0, 2.0, 2.0))
    prop = so.SplitOperator()
    norm0 = grid.psi_norm
    assert norm0 == pytest.approx(1.0, abs=1e-10)
    prop.propagate(grid, 0.01, 500)
    assert grid.psi_norm == pytest.approx(norm0, abs=1e-10)


def test_free_gaussian_spreads_analytically():
    sigma, x0, p0 = 1.5, -5.0, 2.0
    grid = make_grid(so.ConstantPotential(0.0), so.Gaussian1d(x0, sigma, p0))
    prop = so.SplitOperator()
    dt, n = 0.01, 400
    prop.propagate(grid, dt, n)
    t = dt * n
    assert grid.t == pytest.approx(t)
    assert grid.expectation_x() == pytest.approx(x0 + p0 * t, abs=1e-6)
    assert grid.expectation_p() == pytest.approx(p0, abs=1e-6)
    assert grid.width_x() == pytest.approx(sigma / np.sqrt(2) * np.sqrt(1 + t**2 / sigma**4), rel=1e-6)


def test_coherent_state_oscillates_without_spreading():
    omega, x0, p0 = 1.0, 3.0, 1.0
    psi0 = so.CoherentState(x0, omega, p0)
    grid = make_grid(so.HarmOscPot(omega), psi0, size=(-20.0, 20.0), samples=2**10)
    prop = so.SplitOperator()
    dt, n = 0.005, 1000
    prop.propagate(grid, dt, n)
    t = dt * n
    assert grid.expectation_x() == pytest.approx(x0 * np.cos(omega * t) + p0 / omega * np.sin(omega * t), abs=1e-4)
    assert grid.width_x() == pytest.approx(psi0.sigma / np.sqrt(2), rel=1e-4)


def test_imaginary_time_finds_oscillator_ground_state():
    omega = 2.0
    grid = make_grid(so.HarmOscPot(omega), so.Gaussian1d(1.0, 0.5, 0.0), size=(-15.0, 15.0), samples=2**9)
    prop = so.SplitOperator(renormalize_every=1)
    prop.propagate(grid, -0.005j, 2000)
    assert prop.ground_state_energy == pytest.approx(omega / 2, rel=1e-4)
    assert grid.expectation_x() == pytest.approx(0.0, abs=1e-6)


def test_absorber_removes_outgoing_packet():
    size = (-40.0, 40.0)
    absorber = so.ExpAbsorber1d(0.0, -2.0, 5.0, 5.0, size[0], size[1])
    grid = make_grid(so.ConstantPotential(0.0), so.Gaussian1d(0.0, 2.0, 5.0), size=size, absorber=absorber)
    assert np.all(np.imag(grid.V) <= 0.0)
    so.SplitOperator().propagate(grid, 0.01, 1500)
    assert grid.psi_norm < 0.05


@pytest.mark.parametrize("workers", [1, -1])
def test_merged_half_steps_match_single_steps(workers):
    def run(use_propagate):
        grid = make_grid(so.GaussBarrier1d(5.0, 2.0, 1.0), so.Gaussian1d(-10.0, 2.0, 2.0))
        prop = so.SplitOperator(workers=workers)
        if use_propagate:
            prop.propagate(grid, 0.01, 300, callback=lambda g: None, every=7)
        else:
            for _ in range(300):
                prop.step(grid, 0.01)
        return grid

    merged, single = run(True), run(False)
    assert merged.t == pytest.approx(single.t)
    assert np.allclose(merged.psi, single.psi, atol=1e-12)


def test_callbacks_and_renormalization_keep_their_schedule():
    grid = make_grid(so.HarmOscPot(1.0), so.Gaussian1d(1.0, 0.5, 0.0), size=(-15.0, 15.0), samples=2**9)
    prop = so.SplitOperator(renormalize_every=4)
    times, norms = [], []
    prop.propagate(grid, -0.01j, 30, callback=lambda g: (times.append(g.t), norms.append(g.psi_norm)), every=6)
    assert times == pytest.approx([0.06, 0.12, 0.18, 0.24, 0.30])
    assert norms[1] == pytest.approx(1.0)  # step 12 is a renormalization step
    assert norms[0] != pytest.approx(1.0)  # step 6 is not


class DrivenOscillator(so.Potential1d):
    """V = omega^2 x^2/2 - F sin(omega_d t) x; <x> follows the classical forced oscillator."""

    is_time_dependent = True

    def __init__(self, omega, force, omega_d):
        self.omega, self.force, self.omega_d = omega, force, omega_d

    def V(self, x, t):
        return 0.5 * self.omega**2 * x**2 - self.force * np.sin(self.omega_d * t) * x + 0j


def test_time_dependent_potential_is_second_order():
    omega, force, omega_d, x0, t_end = 1.0, 1.0, 2.5, 1.0, 4.0
    A = force / (omega**2 - omega_d**2)
    x_exact = x0 * np.cos(omega * t_end) - A * omega_d / omega * np.sin(omega * t_end) + A * np.sin(omega_d * t_end)

    potential, psi0 = DrivenOscillator(omega, force, omega_d), so.CoherentState(x0, omega, 0.0)
    errors = []
    for dt in (0.04, 0.02):
        grid = make_grid(potential, psi0, (-20.0, 20.0), 2**10)
        so.SplitOperator().propagate(grid, dt, round(t_end / dt), callback=lambda g: None, every=7)
        errors.append(abs(grid.expectation_x() - x_exact))
        assert grid.V == pytest.approx(grid._potential.V(grid.x_vals, grid.t))  # V belongs to the current time
    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.1)


@pytest.mark.parametrize("order", [2, 4, 6])
def test_splitting_has_the_stated_order(order):
    omega, x0, p0, t_end = 1.0, 3.0, 1.0, 2.0
    x_exact = x0 * np.cos(omega * t_end) + p0 / omega * np.sin(omega * t_end)
    errors = []
    for dt in (0.1, 0.05):
        grid = make_grid(so.HarmOscPot(omega), so.CoherentState(x0, omega, p0), (-20.0, 20.0), 2**10)
        so.SplitOperator(order=order).propagate(grid, dt, round(t_end / dt))
        assert grid.t == pytest.approx(t_end)
        errors.append(abs(grid.expectation_x() - x_exact))
    assert errors[0] / errors[1] == pytest.approx(2.0**order, rel=0.1)


def test_fourth_order_with_time_dependent_potential():
    omega, force, omega_d, x0, t_end = 1.0, 1.0, 2.5, 1.0, 4.0
    A = force / (omega**2 - omega_d**2)
    x_exact = x0 * np.cos(omega * t_end) - A * omega_d / omega * np.sin(omega * t_end) + A * np.sin(omega_d * t_end)

    potential, psi0 = DrivenOscillator(omega, force, omega_d), so.CoherentState(x0, omega, 0.0)
    errors = []
    for dt in (0.08, 0.04):
        grid = make_grid(potential, psi0, (-20.0, 20.0), 2**10)
        so.SplitOperator(order=4).propagate(grid, dt, round(t_end / dt), callback=lambda g: None, every=7)
        errors.append(abs(grid.expectation_x() - x_exact))
    assert errors[0] / errors[1] == pytest.approx(16.0, rel=0.1)


def test_fourth_order_merged_steps_match_single_steps():
    def run(use_propagate):
        grid = make_grid(so.GaussBarrier1d(5.0, 2.0, 1.0), so.Gaussian1d(-10.0, 2.0, 2.0))
        prop = so.SplitOperator(order=4)
        if use_propagate:
            prop.propagate(grid, 0.02, 100)
        else:
            for _ in range(100):
                prop.step(grid, 0.02)
        return grid

    merged, single = run(True), run(False)
    assert merged.t == pytest.approx(single.t)
    assert np.allclose(merged.psi, single.psi, atol=1e-12)


def test_higher_orders_reject_imaginary_time_and_unknown_orders():
    grid = make_grid(so.HarmOscPot(1.0), so.Gaussian1d(1.0, 0.5, 0.0), size=(-15.0, 15.0), samples=2**9)
    with pytest.raises(ValueError, match="real time step"):
        so.SplitOperator(order=4).step(grid, -0.01j)
    with pytest.raises(ValueError, match="order"):
        so.SplitOperator(order=3)


def test_assigned_psi_is_copied():
    grid = so.Grid1d((-10, 10), 128, so.HarmOscPot(1.0), so.Gaussian1d(0.0, 1.0, 0.5))
    start = grid.psi.copy()
    reference = start.copy()
    grid.psi = start
    so.SplitOperator().propagate(grid, 0.01, 5)
    assert np.array_equal(start, reference)
    # the same for a frame restored from a recording
    rec = so.Recorder()
    rec(grid)
    frame = rec.frames[0].copy()
    rec.restore(grid, 0)
    so.SplitOperator().propagate(grid, 0.01, 5)
    assert np.array_equal(rec.frames[0], frame)


@pytest.mark.parametrize("order", [4, 6])
def test_higher_orders_with_a_diverging_absorber(order):
    # the backward substeps amplify in the absorber, which must not overflow
    norms = []
    for o in (2, order):
        absorber = so.ManolopoulosAbsorber1d(2.0, -40, 40)
        grid = so.Grid1d((-40, 40), 512, so.ConstantPotential(0.0), so.Gaussian1d(0, 2, 4), absorber=absorber)
        so.SplitOperator(order=o).propagate(grid, 0.01, 1500)
        norms.append(grid.psi_norm)
    assert norms[0] < 0.02
    assert norms[1] < 0.02


def test_higher_orders_keep_their_order_with_a_weak_absorber():
    def run(order, dt):
        absorber = so.PowerAbsorber1d(8, 1.0, -15, 15)
        grid = so.Grid1d((-15, 15), 256, so.HarmOscPot(1.0), so.Gaussian1d(5, 1, 0), absorber=absorber)
        so.SplitOperator(order=order).propagate(grid, dt, int(round(2 / dt)))
        return grid.psi

    exact = run(6, 0.0025)
    errors = [np.linalg.norm(run(4, dt) - exact) for dt in (0.04, 0.02)]
    assert errors[0] / errors[1] == pytest.approx(16, rel=0.2)


def test_backward_propagation_with_a_time_dependent_potential():
    potential = so.HarmOscPot(1.0) + (lambda t: np.sin(t)) * so.LinearPotential1d(1.0)
    grid = so.Grid1d((-15, 15), 256, potential, so.CoherentState(1, 1, 0))
    start = grid.psi.copy()
    prop = so.SplitOperator()
    prop.propagate(grid, 0.01, 300)
    prop.propagate(grid, -0.01, 300)
    assert grid.t == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(grid.psi, start, atol=1e-10)
