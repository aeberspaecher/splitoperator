"""Tests of quantum Brownian motion (Caldeira-Leggett) in phase space."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.animation import FuncAnimation

import so_schroedinger as so
from so_schroedinger.brownian import CaldeiraLeggett, animate_wigner, thermal_wigner

HO = lambda x: x**2 / 2


def coherent(x0, p0=0.0):
    return lambda x: np.exp(-((x - x0) ** 2) / 2 + 1j * p0 * x)


def test_pure_state_and_rotation():
    bath = CaldeiraLeggett((-10, 10), 128, 8.0, 128, potential=HO)
    bath.set_wavefunction(so.Gaussian1d(3.0, 1.0, 0.0))
    assert bath.norm == pytest.approx(1.0)
    assert bath.purity == pytest.approx(1.0, abs=1e-10)
    assert bath.energy == pytest.approx(5.0, abs=1e-10)
    bath.evolve(0.01, 157)  # a quarter period
    assert bath.t == pytest.approx(1.57)
    assert bath.mean_x == pytest.approx(3 * np.cos(1.57), abs=1e-3)
    assert bath.mean_p == pytest.approx(-3 * np.sin(1.57), abs=1e-3)
    assert bath.purity == pytest.approx(1.0, abs=1e-8)
    assert bath.energy == pytest.approx(5.0, abs=1e-3)


def test_damped_oscillator_mean():
    gamma = 0.2
    bath = CaldeiraLeggett((-12, 12), 128, 8.0, 128, potential=HO, gamma=gamma, temperature=1.0)
    bath.set_wavefunction(coherent(3.0))
    t, x = [], []
    bath.evolve(0.02, 500, callback=lambda b: (t.append(b.t), x.append(b.mean_x)))
    t = np.array(t)
    omega = np.sqrt(1 - gamma**2 / 4)
    exact = 3 * np.exp(-gamma * t / 2) * (np.cos(omega * t) + gamma / (2 * omega) * np.sin(omega * t))
    assert np.max(np.abs(np.array(x) - exact)) < 1e-3
    assert bath.norm == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("omega", [1.0, 1.5])
def test_thermalization(omega):
    kt = 1.0
    bath = CaldeiraLeggett((-12, 12), 128, 8.0, 128, potential=lambda x: omega**2 * x**2 / 2, gamma=0.5, temperature=kt)
    bath.set_wavefunction(coherent(2.0, 1.0))
    bath.evolve(0.05, 800)
    # up to the splitting error of order (omega dt)^2
    assert bath.expectation(lambda x, p: p**2) == pytest.approx(kt, rel=3e-3)
    assert bath.expectation(lambda x, p: x**2) == pytest.approx(kt / omega**2, rel=3e-3)
    assert bath.negativity < 1e-10


def test_lindblad_steady_state():
    # the minimal Lindblad term keeps the state physical at low temperature
    gamma, kt = 0.5, 0.1
    moments = {}
    for lindblad in (False, True):
        bath = CaldeiraLeggett((-10, 10), 128, 8.0, 128, potential=HO, gamma=gamma, temperature=kt, lindblad=lindblad)
        bath.set_wavefunction(coherent(0.0))
        bath.evolve(0.05, 800)
        moments[lindblad] = (bath.expectation(lambda x, p: x**2), bath.expectation(lambda x, p: p**2), bath.purity)
    assert moments[False][2] == pytest.approx(1 / (2 * kt), rel=1e-3)  # purity 5: not a density matrix
    d = gamma / (16 * kt)
    p2 = kt + d / gamma
    x2 = p2 + gamma * d
    assert moments[True][0] == pytest.approx(x2, rel=1e-3)
    assert moments[True][1] == pytest.approx(p2, rel=1e-3)
    assert moments[True][2] == pytest.approx(1 / (2 * np.sqrt(x2 * p2 - d**2)), rel=1e-3)
    assert moments[True][2] < 1


def test_quadratic_quantum_equals_classical():
    cat = lambda x: coherent(4.0)(x) + coherent(-4.0)(x)
    W = []
    for classical in (False, True):
        bath = CaldeiraLeggett((-12, 12), 128, 8.0, 128, potential=HO, gamma=0.1, temperature=0.5, classical=classical)
        bath.set_wavefunction(cat)
        bath.evolve(0.05, 100)
        W.append(bath.W)
    assert np.max(np.abs(W[0] - W[1])) < 1e-10


def test_decoherence_rate():
    # the interference term of a cat in an oscillator decays as exp(-gamma kt int d_x(t)^2 dt)
    gamma, kt, d = 0.01, 1.0, 8.0
    parts = []
    for f in (coherent(d / 2), coherent(-d / 2), lambda x: coherent(d / 2)(x) + coherent(-d / 2)(x)):
        bath = CaldeiraLeggett((-12, 12), 256, 8.0, 256, potential=HO, gamma=gamma, temperature=kt)
        X, R = bath.x[:, None], bath.r[None, :]
        bath.W = bath._to_p(f(X + R / 2) * np.conj(f(X - R / 2)))
        times, frames = bath.evolve(0.02, 160, every=40)
        parts.append(frames)
    interference = np.abs(parts[2] - parts[0] - parts[1]).max(axis=(1, 2))
    theory = interference[0] * np.exp(-gamma * kt * d**2 * (times / 2 + np.sin(2 * times) / 4))
    np.testing.assert_allclose(interference, theory, rtol=0.03)


def test_time_dependent_potential_and_mixture():
    # a uniform force F(t) = -cos t displaces the packet by the classical amount
    bath = CaldeiraLeggett((-10, 10), 128, 8.0, 128, potential=lambda x, t: HO(x) + x * np.cos(t))
    bath.set_wavefunction(coherent(0.0))
    bath.evolve(0.01, 200)
    t = 2.0
    # x'' = -x - cos t, x(0) = x'(0) = 0: x = -t sin(t) / 2
    assert bath.mean_x == pytest.approx(-t * np.sin(t) / 2, abs=1e-3)

    mix = CaldeiraLeggett((-10, 10), 128, 8.0, 128, potential=HO)
    g = lambda x, x0: np.exp(-((x - x0) ** 2) / 2) / np.pi**0.25
    mix.set_density_matrix(lambda x, y: (g(x, 2) * g(y, 2) + g(x, -2) * g(y, -2)) / 2)
    assert mix.purity == pytest.approx((1 + np.exp(-8)) / 2, abs=1e-8)  # overlap e^-4 of the two packets
    assert mix.negativity < 1e-12


def test_thermal_wigner():
    x, p = np.linspace(-10, 10, 201), np.linspace(-10, 10, 201)
    W = thermal_wigner(x, p, 1.0, 0.0)
    assert np.sum(W) * 0.1 * 0.1 == pytest.approx(1.0)
    assert W.max() == pytest.approx(1 / np.pi)  # the ground state
    hot = thermal_wigner(x, p, 1.0, 2.0)
    assert np.sum(p**2 * hot.sum(axis=0)) * 0.01 == pytest.approx(0.5 / np.tanh(0.25), rel=1e-6)


def test_animation():
    bath = CaldeiraLeggett((-6, 6), 32, 4.0, 32, potential=HO, gamma=0.1, temperature=1.0)
    bath.set_wavefunction(coherent(1.0))
    times, frames = bath.evolve(0.1, 6, every=2)
    assert frames.shape == (4, 32, 32)
    anim = animate_wigner(bath.x, bath.p, frames, times, potential=HO(bath.x), title="test")
    assert isinstance(anim, FuncAnimation)
    anim.to_jshtml()
    anim = animate_wigner(bath.x, bath.p, [frames, -frames], times, labels=["a", "b"])
    anim.to_jshtml()


def test_errors():
    with pytest.raises(ValueError):
        CaldeiraLeggett((-1, 1), 8, 1.0, 7, potential=HO)
    with pytest.raises(ValueError):
        CaldeiraLeggett((-1, 1), 8, 1.0, 8, potential=HO, gamma=0.1, lindblad=True)
    with pytest.raises(ValueError):
        CaldeiraLeggett((-1, 1), 8, 1.0, 8, potential=HO).set_wigner(np.ones((4, 4)))
