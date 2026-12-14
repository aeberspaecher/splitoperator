import numpy as np
import pytest
from scipy.special import ai_zeros

import so_schroedinger as so

x = np.linspace(-10, 10, 201)


def test_cosine_and_function_potentials():
    lat = so.CosinePotential1d(2.0, 4.0, x0=1.0)
    assert np.allclose(lat.V(x, 0), 2.0 * np.cos(2 * np.pi * (x - 1.0) / 4.0))
    assert not lat.is_time_dependent
    f = so.FunctionPotential(lambda r: r**2)
    assert np.allclose(f.V(x, 0), x**2)
    assert np.iscomplexobj(f.V(x, 0))
    g = so.FunctionPotential(lambda r, t: r * t, time_dependent=True)
    assert g.is_time_dependent
    assert np.allclose(g.V(x, 2.0), 2 * x)
    X, Y = np.meshgrid(x, x, indexing="ij")
    assert so.FunctionPotential(lambda r: r[0] * r[1]).V((X, Y), 0).shape == X.shape


def test_airy_packet_is_normalized_and_accelerates():
    size = (-300.0, 100.0)
    grid = so.Grid1d(size, 2**13, so.ConstantPotential(0.0), so.AiryPacket1d(0.0, 1.0, a=0.02))
    assert grid.psi_norm == pytest.approx(1.0, abs=1e-6)
    peak0 = grid.x_vals[np.argmax(grid.density)]
    so.SplitOperator().propagate(grid, 0.005, 1000)  # t = 5
    peak = grid.x_vals[np.argmax(grid.density)]
    assert peak - peak0 == pytest.approx(5.0**2 / 4, abs=0.15)
    with pytest.raises(ValueError):
        so.AiryPacket1d(0.0, 1.0, a=0.0)


def test_bouncer_levels_are_airy_zeros():
    class Odd(so.WavePacket):
        def psi(self, r):
            g = so.Gaussian1d(5.0, 1.0, 0.0)
            return (g.psi(r) - g.psi(-r)) / np.sqrt(2)

    grid = so.Grid1d((-30.0, 30.0), 2**10, so.FunctionPotential(lambda r: np.abs(r)), Odd())
    E, _ = so.lowest_eigenstates(grid, 3)
    # odd states of |x| are the bouncer states; the even ones lie in between
    E_odd = -ai_zeros(2)[0] * 0.5 ** (1 / 3)
    E_even = -ai_zeros(2)[1] * 0.5 ** (1 / 3)
    assert E[0] == pytest.approx(E_even[0], abs=1e-3)  # the kink of |x| limits the accuracy of the even states
    assert E[1] == pytest.approx(E_odd[0], abs=1e-6)
    assert E[2] == pytest.approx(E_even[1], abs=1e-3)


def test_transmission_spectrum_poeschl_teller():
    V0, a = 1.0, 1.0
    size = (-150.0, 150.0)
    grid = so.Grid1d(
        size,
        2**12,
        so.FunctionPotential(lambda r: V0 / np.cosh(r / a) ** 2),
        so.Gaussian1d(-40.0, 2.0, 1.6),
        absorber=so.ManolopoulosAbsorber1d(0.05, *size),
    )
    spectrum = so.analyzers.TransmissionSpectrum(30.0)
    spectrum(grid)
    so.SplitOperator().propagate(grid, 0.02, 15_000, callback=spectrum)
    E = np.linspace(0.1, 3.0, 30)
    k = np.sqrt(2 * E)
    s2 = np.sinh(np.pi * k * a) ** 2
    T_exact = s2 / (s2 + np.cosh(np.pi * np.sqrt(2 * V0 * a**2 - 0.25)) ** 2)
    assert np.allclose(spectrum.spectrum(E), T_exact, atol=3e-3)
    # energies the packet does not contain are NaN
    assert np.isnan(spectrum.spectrum(40.0)[0])


def test_transmission_spectrum_needs_1d():
    grid = so.Grid2d(((-5, 5), (-5, 5)), 16, so.HarmOscPot2d(1.0, 1.0), so.Gaussian2d(0.0, 0.0, 1.0))
    with pytest.raises(ValueError):
        so.analyzers.TransmissionSpectrum(1.0)(grid)


def test_bloch_oscillation_amplitude():
    a, V0, F = 1.0, -4.0, 0.5
    lattice = so.CosinePotential1d(V0, a)
    trapped = so.Grid1d((-60.0, 60.0), 2**11, lattice + so.HarmOscPot(0.05), so.Gaussian1d(0.0, 5.0, 0.0))
    so.ground_state(trapped, dt=0.002)
    grid = so.Grid1d((-60.0, 60.0), 2**11, lattice + so.LinearPotential1d(F), so.Gaussian1d(0.0, 5.0, 0.0))
    grid.psi = trapped.psi
    obs = so.analyzers.Observables()
    T_B = 2 * np.pi / (F * a)
    so.SplitOperator().propagate(grid, 0.005, int(T_B / 0.005), callback=obs, every=10)
    # width of the lowest band from the plane wave Hamiltonian
    m = np.arange(-10, 11)
    off = np.full(20, V0 / 2)
    E = [
        np.linalg.eigvalsh(np.diag((q + 2 * np.pi * m) ** 2 / 2) + np.diag(off, 1) + np.diag(off, -1))[0]
        for q in (0, np.pi)
    ]
    W = abs(E[1] - E[0])
    assert np.ptp(obs.position) == pytest.approx(W / F, rel=0.01)
    assert obs.position[-1] == pytest.approx(0.0, abs=0.05)  # back after one Bloch period
