import builtins

import numpy as np
import pytest

from so_schroedinger import traces
from so_schroedinger.disks import ThreeDisk
from so_schroedinger.traces import gutzwiller_terms, harmonic_inversion, length_spectrum, orbit_signal, windowed_trace


@pytest.fixture(params=["default", "matrix pencil"])
def backend(request, monkeypatch):
    if request.param == "matrix pencil":  # hide pyharminv, if installed, to test the built-in method
        real_import = builtins.__import__

        def no_pyharminv(name, *args, **kwargs):
            if name.startswith("pyharminv"):
                raise ImportError(name)
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", no_pyharminv)
    return request.param


def test_hann_transform_matches_quadrature():
    k0, k1 = 3.0, 11.0
    k = np.linspace(k0, k1, 200001)
    w = np.sin(np.pi * (k - k0) / (k1 - k0)) ** 2
    for q in (0.0, 1e-9, 0.3, 2 * np.pi / (k1 - k0), 5.0):
        exact = np.trapezoid(w * np.exp(1j * q * k), k)
        assert abs(traces._hann_ft(q, k0, k1) - exact) < 1e-8


def test_gutzwiller_terms_repetitions_and_signs():
    cycles = [{"length": 2.0, "Lambda": 4.0, "n": 1}, {"length": 3.0, "Lambda": -9.0, "n": 2}]
    lengths, amps = gutzwiller_terms(cycles, 6.5)
    assert np.allclose(lengths, [2, 3, 4, 6, 6])
    first = 2 / np.sqrt(abs((1 - 4) * (1 - 1 / 4)))
    assert np.isclose(amps[0], -first)  # one bounce: phase -1
    assert np.isclose(amps[1], 3 / np.sqrt((1 + 9) * (1 + 1 / 9)))


def test_harmonic_inversion_beats_the_fourier_limit(backend):
    t = np.arange(0, 40, 0.1)  # Fourier resolution 2 pi / 40 = 0.16
    w_true = np.array([3.0 - 0.02j, 3.05 - 0.03j, 5.0 - 0.01j])
    a_true = np.array([1.0, 0.7, 0.5])
    signal = (a_true[None, :] * np.exp(-1j * np.outer(t, w_true))).sum(1)
    omega, amp = harmonic_inversion(signal, 0.1, (1.0, 6.0))
    strong = np.abs(amp) > 0.1
    assert np.allclose(omega[strong], w_true, atol=1e-6)
    assert np.allclose(amp[strong], a_true, atol=1e-5)


def test_three_disk_length_spectrum_and_semiclassical_quantization(backend):
    three = ThreeDisk(6.0)
    cycles = three.cycles(6)
    resonances = three.stored_resonances()
    window = (20.0, 790.0)
    near = np.arange(8.30, 8.33, 0.0005)  # the cycle 01
    lengths, amps = gutzwiller_terms(cycles, 26.0)
    exact = np.abs(length_spectrum(resonances, near, window)).max()
    predicted = np.abs(windowed_trace(lengths, amps, near, window)).max()
    assert abs(exact / predicted - 1) < 0.02

    step = 0.02
    grid = np.arange(0.5, 26.0, step)
    omega, amp = harmonic_inversion(orbit_signal(lengths, amps, grid, 0.04), step, (20.0, 26.0), t0=grid[0])
    long_lived = resonances[(resonances.real > 20.5) & (resonances.real < 25.5) & (resonances.imag > -0.3)]
    for z in long_lived:
        assert np.min(np.abs(omega - z)) < 0.02
