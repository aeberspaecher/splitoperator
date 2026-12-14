import numpy as np
import pytest

import so_schroedinger as so
from so_schroedinger import units

x = np.linspace(-10, 10, 201)
X, Y = np.meshgrid(np.linspace(-3, 3, 31), np.linspace(-2, 2, 21), indexing="ij")


def test_potential_arithmetic():
    a, b = so.HarmOscPot(1.0), so.GaussBarrier1d(0.0, 2.0, 1.0)
    assert np.allclose((a - b).V(x, 0), a.V(x, 0) - b.V(x, 0))
    assert np.allclose((2 * a + b / 4).V(x, 0), 2 * a.V(x, 0) + b.V(x, 0) / 4)
    assert np.allclose((-a).V(x, 0), -a.V(x, 0))
    assert np.allclose((a + 3.0).V(x, 0), a.V(x, 0) + 3.0)
    assert np.allclose((3.0 - a).V(x, 0), 3.0 - a.V(x, 0))
    assert np.allclose(sum([a, b, a]).V(x, 0), 2 * a.V(x, 0) + b.V(x, 0))
    assert not (2 * a + b).is_time_dependent
    assert len((a + b + a)._pots) == 3


def test_time_modulated_and_shifted_potentials():
    a = so.HarmOscPot(1.0)
    m = (lambda t: np.cos(t)) * a
    assert m.is_time_dependent
    assert np.allclose(m.V(x, 0.7), np.cos(0.7) * a.V(x, 0.7))
    s = a.shifted(2.0)
    assert not s.is_time_dependent
    assert np.allclose(s.V(x, 0), a.V(x - 2.0, 0))
    moving = a.shifted(lambda t: 0.5 * t)
    assert moving.is_time_dependent
    assert np.allclose(moving.V(x, 2.0), a.V(x - 1.0, 0))


def test_shift_in_2d():
    pot = so.HarmOscPot2d(1.0, 2.0)
    s = pot.shifted((1.0, -0.5))
    assert np.allclose(s.V((X, Y), 0), pot.V((X - 1.0, Y + 0.5), 0))


def test_scaled_potential_propagates_like_scaled_frequency():
    # 4 * (x^2 / 2) is an oscillator with omega = 2
    grid = so.Grid1d((-15, 15), 256, 4 * so.HarmOscPot(1.0), so.Gaussian1d(0.0, 1.0, 0.0))
    assert so.ground_state(grid) == pytest.approx(1.0, abs=1e-8)


def test_units():
    assert 27.211386245988 * units.eV == pytest.approx(1.0)
    assert 1 / units.angstrom == pytest.approx(0.529177210903)
    assert units.omega_from_wavelength(800.0) == pytest.approx(0.05695, rel=1e-3)  # 1.55 eV
    assert units.wavelength_from_omega(units.omega_from_wavelength(532.0)) == pytest.approx(532.0)
    E0 = units.field_from_intensity(1e14)
    assert E0 == pytest.approx(0.0534, rel=1e-3)
    assert units.intensity_from_field(E0) == pytest.approx(1e14)
    # U_p at 800 nm and 1e14 W/cm^2 is about 6 eV
    u_p = units.ponderomotive_energy(E0, units.omega_from_wavelength(800.0))
    assert u_p / units.eV == pytest.approx(5.98, rel=1e-2)


def _run_grid():
    return so.Grid1d((-30, 30), 512, so.GaussBarrier1d(0.0, 1.0, 0.5), so.Gaussian1d(-10.0, 2.0, 1.5))


def test_save_and_resume_state(tmp_path):
    prop = so.SplitOperator()
    reference = _run_grid()
    prop.propagate(reference, 0.01, 400)

    grid = _run_grid()
    prop.propagate(grid, 0.01, 200)
    grid.save_state(tmp_path / "state.npz")
    resumed = _run_grid()
    resumed.load_state(tmp_path / "state.npz")
    assert resumed.t == pytest.approx(2.0)
    prop.propagate(resumed, 0.01, 200)
    assert np.allclose(resumed.psi, reference.psi, atol=1e-12)


def test_load_state_checks_geometry(tmp_path):
    grid = _run_grid()
    grid.save_state(tmp_path / "state.npz")
    other = so.Grid1d((-30, 30), 256, so.ConstantPotential(0.0), so.Gaussian1d(0.0, 1.0, 0.0))
    with pytest.raises(ValueError, match="points"):
        other.load_state(tmp_path / "state.npz")
    shifted = so.Grid1d((-20, 40), 512, so.ConstantPotential(0.0), so.Gaussian1d(0.0, 1.0, 0.0))
    with pytest.raises(ValueError, match="bounds"):
        shifted.load_state(tmp_path / "state.npz")


def test_recorder_round_trip_and_restore(tmp_path):
    grid = so.Grid2d(((-8, 8), (-8, 8)), 64, so.HarmOscPot2d(1.0, 1.0), so.Gaussian2d(1.0, 0.0, 1.0))
    rec = so.Recorder()
    rec(grid)
    so.SplitOperator().propagate(grid, 0.01, 100, callback=rec, every=25)
    assert len(rec) == 5
    assert rec.frames.shape == (5, 64, 64)
    rec.save(tmp_path / "run.npz")

    loaded = so.Recorder.load(tmp_path / "run.npz")
    assert np.allclose(loaded.t, rec.t)
    assert np.array_equal(loaded.frames, rec.frames)

    fresh = so.Grid2d(((-8, 8), (-8, 8)), 64, so.HarmOscPot2d(1.0, 1.0), so.Gaussian2d(1.0, 0.0, 1.0))
    loaded.restore(fresh, 2)
    assert fresh.t == pytest.approx(0.5)
    assert np.allclose(fresh.psi, rec.frames[2])


def test_recorder_stride():
    grid = so.Grid1d((-10, 10), 128, so.ConstantPotential(0.0), so.Gaussian1d(0.0, 1.0, 0.0))
    rec = so.Recorder(stride=4, dtype=np.complex64)
    rec(grid)
    assert rec.frames.shape == (1, 32)
    assert rec.frames.dtype == np.complex64
    with pytest.raises(ValueError):
        rec.restore(grid)
