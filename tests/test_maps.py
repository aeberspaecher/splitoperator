import numpy as np

from so_schroedinger.maps import QuantumStandardMap, StandardMap, classical_otoc


def test_standard_map_is_area_preserving_and_wraps():
    smap = StandardMap(5.0)
    rng = np.random.default_rng(0)
    x, p = rng.random(1000) * 2 * np.pi, (rng.random(1000) - 0.5) * 2 * np.pi
    xs, ps = smap.orbit(x, p, 20)
    assert xs.shape == ps.shape == (21, 1000)
    assert np.all((xs >= 0) & (xs < 2 * np.pi)) and np.all((ps >= -np.pi) & (ps < np.pi))
    # the tangent map has determinant one
    e1 = np.array(smap.tangent_step(x, p, np.ones_like(x), np.zeros_like(x)))
    e2 = np.array(smap.tangent_step(x, p, np.zeros_like(x), np.ones_like(x)))
    assert np.allclose(e1[2] * e2[3] - e1[3] * e2[2], 1.0)


def test_lyapunov_exponent_at_strong_kicks():
    assert abs(StandardMap(12.0).lyapunov(50_000) - np.log(6.0)) < 0.03
    assert abs(StandardMap(5.0).lyapunov(50_000) - 0.985) < 0.03


def test_quantum_map_is_unitary_and_reversible():
    qm = QuantumStandardMap(512, 5.0)
    psi = qm.coherent_state(1.0, 0.5)
    assert np.isclose(np.sum(np.abs(psi) ** 2), 1.0)
    later = qm.step(psi, 7)
    assert np.isclose(np.sum(np.abs(later) ** 2), 1.0)
    assert np.allclose(qm.step(later, -7), psi, atol=1e-12)


def test_husimi_is_normalized_and_peaks_at_the_packet():
    qm = QuantumStandardMap(1024, 5.0)
    x0, p, q = qm.husimi(qm.coherent_state(1.0, 0.5), 128)
    assert np.isclose(q.mean(), 1.0)
    i_p, i_x = np.unravel_index(np.argmax(q), q.shape)
    assert abs(x0[i_x] - 1.0) < 0.06 and abs(p[i_p] - 0.5) < 0.06


def test_otoc_follows_classical_growth_then_saturates():
    qm = QuantumStandardMap(4096, 5.0)
    quantum = qm.otoc(14, rng=np.random.default_rng(1))
    classical = classical_otoc(5.0, qm.hbar, 14, 50_000, rng=np.random.default_rng(2))
    early = slice(0, 4)
    assert np.allclose(quantum[early], classical[early], rtol=0.3)
    assert quantum[3] > 50 * quantum[0]  # exponential growth
    assert np.all(quantum[-4:] > 0.6)  # saturated
    assert classical[-1] > 10  # the linearized classical correlator never saturates


def test_otoc_grows_slowly_on_an_invariant_curve():
    qm = QuantumStandardMap(1024, 0.6)
    c = qm.otoc(200, psi=qm.coherent_state(1.0, 0.5))
    assert c[200] < 0.5
    big = QuantumStandardMap(4096, 0.6)
    assert big.otoc(200, psi=big.coherent_state(1.0, 0.5))[200] < c[200] / 8  # power law in hbar
