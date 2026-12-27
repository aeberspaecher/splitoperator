r"""Nonlinear eigenvalue problems by contour integrals.

A nonlinear eigenvalue problem (NEP) asks for the $\lambda$ and $x \ne 0$
with $A(\lambda)\,x = 0$, for a matrix $A(z)$ that depends analytically
on $z$: the BEM matrices of :mod:`~so_schroedinger.cavities` and
:mod:`~so_schroedinger.disks` (whose entries hold Hankel functions of
$kr$), delay equations, quadratic or rational eigenproblems.
:func:`general_nep` finds all eigenvalues inside a closed contour and
their eigenvectors, needing nothing but solves with $A(z)$.

Beyn's method
    Near an eigenvalue $\lambda_j$, $A(z)^{-1}$ has a pole with residue
    $v_j w_j^H$ (right and left null vectors). By Keldysh's theorem the
    contour integrals of a random $n \times m$ probing block $V$

    $$A_p = \frac{1}{2\pi i}\oint_\Gamma z^p A(z)^{-1} V\,dz
    = \sum_{\lambda_j \in \Gamma} \lambda_j^p\, v_j w_j^H V$$

    only see the eigenvalues inside $\Gamma$. With $A_0 = U\Sigma W^H$
    (rank $r$, the number of eigenvalues inside), the $r \times r$ matrix
    $B = U^H A_1 W \Sigma^{-1}$ has the eigenvalues $\lambda_j$, and $U$
    times its eigenvectors are the $v_j$ (Beyn, Linear Algebra Appl.
    **436**, 3839 (2012)). The trapezoidal rule on a circle or an ellipse
    converges geometrically in the number of nodes, so a few dozen
    factorizations of $A$ usually suffice. Semisimple degenerate
    eigenvalues (the $\cos m\varphi$ and $\sin m\varphi$ modes of a disk)
    simply come out twice, with independent vectors, where determinant
    methods see a double zero.

    $V$ needs at least $r$ columns. With $K$ moments the block Hankel
    matrices $H_0 = [A_{i+j}]$, $H_1 = [A_{i+j+1}]$, $i, j < K$, probe
    $mK$ directions for the price of $m$ (Beyn's higher-moment variant;
    Asakura et al., JSIAM Lett. **1**, 52 (2009)), so when the rank fills
    the probing space more moments are tried first, which costs no new
    solves, and then more columns.

Polishing and filtering
    The quadrature smears the eigenvalues by its error, worst near the
    contour, so every estimate is polished by Newton's method on the
    bordered system $A(\lambda)x = 0$, $c^H x = 1$ (a few more evaluations
    of $A$ per eigenvalue), and kept if it lies inside the contour with a
    small relative residual $\|A(\lambda)x\|/(\|A\|_F\|x\|)$, with
    $\|A\|_F$ the median over the contour nodes.
    Running again with more nodes or a slightly different contour is the
    best check that the roots stay put.

Caveats
    $A(z)$ must be analytic inside and on the contour: keep the contour
    away from branch points and cuts (for 2d Helmholtz problems, from
    $k = 0$, where $H^{(1)}_0(kr)$ has a logarithmic branch point). And no
    eigensolver can tell a spurious solution of the discretized equations,
    such as the real interior eigenvalues that some boundary integral
    formulations add, from a physical one: that test needs the physics
    (:meth:`~so_schroedinger.cavities.DielectricCavity.resonances` checks
    that real zeros move with the refractive index).
"""

from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as la

__all__ = ["Ellipse", "NEPResult", "general_nep"]


class Ellipse:
    r"""The contour $z(\theta) = c + r_x\cos\theta + i\,r_y\sin\theta$,
    counterclockwise; a circle if ``ry`` is omitted.

    :meth:`around` makes the ellipse with the aspect ratio of a rectangle
    that passes through its corners."""

    def __init__(self, center, rx, ry=None):
        self.center = complex(center)
        self.rx = float(rx)
        self.ry = float(rx if ry is None else ry)
        if self.rx <= 0 or self.ry <= 0:
            raise ValueError("semi-axes must be positive")

    @classmethod
    def around(cls, re_range, im_range):
        r"""The smallest ellipse with the rectangle's aspect ratio that
        contains it: semi-axes $\sqrt 2$ times the half sides."""
        (x0, x1), (y0, y1) = re_range, im_range
        c = 0.5 * (x0 + x1) + 0.5j * (y0 + y1)
        return cls(c, np.sqrt(0.5) * (x1 - x0), np.sqrt(0.5) * (y1 - y0))

    def nodes(self, n):
        """Trapezoidal nodes and weights $z'(\\theta)\\,2\\pi/n$."""
        th = 2 * np.pi * (np.arange(n) + 0.5) / n  # off the axes, where real zeros tend to sit
        z = self.center + self.rx * np.cos(th) + 1j * self.ry * np.sin(th)
        dz = (-self.rx * np.sin(th) + 1j * self.ry * np.cos(th)) * (2 * np.pi / n)
        return z, dz

    def inside(self, z, margin=0.0):
        """True for points inside (``margin`` > 0 widens the ellipse by that
        fraction)."""
        w = np.asarray(z) - self.center
        return (w.real / self.rx) ** 2 + (w.imag / self.ry) ** 2 < (1 + margin) ** 2

    def __repr__(self):
        return f"Ellipse(center={self.center:.6g}, rx={self.rx:.6g}, ry={self.ry:.6g})"


@dataclass
class NEPResult:
    """Eigenvalues inside the contour (sorted by real part), unit
    eigenvectors as columns, relative residuals, and diagnostics: the
    singular values of the moment matrix and the rank cut, the probing
    columns and moments finally used, the number of evaluations of A, and
    the estimates that were discarded (outside the contour, residual too
    large, or duplicates)."""

    values: np.ndarray
    vectors: np.ndarray
    residuals: np.ndarray
    singular_values: np.ndarray
    rank: int
    n_cols: int
    n_moments: int
    evaluations: int
    discarded: np.ndarray = field(default_factory=lambda: np.array([], complex))

    def __len__(self):
        return len(self.values)


def _rel_residual(mat, x, ref):
    return np.linalg.norm(mat @ x) / (ref * np.linalg.norm(x))


def _newton(A, lam, x, dA, tol, max_iter, counter, ref):
    """Newton's method on [A(l) x; c^H x - 1] = 0 (c the starting vector);
    A'(l) x by a forward difference unless dA is given. Steps that do not
    lower the residual are rejected (as at a degenerate eigenvalue, where
    the bordered Jacobian is singular)."""

    x = x / np.linalg.norm(x)
    c = x.conj()
    mat = A(lam)
    counter[0] += 1
    res = _rel_residual(mat, x, ref)
    for _ in range(max_iter):
        if dA is not None:
            d = dA(lam) @ x
        else:
            h = 1e-7 * max(1.0, abs(lam))
            d = (A(lam + h) @ x - mat @ x) / h
        counter[0] += 1
        n = len(x)
        jac = np.zeros((n + 1, n + 1), complex)
        jac[:n, :n], jac[:n, n], jac[n, :n] = mat, d, c
        rhs = -np.concatenate([mat @ x, [c @ x - 1]])
        try:
            step = np.linalg.solve(jac, rhs)
        except np.linalg.LinAlgError:
            break
        lam_new, x_new = lam + step[n], x + step[:n]
        mat_new = A(lam_new)
        counter[0] += 1
        res_new = _rel_residual(mat_new, x_new, ref)
        if not np.isfinite(res_new) or res_new >= res:
            break
        converged = abs(step[n]) < tol * max(1.0, abs(lam))
        lam, x, mat, res = lam_new, x_new, mat_new, res_new
        if converged:
            break
    return lam, x / np.linalg.norm(x), res


def general_nep(
    A,
    contour,
    n_nodes=64,
    n_cols=None,
    n_moments=1,
    max_moments=4,
    rank_tol=1e-10,
    polish=True,
    dA=None,
    tol=1e-12,
    max_residual=1e-8,
    max_cols=None,
    rng=None,
):
    r"""All eigenvalues $\lambda$ of $A(\lambda)x = 0$ inside ``contour``,
    with their eigenvectors, by Beyn's contour integral method.

    Parameters
    ----------
    A : callable
        ``A(z)`` returns the square matrix (numpy array) at complex ``z``;
        it must be analytic inside and on the contour.
    contour : Ellipse or (center, radius)
    n_nodes : int
        Trapezoidal nodes on the contour, one LU factorization each.
    n_cols : int, optional
        Columns of the random probing block (default 8, at most the size
        of $A$). Doubled while the rank fills the probing space even with
        ``max_moments`` moments, up to ``max_cols``.
    n_moments : int
        Moments $K$ to start with (block Hankel size); raised up to
        ``max_moments`` before columns are added, and further (up to a
        quarter of ``n_nodes``) once the columns reach the size of $A$, as
        for small matrices with many eigenvalues.
    rank_tol : float
        Singular values of the moment matrix below ``rank_tol`` times the
        size of the integrand count as zero.
    polish : bool
        Newton's method on each estimate (``tol`` relative change of
        $\lambda$), with ``dA(z)`` $= A'(z)$ if given, else a finite
        difference.
    max_residual : float
        Estimates with a larger relative residual are discarded.
    rng : seed or numpy Generator for the probing block.

    Returns
    -------
    NEPResult
    """

    if not isinstance(contour, Ellipse):
        center, radius = contour
        contour = Ellipse(center, radius)
    rng = np.random.default_rng(rng)
    z, dz = contour.nodes(n_nodes)
    rho = max(contour.rx, contour.ry)
    zeta = (z - contour.center) / rho  # moments in a scaled variable, |zeta| <= 1
    evaluations = [0]

    lus, norms = [], []
    for zj in z:
        mat = A(zj)
        norms.append(np.linalg.norm(mat))
        lus.append(la.lu_factor(mat, check_finite=True))
        evaluations[0] += 1
    ref = float(np.median(norms))  # the size of A, for relative residuals
    n = lus[0][0].shape[0]
    m = min(n, 8 if n_cols is None else int(n_cols))
    max_cols = n if max_cols is None else min(int(max_cols), n)
    k_limit = max(1, n_nodes // 4)  # 2K moments need well over 2K nodes
    K = min(max(1, int(n_moments)), k_limit)
    V = rng.standard_normal((n, 0)) + 0j

    while True:
        if V.shape[1] < m:
            extra = m - V.shape[1]
            V = np.hstack([V, rng.standard_normal((n, extra)) + 1j * rng.standard_normal((n, extra))])
            Y = np.stack([la.lu_solve(lu, V) for lu in lus])  # (nodes, n, m)
            scale = np.sum(np.abs(dz) * np.linalg.norm(Y, ord=2, axis=(1, 2))) / (2 * np.pi)
        while True:
            moments = [np.einsum("j,jab->ab", dz * zeta**p, Y) / (2j * np.pi) for p in range(2 * K)]
            h0 = np.block([[moments[i + j] for j in range(K)] for i in range(K)])
            h1 = np.block([[moments[i + j + 1] for j in range(K)] for i in range(K)])
            u, s, Wh = np.linalg.svd(h0, full_matrices=False)
            r = int(np.sum(s > rank_tol * scale))
            full = r >= min(h0.shape) and r > 0
            # past max_moments only when no columns can be added (A smaller than the count)
            cap = max_moments if m < max_cols else k_limit
            if not full or K >= min(cap, k_limit):
                break
            K += 1
        if not full or m >= max_cols:
            break
        m = min(2 * m, max_cols)

    if r == 0:
        empty = np.array([], complex)
        return NEPResult(empty, np.zeros((n, 0), complex), np.array([]), s, 0, m, K, evaluations[0])
    if full:
        import warnings

        warnings.warn(
            f"general_nep: the moment matrix has full rank {r} even with {m} columns and {K} moments; "
            "eigenvalues may be missing (use more columns or split the contour)",
            stacklevel=2,
        )

    ur, sr, Wr = u[:, :r], s[:r], Wh[:r].conj().T
    B = ur.conj().T @ h1 @ Wr / sr
    mu, eigvecs = np.linalg.eig(B)
    values = contour.center + rho * mu
    vectors = ur[:n] @ eigvecs  # the first block row of h0 spans the right eigenvectors

    kept, kept_x, kept_res, discarded = [], [], [], []
    for lam, x in zip(values, vectors.T, strict=True):
        if not contour.inside(lam, margin=0.05) or np.linalg.norm(x) == 0:
            discarded.append(lam)
            continue
        if polish:
            lam, x, res = _newton(A, lam, x, dA, tol, 12, evaluations, ref)
        else:
            x = x / np.linalg.norm(x)
            res = _rel_residual(A(lam), x, ref)
            evaluations[0] += 1
        dup = any(
            abs(lam - l2) < 1e-8 * max(1.0, abs(lam)) and abs(np.vdot(x2, x)) > 0.99
            for l2, x2 in zip(kept, kept_x, strict=True)
        )
        if not contour.inside(lam) or res > max_residual or dup:
            discarded.append(lam)
            continue
        kept.append(lam)
        kept_x.append(x)
        kept_res.append(res)

    order = np.argsort(np.real(kept)) if kept else np.array([], int)
    return NEPResult(
        np.array(kept, complex)[order],
        np.array(kept_x, complex).T[:, order] if kept else np.zeros((n, 0), complex),
        np.array(kept_res)[order],
        s,
        r,
        m,
        K,
        evaluations[0],
        np.array(discarded, complex),
    )
