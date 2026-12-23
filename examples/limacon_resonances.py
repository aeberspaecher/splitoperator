"""Compute the TM resonances of the dielectric limaçon (eps = 0.43, n = 3.3)
that notebook 59 uses for the fractal Weyl law, and store them in
so_schroedinger/data/limacon_resonances_n3.3.npz.

The BEM determinant of each symmetry class is sampled on two lines below the
real axis and its zeros are found as poles of rational (AAA) approximations,
``DielectricCavity.resonances(..., shift=(0.03, 0.10))``, in windows of width
0.5 searched in parallel. Run with
``OMP_NUM_THREADS=1 python examples/limacon_resonances.py [k_max]``; up to
kR = 25 this takes about an hour on four cores.
"""

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from so_schroedinger.cavities import Curve, DielectricCavity

K_MIN, K_MAX, WIDTH, DEPTH = 3.0, 25.0, 0.5, 0.13
cavity = DielectricCavity(Curve.limacon(0.43), 3.3, points_per_wavelength=5)


def search(job):
    parity, x = job
    cache = Path(f"/tmp/limacon_{parity}_{x:06.2f}.npy")  # lets an interrupted run resume
    if cache.exists():
        return parity, np.load(cache)
    k = cavity.resonances((x, x + WIDTH), DEPTH, parity, shift=(0.03, 0.10))
    np.save(cache, k)
    return parity, k


if __name__ == "__main__":
    k_max = float(sys.argv[1]) if len(sys.argv) > 1 else K_MAX
    start = time.time()
    jobs = [(parity, x) for x in np.arange(K_MIN, k_max, WIDTH)[::-1] for parity in ("even", "odd")]
    with Pool() as pool:
        parts = pool.map(search, jobs, chunksize=1)  # longest first
    out = {}
    for parity in ("even", "odd"):
        k = np.concatenate([p for par, p in parts if par == parity and len(p)])
        out[parity] = np.sort_complex(k[k.real < k_max])
    path = Path(__file__).parent.parent / "so_schroedinger" / "data" / "limacon_resonances_n3.3.npz"
    np.savez_compressed(path, **out)
    print({p: len(k) for p, k in out.items()}, f"resonances in {time.time() - start:.0f} s -> {path}")
