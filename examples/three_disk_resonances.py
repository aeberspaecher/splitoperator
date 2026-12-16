"""Compute the A1 resonances of the three-disk system (R = 6, a = 1) that
notebook 55 uses for the fractal Weyl law, and store them in
so_schroedinger/data/three_disk_A1_R6.npz.

The determinant is sampled on the real axis and its zeros are found as
poles of rational (AAA) approximations, ``ThreeDisk.resonances(...,
method="aaa")``, in intervals of Re k searched in parallel. Run with
``OMP_NUM_THREADS=1 python examples/three_disk_resonances.py [k_max]``; up
to k = 800 this takes about twenty minutes on four cores.
"""

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from so_schroedinger.disks import ThreeDisk

K_MAX, DEPTH, CHUNK = 800.5, 0.5, 8.0
three = ThreeDisk(6.0)


def search(x):
    cache = Path(f"/tmp/three_disk_{x:07.1f}.npy")  # lets an interrupted run resume
    if cache.exists():
        return np.load(cache)
    k = three.resonances((x, x + CHUNK), DEPTH, "A1", method="aaa")
    np.save(cache, k)
    return k


if __name__ == "__main__":
    k_max = float(sys.argv[1]) if len(sys.argv) > 1 else K_MAX
    start = time.time()
    with Pool() as pool:
        parts = pool.map(search, np.arange(0.5, k_max, CHUNK)[::-1], chunksize=1)  # longest first
    k = np.sort_complex(np.concatenate([p for p in parts if len(p)]))
    k = k[k.real < k_max]
    out = Path(__file__).parent.parent / "so_schroedinger" / "data" / "three_disk_A1_R6.npz"
    np.savez_compressed(out, k=k, R=6.0, a=1.0, depth=DEPTH)
    print(f"{len(k)} resonances in {time.time() - start:.0f} s, written to {out}")
