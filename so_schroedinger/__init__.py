"""Quantum and wave dynamics in pure Python.

At the core is split operator time propagation for the time-dependent
Schroedinger equation on 1d, 2d and 3d grids. Around it are eigenstates and
spectra, the Gross-Pitaevskii and Lindblad equations, classical rays,
Bohmian and semiclassical trajectories, WKB, and grid-free methods for
chaos and resonances: wave-matching and boundary element determinants,
periodic orbits and trace formulas, and quantum maps.

Quantum calculations are in (Hartree) atomic units, hbar = m = 1.
"""

from . import (
    analyzers,
    bec,
    billiards,
    bohm,
    brownian,
    cavities,
    control,
    dipolar,
    disks,
    dvr,
    floquet,
    jumps,
    laser,
    maps,
    multicomponent,
    nep,
    phasespace,
    playground,
    plotting,
    propagators,
    scattering,
    semiclassical,
    spectroscopy,
    tdh,
    traces,
    twoparticles,
    units,
    wkb,
)
from .animation import animate1d, animate2d, embed_animation
from .eigenstates import *
from .grid import *
from .phasespace import *
from .playground import Playground2d
from .potentials import *
from .recorder import *
from .shapes import *
from .timeprop import *
from .wavepackets import *

__version__ = "0.5.0"
