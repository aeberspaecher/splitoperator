"""Split operator time propagation for the time-dependent Schroedinger
equation.

All quantities are in (Hartree) atomic units, hbar = m = 1.
"""

from . import (
    analyzers,
    bec,
    billiards,
    bohm,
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
from .animation import animate1d, animate2d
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
