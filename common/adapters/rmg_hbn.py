"""Generate reciprocal vectors for the commensurate RMG/hBN model."""
import math
from common.models.angles import LATTICE
from .shared import MODULE, branch, inputs, plan, continuum, resources, check_ranks, metrics, check_grid


def describe(cfg):
    plan(cfg)
    m = cfg['model']
    if 'kind' in m:
        raise ValueError('Expected RMG/hBN settings')
    t = math.radians(m['theta'])
    phase = complex(math.cos(t), math.sin(t))
    b1 = 2*math.pi*(1-1j/math.sqrt(3))*(1/2.46-phase/LATTICE[m['theta']])
    b2 = b1*complex(-.5,math.sqrt(3)/2)
    return continuum(cfg, 'rmg-hbn', ((b1.real,b1.imag),(b2.real,b2.imag)))
