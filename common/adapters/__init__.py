"""A continuum model supplies its own stage graph, basis and response conventions."""
from dataclasses import dataclass
from math import prod


@dataclass(frozen=True)
class Continuum:
    model_id: str
    mesh: tuple
    basis: tuple  # ordered (axis, length) pairs, fastest axis last
    filling: float
    reciprocal: tuple
    interactions: dict
    units: tuple = ('eV', 'angstrom')

    @property
    def shape(self):
        d = prod(length for _,length in self.basis)
        return (prod(self.mesh), d, d)

    def describe(self):
        return dict(model_id=self.model_id, k_grid=self.mesh, basis=self.basis, filling=self.filling,
                    reciprocal=self.reciprocal, H0_shape=self.shape, units=self.units,
                    interactions=self.interactions)

    def check_state(self, h0, fields):
        import numpy as np
        if h0.shape!=self.shape or float(fields['filling'])!=self.filling:
            raise ValueError('Unexpected H0 shape or filling')
        if not np.allclose(fields['bvec'],self.reciprocal,rtol=0,atol=1e-12):
            raise ValueError('Reciprocal lattice mismatch')


def resolve(model_id):
    # Explicit allowlist. Job files cannot provide module names or source paths.
    if model_id=='tmg':
        from . import tmg
        return tmg
    if model_id=='plane-wave':
        from . import plane_wave
        return plane_wave
    if model_id=='rmg-hbn':
        from . import rmg_hbn
        return rmg_hbn
    raise ValueError('Unsupported continuum model')
