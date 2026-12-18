"""External H0 uses the same all-band solver, grid and stage diagnostics."""
from .shared import MODULE, branch, inputs, continuum, resources, check_ranks, metrics, check_grid


def describe(cfg):
    m = cfg['model']
    if m.get('kind') != 'plane-wave':
        raise ValueError('Expected external plane-wave settings')
    return continuum(cfg, 'plane-wave', ((m['b1x'],m['b1y']), (m['b2x'],m['b2y'])))
