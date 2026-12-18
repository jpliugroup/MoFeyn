"""Model conventions shared by the solver, project validator and offline Forge."""
from math import prod


def mesh(m):
    ny = m['nk']
    return (20 if ny == 21 else ny, ny)


def layer_count(m):
    return m['M']+m['N'] if m.get('kind')=='tmg' else m['layers']


def basis(m):
    return (('spin', 2), ('valley', 2), ('G', m['nD']**2),
            ('layer', layer_count(m)), ('sublattice', 2))


def dimension(m):
    return prod(size for _,size in basis(m))


def filling(m):
    return dimension(m)//2 + m.get('nu', 1)


def validate_filling(m):
    nu = m.get('nu',1.)
    if abs(nu) >= dimension(m)//2:
        raise ValueError('Filling must lie strictly between empty and full')
    excess = nu*prod(mesh(m))
    if abs(excess-round(excess)) > 1e-8:
        raise ValueError('Zero-temperature filling requires integer ν × Nk')
