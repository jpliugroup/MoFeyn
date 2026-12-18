"""State transfer between isolated MPI stages."""
import numpy as np
from .continuum import chemical_potential
from .basis import filling, mesh, dimension


def read_hf(folder, model):
    with np.load(folder/'fields.npz',allow_pickle=False) as src:
        if not src['converged']:
            raise ValueError('HF did not converge')
        geom = {k:src[k] for k in ('Ls','kvec','Gvec','bvec','d0','filling')}
        energies = {k:float(src[k]) for k in ('Etot','EHartree','EFock')}
        H = src['paramF']
        # Match the SCF addition order without allocating a second global matrix.
        h0 = np.load(folder/'H0.npy', mmap_mode='r', allow_pickle=False)
        hartree = src['paramH']
        for k in range(len(H)):
            H[k] += h0[k] + hartree
    nk, d = np.prod(mesh(model)), dimension(model)
    if H.shape != (nk,d,d) or geom['filling'] != filling(model):
        raise ValueError('Inconsistent HF state')
    for h in H:
        if not np.isfinite(h).all() or not np.allclose(h,h.T.conj(),atol=1e-10,rtol=1e-12):
            raise ValueError('Non-Hermitian HF Hamiltonian')
    return H,geom,energies


def fermi(E, filling):
    # The saved Ek precedes the last update. Re-evaluate mu on the exported fields.
    mu = chemical_potential(E, filling, output=False)
    if np.count_nonzero(E < mu) != round(len(E)*filling) or np.any(E==mu):
        raise ValueError('The supplied zero-temperature response needs an unambiguous occupied subspace')
    return mu
