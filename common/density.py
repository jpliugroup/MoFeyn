"""Total-density plane-wave matrix elements for MPA and RPA."""
import numpy as np
from numba import njit


@njit
def contract_density(out, left_conj, right, plus):
    """Accumulate in reference Q, G, spin-valley and orbital order."""
    num_G, gsgv, nsub = right.shape
    for iQ in range(num_G):
        for iG in range(num_G):
            j = plus[iG,iQ]
            if j < num_G:
                for isv in range(gsgv):
                    for isub in range(nsub):
                        out[iQ] += left_conj[j,isv,isub]*right[iG,isv,isub]


@njit
def get_vqQ(iq, kvec, Gvec, num_G, kappa, Uvalue, eps_r):
    """v(q+Q) 裸库仑势（对应 GW.py 的 get_vqQ）。"""
    vqQ = np.zeros(num_G, dtype=np.float64)
    for iQ0 in range(num_G):
        d = kvec[iq] + Gvec[iQ0]
        norm_qQ = np.sqrt(d[0] * d[0] + d[1] * d[1])
        if norm_qQ > 1e-12:
            vqQ[iQ0] = 1. / np.sqrt(norm_qQ ** 2 + kappa ** 2) * Uvalue / eps_r
        else:
            vqQ[iQ0] = 0.0
    return vqQ
