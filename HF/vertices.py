"""Layer density and transfer tables for all-band plane waves."""
import numpy as np
from numpy import zeros
from numba import njit


def prepare(space):
    N1, nD = space.layers, space.nD
    Gvec, num_G = space.Gvec, len(space.Gvec)
    G1, G2 = space.bvec
    num_k0, num_k1 = space.mesh
    num_kpt = len(space.kvec)
    Coulomb_U_layer = space.coulomb.layer_kernel()
    pairs = space.vertex.packed_pairs()
    q_offsets, base_G, shifted_G, _, state_index = pairs

    @njit
    def VQHatree_mat(iQ):
        Qvec=Gvec[iQ]
        VQH_mat=zeros((N1, N1), 'float')
        for l1 in range(N1):
            for l2 in range(N1):
                VQH_mat[l1, l2]=Coulomb_U_layer(Qvec, l1, l2)
        return VQH_mat


    @njit
    def build_fock_kernel():
        """Exact integer lookup on the rectangular k and G grids, for either mesh origin."""
        nx, ny = nD*num_k0, nD*num_k1
        stride = 2*ny-1
        center = (nx-1)*stride + ny-1
        kernel = np.empty(((2*nx-1)*stride, N1, N1), dtype=np.float64)
        for dx in range(1-nx, nx):
            for dy in range(1-ny, ny):
                q = (dx/num_k0)*G1 + (dy/num_k1)*G2
                for l0 in range(N1):
                    for l1 in range(N1):
                        kernel[center+dx*stride+dy, l0, l1] = Coulomb_U_layer(q, l0, l1)

        # For two pairs (G'+Q,G') and (G+Q,G), the old transfer is
        # k'-k + G'-(G+Q)+Q = (k'+G')-(k+G). No binning or q cutoff.
        k_index = np.empty(num_kpt, dtype=np.int64)
        for ik in range(num_kpt):
            k_index[ik] = (ik//num_k1)*stride + ik%num_k1
        g_index = np.empty(len(base_G), dtype=np.int64)
        for p in range(len(base_G)):
            g = base_G[p]
            g_index[p] = (g//nD)*num_k0*stride + (g%nD)*num_k1
        return kernel, k_index, g_index


    @njit
    def pack_density(rho):
        packed = np.empty((len(rho), len(base_G), N1, N1, 8, 8), dtype=np.complex128)
        for ik in range(len(rho)):
            for p in range(len(base_G)):
                for l0 in range(N1):
                    for l1 in range(N1):
                        for a in range(8):
                            row = state_index[shifted_G[p], l0, a]
                            for b in range(8):
                                col = state_index[base_G[p], l1, b]
                                packed[ik, p, l0, l1, a, b] = rho[ik, row, col]
        return packed


    @njit
    def local_hartree_density(packed):
        density = np.zeros((num_G, N1), dtype=np.complex128)
        for iq in range(num_G):
            for p in range(q_offsets[iq], q_offsets[iq+1]):
                for l in range(N1):
                    for a in range(8):
                        for ik in range(len(packed)):
                            density[iq, l] += packed[ik, p, l, l, a, a]
        return density


    return pairs, VQHatree_mat, build_fock_kernel, pack_density, local_hartree_density
