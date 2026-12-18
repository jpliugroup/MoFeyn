"""All-band HF · fields · from all_band_HF_distributed.py, Xin Lu & Zhongqing Guo."""
from mpi4py import MPI
from numba import njit
from numpy import concatenate
from numpy import conj
from numpy import dot
from numpy import expand_dims
from numpy import heaviside
from numpy import sum
from numpy import trace
from numpy import transpose
from numpy import zeros
from numpy.linalg import eigh
import numpy as np


def make_fields(model):
    N1 = model.N1
    from common.continuum import chemical_potential
    comm = model.comm
    eps_r = model.eps_r
    filling = model.filling
    kind_subsets = model.kind_subsets
    nall = model.nall
    nhalf = model.nhalf
    num_G = model.num_G
    num_kpt = model.num_kpt
    rank = model.rank
    size = model.size
    local = kind_subsets[rank]
    bare = np.load(model.path/'H0.npy', mmap_mode='r')[local.start:local.stop]

    from .vertices import prepare
    Uvalue = model.space.coulomb.scale
    pairs, VQHatree_mat, build_fock_kernel, pack_density, local_hartree_density = prepare(model.space)
    q_offsets, base_G, shifted_G, reverse_pair, state_index = pairs
    k_counts = np.array([len(indices) for indices in kind_subsets])
    k_starts = np.array([indices.start for indices in kind_subsets])


    @njit
    def hartree_from_density(density, VQ_H):
        paramH = np.zeros((nall, nall), dtype=np.complex128)
        EHartree = 0.0j
        for iq in range(num_G):
            field = dot(VQ_H[iq], density[iq])/eps_r*Uvalue
            # -Q has the reversed index on the centered nD x nD grid.
            EHartree += dot(density[num_G-1-iq], field)
            for p in range(q_offsets[iq], q_offsets[iq+1]):
                for l in range(N1):
                    for a in range(8):
                        row = state_index[base_G[p], l, a]
                        col = state_index[shifted_G[p], l, a]
                        paramH[row, col] = field[l]
        return EHartree, paramH


    @njit
    def accumulate_fock(source, source_start, target_start, fock, kernel, k_index, g_index):
        center = len(kernel)//2
        for iq in range(num_G):
            start, stop = q_offsets[iq], q_offsets[iq+1]
            for kp in range(len(source)):
                for k in range(len(fock)):
                    dk = center + k_index[source_start+kp] - k_index[target_start+k]
                    for src in range(start, stop):
                        for dst in range(start, stop):
                            q = dk + g_index[src] - g_index[dst]
                            for l0 in range(N1):
                                for l1 in range(N1):
                                    v = kernel[q, l0, l1]
                                    for a in range(8):
                                        for b in range(8):
                                            fock[k, dst, l0, l1, a, b] += (
                                                v*source[kp, src, l0, l1, a, b]/eps_r*Uvalue
                                            )


    @njit
    def unpack_fock(fock, packed):
        paramF = np.zeros((len(fock), nall, nall), dtype=np.complex128)
        EFock = 0.0j
        for iq in range(num_G):
            energy = 0.0j
            for k in range(len(fock)):
                for p in range(q_offsets[iq], q_offsets[iq+1]):
                    r = reverse_pair[p]
                    for l0 in range(N1):
                        for l1 in range(N1):
                            for a in range(8):
                                col = state_index[shifted_G[p], l0, a]
                                for b in range(8):
                                    row = state_index[base_G[p], l1, b]
                                    value = fock[k, p, l0, l1, a, b]
                                    paramF[k, row, col] = value
                                    energy += value*packed[k, r, l1, l0, b, a]
            EFock += energy
        return EFock, paramF


    def distributed_fields(packed, VQ_H, VQ_F):
        density = local_hartree_density(packed)
        comm.Allreduce(MPI.IN_PLACE, density, op=MPI.SUM)
        EHartree, paramH = hartree_from_density(density/num_kpt, VQ_H)

        # Keep local targets fixed. Each source chunk visits every rank once.
        fock = np.zeros_like(packed)
        source = packed
        for step in range(size):
            owner = (rank-step) % size
            accumulate_fock(source, k_starts[owner], k_starts[rank], fock, *VQ_F)
            if step < size-1:
                received = np.empty((k_counts[(owner-1) % size],) + packed.shape[1:], dtype=packed.dtype)
                comm.Sendrecv(source, dest=(rank+1) % size, recvbuf=received, source=(rank-1) % size)
                source = received
                del received
        del source
        EFock, paramF = unpack_fock(fock, packed)
        return EHartree, EFock, paramH, paramF


    def mean_field_mpi(k_subset, paramH0_subset, paramF0_subset, VQ_H, VQ_F, final=False):
        Hk=bare+paramH0_subset+paramF0_subset
        Ek_subset, Vk=eigh(Hk)
        del Hk

        ########################### MPI ###########################
        Ek_gather=comm.gather(Ek_subset, root=0)
        comm.barrier()
        if rank==0:
            Ek=concatenate(Ek_gather)
            Ef=chemical_potential(np.sort(Ek, 1), filling, output=True)
            Ef_CNP=(np.sort(Ek, 1)[:, nhalf].min()+np.sort(Ek, 1)[:, nhalf-1].max())/2.
        else:
            Ef=None
            Ef_CNP=None
        Ef=comm.bcast(Ef, root=0)
        Ef_CNP=comm.bcast(Ef_CNP, root=0)
        ###########################################################
        # occupied states
        Vk*=(expand_dims((heaviside(Ef-Ek_subset, 1.)), 1))
        # if not final:
        #     Vk*=(expand_dims((heaviside(Ef-Ek_subset,1.)),1))
        # else:
        #     Vk*=(expand_dims((heaviside(Ef-Ek_subset,1.)*heaviside(Ek_subset-Ef_CNP,1.)),1))

        Vk=np.ascontiguousarray(Vk)
        Eg0=sum(trace(transpose(conj(Vk), [0, 2, 1])@bare@Vk, axis1=-2, axis2=-1))/num_kpt

        ########################### MPI ###########################
        Eg0_gather=comm.gather(Eg0, root=0)
        if rank==0:
            Eg0=sum(Eg0_gather)
        rho_subset=conj(Vk)@transpose(Vk, [0, 2, 1])
        del Vk
        packed=pack_density(rho_subset)
        del rho_subset
        EHartree, EFock, paramH_subset, paramF_subset=distributed_fields(packed, VQ_H, VQ_F)
        del packed

        paramH_subset=expand_dims(paramH_subset, 0)  # (nall,nall) -> (1,nall,nall)
        paramF_subset/=-num_kpt
        EFock_gather=comm.gather(EFock, root=0)
        comm.barrier()
        if rank==0:
            EFock=sum(EFock_gather)
            EHartree/=2.  # density already averaged over k
            EFock/=-2.*num_kpt**2
            Etot=Eg0+EHartree+EFock  # total energy
        else:
            EHartree=None
            EFock=None
            Eg0=None
            Etot=None

        EHartree=comm.bcast(EHartree, root=0)
        EFock=comm.bcast(EFock, root=0)
        Eg0=comm.bcast(Eg0, root=0)
        Etot=comm.bcast(Etot, root=0)
        comm.barrier()
        ###########################################################
        return Etot, Eg0, EHartree, EFock, paramH_subset, paramF_subset, Ek_subset, Ef

    return VQHatree_mat, build_fock_kernel, mean_field_mpi, k_counts, k_starts
