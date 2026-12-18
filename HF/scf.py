"""All-band HF · scf · from all_band_HF_distributed.py, Xin Lu & Zhongqing Guo."""
from mpi4py import MPI
from numpy import abs
from numpy import min
from numpy import real
from numpy import zeros
import numpy as np
import time


def solve(model, settings):
    Gvec = model.Gvec
    Ls = model.Ls
    N1 = model.N1
    Uinput = model.Uinput
    bvec = model.bvec
    comm = model.comm
    d0 = model.d0
    filling = model.filling
    k_subset = model.k_subset
    kvec = model.kvec
    nall = model.nall
    nhalf = model.nhalf
    nsub = model.nsub
    num_G = model.num_G
    num_kpt = model.num_kpt
    path = model.path
    rank = model.rank
    sigma = model.sigma

    from common.prepare import write_h0
    if rank == 0:
        write_h0(model)
    comm.barrier()
    from .fields import make_fields
    VQHatree_mat, build_fock_kernel, mean_field_mpi, counts, starts = make_fields(model)
    def iteration_mpi(Nmax, convthr, mixing, paramH0_subset, paramF0_subset):
        # subset_size, num_more=divmod(kvec.shape[0], size)
        # k_subsets=[kvec[i*(subset_size+1):(i+1)*(subset_size+1)] if i<num_more else kvec[i*subset_size+num_more:(
        #           i+1)*subset_size+num_more] for i in range(size)]  # divide kvec into size subsets
        # k_subset=comm.scatter(k_subsets, root=0)

        VQ_H=zeros((num_G, N1, N1), 'complex')
        for iQ in range(num_G):
            VQ_H[iQ]=VQHatree_mat(iQ)
        VQ_F=build_fock_kernel()

        converged = False
        check_delta = np.nan
        Eg=zeros(Nmax, 'float')
        EHartree=zeros(Nmax, 'float')
        EFock=zeros(Nmax, 'float')
        for it in range(Nmax):
            if it==0:
                paramHi_subset=paramH0_subset
                paramFi_subset=paramF0_subset
            time_loop0=time.time()
            Etot, Eg0t, EHartreet, EFockt, paramH_subset, paramF_subset, Ek_subset, Ef=mean_field_mpi(k_subset,
                                                                                                      paramHi_subset,
                                                                                                      paramFi_subset, VQ_H,
                                                                                                      VQ_F)
            time_loop1=time.time()
            if it==0 and rank==0:
                print('Start iteration')
                print('+----------------------------------------------------------------------------------+')
                print('Niter\tEtot\t\tdE\t\tEHartree\tEFock\t\tEkin\t\tTime elapse (min)')
            Eg[it]=real(Etot)
            EHartree[it]=real(EHartreet)
            EFock[it]=real(EFockt)

            if it>0 and rank==0:
                print(
                    f'{it:3d}\t{Eg[it]:13.10f}\t{Eg[it]-Eg[it-1]:13.10f}\t{EHartree[it]:13.10f}\t{EFock[it]:13.10f}\t{Eg[it]-EHartree[it]-EFock[it]:13.10f}\t\t{(time_loop1-time_loop0)/60:.1f}')
            if (it>1 and it<Nmax):
                if (abs(Eg[it]-Eg[it-1])<convthr):
                    if rank==0:
                        print('Niter\tEtot\t\tdE\t\tEHartree\tEFock\t\tEkin\t\tTime elapse (min)')
                        print('+----------------------------------------------------------------------------------+')
                        print('Convergence is reached!')
                        print('+----------------------------------------------------------------------------------+')
                    paramHsave_subset=paramH_subset
                    paramFsave_subset=paramF_subset
                    Etot1, _, EHartree1, EFock1, _, _, _, _=mean_field_mpi(k_subset, paramH_subset, paramF_subset, VQ_H,
                                                                           VQ_F, final=True)

                    check_delta = float(real(Etot1)-Eg[it])
                    if rank==0:
                        print('Test convergence:', check_delta)
                        if abs(check_delta) > convthr:
                            print('Warning: the final field energy check exceeds convthr.')
                    converged = True
                    Etot=Eg[it]
                    EHartreet=EHartree[it]
                    EFockt=EFock[it]
                    break

                if abs(abs(Eg[it]-Eg[it-1])-abs(Eg[it-1]-Eg[it-2]))<1e-12 and abs(Eg[it]-Eg[it-1])>1e-6:
                    if rank==0:
                        print('Niter\tEtot\t\tdE\t\tEHartree\tEFock\t\tEkin')
                        print('+----------------------------------------------------------------------------------+')
                        print('!!!!!!!!!!!!!')
                        print('Endless loop!')
                        print('!!!!!!!!!!!!!')
                        print('+----------------------------------------------------------------------------------+')
                    paramHsave_subset=paramH_subset
                    paramFsave_subset=paramF_subset
                    Etot, _, EHartreet, EFockt, _, _, _, _=mean_field_mpi(k_subset, paramHi_subset, paramFi_subset, VQ_H,
                                                                          VQ_F, final=True)
                    break
            if (it==Nmax-1 and abs(Eg[it]-Eg[it-1])>convthr):
                if rank==0:
                    print('Niter\tEtot\t\tdE\t\tEHartree\tEFock\t\tEkin')
                    print('+----------------------------------------------------------------------------------+')
                    print('!!!!!!!!!!!!!!!!!!!!!!!!!!!')
                    print('Convergence is NOT reached!')
                    print('!!!!!!!!!!!!!!!!!!!!!!!!!!!')
                    print('delta E is ', Eg[it]-Eg[it-1])
                    print('+----------------------------------------------------------------------------------+')
            if 0<it<Nmax-1:
                if it>1:
                    if abs(Eg[it]-Eg[it-1])>1e-4:
                        mixing=.7
                    elif 1e-4>=abs(Eg[it]-Eg[it-1])>5e-5:
                        mixing=.5
                    elif 5e-5>=abs(Eg[it]-Eg[it-1])>1e-5:
                        mixing=.3
                    elif 1e-5>=abs(Eg[it]-Eg[it-1])>5e-6:
                        mixing=.1

                # Current fields are private working buffers. Keep the last output
                # unmixed, as in the original save and convergence check.
                paramHi_subset*=1-mixing
                paramH_subset*=mixing
                paramHi_subset+=paramH_subset
                paramFi_subset*=1-mixing
                paramF_subset*=mixing
                paramFi_subset+=paramF_subset

            if it==Nmax-1:
                paramHsave_subset=paramH_subset
                paramFsave_subset=paramF_subset
            # As before, steps 0 and 1 both use the initial field.
            del paramH_subset, paramF_subset

        return (paramHsave_subset, paramFsave_subset, real(Etot), real(EHartreet), real(EFockt),
                Ek_subset, Ef, converged, it+1, Eg[it]-Eg[it-1], check_delta)


    def init_cond_subset(k_subset, ispin, iv, isub):
        param0_up=zeros((2*num_G*nsub, 2*num_G*nsub), 'complex')
        param0_dn=zeros((2*num_G*nsub, 2*num_G*nsub), 'complex')
        # initscale=0.01
        initscale=10.0
        if ispin==0:
            param0_up+=initscale*(0.1*np.kron(sigma[iv], np.kron(np.identity(num_G*N1), sigma[isub])))
            param0_dn+=initscale*(0.1*np.kron(sigma[iv], np.kron(np.identity(num_G*N1), sigma[isub])))
        if ispin==1:  # spin dn is favored
            param0_up+=initscale*(0.14*np.kron(sigma[iv], np.kron(np.identity(num_G*N1), sigma[isub])))
            param0_dn+=initscale*(0.07*np.kron(sigma[iv], np.kron(np.identity(num_G*N1), sigma[isub])))

        param0_subset=zeros((len(k_subset), nall, nall), 'complex')
        for nk in range(len(k_subset)):
            param0_subset[nk, 0*nhalf:1*nhalf, 0*nhalf:1*nhalf]=param0_up
            param0_subset[nk, 1*nhalf:2*nhalf, 1*nhalf:2*nhalf]=param0_dn
        return param0_subset


    ispin, iv, isub = settings['ispin'], settings['iv'], settings['isub']
    seed = init_cond_subset(k_subset, ispin, iv, isub)
    seed *= 0.5
    H, F, Etot, EH, EX, E, Ef, converged, steps, iteration_delta, check_delta = iteration_mpi(
        settings['Nmax'], settings['convthr'], settings['mixing'], seed[:1].copy(), seed)
    del seed
    energies = comm.gather(E, root=0)
    matrix_type = MPI.DOUBLE_COMPLEX.Create_contiguous(nall*nall)
    matrix_type.Commit()
    recv = None
    if rank == 0:
        full = np.empty((num_kpt, nall, nall), complex)
        recv = [full, counts, starts, matrix_type]
    comm.Gatherv([F, len(k_subset), matrix_type], recv, root=0)
    matrix_type.Free()
    if rank == 0:
        E = np.concatenate(energies)
        if converged and np.count_nonzero(E <= Ef) != round(num_kpt*filling):
            print('Target filling inaccessible at zero temperature. Check degeneracies at Ef.')
            converged = False
    converged = comm.bcast(converged, root=0)
    if rank == 0:
        np.savez(path/'fields.npz', paramH=H[0], paramF=full, Ek=E, Ef=Ef,
                 Etot=Etot, EHartree=EH, EFock=EX, converged=converged,
                 iterations=steps, iteration_delta=iteration_delta, check_delta=check_delta,
                 Uinput=Uinput, kvec=kvec, Gvec=Gvec,
                 bvec=bvec, Ls=Ls, d0=d0, filling=filling)
        del full, recv
    comm.barrier()
    if converged and settings['observables']:
        Ef_pr = model.Ef_pr
        from .observables import make_observables
        spectrum = comm.bcast(E if rank == 0 else None, root=0)
        shifted = np.linspace(min(spectrum[:, nall//2]), min(spectrum[:, nall//2+1]), Ef_pr)
        make_observables(model)(H[0], F, spectrum, Ef, ispin, iv, isub, shifted)
    return converged
