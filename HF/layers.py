"""Optional RMG layer electrostatics at neutrality. Independent of H0 generation."""
import time
import numpy as np
from numba import njit
from numpy import abs, array, conj, sum, transpose, zeros
from numpy.linalg import eigh, norm
from common.continuum import chemical_potential


def solve(model, Dfield):
    comm, rank = model.comm, model.rank
    N1, nsub, num_G = model.N1, model.nsub, model.num_G
    num_kpt, k_subset, Gvec = model.num_kpt, model.k_subset, model.Gvec
    sigma, eps_r, d0 = model.sigma, model.eps_r, model.d0
    Omega0 = model.space.area
    vF0, gamma0, vf02 = 2.1354*2.46, 0.34, 2.3969
    vperp0 = vF0*0.051/0.80
    ksqr = indStk = 0
    eps0 = 8.854*1e-12*1e-10
    echarge, epsBN = 1.6*1e-19, 4
    Eext = Dfield/epsBN
    filling_Esc = nsub*num_G

    ### onsite potential SC cal. ###
    @njit
    def make_hamk_graphene(kpt, Uonsite):
        hamk=zeros((nsub*num_G, nsub*num_G), 'complex')  # Gvec, layer, sublattice
        for iG in range(0, num_G):
            kx=kpt[0]
            ky=kpt[1]
            kgx=kx+Gvec[iG, 0]
            kgy=ky+Gvec[iG, 1]
            Ut=np.array([[vperp0*(kgx+1.j*kgy), gamma0], [vperp0*(kgx-1.j*kgy), vperp0*(kgx+1.j*kgy)]])
            if indStk==1:
                Ut=transpose(conj(Ut))
            for l1 in range(0, N1):
                # set center gr sheet as the reference for electrostatic potential
                hamk[nsub*iG+l1*2:nsub*iG+2*l1+2, nsub*iG+l1*2:nsub*iG+2*l1+2]+=-vF0*kgx*sigma[1]-vF0*kgy*sigma[2]+Uonsite[
                    l1+1]*sigma[0]+ksqr*(vf02*(+kgx**2-kgy**2)*sigma[1]-vf02*(-2*kgx*kgy)*sigma[2]-(1.232)*(kgx**2+kgy**2)*
                                         sigma[0])
            if N1>1:
                for l1 in range(0, N1-1):
                    hamk[nsub*iG+2*(l1+1):nsub*iG+2*(l1+1)+2, nsub*iG+2*l1:nsub*iG+2*l1+2]+=Ut
                    hamk[nsub*iG+2*l1:nsub*iG+2*l1+2, nsub*iG+2*(l1+1):nsub*iG+2*(l1+1)+2]+=conj(transpose(Ut))
        return hamk


    @njit
    def make_hamkP_graphene(kpt, Uonsite):
        hamk=zeros((nsub*num_G, nsub*num_G), 'complex')
        for iG in range(0, num_G):
            kx=kpt[0]
            ky=kpt[1]
            kgx=kx+Gvec[iG, 0]
            kgy=ky+Gvec[iG, 1]
            Ut=np.array([[vperp0*(-kgx+1.j*kgy), gamma0], [vperp0*(-kgx-1.j*kgy), vperp0*(-kgx+1j*kgy)]])
            if indStk==1:
                Ut=transpose(conj(Ut))
            for l1 in range(0, N1):
                hamk[nsub*iG+l1*2:nsub*iG+2*l1+2, nsub*iG+l1*2:nsub*iG+2*l1+2]+=-vF0*kgx*-sigma[1]-vF0*kgy*sigma[2]+Uonsite[
                    l1+1]*sigma[0]+ksqr*(-vf02*(-kgx**2+kgy**2)*(-sigma[1])-vf02*(2*kgx*kgy)*sigma[2]-(1.232)*(
                            kgx**2+kgy**2)*sigma[0])
            if N1>1:
                for l1 in range(0, N1-1):
                    hamk[nsub*iG+2*(l1+1):nsub*iG+2*(l1+1)+2, nsub*iG+2*l1:nsub*iG+2*l1+2]+=Ut
                    hamk[nsub*iG+2*l1:nsub*iG+2*l1+2, nsub*iG+2*(l1+1):nsub*iG+2*(l1+1)+2]+=conj(transpose(Ut))
        return hamk


    def solve_Ham(Uonsite):
        nk0=zeros((len(k_subset), num_G*nsub, num_G*nsub), 'complex')
        nk0p=zeros((len(k_subset), num_G*nsub, num_G*nsub), 'complex')
        Ek0=zeros((len(k_subset), num_G*nsub), 'float')
        Ek0p=zeros((len(k_subset), num_G*nsub), 'float')
        for nk, kpt in enumerate(k_subset):
            # if rank==0 and ik%10==0:
            #     print(f'{ik+1}/{len(k_subset)}')
            w0, us0=eigh(make_hamk_graphene(kpt, Uonsite))
            w0p, us0p=eigh(make_hamkP_graphene(kpt, Uonsite))
            nk0[nk]=abs(us0)**2
            nk0p[nk]=abs(us0p)**2
            Ek0[nk]=w0
            Ek0p[nk]=w0p

        nk0=nk0.reshape((len(k_subset), num_G, N1, 2, num_G*nsub))
        nk0p=nk0p.reshape((len(k_subset), num_G, N1, 2, num_G*nsub))
        nk0=np.einsum('kGlan->knlGa', nk0.real, optimize='optimal')
        nk0p=np.einsum('kGlan->knlGa', nk0p.real, optimize='optimal')
        nk0=np.ascontiguousarray(nk0)
        nk0p=np.ascontiguousarray(nk0p)
        return Ek0, Ek0p, nk0, nk0p


    @njit
    def get_Uonsite(Ek0, Ek0p, nk0, nk0p, Ef_Esc):
        n0=zeros(N1, 'float')
        n0p=zeros(N1, 'float')
        for nk, kpt in enumerate(k_subset):
            for n in range(num_G*nsub):
                if Ek0[nk, n]<Ef_Esc:
                    for il in range(N1):
                        for iG in range(num_G):
                            for ia in range(2):
                                n0[il]+=nk0[nk, n, il, iG, ia]
                if Ek0p[nk, n]<Ef_Esc:
                    for il in range(N1):
                        for iG in range(num_G):
                            for ia in range(2):
                                n0p[il]+=nk0p[nk, n, il, iG, ia]
        n_bulk=(n0+n0p)/num_kpt  # need to be corrected afterwards
        return n_bulk


    def iteration_Esc(Nmax_Esc=50, convthr_Esc=1e-6):
        nt=eps_r/epsBN*Dfield*eps0/echarge  # 1/A^2
        nb=nt
        ### Initial condition ###
        density=zeros(N1+2, 'float')
        density[0]=nb
        density[-1]=nt
        Efield=zeros(N1+1, 'float')  # E[i] <- E^(i,i+1)
        for i in range(N1+1):
            Efield[i]=Eext  # for density[1-5]
        Uonsite=zeros(N1+1, 'float')  # in eV
        for i in range(1, N1+1):
            Uonsite[i]=Uonsite[i-1]+Efield[i-1]*d0

        density_Nmax=zeros((Nmax_Esc), 'float')  # in eV
        Efield_Nmax=zeros((Nmax_Esc), 'float')  # in eV
        Uonsite_Nmax=zeros((Nmax_Esc), 'float')  # in eV

        for it in range(Nmax_Esc):
            if it==0 and rank==0:
                print('Calculating Uinput')
                print(
                    '----------------------------------------------------------------------------------------------------------')
                print('Niter\tUonsite\t\tdU\t\tdensity\t\tEfield')
                time1=time.time()
            if it==0:
                Uonsitei=Uonsite
            Ek0, Ek0p, nk0, nk0p=solve_Ham(Uonsitei)
            Ek0_KKp=np.concatenate([Ek0, Ek0p], 1)
            comm.barrier()
            ########################### MPI ###########################
            Ek0_KKp_gather=comm.gather(Ek0_KKp, root=0)
            if rank==0:
                Ek0_KKp=np.concatenate(Ek0_KKp_gather)
                Ef_Esc=chemical_potential(np.sort(Ek0_KKp), filling_Esc)
            else:
                Ef_Esc=None
            Ef_Esc=comm.bcast(Ef_Esc, root=0)
            comm.barrier()
            ###########################################################
            n_bulk=get_Uonsite(Ek0, Ek0p, nk0, nk0p, Ef_Esc)
            ########################### MPI ###########################
            n_bulk_gather=comm.gather(n_bulk, root=0)
            if rank==0:
                n_bulk=array(n_bulk_gather)
                n_bulk=sum(n_bulk, 0)
                n_bulk=(n_bulk-num_G*2)*2/Omega0
            else:
                n_bulk=None
            n_bulk=comm.bcast(n_bulk, root=0)
            ###########################################################
            density[1:N1+1]=n_bulk
            for i in range(1, N1+1):
                Efield[i]=Efield[i-1]-density[i]*echarge/(eps0*eps_r)
            for i in range(1, N1+1):
                Uonsite[i]=Uonsite[i-1]+Efield[i-1]*d0
            density_Nmax[it]=norm(density)
            Efield_Nmax[it]=norm(Efield)
            Uonsite_Nmax[it]=norm(Uonsite)
            if it>0 and rank==0:
                print(
                    f'{it:3d}\t{Uonsite_Nmax[it]:13.10f}\t{Uonsite_Nmax[it]-Uonsite_Nmax[it-1]:13.10f}\t{density_Nmax[it]:13.10f}\t{Efield_Nmax[it]:13.10f}')
            if (it>1 and it<Nmax_Esc):
                if (abs(Uonsite_Nmax[it]-Uonsite_Nmax[it-1])<convthr_Esc):
                    if rank==0:
                        print('Niter\tUonsite\t\tdU\t\tdensity\t\tEfield')
                        print('+----------------------------------------------------------------------------------+')
                        print('Convergence is reached!')
                        print('+----------------------------------------------------------------------------------+')
                        time2=time.time()
                        print('The time elapse is ', time2-time1)
                    return Uonsite, density
                if abs(abs(Uonsite_Nmax[it]-Uonsite_Nmax[it-1])-abs(Uonsite_Nmax[it-1]-Uonsite_Nmax[it-2]))<1e-12:
                    if rank==0:
                        print('Niter\tUonsite\t\tdU\t\tdensity\t\tEfield')
                        print('+----------------------------------------------------------------------------------+')
                        print('!!!!!!!!!!!!!')
                        print('Endless loop!')
                        print('!!!!!!!!!!!!!')
                        print('+----------------------------------------------------------------------------------+')
                    break
            if (it==Nmax_Esc-1 and abs(Uonsite_Nmax[it]-Uonsite_Nmax[it-1])>convthr_Esc):
                if rank==0:
                    print('Niter\tUonsite\t\tdU\t\tdensity\t\tEfield')
                    print('+----------------------------------------------------------------------------------+')
                    print('!!!!!!!!!!!!!!!!!!!!!!!!!!!')
                    print('Convergence is NOT reached!')
                    print('!!!!!!!!!!!!!!!!!!!!!!!!!!!')
                    print('delta Uonsite is ', Uonsite_Nmax[it]-Uonsite_Nmax[it-1])
                    print('+----------------------------------------------------------------------------------+')
            if it>0:
                Uonsitei=Uonsite
        raise RuntimeError("Electrostatic iteration did not converge")


    Uonsite, density = iteration_Esc()
    Uinput = Uonsite[1:N1+1] - sum(Uonsite[1:N1+1])/N1
    return Uinput
