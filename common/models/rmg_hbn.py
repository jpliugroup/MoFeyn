"""RMG/hBN · model · from all_band_HF_distributed.py, Xin Lu & Zhongqing Guo."""
from numpy import abs
from numpy import array
from numpy import conj
from numpy import cos
from numpy import cross
from common.continuum import PlaneWaves, linear_potential, mesh, partition, pauli
from numpy import pi
from numpy import sin
from numpy import sqrt
from numpy import sum
from numpy import transpose
from numpy import zeros
from numpy.linalg import norm
import numpy as np
from .angles import LATTICE


def build_model(cfg, comm, path):

    from types import SimpleNamespace
    rank, size = comm.rank, comm.size
    theta0, nD, num_k1 = cfg['theta'], cfg['nD'], cfg['nk']
    num_k0, num_k1 = mesh(cfg)
    N1, eps_r = cfg['layers'], cfg['eps_r']
    indRG, hBN_type, indmeshC = cfg['rg'], cfg['hbn'], cfg['center']
    top_hBN = int(hBN_type > 0)
    periogauge = 1

    num_kpt=num_k1*num_k0
    num_G=nD**2
    nsub=2*N1
    nall=num_G*nsub*4
    nhalf=num_G*nsub*2
    nquarter=num_G*nsub

    # Given filling #
    filling_CNP=nhalf
    ### Useful notations ###

    # Pauli matrices
    sigma = pauli()

    # C3 C6 rotation
    Rot3=array([[np.cos(2*pi/3), -np.sin(2*pi/3), 0],
                [np.sin(2*pi/3), np.cos(2*pi/3), 0],
                [0, 0, 1]])
    Rot6=array([[np.cos(1*pi/3), -np.sin(1*pi/3), 0],
                [np.sin(1*pi/3), np.cos(1*pi/3), 0],
                [0, 0, 1]])

    # theta rotation
    theta=theta0/180*pi  # rad
    Rot=array([[np.cos(theta), -np.sin(theta), 0],
               [np.sin(theta), np.cos(theta), 0],
               [0, 0, 1]])
    Rotm=array([[np.cos(-theta), -np.sin(-theta), 0],
                [np.sin(-theta), np.cos(-theta), 0],
                [0, 0, 1]])

    ### Latitice set-up ###

    # Gr lattice
    ag=2.46  # angstrom
    ag1=array([ag, 0, 0], float)
    ag2=array([ag/2, ag*sqrt(3)/2, 0], float)
    ag3=array([0, 0, 1], float)  # unit z
    Sg0=(ag**2)*sqrt(3.0)/2
    gg1=2*pi*cross(ag2, ag3)/Sg0
    gg2=2*pi*cross(ag3, ag1)/Sg0
    gg3=gg1+gg2

    # hBN lattice

    # a_{hBN}=2.46*54/53, theta=0.449, Ls=122.509
    # a_{hBN}=2.46*54/53, theta=0.747, Ls=108.956
    # a_{hBN}=2.46*54/53, theta=1.360, Ls=82.188
    # a_{hBN}=2.46*55/54, theta=0.770, Ls=109.156
    # a_{hBN}=2.46*55/54, theta=0.882, Ls=103.655
    # a_{hBN}=2.46*55/54, theta=2.743, Ls=48.427
    # a_{hBN}=2.46*56/55, theta=0.715, Ls=113.252
    # a_{hBN}=2.46*56/55, theta=0.968, Ls=100.495
    # a_{hBN}=2.46*56/55, theta=1.005, Ls=98.713

    ab = LATTICE[theta0]
    ab1=np.dot(Rot, array([ab, 0, 0], float))
    ab2=np.dot(Rot, array([ab/2, ab*sqrt(3)/2, 0], float))
    ab3=array([0, 0, 1], float)
    Sb0=(ab**2)*sqrt(3.0)/2
    gb1=2*pi*cross(ab2, ab3)/Sb0
    gb2=2*pi*cross(ab3, ab1)/Sb0
    gb3=gb1+gb2

    # Moire lattice
    deltg1=gg1-gb1
    deltg2=np.dot(Rot3, deltg1)
    Sd0=(norm(deltg1)**2)*sqrt(3.0)/2
    delt1=2*pi*cross(deltg2, ab3)/Sd0
    delt2=2*pi*cross(ab3, deltg1)/Sd0
    # Non rot.
    L1=delt1[0:2]
    L2=delt2[0:2]
    G1=deltg1[0:2]
    G2=deltg2[0:2]
    Ls=norm(delt1)
    # Rot.
    # L1=np.array([Ls,0])
    # L2=np.array([Ls/2,Ls*sqrt(3)/2])
    # G2=np.array([0,4*pi/(sqrt(3)*Ls)])
    # G1=np.array([2*pi/Ls,-2*pi/(sqrt(3)*Ls)])


    bvec=np.array([G1, G2])

    space = PlaneWaves(cfg, bvec, Ls)
    Omega0 = space.area
    # # Commensuration (for check)
    # numdg1=(delt1[0]-delt1[1]/sqrt(3))/ag
    # numdg2=delt1[1]*2/sqrt(3)/ag
    # d1=np.dot(Rotm,delt1)
    # d2=np.dot(Rotm,delt2)
    # numdb1=(d1[0]-d1[1]/sqrt(3))/ab
    # numdb2=d1[1]*2/sqrt(3)/ab
    # gf1=round(numdg1)*ag1+round(numdg2)*ag2
    # bf1=round(numdb1)*ab1+round(numdb2)*ab2
    # Ls_com=norm(gf1)


    # Constants
    muB=5.7883818012*10**(-5)
    d0 = space.d0
    Qz=2*pi/(2*d0)
    vF0=2.1354*2.46  # 5.253084
    gamma0=0.34
    vperp0=vF0*0.051/0.80
    Ef_pr=100  ## devide the energy into 100 pcs
    ### Moire potential: Ud-induced change is neglected for now ###

    # RG

    alpha=2.74/eps_r  # alpha_0=e^2 / (4*pi*epsilon_0 * hbar * vF0) all in SI units

    # Ec/Ec'=Gvec_gr / (G_moire*ncut)=Ls/(ag*ncut)
    ncutRG=(nD+1)//2
    if indRG==1:
        vF=vF0*(1+alpha/4*np.log(Ls/(ag*ncutRG)))
        gamma=gamma0*(1+alpha/4*np.log(Ls/(ag*ncutRG)))
        vperp=vperp0
    else:
        vF=vF0
        gamma=gamma0
        vperp=vperp0


    def moire_potential(xipara):
        # Decomposed version
        V0r=0.0289
        V1r=0.0210
        if xipara==0:
            phir=-0.29
        elif xipara==1:
            phir=2.385952653589793  #
        Veff=-1/2*V1r*np.array([[np.exp(1j*(phir+2*pi/3)), 0], [0, np.exp(1j*(phir+2*pi/3))]])
        Meff=-1j*V1r*sqrt(3)/2*np.array([[np.exp(1j*(phir+2*pi/3)), 0], [0, -np.exp(1j*(phir+2*pi/3))]])
        Aeff1=V1r*np.array([cos(4*pi/3), sin(4*pi/3)])*np.exp(1j*(phir+2*pi/3))
        Aeff2=V1r*np.array([cos(6*pi/3), sin(6*pi/3)])*np.exp(1j*(phir+2*pi/3))
        Aeff3=V1r*np.array([cos(8*pi/3), sin(8*pi/3)])*np.exp(1j*(phir+2*pi/3))

        if indRG==1:
            Aeff1=Aeff1*(1+alpha/4*np.log(Ls/(ag*ncutRG)))
            Aeff2=Aeff2*(1+alpha/4*np.log(Ls/(ag*ncutRG)))
            Aeff3=Aeff3*(1+alpha/4*np.log(Ls/(ag*ncutRG)))
            Meff=Meff*(1+alpha/4*np.log(Ls/(ag*ncutRG)))**2

        Uk=zeros((4, 2, 2), complex)
        Ukp=zeros((4, 2, 2), complex)
        Uk[0]=V0r*sigma[0]
        Uk[1]=Veff+Meff+Aeff1[0]*sigma[1]+Aeff1[1]*sigma[2]
        Uk[2]=Veff+Meff+Aeff2[0]*sigma[1]+Aeff2[1]*sigma[2]
        Uk[3]=Veff+Meff+Aeff3[0]*sigma[1]+Aeff3[1]*sigma[2]
        Ukp[0]=V0r*sigma[0]
        Ukp[1]=conj(Veff+Meff+Aeff1[0]*(sigma[1])+Aeff1[1]*sigma[2])
        Ukp[2]=conj(Veff+Meff+Aeff2[0]*(sigma[1])+Aeff2[1]*sigma[2])
        Ukp[3]=conj(Veff+Meff+Aeff3[0]*(sigma[1])+Aeff3[1]*sigma[2])
        return Uk, Ukp


    if hBN_type==1:
        Uk, Ukp=moire_potential(0)
        Uk_top, Ukp_top=moire_potential(0)
    elif hBN_type==2:
        Uk, Ukp=moire_potential(0)
        Uk_top, Ukp_top=moire_potential(1)
    elif hBN_type==3:
        Uk, Ukp=moire_potential(1)
        Uk_top, Ukp_top=moire_potential(0)
    elif hBN_type==4:
        Uk, Ukp=moire_potential(1)
        Uk_top, Ukp_top=moire_potential(1)
    elif hBN_type==0:
        Uk, Ukp=moire_potential(0)
        Uk_top, Ukp_top=moire_potential(0)
    elif hBN_type==-1:
        Uk, Ukp=moire_potential(1)
        Uk_top, Ukp_top=moire_potential(1)


    Gvec, kvec = space.Gvec, space.kvec
    kind_subsets = partition(num_kpt, size)
    k_subset = kvec[kind_subsets[rank]]

    #only for plot band
    kvec_plot=zeros((num_kpt, 2), 'float')
    for ik0 in range(0, num_k0):
        for ik1 in range(0, num_k1):
            kvec_plot[ik0*num_k1+ik1, 0:2]=(ik0)*bvec[0, 0:2]/num_k0+(ik1)*bvec[1, 0:2]/num_k1

    def make_hamk(kvec, Uonsite):
        ham_ksub=zeros((kvec.shape[0], nsub*num_G, nsub*num_G), 'complex')  # Gvec, layer, sublattice
        for nk, kpt in enumerate(kvec):
            kx=kpt[0]
            ky=kpt[1]
            hamk=zeros((nsub*num_G, nsub*num_G), 'complex')
            for iG in range(0, num_G):
                i0=iG//nD
                i1=iG-i0*nD
                kgx=kx+Gvec[iG, 0]
                kgy=ky+Gvec[iG, 1]
                Ut=np.array([[vperp*(kgx+1.j*kgy), gamma], [vperp*(kgx-1.j*kgy), vperp*(kgx+1.j*kgy)]])
                for l1 in range(0, N1):
                    # set center gr sheet as the reference for electrostatic potential
                    hamk[nsub*iG+l1*2:nsub*iG+2*l1+2, nsub*iG+l1*2:nsub*iG+2*l1+2]+=-vF*kgx*sigma[1]-vF*kgy*sigma[2]+ \
                                                                                    Uonsite[l1]*sigma[0]
                if N1>1:
                    for l1 in range(0, N1-1):
                        hamk[nsub*iG+2*(l1+1):nsub*iG+2*(l1+1)+2, nsub*iG+2*l1:nsub*iG+2*l1+2]+=Ut
                        hamk[nsub*iG+2*l1:nsub*iG+2*l1+2, nsub*iG+2*(l1+1):nsub*iG+2*(l1+1)+2]+=conj(transpose(Ut))

                # layer 0
                jG0=iG
                hamk[nsub*jG0:nsub*jG0+2, nsub*iG:nsub*iG+2]+=Uk[0]
                if i0<(nD-1):
                    jG1=(i0+1)*nD+i1
                    hamk[nsub*jG1:nsub*jG1+2, nsub*iG:nsub*iG+2]+=Uk[1]  # jG1>>iG
                    hamk[nsub*iG:nsub*iG+2, nsub*jG1:nsub*jG1+2]+=conj(transpose(Uk[1]))
                if i1<(nD-1):  # G1
                    jG1=i0*nD+i1+1
                    # twist
                    hamk[nsub*jG1:nsub*jG1+2, nsub*iG:nsub*iG+2]+=Uk[2]  # jG1>>iG
                    hamk[nsub*iG:nsub*iG+2, nsub*jG1:nsub*jG1+2]+=conj(transpose(Uk[2]))

                if i0>0 and i1>0:  # G3=G1+G2
                    jG2=(i0-1)*nD+i1-1
                    # twist
                    hamk[nsub*jG2:nsub*jG2+2, nsub*iG:nsub*iG+2]+=Uk[3]  # jG2>>iG
                    hamk[nsub*iG:nsub*iG+2, nsub*jG2:nsub*jG2+2]+=conj(transpose(Uk[3]))
                iG=jG0

                if top_hBN==1:
                    # layer 4
                    jG0=iG
                    hamk[nsub*jG0+(N1-1)*2:nsub*jG0+(N1-1)*2+2, nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2]+=Uk_top[0]
                    if i0<(nD-1):
                        jG1=(i0+1)*nD+i1
                        hamk[nsub*jG1+(N1-1)*2:nsub*jG1+(N1-1)*2+2, nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2]+=Uk_top[
                            1]  # jG1>>iG
                        hamk[nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2, nsub*jG1+(N1-1)*2:nsub*jG1+(N1-1)*2+2]+=conj(
                            transpose(Uk_top[1]))
                    if i1<(nD-1):  # G1
                        jG1=i0*nD+i1+1
                        # twist
                        hamk[nsub*jG1+(N1-1)*2:nsub*jG1+(N1-1)*2+2, nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2]+=Uk_top[
                            2]  # jG1>>iG
                        hamk[nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2, nsub*jG1+(N1-1)*2:nsub*jG1+(N1-1)*2+2]+=conj(
                            transpose(Uk_top[2]))
                    if i0>0 and i1>0:  # G3=G1+G2
                        jG2=(i0-1)*nD+i1-1
                        # twist
                        hamk[nsub*jG2+(N1-1)*2:nsub*jG2+(N1-1)*2+2, nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2]+=Uk_top[
                            3]  # jG2>>iG
                        hamk[nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2, nsub*jG2+(N1-1)*2:nsub*jG2+(N1-1)*2+2]+=conj(
                            transpose(Uk_top[3]))
                    iG=jG0
            ham_ksub[nk]=hamk
        return ham_ksub


    def make_hamkP(kvec, Uonsite):
        ham_ksub=zeros((kvec.shape[0], nsub*num_G, nsub*num_G), 'complex')  # Gvec, layer, sublattice
        for nk, kpt in enumerate(kvec):
            kx=kpt[0]
            ky=kpt[1]
            hamk=zeros((nsub*num_G, nsub*num_G), 'complex')
            for iG in range(0, num_G):
                i0=iG//nD
                i1=iG-i0*nD
                kgx=kx+Gvec[iG, 0]
                kgy=ky+Gvec[iG, 1]
                Ut=np.array([[vperp*(-kgx+1.j*kgy), gamma], [vperp*(-kgx-1.j*kgy), vperp*(-kgx+1j*kgy)]])
                for l1 in range(0, N1):
                    hamk[nsub*iG+l1*2:nsub*iG+2*l1+2, nsub*iG+l1*2:nsub*iG+2*l1+2]+=-vF*kgx*-sigma[1]-vF*kgy*sigma[2]+ \
                                                                                    Uonsite[l1]*sigma[0]
                if N1>1:
                    for l1 in range(0, N1-1):
                        hamk[nsub*iG+2*(l1+1):nsub*iG+2*(l1+1)+2, nsub*iG+2*l1:nsub*iG+2*l1+2]+=Ut
                        hamk[nsub*iG+2*l1:nsub*iG+2*l1+2, nsub*iG+2*(l1+1):nsub*iG+2*(l1+1)+2]+=conj(transpose(Ut))

                # layer 0
                jG0=iG
                hamk[nsub*jG0:nsub*jG0+2, nsub*iG:nsub*iG+2]+=Ukp[0]
                if i0>0:
                    jG1=(i0-1)*nD+i1
                    hamk[nsub*jG1:nsub*jG1+2, nsub*iG:nsub*iG+2]+=Ukp[1]  # jG1>>iG
                    hamk[nsub*iG:nsub*iG+2, nsub*jG1:nsub*jG1+2]+=conj(transpose(Ukp[1]))
                if i1>0:  # G1
                    jG1=i0*nD+i1-1
                    # twist
                    hamk[nsub*jG1:nsub*jG1+2, nsub*iG:nsub*iG+2]+=Ukp[2]  # jG1>>iG
                    hamk[nsub*iG:nsub*iG+2, nsub*jG1:nsub*jG1+2]+=conj(transpose(Ukp[2]))

                if i0<(nD-1) and i1<(nD-1):  # G6=G1+G2
                    jG2=(i0+1)*nD+i1+1
                    # twist
                    hamk[nsub*jG2:nsub*jG2+2, nsub*iG:nsub*iG+2]+=Ukp[3]  # jG2>>iG
                    hamk[nsub*iG:nsub*iG+2, nsub*jG2:nsub*jG2+2]+=conj(transpose(Ukp[3]))

                if top_hBN==1:
                    # layer 4
                    jG0=iG
                    hamk[nsub*jG0+(N1-1)*2:nsub*jG0+(N1-1)*2+2, nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2]+=Ukp_top[0]
                    if i0>0:
                        jG1=(i0-1)*nD+i1
                        hamk[nsub*jG1+(N1-1)*2:nsub*jG1+(N1-1)*2+2, nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2]+=Ukp_top[
                            1]  # jG1>>iG
                        hamk[nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2, nsub*jG1+(N1-1)*2:nsub*jG1+(N1-1)*2+2]+=conj(
                            transpose(Ukp_top[1]))
                    if i1>0:  # G1
                        jG1=i0*nD+i1-1
                        # twist
                        hamk[nsub*jG1+(N1-1)*2:nsub*jG1+(N1-1)*2+2, nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2]+=Ukp_top[
                            2]  # jG1>>iG
                        hamk[nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2, nsub*jG1+(N1-1)*2:nsub*jG1+(N1-1)*2+2]+=conj(
                            transpose(Ukp_top[2]))

                    if i0<(nD-1) and i1<(nD-1):  # G6=G1+G2
                        jG2=(i0+1)*nD+i1+1
                        # twist
                        hamk[nsub*jG2+(N1-1)*2:nsub*jG2+(N1-1)*2+2, nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2]+=Ukp_top[
                            3]  # jG2>>iG
                        hamk[nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2, nsub*jG2+(N1-1)*2:nsub*jG2+(N1-1)*2+2]+=conj(
                            transpose(Ukp_top[3]))
            ham_ksub[nk]=hamk
        return ham_ksub


    def make_hamk_all(kvec, Uonsite):
        HupK=make_hamk(kvec, Uonsite)
        HupKp=make_hamkP(kvec, Uonsite)
        HdnK=make_hamk(kvec, Uonsite)
        HdnKp=make_hamkP(kvec, Uonsite)
        Ham=zeros((kvec.shape[0], nall, nall), 'complex')
        Ham[:, 0*nquarter:1*nquarter, 0*nquarter:1*nquarter]=HupK
        Ham[:, 1*nquarter:2*nquarter, 1*nquarter:2*nquarter]=HupKp
        Ham[:, 2*nquarter:3*nquarter, 2*nquarter:3*nquarter]=HdnK
        Ham[:, 3*nquarter:4*nquarter, 3*nquarter:4*nquarter]=HdnKp
        return Ham


    ############################


    ### Coulomb Interaction matrix ###

    return SimpleNamespace(
        Dfield=0.,
        Ef_pr=Ef_pr,
        G1=G1,
        G2=G2,
        Gvec=Gvec,
        L1=L1,
        L2=L2,
        Ls=Ls,
        N1=N1,
        Omega0=Omega0,
        Uinput=linear_potential(cfg),
        bvec=bvec,
        comm=comm,
        d0=d0,
        eps_r=eps_r,
        space=space,
        filling=float(space.filling),
        filling_CNP=filling_CNP,
        hBN_type=hBN_type,
        indRG=indRG,
        k_subset=k_subset,
        kind_subsets=kind_subsets,
        kvec=kvec,
        kvec_plot=kvec_plot,
        make_hamk_all=make_hamk_all,
        nD=nD,
        nall=nall,
        nhalf=nhalf,
        nsub=nsub,
        num_G=num_G,
        num_k0=num_k0,
        num_k1=num_k1,
        num_kpt=num_kpt,
        path=path,
        periogauge=periogauge,
        rank=rank,
        sigma=sigma,
        size=size,
        theta0=theta0,
        vF=vF,
        vperp=vperp,
    )
