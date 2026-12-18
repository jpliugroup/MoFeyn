"""Compatibility only. RnG standalone lattice and field reconstruction by Guo, Lu and Yang."""
import numpy as np
from numpy import zeros, cross, transpose, conj, abs, pi, sqrt, sin, cos
from numpy.linalg import norm
from common.continuum import PlaneWaves


def reconstruct(cfg, direct):
    theta0, nD = float(cfg['theta0']), int(cfg['nD'])
    N1, eps_r = int(cfg['N1']), float(cfg['eps_r'])
    num_G = nD**2
    nsub = 2*N1
    nquarter = num_G*nsub
    nall = 4*nquarter
    if not direct:
        indRG = int(cfg['indRG'])
        hBN_type = int(cfg['hBN_type'])
        top_hBN = int(hBN_type > 0)
    ### Useful notations ###

    # Pauli matrices
    sigma=zeros((4,2,2),'complex')
    sigma[0]=np.array([[1,0],[0,1]])
    sigma[1]=np.array([[0,1],[1,0]])
    sigma[2]=np.array([[0,-1j],[1j,0]])
    sigma[3]=np.array([[1,0],[0,-1]])

    # C3 C6 rotation
    Rot3=np.array([[np.cos(2*pi/3),-np.sin(2*pi/3),0],
            [np.sin(2*pi/3),np.cos(2*pi/3),0],
            [0,0,1]])
    Rot6=np.array([[np.cos(1*pi/3),-np.sin(1*pi/3),0],
            [np.sin(1*pi/3),np.cos(1*pi/3),0],
            [0,0,1]])

    # theta rotation
    theta=theta0/180*pi #rad
    Rot=np.array([[np.cos(theta),-np.sin(theta),0],
                [np.sin(theta),np.cos(theta),0],
                [0,0,1]])
    Rotm=np.array([[np.cos(-theta),-np.sin(-theta),0],
                    [np.sin(-theta),np.cos(-theta),0],
                    [0,0,1]])

    ### Latitice set-up ###

    # Gr lattice
    ag=2.46 #angstrom
    ag1=np.array([ag,0,0],float)
    ag2=np.array([ag/2,ag*sqrt(3)/2,0],float)
    ag3=np.array([0,0,1],float) # unit z
    Sg0=(ag**2)*sqrt(3.0)/2
    gg1=2*pi*cross(ag2,ag3)/Sg0
    gg2=2*pi*cross(ag3,ag1)/Sg0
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

    if abs(theta0-0.165)<1e-12:#Fan:可以写成valid_theta0 = [0.165, 0.363······]     if any(abs(theta0 - t) < 1e-12 for t in valid_theta0):
        ab=2.46*59/58
    elif abs(theta0-0.363)<1e-12:
        ab=2.46*59/58
    elif abs(theta0-0.433)<1e-12:
        ab=2.46*59/58
    elif abs(theta0-0.523)<1e-12:
        ab=2.46*59/58
    elif abs(theta0-0.600)<1e-12:
        ab=2.46*59/58
    elif abs(theta0-0.639)<1e-12:
        ab=2.46*59/58
    elif abs(theta0-0.707)<1e-12:
        ab=2.46*59/58

    elif abs(theta0-0.357)<1e-12:
        ab=2.46*64/63
    elif abs(theta0-0.403)<1e-12:
        ab=2.46*65/64
    elif abs(theta0-0.465)<1e-12:
        ab=2.46*67/66
    elif abs(theta0-0.508)<1e-12:
        ab=2.46*69/68
    elif abs(theta0-0.552)<1e-12:
        ab=2.46*70/69
    elif abs(theta0-0.604)<1e-12:
        ab=2.46*74/73
    elif abs(theta0-0.613)<1e-12:
        ab=2.46*75/74
    elif abs(theta0-0.621)<1e-12:
        ab=2.46*78/77
    elif abs(theta0-0.646)<1e-12:
        ab=2.46*79/78
    elif abs(theta0-0.665)<1e-12:
        ab=2.46*82/81
    elif abs(theta0-0.682)<1e-12:
        ab=2.46*82/81
    elif abs(theta0-0.699)<1e-12:
        ab=2.46*82/81
    elif abs(theta0-0.746)<1e-12:
        ab=2.46*90/89
    elif abs(theta0-0.751)<1e-12:
        ab=2.46*92/91
    elif abs(theta0-0.773)<1e-12:
        ab=2.46*95/94

    # theta_list=array([0.165,0.159,0.349,0.357,0.403,0.465,0.508,0.552,0.604,0.613,0.621,0.646,0.665,0.682,0.699,0.746,0.751,0.773])

    # 14.0nm
    elif abs(theta0-0.356)<1e-12:
        ab=2.46*61/60
    elif abs(theta0-0.478)<1e-12:
        ab=2.46*65/64
    elif abs(theta0-0.524)<1e-12:
        ab=2.46*67/66
    elif abs(theta0-0.611)<1e-12:
        ab=2.46*71/70
    elif abs(theta0-0.624)<1e-12:
        ab=2.46*72/71
    elif abs(theta0-0.688)<1e-12:
        ab=2.46*77/76
    elif abs(theta0-0.734)<1e-12:
        ab=2.46*82/81
    elif abs(theta0-0.742)<1e-12:
        ab=2.46*84/83
    # 13.5nm
    elif abs(theta0-0.202)<1e-12:
        ab=2.46*56/55
    elif abs(theta0-0.355)<1e-12:
        ab=2.46*58/57
    elif abs(theta0-0.573)<1e-12:
        ab=2.46*65/64
    elif abs(theta0-0.591)<1e-12:
        ab=2.46*66/65
    elif abs(theta0-0.635)<1e-12:
        ab=2.46*69/68
    elif abs(theta0-0.647)<1e-12:
        ab=2.46*70/69
    elif abs(theta0-0.679)<1e-12:
        ab=2.46*71/70
    # 0.356 0.478 0.524 0.611 0.624 0.688 0.734 0.742 0.202 0.355 0.573 0.591 0.635 0.647 0.679

    elif abs(theta0-0.186)<1e-12:
        ab=2.46*58/57
    elif abs(theta0-0.159)<1e-12:
        ab=2.46*60/59
    elif abs(theta0-0.349)<1e-12:
        ab=2.46*60/59
    elif abs(theta0-0.201)<1e-12:
        ab=2.46*56/55
    elif abs(theta0-0.236)<1e-12:
        ab=2.46*54/53
    elif abs(theta0-0.344)<1e-12:
        ab=2.46*54/53
    elif abs(theta0-0.353)<1e-12:
        ab=2.46*55/54
    elif abs(theta0-0.449)<1e-12:
        ab=2.46*54/53
    elif abs(theta0-0.747)<1e-12:
        ab=2.46*54/53
    elif abs(theta0-1.360)<1e-12:
        ab=2.46*54/53
    elif abs(theta0-1.676)<1e-12:
        ab=2.46*54/53
    elif abs(theta0-2.102)<1e-12:
        ab=2.46*54/53
    elif abs(theta0-0.770)<1e-12:
        ab=2.46*55/54
    elif abs(theta0-0.882)<1e-12:
        ab=2.46*55/54
    elif abs(theta0-2.743)<1e-12:
        ab=2.46*55/54
    elif abs(theta0-0.715)<1e-12:
        ab=2.46*56/55
    elif abs(theta0-0.968)<1e-12:
        ab=2.46*56/55
    elif abs(theta0-1.005)<1e-12:
        ab=2.46*56/55
    elif abs(theta0-1.080)<1e-12:
        ab=2.46*56/55
    elif abs(theta0-1.622)<1e-12:
        ab=2.46*56/55
    elif abs(theta0-2.016)<1e-12:
        ab=2.46*56/55
    else:
        raise ValueError(f'Unsupported theta0: {theta0}')
    # ab=2.46*55/54 #2.504 #angstrom
    ab1=np.dot(Rot,np.array([ab,0,0],float))
    ab2=np.dot(Rot,np.array([ab/2,ab*sqrt(3)/2,0],float))
    ab3=np.array([0,0,1],float)
    Sb0=(ab**2)*sqrt(3.0)/2
    gb1=2*pi*cross(ab2,ab3)/Sb0
    gb2=2*pi*cross(ab3,ab1)/Sb0
    gb3=gb1+gb2

    # Moire lattice
    deltg1=gg1-gb1
    deltg2=np.dot(Rot3,deltg1)
    Sd0=(norm(deltg1)**2)*sqrt(3.0)/2
    delt1=2*pi*cross(deltg2,ab3)/Sd0
    delt2=2*pi*cross(ab3,deltg1)/Sd0
    L1=delt1[0:2]
    L2=delt2[0:2]
    G1=deltg1[0:2]
    G2=deltg2[0:2]
    Ls=norm(delt1)

    bvec=np.array([G1,G2])
    bvec0=G1
    bvec1=G2

    Omega0=(Ls**2)*sqrt(3.0)/2.0

    # Constants
    muB=5.7883818012*10**(-5)
    d0=3.35
    Qz=2*pi/(2*d0)
    vF0=2.1354*2.46#5.253084
    gamma0=0.34
    vperp0=vF0*0.051/0.80
    vf02= 2.3969


    if not direct:
        ### Moire potential: Ud-induced change is neglected for now ###

        # RG

        alpha=2.74/eps_r # alpha_0=e^2 / (4*pi*epsilon_0 * hbar * vF0) all in SI units

        # Ec/Ec'=Gvec_gr / (G_moire*ncut)=Ls/(ag*ncut)
        ncutRG=(nD+1)//2
        if indRG == 1:
            vF= vF0 * (1 + alpha/4 * np.log(Ls/(ag*ncutRG) ))
            gamma=gamma0 * (1 + alpha/4 * np.log(Ls/(ag*ncutRG) ))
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
                phir=2.385952653589793#
            Veff=-1/2*V1r*np.array([[np.exp(1j*(phir+2*pi/3)),0],[0,np.exp(1j*(phir+2*pi/3))]])
            Meff=-1j*V1r*sqrt(3)/2*np.array([[np.exp(1j*(phir+2*pi/3)),0],[0,-np.exp(1j*(phir+2*pi/3))]])
            Aeff1=V1r*np.array([cos(4*pi/3),sin(4*pi/3)])*np.exp(1j*(phir+2*pi/3))
            Aeff2=V1r*np.array([cos(6*pi/3),sin(6*pi/3)])*np.exp(1j*(phir+2*pi/3))
            Aeff3=V1r*np.array([cos(8*pi/3),sin(8*pi/3)])*np.exp(1j*(phir+2*pi/3))


            if indRG == 1:
                Aeff1=Aeff1 * (1 + alpha/4 * np.log(Ls/(ag*ncutRG) ))
                Aeff2=Aeff2 * (1 + alpha/4 * np.log(Ls/(ag*ncutRG) ))
                Aeff3=Aeff3 * (1 + alpha/4 * np.log(Ls/(ag*ncutRG) ))
                Meff=Meff * (1 + alpha/4 * np.log(Ls/(ag*ncutRG) ))**2

            Uk=zeros((4,2,2),complex)
            Ukp=zeros((4,2,2),complex)
            Uk[0]=V0r*sigma[0]
            Uk[1]=Veff+Meff+Aeff1[0]*sigma[1]+Aeff1[1]*sigma[2]
            Uk[2]=Veff+Meff+Aeff2[0]*sigma[1]+Aeff2[1]*sigma[2]
            Uk[3]=Veff+Meff+Aeff3[0]*sigma[1]+Aeff3[1]*sigma[2]
            Ukp[0]=V0r*sigma[0]
            Ukp[1]=conj(Veff+Meff+Aeff1[0]*(sigma[1])+Aeff1[1]*sigma[2])
            Ukp[2]=conj(Veff+Meff+Aeff2[0]*(sigma[1])+Aeff2[1]*sigma[2])
            Ukp[3]=conj(Veff+Meff+Aeff3[0]*(sigma[1])+Aeff3[1]*sigma[2])
            return Uk,Ukp

        if hBN_type==1:
            Uk,Ukp=moire_potential(0)
            Uk_top,Ukp_top=moire_potential(0)
        elif hBN_type==2:
            Uk,Ukp=moire_potential(0)
            Uk_top,Ukp_top=moire_potential(1)
        elif hBN_type==3:
            Uk,Ukp=moire_potential(1)
            Uk_top,Ukp_top=moire_potential(0)
        elif hBN_type==4:
            Uk,Ukp=moire_potential(1)
            Uk_top,Ukp_top=moire_potential(1)
        elif hBN_type==0:
            Uk,Ukp=moire_potential(0)
            Uk_top,Ukp_top=moire_potential(0)
        elif hBN_type==-1:
            Uk,Ukp=moire_potential(1)
            Uk_top,Ukp_top=moire_potential(1)



    m = dict(nk=int(cfg['num_k1']), nD=nD, layers=N1, center=int(cfg.get('indmeshC',0)),
             eps_r=eps_r, nu=cfg.get('nu',1.))
    space = PlaneWaves(m,bvec,Ls)
    if direct:
        return space, None
    Gvec = space.Gvec
    ### Ham. for HF ###
    # We consider spin and valley simultaneously here.
    # @njit # commented out to save memory?
    def make_hamk(kvec,Uonsite):
        ham_ksub=zeros((kvec.shape[0],nsub*num_G,nsub*num_G),'complex')   # Gvec, layer, sublattice
        for nk,kpt in enumerate(kvec):
            kx=kpt[0]
            ky=kpt[1]
            hamk=zeros((nsub*num_G,nsub*num_G),'complex')
            for iG in range(0,num_G):
                i0=iG//nD
                i1=iG-i0*nD
                kgx=kx+Gvec[iG,0]
                kgy=ky+Gvec[iG,1]
                Ut=np.array([[vperp*(kgx+1.j*kgy),gamma],[vperp*(kgx-1.j*kgy),vperp*(kgx+1.j*kgy)]])
                for l1 in range(0,N1):
                    # set center gr sheet as the reference for electrostatic potential
                    hamk[nsub*iG+l1*2:nsub*iG+2*l1+2,nsub*iG+l1*2:nsub*iG+2*l1+2]+= -vF*kgx*sigma[1]-vF*kgy*sigma[2]+Uonsite[l1]*sigma[0]
                if N1>1:
                    for l1 in range(0,N1-1):
                        hamk[nsub*iG+2*(l1+1):nsub*iG+2*(l1+1)+2,nsub*iG+2*l1:nsub*iG+2*l1+2]+=Ut
                        hamk[nsub*iG+2*l1:nsub*iG+2*l1+2,nsub*iG+2*(l1+1):nsub*iG+2*(l1+1)+2]+=conj(transpose(Ut))

                # layer 0
                jG0=iG
                hamk[nsub*jG0:nsub*jG0+2,nsub*iG:nsub*iG+2]+=Uk[0]
                if i0<(nD-1):
                    jG1=(i0+1)*nD+i1
                    hamk[nsub*jG1:nsub*jG1+2,nsub*iG:nsub*iG+2]+=Uk[1]    #jG1>>iG
                    hamk[nsub*iG:nsub*iG+2,nsub*jG1:nsub*jG1+2]+=conj(transpose(Uk[1]))
                if i1<(nD-1):   #G1
                    jG1=i0*nD + i1 + 1
                    #twist
                    hamk[nsub*jG1:nsub*jG1+2,nsub*iG:nsub*iG+2]+=Uk[2]     #jG1>>iG
                    hamk[nsub*iG:nsub*iG+2,nsub*jG1:nsub*jG1+2]+=conj(transpose(Uk[2]))

                if i0>0 and i1>0:        #G3=G1+G2
                    jG2=(i0-1)*nD+i1 -1
                    #twist
                    hamk[nsub*jG2:nsub*jG2+2,nsub*iG:nsub*iG+2]+=Uk[3]      #jG2>>iG
                    hamk[nsub*iG:nsub*iG+2,nsub*jG2:nsub*jG2+2]+=conj(transpose(Uk[3]))
                iG=jG0

                if top_hBN==1:
                    # layer 4
                    jG0=iG
                    hamk[nsub*jG0+(N1-1)*2:nsub*jG0+(N1-1)*2+2,nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2]+=Uk_top[0]
                    if i0<(nD-1):
                        jG1=(i0+1)*nD+i1
                        hamk[nsub*jG1+(N1-1)*2:nsub*jG1+(N1-1)*2+2,nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2]+=Uk_top[1]    #jG1>>iG
                        hamk[nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2,nsub*jG1+(N1-1)*2:nsub*jG1+(N1-1)*2+2]+=conj(transpose(Uk_top[1]))
                    if i1<(nD-1):   #G1
                        jG1=i0*nD + i1 + 1
                        #twist
                        hamk[nsub*jG1+(N1-1)*2:nsub*jG1+(N1-1)*2+2,nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2]+=Uk_top[2]     #jG1>>iG
                        hamk[nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2,nsub*jG1+(N1-1)*2:nsub*jG1+(N1-1)*2+2]+=conj(transpose(Uk_top[2]))
                    if i0>0 and i1>0:        #G3=G1+G2
                        jG2=(i0-1)*nD+i1 -1
                        #twist
                        hamk[nsub*jG2+(N1-1)*2:nsub*jG2+(N1-1)*2+2,nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2]+=Uk_top[3]      #jG2>>iG
                        hamk[nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2,nsub*jG2+(N1-1)*2:nsub*jG2+(N1-1)*2+2]+=conj(transpose(Uk_top[3]))
                    iG=jG0
            ham_ksub[nk]=hamk
        return ham_ksub

    # @njit # commented out to save memory?
    def make_hamkP(kvec,Uonsite):
        ham_ksub=zeros((kvec.shape[0],nsub*num_G,nsub*num_G),'complex')   # Gvec, layer, sublattice
        for nk,kpt in enumerate(kvec):
            kx=kpt[0]
            ky=kpt[1]
            hamk=zeros((nsub*num_G,nsub*num_G),'complex')
            for iG in range(0,num_G):
                i0=iG//nD
                i1=iG-i0*nD
                kgx=kx+Gvec[iG,0]
                kgy=ky+Gvec[iG,1]
                Ut=np.array([[vperp*(-kgx+1.j*kgy),gamma],[vperp*(-kgx-1.j*kgy),vperp*(-kgx+1j*kgy)]])
                for l1 in range(0,N1):
                    hamk[nsub*iG+l1*2:nsub*iG+2*l1+2,nsub*iG+l1*2:nsub*iG+2*l1+2]+= -vF*kgx*-sigma[1]-vF*kgy*sigma[2]+ Uonsite[l1]*sigma[0]
                if N1>1:
                    for l1 in range(0,N1-1):
                        hamk[nsub*iG+2*(l1+1):nsub*iG+2*(l1+1)+2,nsub*iG+2*l1:nsub*iG+2*l1+2]+=Ut
                        hamk[nsub*iG+2*l1:nsub*iG+2*l1+2,nsub*iG+2*(l1+1):nsub*iG+2*(l1+1)+2]+=conj(transpose(Ut))

                # layer 0
                jG0=iG
                hamk[nsub*jG0:nsub*jG0+2,nsub*iG:nsub*iG+2]+=Ukp[0]
                if i0>0:
                    jG1=(i0-1)*nD+i1
                    hamk[nsub*jG1:nsub*jG1+2,nsub*iG:nsub*iG+2]+=Ukp[1]     #jG1>>iG
                    hamk[nsub*iG:nsub*iG+2,nsub*jG1:nsub*jG1+2]+=conj(transpose(Ukp[1]))
                if i1>0:   #G1
                    jG1=i0*nD + i1 - 1
                    #twist
                    hamk[nsub*jG1:nsub*jG1+2,nsub*iG:nsub*iG+2]+=Ukp[2]     #jG1>>iG
                    hamk[nsub*iG:nsub*iG+2,nsub*jG1:nsub*jG1+2]+=conj(transpose(Ukp[2]))

                if i0<(nD-1) and i1<(nD-1):        #G6=G1+G2
                    jG2=(i0+1)*nD+i1 +1
                    #twist
                    hamk[nsub*jG2:nsub*jG2+2,nsub*iG:nsub*iG+2]+=Ukp[3]      #jG2>>iG
                    hamk[nsub*iG:nsub*iG+2,nsub*jG2:nsub*jG2+2]+=conj(transpose(Ukp[3]))

                if top_hBN==1:
                    # layer 4
                    jG0=iG
                    hamk[nsub*jG0+(N1-1)*2:nsub*jG0+(N1-1)*2+2,nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2]+=Ukp_top[0]
                    if i0>0:
                        jG1=(i0-1)*nD+i1
                        hamk[nsub*jG1+(N1-1)*2:nsub*jG1+(N1-1)*2+2,nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2]+=Ukp_top[1]     #jG1>>iG
                        hamk[nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2,nsub*jG1+(N1-1)*2:nsub*jG1+(N1-1)*2+2]+=conj(transpose(Ukp_top[1]))
                    if i1>0:   #G1
                        jG1=i0*nD + i1 - 1
                        #twist
                        hamk[nsub*jG1+(N1-1)*2:nsub*jG1+(N1-1)*2+2,nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2]+=Ukp_top[2]     #jG1>>iG
                        hamk[nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2,nsub*jG1+(N1-1)*2:nsub*jG1+(N1-1)*2+2]+=conj(transpose(Ukp_top[2]))

                    if i0<(nD-1) and i1<(nD-1):        #G6=G1+G2
                        jG2=(i0+1)*nD+i1 +1
                        #twist
                        hamk[nsub*jG2+(N1-1)*2:nsub*jG2+(N1-1)*2+2,nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2]+=Ukp_top[3]      #jG2>>iG
                        hamk[nsub*iG+(N1-1)*2:nsub*iG+(N1-1)*2+2,nsub*jG2+(N1-1)*2:nsub*jG2+(N1-1)*2+2]+=conj(transpose(Ukp_top[3]))
            ham_ksub[nk]=hamk
        return ham_ksub

    # @njit # commented out to save memory?
    def make_hamk_all(kvec,Uonsite):
        HupK=make_hamk(kvec,Uonsite)
        HupKp=make_hamkP(kvec,Uonsite)
        HdnK=make_hamk(kvec,Uonsite)
        HdnKp=make_hamkP(kvec,Uonsite)
        Ham=zeros((kvec.shape[0],nall,nall),'complex')
        Ham[:,0*nquarter:1*nquarter,0*nquarter:1*nquarter]=HupK
        Ham[:,1*nquarter:2*nquarter,1*nquarter:2*nquarter]=HupKp
        Ham[:,2*nquarter:3*nquarter,2*nquarter:3*nquarter]=HdnK
        Ham[:,3*nquarter:4*nquarter,3*nquarter:4*nquarter]=HdnKp
        return Ham

    return space, make_hamk_all
