"""RMG/hBN · observables · from all_band_HF_distributed.py, Xin Lu & Zhongqing Guo."""
from numba import njit
from numpy import conj
from numpy import matmul
from numpy import matrix
from numpy import pi
from numpy import transpose
from numpy import zeros
from numpy.linalg import det
from numpy.linalg import eigh
from numpy.linalg import norm
from scipy.interpolate import griddata
import matplotlib.pyplot as plt
import numpy as np


def make_observables(model):
    Dfield = model.Dfield
    Ef_pr = model.Ef_pr
    Gvec = model.Gvec
    L1 = model.L1
    L2 = model.L2
    N1 = model.N1
    Uinput = model.Uinput
    bvec = model.bvec
    comm = model.comm
    filling = model.filling
    filling_CNP = model.filling_CNP
    hBN_type = model.hBN_type
    indRG = model.indRG
    k_subset = model.k_subset
    kvec = model.kvec
    kvec_plot = model.kvec_plot
    make_hamk_all = model.make_hamk_all
    nD = model.nD
    nall = model.nall
    nsub = model.nsub
    num_G = model.num_G
    num_k0 = model.num_k0
    num_k1 = model.num_k1
    path = model.path
    periogauge = model.periogauge
    rank = model.rank
    sigma = model.sigma
    theta0 = model.theta0
    vF = model.vF
    vperp = model.vperp

    def bandstructure(bs_energy, Ef, ispin, iv, isub):
        Ek=np.transpose(bs_energy)

        nptk=num_k1//3+num_k1//2+num_k1//6+1
        ek=zeros((nall, nptk), float)
        kline=zeros(nptk, float)

        # X to K (start and end point included)
        for ik in range(0, num_k1//3+1):
            ikr=ik
            ikt=(num_k1//3)*num_k1+(num_k1//3)*2-(ik*num_k1+ik*2)
            kline[ik]=norm(kvec_plot[ikr*num_k1+ikr*2, 0:2])
            ek[:, ik]=Ek[:, ikt]-(Ef)
        # K to M (only end point included)
        for ik in range(num_k1//3+1, num_k1//3+num_k1//2+1):
            ikr=ik-num_k1//3
            ikt=ikr*num_k1+ikr
            kline[ik]=kline[num_k1//3]+norm(kvec_plot[ikr*num_k1+ikr, 0:2])
            ek[:, ik]=Ek[:, ikt]-(Ef)
        # M to Y (only end point included)
        for ik in range(num_k1//3+num_k1//2+1, num_k1//3+num_k1//2+1+num_k1//6):
            ikr=ik-num_k1//3-num_k1//2
            ikt=(num_k1//2)*num_k1+(num_k1//2)+ikr*num_k1-ikr
            # kline[ik] = kline[num_k1//3 + num_k1//2] + norm(kvec[ikr*num_k1 - ikr,0:2])
            kline[ik]=kline[num_k1//3+num_k1//2]+norm(kvec_plot[ikr*num_k1, 0:2]-kvec_plot[ikr, 0:2])
            ek[:, ik]=Ek[:, ikt]-(Ef)


        plt.figure(figsize=(20, 20))
        for n in range(0, nall):
            plt.plot(kline, ek[n, :], 'b-')
        np.savez(f'{path}/Ek_Dfield{Dfield:.3f}_init{ispin:d}{iv:d}{isub:d}',kline=kline,ek=ek)


        middle=int(nall/2)
        y_min=0.13*np.min(ek[middle-3, :])
        y_max=0.13*np.max(ek[middle+3, :])
        plt.ylim((-0.2, 0.2))

        # xlabels=['$X$','$K$','$M$','$Y$','$K$']
        xlabels=['$K_s$', '$\Gamma_s$', '$M_s$', '$\overline{K}_s$']
        plt.yticks(fontsize=22)
        # plt.xticks((kline[0], kline[num_k1//3], kline[num_k1//3+num_k1//2], kline[num_k1//3+num_k1//2+num_k1//6], kline[num_k1//3+num_k1//2+num_k1//6+num_k1//3]),xlabels,fontsize=22)
        plt.xticks((kline[0], kline[num_k1//3], kline[num_k1//3+num_k1//2],
                    kline[num_k1//3+num_k1//2+num_k1//6]), xlabels, fontsize=22)
        plt.xlim((kline[0], kline[-1]))
        plt.ylabel('Energy(eV)', fontsize=28)
        plt.tight_layout()

        if indRG==0:
            plt.title(r'$\theta$=%g$^{\circ}$'%(theta0), fontsize=22)
            plt.savefig(
                f"{path}/Dfield{Dfield:.3f}_HFband_hBN{hBN_type:d}_filling{filling}_init{ispin:d}{iv:d}{isub:d}.pdf",
                bbox_inches='tight')
        if indRG==1:
            plt.title(r'RG, $\theta$=%g$^{\circ}$'%(theta0), fontsize=22)
            plt.savefig(
                f"{path}/Dfield{Dfield:.3f}_HFband_hBN{hBN_type:d}_filling{filling}_init{ispin:d}{iv:d}{isub:d}.pdf",
                bbox_inches='tight')
        print(f'fig saved')
        plt.close()



    @njit
    def velocity():
        tBA1x=np.array([[vperp*(1), 0], [vperp*(1), vperp*(1)]])
        tBA1y=np.array([[vperp*(1.j), 0], [vperp*(-1.j), vperp*(1j)]])
        tBA1xp=np.array([[vperp*(-1), 0], [vperp*(-1), vperp*(-1)]])
        tBA1yp=np.array([[vperp*(1.j), 0], [vperp*(-1.j), vperp*(1j)]])
        tLx=tBA1x;
        tLy=tBA1y;
        tLxp=tBA1xp;
        tLyp=tBA1yp
        dHx0=zeros((nsub*num_G, nsub*num_G), 'complex')
        dHy0=zeros((nsub*num_G, nsub*num_G), 'complex')
        dHx0p=zeros((nsub*num_G, nsub*num_G), 'complex')
        dHy0p=zeros((nsub*num_G, nsub*num_G), 'complex')
        for iG in range(0, num_G):
            for im in range(0, N1):
                dHx0[iG*nsub+im*2:iG*nsub+im*2+2, iG*nsub+im*2:iG*nsub+im*2+2]=-vF*(sigma[1])
                dHy0[iG*nsub+im*2:iG*nsub+im*2+2, iG*nsub+im*2:iG*nsub+im*2+2]=-vF*(sigma[2])
                dHx0p[iG*nsub+im*2:iG*nsub+im*2+2, iG*nsub+im*2:iG*nsub+im*2+2]=-vF*(-sigma[1])
                dHy0p[iG*nsub+im*2:iG*nsub+im*2+2, iG*nsub+im*2:iG*nsub+im*2+2]=-vF*(sigma[2])
                if im<N1-1:
                    dHx0[iG*nsub+im*2:nsub*iG+im*2+2, iG*nsub+(im+1)*2:nsub*iG+(im+1)*2+2]=conj(transpose(tLx))
                    dHx0[iG*nsub+(im+1)*2:nsub*iG+(im+1)*2+2, iG*nsub+(im)*2:nsub*iG+(im)*2+2]=tLx
                    dHy0[iG*nsub+im*2:nsub*iG+im*2+2, iG*nsub+(im+1)*2:nsub*iG+(im+1)*2+2]=conj(transpose(tLy))
                    dHy0[iG*nsub+(im+1)*2:nsub*iG+(im+1)*2+2, iG*nsub+(im)*2:nsub*iG+(im)*2+2]=tLy
                    dHx0p[iG*nsub+im*2:nsub*iG+im*2+2, iG*nsub+(im+1)*2:nsub*iG+(im+1)*2+2]=conj(transpose(tLxp))
                    dHx0p[iG*nsub+(im+1)*2:nsub*iG+(im+1)*2+2, iG*nsub+im*2:nsub*iG+im*2+2]=tLxp
                    dHy0p[iG*nsub+im*2:nsub*iG+im*2+2, iG*nsub+(im+1)*2:nsub*iG+(im+1)*2+2]=conj(transpose(tLyp))
                    dHy0p[iG*nsub+(im+1)*2:nsub*iG+(im+1)*2+2, iG*nsub+im*2:nsub*iG+im*2+2]=tLyp
        dHx=zeros((4*nsub*num_G,4*nsub*num_G),'complex')
        dHy=zeros((4*nsub*num_G,4*nsub*num_G),'complex')
        for iG in range(0,num_G):
            dHx[iG*4*nsub+0*nsub:iG*4*nsub+1*nsub,iG*4*nsub+0*nsub:iG*4*nsub+1*nsub]=dHx0[iG*nsub:(iG+1)*nsub,iG*nsub:(iG+1)*nsub]
            dHx[iG*4*nsub+1*nsub:iG*4*nsub+2*nsub,iG*4*nsub+1*nsub:iG*4*nsub+2*nsub]=dHx0[iG*nsub:(iG+1)*nsub,iG*nsub:(iG+1)*nsub]
            dHx[iG*4*nsub+2*nsub:iG*4*nsub+3*nsub,iG*4*nsub+2*nsub:iG*4*nsub+3*nsub]=dHx0p[iG*nsub:(iG+1)*nsub,iG*nsub:(iG+1)*nsub]
            dHx[iG*4*nsub+3*nsub:iG*4*nsub+4*nsub,iG*4*nsub+3*nsub:iG*4*nsub+4*nsub]=dHx0p[iG*nsub:(iG+1)*nsub,iG*nsub:(iG+1)*nsub]
            dHy[iG*4*nsub+0*nsub:iG*4*nsub+1*nsub,iG*4*nsub+0*nsub:iG*4*nsub+1*nsub]=dHy0[iG*nsub:(iG+1)*nsub,iG*nsub:(iG+1)*nsub]
            dHy[iG*4*nsub+1*nsub:iG*4*nsub+2*nsub,iG*4*nsub+1*nsub:iG*4*nsub+2*nsub]=dHy0[iG*nsub:(iG+1)*nsub,iG*nsub:(iG+1)*nsub]
            dHy[iG*4*nsub+2*nsub:iG*4*nsub+3*nsub,iG*4*nsub+2*nsub:iG*4*nsub+3*nsub]=dHy0p[iG*nsub:(iG+1)*nsub,iG*nsub:(iG+1)*nsub]
            dHy[iG*4*nsub+3*nsub:iG*4*nsub+4*nsub,iG*4*nsub+3*nsub:iG*4*nsub+4*nsub]=dHy0p[iG*nsub:(iG+1)*nsub,iG*nsub:(iG+1)*nsub]
        return dHx0, dHy0, dHx0p, dHy0p,dHx,dHy

    def plot_orbital(total_mag,Ef,nth, ispin,iv,isub):
        all_mag=np.sum(total_mag)
        grid_x, grid_y=np.linspace(kvec[:, 0].min(), kvec[:, 0].max(), 1000), np.linspace(kvec[:, 1].min(),
                                                                                          kvec[:, 1].max(), 1000)
        grid_X, grid_Y=np.meshgrid(grid_x, grid_y)
        grid_Z=griddata(kvec, total_mag, (grid_X, grid_Y), method='cubic')
        plt.figure(figsize=(5, 6))
        plt.imshow(
            grid_Z,
            extent=(grid_x.min(), grid_x.max(), grid_y.min(), grid_y.max()),
            origin='lower',
            cmap='viridis',
            aspect='auto'
        )
        plt.colorbar(label='orbital magnetic moment')
        # plt.scatter(points[:, 0], points[:, 1], c=values, edgecolor='k', cmap='viridis', label='Sample Points')
        plt.xlabel('kx')
        plt.ylabel('ky')
        plt.suptitle(f'orbit_mag Dfield{Dfield:.3f} hBN{hBN_type} filling{filling} init{ispin}{iv}{isub} Ef{Ef:.6f}', y=0.95)
        # plt.legend()
        plt.text(grid_x.min()+0.005, grid_y.max()-0.005, f'{all_mag}', fontsize=15, verticalalignment='top',
                 horizontalalignment='left', color='black')
        plt.tight_layout()
        plt.savefig(f'{path}/{nth:d}_Dfield{Dfield:.3f}_hBN_{hBN_type}_filling{filling}_init{ispin}{iv}{isub}.png',
                    bbox_inches='tight')
        plt.close()


    def chern_number(psi_tem, ispin, iv, isub):
        psi_full=zeros((num_k0+1,num_k1+1,nall),complex)
        for ik0 in range(0, num_k0):
            for ik1 in range(0, num_k1):
                psi_full[ik0,ik1,:]=psi_tem[ik0,ik1,:]
        for ik0 in range(0, num_k0):
            psi_full[ik0,num_k1,:]=psi_tem[ik0,0,:]
        for ik1 in range(0, num_k1):
            psi_full[num_k0,ik1,:]=psi_tem[0,ik1,:]
        psi_full[num_k0,num_k1,:]=psi_tem[0,0,:]

        if periogauge==1:
            ##### Fourier transform #####
            Nr1=nD
            Nr2=nD
            rc=zeros((Nr1*Nr2, 2), float)
            avec=np.array([L1, L2])
            for r1 in range(0, Nr1):
                for r2 in range(0, Nr2):
                    rc[r1*Nr2+r2, 0:2]=(r1-(Nr1-1)/2)*avec[0, 0:2]/Nr1+(r2-(Nr2-1)/2)*avec[1, 0:2]/Nr2

            num_R=Nr1*Nr2

            ur=zeros((4, num_R*nsub,num_k0+1, num_k1+1), complex)
            Wf_tmp=transpose(psi_full,(2,0,1)).reshape((4, num_G*nsub, num_k0+1, num_k1+1))

            for ir in range(0, num_R):
                for iG in range(0, num_G):
                    ur[:, ir*nsub:(ir+1)*nsub, :, :]+=Wf_tmp[:, iG*nsub:(iG+1)*nsub, :, :]*np.exp(
                        1j*(np.dot(Gvec[iG, 0:2], rc[ir, 0:2])))/num_G

            # Enforce periodic gauge
            for ik0 in range(0, num_k0):
                for ir in range(0, num_R):
                    ur[:, ir*nsub:(ir+1)*nsub, ik0, num_k1]=ur[:, ir*nsub:(ir+1)*nsub, ik0, 0]*np.exp(
                        -1j*np.dot(bvec[1, 0:2], rc[ir, 0:2]))

            for ik1 in range(0, num_k1):
                for ir in range(0, num_R):
                    ur[:, ir*nsub:(ir+1)*nsub, num_k0, ik1]=ur[:, ir*nsub:(ir+1)*nsub, 0, ik1]*np.exp(
                        -1j*np.dot(bvec[0, 0:2], rc[ir, 0:2]))

            for ir in range(0, num_R):
                ur[:, ir*nsub:(ir+1)*nsub, num_k0, num_k1]=ur[:, ir*nsub:(ir+1)*nsub, 0, 0]*np.exp(
                    -1j*(np.dot(bvec[0, 0:2], rc[ir, 0:2])+np.dot(bvec[1, 0:2], rc[ir, 0:2])))

            Wf=ur.reshape(4*num_R*nsub, num_k0+1, num_k1+1)
            psi_full=transpose(Wf,(1,2,0))

        berry_curv=np.zeros((num_k0, num_k1), float)
        for ik0 in range(0, num_k0):
            for ik1 in range(0, num_k1):
                Wftmp1=conj((matrix(psi_full[ik0, ik1, :])))
                Wftmp=transpose(matrix(psi_full[ik0+1, ik1,:]))
                M1mat=matmul(Wftmp1, Wftmp)
                M1=det(M1mat)
                if M1==0:
                    print('M1:', ik0, ik1)
                    # print(M1mat)
                    M1=1
                else:
                    M1=M1/norm(M1)

                Wftmp1=conj((matrix(psi_full[ik0+1, ik1, :])))
                Wftmp=transpose(matrix(psi_full[ik0+1, ik1+1,:]))
                M2mat=matmul(Wftmp1, Wftmp)
                M2=det(M2mat)
                if M2==0:
                    print('M2:', ik0, ik1)
                    M2=1
                else:
                    M2=M2/norm(M2)

                Wftmp1=conj((matrix(psi_full[ik0+1, ik1+1, :])))
                Wftmp=transpose(matrix(psi_full[ik0, ik1+1,:]))
                M3mat=matmul(Wftmp1, Wftmp)
                M3=det(M3mat)
                if M3==0:
                    print('M3:', ik0, ik1)
                    M3=1
                else:
                    M3=M3/norm(M3)

                Wftmp1=conj((matrix(psi_full[ik0, ik1+1, :])))
                Wftmp=transpose(matrix(psi_full[ik0, ik1,:]))
                M4mat=matmul(Wftmp1, Wftmp)
                M4=det(M4mat)
                if M4==0:
                    print('M4:', ik0, ik1)
                    M4=1
                else:
                    M4=M4/norm(M4)

                berry_curv[ik0, ik1]=-np.imag(np.log(M1*M2*M3*M4))/(2*pi)

        Chern=np.sum(berry_curv[:, :])
        print(f'Chern number of all the vanlence band init{ispin:d}{iv:d}{isub:d} is', Chern)


    def orbitalmag_Mz(param_full_H,param_full_F, Ek, Ef, ispin, iv, isub, shifted_Ef):
        dHx0, dHy0, dHx0p, dHy0p,dHx,dHy=velocity()

        Hk0=make_hamk_all(k_subset, Uinput)
        Hk=Hk0+param_full_H[np.newaxis, :, :]+param_full_F
        Ek_subset, Vk=eigh(Hk)
        orbit_mag=np.zeros(len(k_subset), float)
        shift_ef_mag=np.zeros((len(k_subset),Ef_pr),float)

        #print(Ek_subset[Ek_subset[:,int(nall/2)]>0])

        ##Chern number
        psi_single_band=Vk[:,:,filling_CNP]
        psi_all=comm.gather(psi_single_band,root=0)
        if rank==0:
            psi_for_chern=np.concatenate(psi_all).reshape(num_k0,num_k1,nall)
            chern_number(psi_for_chern, ispin, iv, isub)


        #plot band structure
        bs_energy_list=comm.gather(Ek_subset, root=0)
        if rank==0:
            bs_energy=np.vstack(bs_energy_list)
            np.savez(path/'spectrum.npz', Ek=bs_energy, Ef=Ef)
            bandstructure(bs_energy, Ef, ispin, iv, isub)


        # for nk, ik in enumerate(kind_subset):
        #     Eb=Ek_subset[nk]; Ub=Vk[nk]
        #     dH1u=np.matmul(np.matmul(conj(transpose(Ub)),dHx),Ub)
        #     dH2u=np.matmul(np.matmul(conj(transpose(Ub)),dHy),Ub)

        #     dV1=zeros((nall, nall), complex)
        #     dV2=zeros((nall, nall), complex)
        #     for n in range(0, nall):
        #         for m in range(0, nall):
        #             if (m!=n and abs(Eb[n]-Eb[m])>0.000001):
        #                 dV1[:, n]+=dH1u[m,n]/(Eb[n]-Eb[m])*Ub[:, m]
        #                 dV2[:, n]+=dH2u[m,n]/(Eb[n]-Eb[m])*Ub[:, m]

        #     dHx_left=dV1.conj().T@Hk[nk]@dV2
        #     dHx_right=dV1.conj().T@dV2
        #     dHy_left=dV2.conj().T@Hk[nk]@dV1
        #     dHy_right=dV2.conj().T@dV1
        #     for n in range(0, nall):
        #         if (Eb[n]<=Ef):
        #             orbit_mag[nk]+=imag(dHx_left[n,n]+(Eb[n]-2*Ef)*dHx_right[n,n]
        #                         -dHy_left[n,n]-(Eb[n]-2*Ef)*dHy_right[n,n])/num_kpt*(
        #                            0.5*(1.60217662/(9.27009994*4.135667662))*2*pi)
        #         for num, efermi in enumerate(shifted_Ef):
        #             if (Eb[n]<=efermi):
        #                 shift_ef_mag[nk,num]+=imag(dHx_left[n, n]+(Eb[n]-2*efermi)*dHx_right[n, n]
        #                                     -dHy_left[n,n]-(Eb[n]-2*efermi)*dHy_right[n, n])/num_kpt*(
        #                                        0.5*(1.60217662/(9.27009994*4.135667662))*2*pi)

        # total_shift_mag_tem=array(comm.gather(shift_ef_mag, root=0))
        # total_mag=comm.gather(orbit_mag, root=0)
        # if rank==0:
        #     ### Ef plot
        #     total_mag=np.concatenate(total_mag)
        #     plot_orbital(total_mag,Ef,0,ispin, iv, isub)

        #     ### shift Ef plot
        #     orb_mz=zeros((Ef_pr))
        #     total_shift_mag=np.vstack(total_shift_mag_tem)
        #     for n in range(Ef_pr):
        #         plot_orbital(total_shift_mag[:,n],shifted_Ef[n],n+1,ispin, iv, isub)
        #         orb_mz[n]=np.sum(total_shift_mag[:, n])

        #     np.savez(f'results_of_Dfield{Dfield:.3f}_init{ispin}{iv}{isub}.npz',mz=orb_mz,ef=shifted_Ef)


    return orbitalmag_Mz
