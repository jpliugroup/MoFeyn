# -*- coding: utf-8 -*-
"""准粒子自洽循环 scQP（对应 GW.py 的 chemical_potential 与 scQP）。"""
import time
import numpy as np

from .mpi import rank
from .self_energy import Sigma_n
from .bandstructure import bandstructure


def chemical_potential(Ek, filling, num_kpt, output=True):
    """给定能带与填充数，二分求解化学势（对应 GW.py 的 chemical_potential）。"""
    Emin = Ek.min()
    Emax = Ek.max()
    num_loop = 100
    mu = (Emin + Emax) / 2.
    for i in range(num_loop):
        mu = (Emin + Emax) / 2.
        occ = np.sum(np.heaviside(mu - Ek, 1.)) / num_kpt
        error = abs(occ - filling)
        if error < 1e-7:
            break
        if occ > filling:
            Emax = mu
        else:
            Emin = mu
        if i == num_loop - 1 and output:
            print("The occupation number can't be reached!!!!!!")
            print('The filling factor is', occ)
    return mu


def scQP(Ek_QP, Ek, Vk, Ef, L, cd_params=None, path_eps=None, system_name=None, path=None, *, return_state=False):
    """自洽计算 GW 自能与准粒子能量（对应 GW.py 的 scQP）。"""
    Nmax_sc = L['Nmax_sc']
    convthr_sc = L['convthr_sc']
    mixing_sc = L['mixing_sc']
    withZ = L['withZ']
    nQP = L['nQP']
    noccp = L['noccp']
    filling = L['filling']
    nband = L['nband']
    num_kpt = L['num_kpt']

    if Nmax_sc == 1:
        mixing_sc = 1.

    Ek_QP_Nmax = np.zeros([Nmax_sc, Ek_QP.shape[0], nband])
    Sigma = np.zeros(Ek_QP.shape, complex)
    Z_inv = np.zeros(Ek_QP.shape, complex)
    Ef_QP = Ef
    if rank == 0:
        print('Calculating quasiparticle bands')
        print('+----------------------------------------------------------------------------------+')

    target_qp = nQP
    cb = np.arange(target_qp) + nband // 2
    nQP_list = np.zeros(target_qp, int)
    nQP_list[:] = cb

    if rank == 0:
        time7 = time.time()

    band_converged = np.zeros(nQP, bool)
    sc_step = 1
    iter_Ek_QP = np.zeros([sc_step + 1, Ek_QP.shape[0], nband])
    iter_Ek_QP[0] = Ek_QP
    for sc in range(sc_step):
        for qpnum, iQP in enumerate(nQP_list):
            if rank == 0:
                time70 = time.time()
                print(f'* Loop {qpnum} in {nQP}:')
            for isc in range(Nmax_sc):
                if rank == 0:
                    time71 = time.time()
                Sigma[:, iQP], Z_inv[:, iQP] = Sigma_n(iQP, Ek_QP, Ek, Vk, Ef_QP, withZ, L, cd_params, path_eps, system_name)
                Ek_QP[:, iQP] = (Ek[:, iQP] + Sigma[:, iQP].real) * mixing_sc + Ek_QP[:, iQP] * (1 - mixing_sc)
                Ek_QP_Nmax[isc, :, iQP] = Ek_QP[:, iQP]
                iter_Ek_QP[sc + 1, :, iQP] = Ek_QP[:, iQP]

                if isc > 0:
                    Ek_QP_max_err = np.amax(np.absolute(Ek_QP_Nmax[isc, :, iQP:iQP + 1] - Ek_QP_Nmax[isc - 1, :, iQP:iQP + 1]))
                    if Ek_QP_max_err < convthr_sc:
                        band_converged[qpnum] = True
                        if rank == 0:
                            print('Convergence reached.')
                        break
                    if isc == Nmax_sc - 1 and Ek_QP_max_err > convthr_sc:
                        if rank == 0:
                            print(f'Convergence NOT reached for iQP{iQP} !!!')
                            print(f'Error: {Ek_QP_max_err}')
                        break

            if rank == 0:
                time73 = time.time()
                print(f'Time elpase: {time73 - time70:.3f} s of sc step {isc}')

        Ef_QP = chemical_potential(Ek_QP, filling, num_kpt)
        err = np.amax(np.absolute(iter_Ek_QP[sc + 1, :, nQP_list] - iter_Ek_QP[sc, :, nQP_list]))

        if rank == 0:
            time8 = time.time()
            print(f'\nTime: {time8 - time7:13.6f}s  and err is {err:.7f}')
            print('+----------------------------------------------------------------------------------+')

        if err < convthr_sc:
            if rank == 0:
                print('Convergence reached.')
            break

    if return_state:
        # Keep HF band identity through crossings. Only the legacy plot sorts energies.
        return dict(Ek_QP_by_hf_band=Ek_QP, qp_band_ids=nQP_list, Sigma=Sigma,
                    Z_inv=Z_inv, Ef_QP=Ef_QP, band_converged=band_converged,
                    single_step=Nmax_sc == 1)

    if rank == 0:
        Ek_QP = np.sort(Ek_QP, -1)
        print(f'QP indices: {nQP_list}')
        Ef_QP = chemical_potential(Ek_QP, filling, num_kpt)
        dirGap, indirGap, bandwidth, Ek_QP_kin = bandstructure(Ek_QP, Ef_QP, L, system_name, path, noccp)
        np.savez(f'{path}/{system_name}_Ek_QP.npz', Ek_QP=Ek_QP, Ek=Ek, Sigma=Sigma,
                 Z_inv=Z_inv, Ef_QP=Ef_QP, Ek_QP_kin=Ek_QP_kin)
        print('+==================================================================================+')
    return Ek_QP
