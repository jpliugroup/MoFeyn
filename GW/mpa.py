# -*- coding: utf-8 -*-
"""MPA（plasmon multipole）屏蔽与自能，逻辑与 GW.py 一致，参数改为显式传入。

- epsilon_mpi: 用 MPA 拟合屏蔽，得到 R/Omega/vR 并保存。
- Sigma_n_mpi: 用 MPA 拟合系数计算自能（对应 GW.py 的 Sigma_n_mpi）。
"""
import time
import numpy as np
from numpy.linalg import inv
from numba import njit
from common.density import contract_density, get_vqQ
from mpi4py import MPI

from .mpi import comm, size, rank


def q0_index(L):
    """被剔除的 q=0 网格索引（与 GW.py 的 num_k1//2*num_k1+num_k1//2 一致）。"""
    num_k1 = L['num_k1']
    if "gamma_index" in L:
        return L["gamma_index"]
    return num_k1 // 2 * num_k1 + num_k1 // 2


@njit
def k2kq(ik, iq, Ek, Vk, ikq, G0shift, G1shift, num_G, gsgv, nsub, nD):
    """给定 k,q，返回 k+q 的能量和波函数；Vk 索引顺序为 (Nk,band,nG,gsgv,sub)。"""
    Ekq = Ek[ikq[ik, iq]]
    Vkq_cut = np.zeros((gsgv * num_G * nsub, nD + 1, nD + 1, gsgv, nsub), dtype=np.complex128)
    Vkq_cut[:, :-1, :-1, :, :] = Vk[ikq[ik, iq]].reshape((gsgv * num_G * nsub, nD, nD, gsgv, nsub))
    iG0 = np.arange(nD) + G0shift[ik, iq]
    iG1 = np.arange(nD) + G1shift[ik, iq]
    Vkq = (Vkq_cut[:, iG0, :, :, :])[:, :, iG1, :, :].reshape((gsgv * num_G * nsub, num_G, gsgv, nsub))
    return Ekq, Vkq


@njit
def chiqk_new(nu, iq0k_subset, Ek, Vk, Ef, num_kpt, num_G, gsgv, nsub, nband, iGpQ, delta, ikq, G0shift, G1shift, nD):
    """直接数值积分计算 chiQQ(q,nu) 的 k 分量（对应 GW.py 的 chiqk_new）。"""
    ChiQQq = np.zeros((num_kpt, num_G, num_G), dtype=np.complex128)
    for nqk in range(iq0k_subset.shape[0]):
        iqk = iq0k_subset[nqk]
        iq = iqk // num_kpt
        ik = iqk % num_kpt
        Vkt = Vk[ik]
        Ekt = Ek[ik]
        Ekqt, Vkqt = k2kq(ik, iq, Ek, Vk, ikq, G0shift, G1shift, num_G, gsgv, nsub, nD)
        Vkqt_conj = np.conj(Vkqt)

        ChiQQqk = np.zeros((num_G, num_G), dtype=np.complex128)
        nu1 = nu + 1.j * delta
        nu2 = nu - 1.j * delta

        count_fermi_m = 0
        for Eki in Ekt:
            if Ef - Eki > 0:
                count_fermi_m += 1
        count_fermi_n = 0
        for Eki in Ekqt:
            if Ef - Eki > 0:
                count_fermi_n += 1

        for m in range(count_fermi_m):
            Vkm = Vkt[m]
            Ekm = Ekt[m]
            for n in range(count_fermi_n, nband):
                Vkn_conj = Vkqt_conj[n]
                Ekqn = Ekqt[n]
                denom = nu1 + Ekm - Ekqn
                lambQ = np.zeros(num_G, dtype=np.complex128)
                contract_density(lambQ, Vkn_conj, Vkm, iGpQ)
                for iQ0 in range(num_G):
                    for iQ1 in range(num_G):
                        ChiQQqk[iQ0, iQ1] += np.conj(lambQ[iQ0]) * lambQ[iQ1] / denom

        for m in range(count_fermi_m, nband):
            Vkm = Vkt[m]
            Ekm = Ekt[m]
            for n in range(count_fermi_n):
                Vkn_conj = Vkqt_conj[n]
                Ekqn = Ekqt[n]
                denom = nu2 + Ekm - Ekqn
                lambQ = np.zeros(num_G, dtype=np.complex128)
                contract_density(lambQ, Vkn_conj, Vkm, iGpQ)
                for iQ0 in range(num_G):
                    for iQ1 in range(num_G):
                        ChiQQqk[iQ0, iQ1] -= np.conj(lambQ[iQ0]) * lambQ[iQ1] / denom
        ChiQQqk *= 1. / num_kpt
        ChiQQq[iq] += ChiQQqk
    return ChiQQq


def mpa_coeff(z, Xz, num_G):
    """计算 plasmon multipole 模型的系数矩阵（对应 GW.py 的 mpa_coeff）。"""
    n_p = z.shape[0] // 2
    z1 = z[:n_p]
    z2 = z[n_p:]
    X1 = np.transpose(Xz[:n_p], [1, 2, 0])
    X2 = np.transpose(Xz[n_p:], [1, 2, 0])
    v1 = X1 * (z1 ** (2 * n_p))[None, None, :]
    v2 = X2 * (z2 ** (2 * n_p))[None, None, :]
    Z1 = np.vander(z1 ** 2, increasing=True)[None, None, :, :]
    Z2 = np.vander(z2 ** 2, increasing=True)[None, None, :, :]
    M1 = X1[..., None] * Z1
    M2 = X2[..., None] * Z2

    # note the version of numpy!!!!
    flat_a = (Z2 @ inv(Z1) @ M1 - M2).reshape(num_G, num_G, n_p, n_p)
    flat_b = ((-Z2 @ inv(Z1) @ v1[..., None])[..., 0] + v2).reshape(num_G, num_G, n_p)
    b = np.zeros_like(flat_b)
    for i in range(num_G):
        for j in range(num_G):
            b[i, j] = np.linalg.solve(flat_a[i, j], flat_b[i, j])
    C = np.concatenate([np.vstack([np.zeros(n_p - 1), np.eye(n_p - 1)])[None, None, :] * np.ones([num_G, num_G, 1, 1]), -b[..., None]], axis=-1)
    Omega2 = np.linalg.eigvals(C)
    Omega = np.where(np.real(Omega2) >= 0, np.sqrt(Omega2), np.sqrt(-np.conj(Omega2)))
    A1 = 2. * Omega[:, :, None, :] / ((z1 ** 2)[None, None, :, None] - Omega2[:, :, None, :])
    R = np.zeros_like(X1)
    for i in range(num_G):
        for j in range(num_G):
            R[i, j] = np.linalg.solve(A1[i, j], X1[i, j])

    return R, Omega, Omega2


def epsilon_mpi(Ek, Vk, Ef, w_max, wp, npole, L, path_eps, system_name):
    """MPA 拟合屏蔽，保存 R/Omega/vR（对应 GW.py 的 epsilon_mpi）。"""
    num_kpt = L['num_kpt']
    num_G = L['num_G']
    num_k1 = L['num_k1']
    iGpQ = L['iGpQ']
    kvec = L['kvec']
    Gvec = L['Gvec']
    gsgv = L['gsgv']
    nsub = L['nsub']
    nband = L['nband']
    nD = L['nD']
    kappa = L['kappa']
    Uvalue = L['Uvalue']
    eps_r = L['eps_r']
    delta = L['delta']
    ikq = L['ikq']
    G0shift = L['G0shift']
    G1shift = L['G1shift']
    q0 = q0_index(L)

    if npole == 1:
        wn = np.array([0]) * w_max
    elif npole == 2:
        wn = np.array([0, 1]) * w_max
    elif npole == 3:
        wn = np.array([0, 1 / 2, 1]) * w_max
    elif npole == 4:
        wn = np.array([0, 1 / 4, 1 / 2, 1]) * w_max
    elif npole == 6:
        wn = np.array([0, 1 / 8, 1 / 4, 1 / 2, 3 / 4, 1]) * w_max
    elif npole == 8:
        wn = np.array([0, 1 / 8, 1 / 4, 3 / 8, 1 / 2, 5 / 8, 3 / 4, 1]) * w_max
    elif npole == 10:
        wn = np.array([0, 1 / 16, 1 / 8, 3 / 16, 1 / 4, 5 / 16, 3 / 8, 1 / 2, 3 / 4, 1]) * w_max
    elif npole == 12:
        wn = np.array([0, 1 / 16, 1 / 8, 3 / 16, 1 / 4, 9 / 32, 5 / 16, 3 / 8, 7 / 16, 1 / 2, 3 / 4, 1]) * w_max
    else:
        raise ValueError(f'unsupported npole={npole}')
    wp_opt = wp

    z1 = wn + .1j * wp_opt
    z2 = wn + 1.j * wp_opt
    z1[0] = .0
    z = np.array(np.hstack([z1, z2]))

    iq0k_zip = [iq * num_kpt + ik for iq in np.delete(np.arange(num_kpt), q0) for ik in range(num_kpt)]
    subset_size, num_more = divmod(len(iq0k_zip), size)
    iq0k_subsets = [
        iq0k_zip[i * (subset_size + 1):(i + 1) * (subset_size + 1)] if i < num_more
        else iq0k_zip[i * subset_size + num_more:(i + 1) * subset_size + num_more]
        for i in range(size)
    ]
    iq0k_subset = comm.scatter(iq0k_subsets, root=0)
    iq0k_subset = np.array(iq0k_subset)

    if rank == 0:
        print('Calculating MPA')
        print('+----------------------------------------------------------------------------------+')
        print('Progress on MPI_RANK_0\ttime')
        Xz = np.zeros((num_kpt, 2 * npole, num_G, num_G), dtype=np.complex128)
    else:
        Xz = None

    for count, inu in enumerate(range(2 * npole)):
        nu = z[inu]
        if rank == 0:
            print(f'{count + 1}/{2 * npole}', end='\t')
            time5 = time.time()
        chiQQq = chiqk_new(nu, np.ascontiguousarray(iq0k_subset), np.ascontiguousarray(Ek), np.ascontiguousarray(Vk), Ef,
                           num_kpt, num_G, gsgv, nsub, nband, iGpQ, delta, ikq, G0shift, G1shift, nD)
        if rank == 0:
            time6 = time.time()
            print(f'{time6 - time5:13.6f}s')

        chiQQq_total = np.zeros_like(chiQQq) if rank == 0 else None
        comm.Reduce(chiQQq, chiQQq_total, op=MPI.SUM, root=0)
        if rank == 0:
            chiQQq = chiQQq_total
            for iqt in range(num_kpt):
                v_Chi = np.zeros((num_G, num_G), dtype=np.complex128)
                vqQ = get_vqQ(iqt, kvec, Gvec, num_G, kappa, Uvalue, eps_r)
                for iQ0 in range(num_G):
                    for iQ1 in range(num_G):
                        v_Chi[iQ0, iQ1] += vqQ[iQ0] * chiQQq[iqt, iQ0, iQ1]
                Xz[iqt, count] = inv(np.eye(num_G) - v_Chi) - np.eye(num_G)
        comm.barrier()

    if rank == 0:
        Xz += np.ones((num_kpt, 2 * npole, num_G, num_G), dtype=np.complex128) * 1e-9
        for iqt in range(num_kpt):
            if iqt != q0:
                R, Omega_tmp, Omega2_tmp = mpa_coeff(z, Xz[iqt], num_G)
                vqQ = get_vqQ(iqt, kvec, Gvec, num_G, kappa, Uvalue, eps_r)
                vR_tmp = np.einsum('ijk,j->ijk', R, vqQ)
                if nD != 1 or "gamma_index" in L:
                    np.savez(f'{path_eps}/{system_name}_iq{iqt}.npz', R=R, vR=vR_tmp, Omega=Omega_tmp, Omega2=Omega2_tmp)

        print('Progress on MPI_RANK_0\ttime')
        print('+----------------------------------------------------------------------------------+')


@njit
def Sigma_k_q_mpa(iQP, vR, Omega, EkQPn, Ek, Vk, Ekq, Vkq, Ef,
                  num_G, gsgv, nsub, nband, npole, iGpQ, delta_self):
    """用 MPA 计算 (ik,iq) 处的自能（对应 GW.py 的 Sigma_k_q_mpa）。"""
    Vk_n = Vk[iQP]
    omega = EkQPn
    omega1 = omega + Omega - 1.j * delta_self
    omega2 = omega - Omega + 1.j * delta_self
    Sigma_n_kq = .0j
    dSigma_n_kq = .0j

    for m in range(nband):
        Ekq_m = Ekq[m]
        Vkq_m_conj = np.conj(Vkq[m])
        CC = np.zeros(num_G, dtype=np.complex128)
        CCCC = np.zeros((num_G, num_G), dtype=np.complex128)
        contract_density(CC, Vkq_m_conj, Vk_n, iGpQ)
        for iQ0 in range(num_G):
            for iQ1 in range(num_G):
                CCCC[iQ0, iQ1] += np.conj(CC[iQ0]) * CC[iQ1]

        if Ef - Ekq_m > 0:
            for iQ0 in range(num_G):
                for iQ1 in range(num_G):
                    for l in range(npole):
                        Sigma_n_kq += CCCC[iQ0, iQ1] * vR[iQ1, iQ0, l] / (omega1[iQ1, iQ0, l] - Ekq_m)
                        dSigma_n_kq += -CCCC[iQ0, iQ1] * vR[iQ1, iQ0, l] / (omega1[iQ1, iQ0, l] - Ekq_m) ** 2
        else:
            for iQ0 in range(num_G):
                for iQ1 in range(num_G):
                    for l in range(npole):
                        Sigma_n_kq += CCCC[iQ0, iQ1] * vR[iQ1, iQ0, l] / (omega2[iQ1, iQ0, l] - Ekq_m)
                        dSigma_n_kq += -CCCC[iQ0, iQ1] * vR[iQ1, iQ0, l] / (omega2[iQ1, iQ0, l] - Ekq_m) ** 2

    return Sigma_n_kq, dSigma_n_kq


def Sigma_n_mpi(iQP, Ek_QP, Ek, Vk, Ef, withZ, L, path_eps, system_name):
    """所有 q 求和得到带 iQP 的自能 Sigma_n 和 Z_inv（对应 GW.py 的 Sigma_n_mpi）。"""
    num_kpt = L['num_kpt']
    num_G = L['num_G']
    gsgv = L['gsgv']
    nsub = L['nsub']
    nband = L['nband']
    npole = L['npole']
    iGpQ = L['iGpQ']
    delta_self = L['delta_self']
    ikq = L['ikq']
    G0shift = L['G0shift']
    G1shift = L['G1shift']
    nD = L['nD']
    q0 = q0_index(L)

    iq0k_zip = [iq * num_kpt + ik for iq in np.delete(np.arange(num_kpt), q0) for ik in range(num_kpt)]
    subset_size, num_more = divmod(len(iq0k_zip), size)
    iq0k_subsets = [
        iq0k_zip[i * (subset_size + 1):(i + 1) * (subset_size + 1)] if i < num_more
        else iq0k_zip[i * subset_size + num_more:(i + 1) * subset_size + num_more]
        for i in range(size)
    ]
    iq0k_subset = comm.scatter(iq0k_subsets, root=0)
    iq0k_subset = np.array(iq0k_subset)

    Sigma_n = np.zeros(num_kpt, dtype=np.complex128)
    dSigma_n = np.zeros(num_kpt, dtype=np.complex128)
    for nqk in range(iq0k_subset.shape[0]):
        iqk = iq0k_subset[nqk]
        iq = iqk // num_kpt
        ik = iqk % num_kpt
        MPA_data = np.load(f'{path_eps}/{system_name}_iq{iq}.npz')
        vR = MPA_data['vR']
        Omega = MPA_data['Omega']
        Vkt = Vk[ik]
        Ekt = Ek[ik]
        Ekqt, Vkqt = k2kq(ik, iq, Ek, Vk, ikq, G0shift, G1shift, num_G, gsgv, nsub, nD)

        Sigma_n_kq, dSigma_n_kq = Sigma_k_q_mpa(iQP, vR, Omega, Ek_QP[ik, iQP], Ekt, Vkt, Ekqt, Vkqt, Ef,
                                                num_G, gsgv, nsub, nband, npole, iGpQ, delta_self)
        Sigma_n[ik] += Sigma_n_kq
        dSigma_n[ik] += dSigma_n_kq

    Sigma_n_gather = comm.gather(Sigma_n, root=0)
    dSigma_n_gather = comm.gather(dSigma_n, root=0)
    comm.barrier()
    if rank == 0:
        Sigma_n_gather = np.array(Sigma_n_gather)
        Sigma_n = np.sum(Sigma_n_gather, axis=0)
        dSigma_n_gather = np.array(dSigma_n_gather)
        dSigma_n = np.sum(dSigma_n_gather, axis=0)
        Sigma_n /= num_kpt - 1
        dSigma_n /= num_kpt - 1
        Z_inv = 1. - np.real(dSigma_n)
        if withZ == 1:
            Sigma_n /= Z_inv
    else:
        Sigma_n = None
        Z_inv = None
    Sigma_n = comm.bcast(Sigma_n, root=0)
    Z_inv = comm.bcast(Z_inv, root=0)
    return Sigma_n, Z_inv
