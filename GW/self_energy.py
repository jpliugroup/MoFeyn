# -*- coding: utf-8 -*-
"""自能分派：MPA 与 CD 统一为 Sigma_n(iQP) 接口，供 scQP 循环调用。"""
import numpy as np
from mpi4py import MPI

from .mpi import comm, size, rank
from . import mpa
from . import cd


def mpa_sigma_n(iQP, Ek_QP, Ek, Vk, Ef, withZ, L, path_eps, system_name):
    """MPA 自能（沿用 GW.py 的 Sigma_n_mpi）。"""
    return mpa.Sigma_n_mpi(iQP, Ek_QP, Ek, Vk, Ef, withZ, L, path_eps, system_name)


def cd_sigma_n(iQP, Ek_QP, Ek, Vk, Ef, withZ, L, cd_params):
    """CD 自能：对所有 k 点做围道积分，返回 Sigma_n 与 Z_inv（与 MPA 接口一致）。

    按 q 并行（与 MPA 一致），每个 q 的 qdat 在所有 k 点间复用；
    Z 因子用中心差分 dSigma/domega 得到（cd_params['domega']）。
    """
    num_kpt = L['num_kpt']
    dofs = cd_params['dofs']
    geometry, Vk_cd = cd.prepare_cd(Ek, Vk, Ef, L['kvec'], L['Gvec'], L['bvec'], dofs, fold=L.get('fold_cd'))
    density_Gvectors = geometry['density_Gvectors']
    bvec = L['bvec']
    layer_positions = cd_params['layer_positions']
    eps_r = L['eps_r']
    kappa = L['kappa']
    eta_g = cd_params['eta_g']
    frequency_split = cd_params['frequency_split']
    n_main = cd_params['n_main']
    n_tail = cd_params['n_tail']
    scale = cd_params['scale']
    near_width = cd_params['near_width']
    layer_quadrature = cd_params['layer_quadrature']
    domega = cd_params['domega']

    u_gl, w_gl = cd._cd_frequency_grid(frequency_split, n_main, n_tail)
    num_q = len(geometry['qweight'])
    omega_list = Ek_QP[:, iQP]
    screen_bands = cd_params.get('screen_bands')
    sigma_bands = cd_params.get('sigma_bands')

    # 按 q 分片（与 GW.py 的 scatter 方式一致）
    subset_size, num_more = divmod(num_q, size)
    q_subsets = [
        range(num_q)[i * (subset_size + 1):(i + 1) * (subset_size + 1)] if i < num_more
        else range(num_q)[i * subset_size + num_more:(i + 1) * subset_size + num_more]
        for i in range(size)
    ]
    my_q = comm.scatter(q_subsets, root=0)
    my_q = np.array(my_q, dtype=int)

    Sigma_local, dSigma_local = cd.sigma_cd_diagonal_over_q(
        Ek, Vk_cd, Ef, geometry, iQP, omega_list, my_q, u_gl, w_gl,
        bvec, density_Gvectors, layer_positions, dofs, eps_r, kappa,
        eta_g, scale, near_width, layer_quadrature, withZ=bool(withZ), domega=domega,
        screen_bands=screen_bands, sigma_bands=sigma_bands,
    )

    Sigma_total = np.zeros(num_kpt, complex) if rank == 0 else None
    dSigma_total = np.zeros(num_kpt, complex) if rank == 0 else None
    comm.Reduce(Sigma_local, Sigma_total, op=MPI.SUM, root=0)
    comm.Reduce(dSigma_local, dSigma_total, op=MPI.SUM, root=0)
    comm.barrier()
    if rank == 0:
        Sigma_n = Sigma_total
        dSigma_n = dSigma_total
        Z_inv = 1. - np.real(dSigma_n)
        if withZ == 1:
            Sigma_n = Sigma_n / Z_inv
    else:
        Sigma_n = None
        Z_inv = None
    Sigma_n = comm.bcast(Sigma_n, root=0)
    Z_inv = comm.bcast(Z_inv, root=0)
    return Sigma_n, Z_inv


def Sigma_n(iQP, Ek_QP, Ek, Vk, Ef, withZ, L, cd_params=None, path_eps=None, system_name=None):
    """按 L['method'] 分派自能计算，接口与 GW.py 的 Sigma_n_mpi 一致。"""
    method = L['method']
    if method == 'MPA':
        return mpa_sigma_n(iQP, Ek_QP, Ek, Vk, Ef, withZ, L, path_eps, system_name)
    elif method == 'CD':
        return cd_sigma_n(iQP, Ek_QP, Ek, Vk, Ef, withZ, L, cd_params)
    else:
        raise ValueError(f'unknown method {method} (expected "MPA" or "CD")')
