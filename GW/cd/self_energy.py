# -*- coding: utf-8 -*-
"""主流程（围道积分）：HF 数据 → 密度顶角 → Wc → CD 自能。

compute_self_energy 输入 GW.py 的 Ek、Vk（已转成 CD 顺序）、Ef 及 geometry，
输出指定 k/带的复自能字典。不涉及 MPI，由外层 gw/self_energy.py 做 k 并行。
"""
from pathlib import Path
import numpy as np
from .geometry import prepare_geometry, to_cd_layout, shift_coefficients, self_energy_vertex
from .interaction import coulomb_matrix
from .screening import pack_chi_transitions, build_q_cache
from .contour import _cd_frequency_grid, _cd_state_projection, Sigma_cd


def prepare_cd(Ek, Vk, Ef, kvec, Gvec, bvec, dofs, density_Gvectors=None, *, fold=None):
    """一次构建 CD 所需的 geometry 与 CD 顺序波函数。"""
    Vk_cd = to_cd_layout(Vk, dofs)
    geometry = prepare_geometry(kvec, Gvec, bvec, dofs, density_Gvectors, fold=fold)
    return geometry, Vk_cd


def compute_self_energy(Ek, Vk_cd, Ef, geometry, k_index, target_bands, omega, *,
                        dofs, bvec, density_Gvectors, layer_positions,
                        eps_r=8., kappa=.0025, eta_g=.001,
                        frequency_split=2., n_main=64, n_tail=32,
                        scale=.1, near_width=.015, layer_quadrature=16,
                        screen_bands=None, sigma_bands=None,
                        include_exchange=False, verbose=False):
    """固定 HF 背景，计算所选带的 Sigma_ab(k,omega)，返回普通字典。

    target_bands、screen_bands、sigma_bands 均为全局 HF 带号。
    omega 是所有目标带共用的实频率；结果为 [频率,目标带,目标带]。
    """
    if np.min(abs(Ek - Ef)) < 1e-10:
        raise ValueError("零温占据要求 Ef 不落在保留能级上。")
    if eta_g <= 0 or kappa <= 0:
        raise ValueError("当前有限 η CD 和相互作用模型采用 eta_g>0、kappa>0。")

    nb = Ek.shape[1]
    screen_bands = np.arange(nb) if screen_bands is None else np.asarray(screen_bands)
    sigma_bands = np.arange(nb) if sigma_bands is None else np.asarray(sigma_bands)
    target_bands = np.asarray(target_bands)
    omega = np.atleast_1d(omega)
    u_gl, w_gl = _cd_frequency_grid(frequency_split, n_main, n_tail)

    nt = len(target_bands)
    Sigma_res = np.zeros((len(omega), nt, nt), complex)
    Sigma_line = np.zeros_like(Sigma_res)
    Sigma_x = np.zeros((nt, nt), complex)
    screen_loss, sigma_loss = [], []
    external = Vk_cd[k_index][:, target_bands]

    for iq, weight in enumerate(geometry["qweight"]):
        # 1. 由所有活跃的占据—空态跃迁构造 chi 和 Wc。
        qdat = pack_chi_transitions(Ek, Vk_cd, Ef, geometry, iq, screen_bands)
        v = coulomb_matrix(bvec, density_Gvectors, layer_positions, dofs, geometry, iq,
                           eps_r, kappa, layer_quadrature)
        qdat = build_q_cache(qdat, v, u_gl, w_gl)

        # 2. 自能的中间态取 k-q，折回时同步重标记 G。
        ikq = geometry["ik_minus"][k_index, iq]
        shift = geometry["shift_minus"][k_index, iq]
        internal, loss = shift_coefficients(Vk_cd[ikq][:, sigma_bands], shift, geometry)
        F = self_energy_vertex(external, internal, geometry)
        Em = Ek[ikq, sigma_bands]

        # 3. 同一个外部子空间的所有 omega 复用虚轴投影。
        projection = _cd_state_projection(qdat, F)
        for iw, omega_abs in enumerate(omega):
            SR, SL = Sigma_cd(qdat, F, Em, omega_abs, Ef, eta_g,
                              scale, near_width, projection)
            Sigma_res[iw] += weight * SR
            Sigma_line[iw] += weight * SL

        # 交换单独输出；始终求和所有已导出的占据态，不受 sigma_bands 截断。
        if include_exchange:
            occupied = np.flatnonzero(Ek[ikq] < Ef)
            Uocc, _ = shift_coefficients(Vk_cd[ikq][:, occupied], shift, geometry)
            Focc = self_energy_vertex(external, Uocc, geometry)
            Sigma_x -= weight * np.einsum("mia,ij,mjb->ab", Focc.conj(), v, Focc, optimize=True)

        screen_loss.append(qdat["shift_loss"])
        sigma_loss.append(loss)
        if verbose:
            print(f"q {iq + 1}/{len(geometry['qfrac'])}: {len(qdat['dE'])} transitions", flush=True)

    result = dict(
        omega=omega, target_bands=target_bands, k_index=k_index,
        hf_energies=Ek[k_index, target_bands],
        sigma_c=Sigma_res + Sigma_line, sigma_line=Sigma_line, sigma_residue=Sigma_res,
        q_fractional=geometry["qfrac"], q_weights=geometry["qweight"],
        screen_shift_loss=np.array(screen_loss), sigma_shift_loss=np.array(sigma_loss),
        screen_bands=screen_bands, sigma_bands=sigma_bands,
        eta_g=eta_g, eps_r=eps_r, kappa=kappa,
    )
    if include_exchange:
        result["sigma_x"] = Sigma_x
        result["sigma_xc"] = Sigma_x[None] + result["sigma_c"]
    return result


def sigma_cd_diagonal_over_q(Ek, Vk_cd, Ef, geometry, target_band, omega_list,
                             q_indices, u_gl, w_gl, bvec, density_Gvectors,
                             layer_positions, dofs, eps_r, kappa, eta_g, scale,
                             near_width, layer_quadrature, withZ=False, domega=1e-3,
                             screen_bands=None, sigma_bands=None):
    """对给定 q 子集求和，得到对角自能 Sigma[k, target_band]（及可选的 Z 因子）。

    对一个 q 只构建一次 qdat（chi 与 Wc），在所有 k 点间复用；同一 (k,q) 的
    投影也复用，仅在不同 omega 上多次求 Sigma_cd，避免 O(Nk^2) 的跃迁打包。
    screen_bands 控制屏蔽用哪些带，sigma_bands 控制自能中间态用哪些带，
    均为全局 HF 带号，None 表示全带（与原 CD 代码一致）。
    """
    num_kpt = len(Ek)
    nb = Ek.shape[1]
    screen_bands = np.arange(nb) if screen_bands is None else np.asarray(screen_bands)
    sigma_bands = np.arange(nb) if sigma_bands is None else np.asarray(sigma_bands)
    sigma = np.zeros(num_kpt, complex)
    dsigma = np.zeros(num_kpt, complex)
    target = [target_band]
    for iq in q_indices:
        weight = geometry["qweight"][iq]
        qdat = pack_chi_transitions(Ek, Vk_cd, Ef, geometry, iq, screen_bands)
        v = coulomb_matrix(bvec, density_Gvectors, layer_positions, dofs, geometry, iq,
                           eps_r, kappa, layer_quadrature)
        qdat = build_q_cache(qdat, v, u_gl, w_gl)
        for ik in range(num_kpt):
            ikq = geometry["ik_minus"][ik, iq]
            shift = geometry["shift_minus"][ik, iq]
            internal, _ = shift_coefficients(Vk_cd[ikq][:, sigma_bands], shift, geometry)
            external = Vk_cd[ik][:, target]
            F = self_energy_vertex(external, internal, geometry)
            Em = Ek[ikq, sigma_bands]
            projection = _cd_state_projection(qdat, F)
            w = float(omega_list[ik])
            SR, SL = Sigma_cd(qdat, F, Em, w, Ef, eta_g, scale, near_width, projection)
            sigma[ik] += weight * (SR[0, 0] + SL[0, 0])
            if withZ:
                SRp, SLp = Sigma_cd(qdat, F, Em, w + domega, Ef, eta_g, scale, near_width, projection)
                SRm, SLm = Sigma_cd(qdat, F, Em, w - domega, Ef, eta_g, scale, near_width, projection)
                dsigma[ik] += weight * ((SRp[0, 0] + SLp[0, 0]) - (SRm[0, 0] + SLm[0, 0])) / (2 * domega)
    return sigma, dsigma


def save_sigma(filename, result):
    """结果字典直接写入 NPZ。"""
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(filename, **result)
