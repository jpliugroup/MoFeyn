# -*- coding: utf-8 -*-
"""跃迁打包、chi_of_z、Wc_of_z 和 qdat 数据结构（围道积分用）。"""
import numpy as np
from .geometry import shift_coefficients, build_lam


def pack_chi_transitions(Ek, Vk, Ef, geometry, iq, bands):
    """打包 Wbar(q,z)=W_phys(q,-z) 所需的跃迁，spin/valley 已显式计入。"""
    LTR, dE, sgn = [], [], []
    loss = 0.
    for ik in range(len(Ek)):
        ikq = geometry["ik_plus"][ik, iq]
        shift = geometry["shift_plus"][ik, iq]
        Ekq = Ek[ikq, bands]
        Em = Ek[ik, bands]
        Vkq, error = shift_coefficients(Vk[ikq][:, bands], shift, geometry)
        loss = max(loss, error)
        occ_m = np.flatnonzero(Em < Ef)
        emp_m = np.flatnonzero(Em > Ef)
        occ_n = np.flatnonzero(Ekq < Ef)
        emp_n = np.flatnonzero(Ekq > Ef)

        for n, m, sign in ((emp_n, occ_m, 1), (occ_n, emp_m, -1)):
            if len(n) == 0 or len(m) == 0:
                continue
            LAM = build_lam(Vkq[:, n], Vk[ik][:, bands][:, m], geometry)
            LTR.append(LAM.transpose(1, 2, 0).reshape(len(n) * len(m), -1))
            dE.append((Em[m][None, :] - Ekq[n][:, None]).ravel())
            sgn.append(np.full(len(n) * len(m), sign))

    nc = geometry["dofs"]["layer"] * len(geometry["Qvec"])
    if LTR:
        LTR = np.concatenate(LTR)
        # 与 v6 一样，同时反转 dE 和 sgn，明确构造 chi_phys(q,-z)。
        dE = -np.concatenate(dE)
        sgn = -np.concatenate(sgn)
        active = np.linalg.norm(LTR, axis=1) > 1e-14
        LTR, dE, sgn = LTR[active], dE[active], sgn[active]
    else:
        LTR = np.empty((0, nc), complex)
        dE, sgn = np.empty(0), np.empty(0)
    return dict(LTR=LTR, dE=dE, sgn=sgn, num_kpt=len(Ek), shift_loss=loss)


def chi_of_z(qdat, z, eta=0.):
    """原版的谱求和；显式 full spin/full valley 下 gdeg=1。"""
    w = qdat["sgn"] / (z + 1j * eta * qdat["sgn"] + qdat["dE"])
    LTR = qdat["LTR"]
    return (LTR.conj().T @ (w[:, None] * LTR)) / qdat["num_kpt"]


def Wc_of_z(qdat, z, eta=0.):
    """解 (I-v chi) Wc = v chi v；CD 中 eta_chi=0。"""
    chi = chi_of_z(qdat, z, eta)
    v = qdat["v"]
    vchi = v @ chi
    return np.linalg.solve(np.eye(len(v)) - vchi, vchi @ v)


def build_q_cache(qdat, v, u_gl, w_gl):
    """为一个 q 计算静态及虚轴 Wc，直接写入 qdat 字典。"""
    qdat = dict(qdat)
    qdat["v"] = v
    qdat["u_gl"] = u_gl
    qdat["w_gl"] = w_gl
    qdat["Wc_0"] = Wc_of_z(qdat, 0j)
    qdat["Wc_iu"] = np.array([Wc_of_z(qdat, 1j * u) for u in u_gl])
    return qdat


def _cd_projected_Wdiv(qdat, z, zg, F, Wg):
    """原版 resolvent 差商，用于积分节点恰好碰到 G 极点的可去奇点。"""
    w = -qdat["sgn"] / ((z + qdat["dE"]) * (zg + qdat["dE"]))
    LTR = qdat["LTR"]
    cd = (LTR.conj().T @ (w[:, None] * LTR)) / qdat["num_kpt"]
    fullz = Wc_of_z(qdat, z) + qdat["v"]
    fullg = Wg + qdat["v"]
    return F.conj().T @ fullz @ cd @ fullg @ F
