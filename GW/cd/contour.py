# -*- coding: utf-8 -*-
"""CD 频率积分（围道积分用）。"""
import numpy as np
from .screening import Wc_of_z, _cd_projected_Wdiv


def _cd_frequency_grid(split, n_main, n_tail):
    """原版正虚轴网格，覆盖 [0,∞)；split 不是频率截止。"""
    p1, p2 = min(.02, .1 * split), min(.3, .5 * split)
    sizes = [n_main // 3 + (j < n_main % 3) for j in range(3)]
    us, ws = [], []
    for lo, hi, n in zip([0., p1, p2], [p1, p2, split], sizes):
        x, w = np.polynomial.legendre.leggauss(n)
        us.append(lo + (hi - lo) * (x + 1) / 2)
        ws.append((hi - lo) * w / 2)
    x, w = np.polynomial.legendre.leggauss(n_tail)
    t = (x + 1) / 2
    us.append(split + split * t / (1 - t))
    ws.append(w * .5 * split / (1 - t)**2)
    return np.concatenate(us), np.concatenate(ws)


def _cd_state_projection(qdat, F):
    """投影在不同 omega 之间复用。F 的形状为 [中间带,通道,目标带]。"""
    FW = np.einsum("mia,uij,mjb->umab", F.conj(), qdat["Wc_iu"], F, optimize=True)
    A0 = np.einsum("mia,ij,mjb->mab", F.conj(), qdat["Wc_0"], F, optimize=True)
    return FW, A0


def _cd_finite_channel(FW, Fg, d, sign, eta, scale, u_gl, w_gl, divided_difference):
    """原版极点匹配减除：h(zg)=Fg。返回 residue, line，二者均为复矩阵。"""
    D = complex(d, sign * eta)
    zg = -D
    lam = scale
    u = u_gl[:, None, None]
    h = Fg * (lam * lam - D * D) / (lam * lam + u * u)

    terms = []
    # 原版的标量 FW.conj() 在带矩阵中必须改成共轭转置。
    for direction, values in ((1, FW), (-1, FW.conj().transpose(0, 2, 1))):
        denom = D + direction * 1j * u_gl
        near = abs(denom) < 1e-10
        quotient = np.empty_like(values)
        np.divide(values - h, denom[:, None, None], out=quotient,
                  where=~near[:, None, None])
        for j in np.flatnonzero(near):
            z = direction * 1j * u_gl[j]
            quotient[j] = divided_difference(z) - Fg * (z + zg) / (lam * lam - z * z)
        terms.append(quotient)

    regular = -np.einsum("u,uab->ab", w_gl, terms[0] + terms[1]) / (2 * np.pi)
    analytic = Fg * (D + sign * lam) / (2 * lam)
    residue = sign * Fg * (.5 if d == 0 else float(sign * d > 0))
    return residue, regular + analytic - residue


def Sigma_cd(qdat, F, Em, omega_abs, Ef, eta_g=.001,
             scale=.1, near_width=.015, projection=None):
    """单个 q 的有限 η CD 自能，返回 SR, SL；不包含 q 积分权重。

    SR 为 G 极点留数，SL 为虚轴积分，Sigma_c=SR+SL。
    full spin/full valley 已在 F 和 W 中，不再乘简并因子。
    """
    if projection is None:
        projection = _cd_state_projection(qdat, F)
    FW, A0 = projection
    u_gl, w_gl = qdat["u_gl"], qdat["w_gl"]
    u = u_gl[:, None, None]
    nt = F.shape[-1]
    SR = np.zeros((nt, nt), complex)
    SL = np.zeros_like(SR)
    d = omega_abs - Em
    s = np.where(Em < Ef, -1, 1)

    for m in range(len(Em)):
        D = d[m] + 1j * s[m] * eta_g
        if abs(d[m]) < max(near_width, 4 * eta_g):
            # 靠近 G 极点：原版的极点匹配解析减除。
            zg = -D
            Wg = Wc_of_z(qdat, zg)
            Fg = F[m].conj().T @ Wg @ F[m]
            residue, line = _cd_finite_channel(
                FW[:, m], Fg, d[m], s[m], eta_g, scale, u_gl, w_gl,
                divided_difference=lambda z: _cd_projected_Wdiv(qdat, z, zg, F[m], Wg),
            )
            SR += residue
            SL += line
        else:
            # 远通道：原版的静态减除，只有出现留数时才需要 W(zg)。
            ref = A0[m] * scale**2 / (scale**2 + u * u)
            Np = FW[:, m] - ref
            Nm = FW[:, m].conj().transpose(0, 2, 1) - ref
            SL += -.5 * A0[m] * scale / (D + np.sign(d[m]) * scale)
            SL -= np.einsum("u,uab->ab", w_gl, Np / (D + 1j * u) + Nm / (D - 1j * u)) / (2 * np.pi)
            if s[m] * d[m] > 0:
                Wg = Wc_of_z(qdat, -D)
                SR += s[m] * (F[m].conj().T @ Wg @ F[m])
    return SR, SL
