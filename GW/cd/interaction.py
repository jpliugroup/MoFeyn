# -*- coding: utf-8 -*-
"""层分辨 Coulomb 矩阵（围道积分用），含动量单元平均和每摩尔胞归一化。"""
import numpy as np
from .cell_integral import cell_average_cart

E2_EV_ANGSTROM = 14.3996454784255


def coulomb_matrix(bvec, density_Gvectors, layer_positions, dofs, geometry, iq,
                   eps_r, kappa, layer_quadrature=16):
    """v[lQ,l'Q'] = delta_QQ' <2πe² exp(-r|zl-zl'|)/(eps_r A_M r)>。

    r=sqrt(|q+Q|²+kappa²)。同层沿用 v6 解析积分；层间采用二维 Gauss 积分。
    """
    area = (2 * np.pi) ** 2 / abs(np.linalg.det(bvec))
    factor = 2 * np.pi * E2_EV_ANGSTROM / (eps_r * area)
    centers = geometry["qcenter"][iq] @ bvec + density_Gvectors
    cell = bvec * geometry["qwidth"][iq, :, None]
    same_layer = cell_average_cart(centers, cell, 1, kappa) * factor

    nl, nq = dofs["layer"], len(centers)
    v = np.zeros((nl, nq, nl, nq), complex)
    if nl == 1:
        return np.diag(same_layer).astype(complex)

    x, w = np.polynomial.legendre.leggauss(layer_quadrature)
    delta = np.array([[a / 2, b / 2] for a in x for b in x]) @ cell
    weights = np.outer(w, w).ravel() / 4
    r = np.sqrt(np.sum((centers[:, None] + delta[None])**2, axis=-1) + kappa**2)
    for l in range(nl):
        for lp in range(nl):
            distance = abs(layer_positions[l] - layer_positions[lp])
            if distance == 0:
                values = same_layer
            else:
                values = factor * ((np.exp(-r * distance) / r) @ weights)
            v[l, :, lp, :] = np.diag(values)
    return v.reshape(nl * nq, nl * nq)
