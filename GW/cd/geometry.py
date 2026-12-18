# -*- coding: utf-8 -*-
"""动量折回与 full spin/full valley 密度顶角（围道积分用）。

输入采用 GW.py 的数据：kvec、Gvec、bvec 及 dofs(spin/valley/layer/sublattice)。
波函数按 GW.py 约定 (Nk,band,nG,gsgv,nsub)，由 to_cd_layout 转为围道积分内部
的 (Nk,spin,valley,G,layer,sublattice,band) 顺序。
"""
from itertools import product
import numpy as np


def to_cd_layout(Vk, dofs):
    """把 GW.py 的 Vk (Nk,band,nG,gsgv,nsub) 转成 (Nk,D,band)，D=spin*valley*G*layer*sublattice。

    假定 gsgv=spin*valley（valley 最快）且 nsub=layer*sublattice（sublattice 最快），
    与 GW.py 的 reshape('ksGan->knGsa') 内部顺序一致。
    """
    Nk, nband, nG, gsgv, nsub = Vk.shape
    ns, nv = dofs['spin'], dofs['valley']
    nl, na = dofs['layer'], dofs['sublattice']
    if ns * nv != gsgv or nl * na != nsub:
        raise ValueError('dofs 与 Vk 形状不一致：spin*valley != gsgv 或 layer*sublattice != nsub')
    v = Vk.reshape(Nk, nband, nG, ns, nv, nl, na)
    v = np.transpose(v, (0, 3, 4, 2, 5, 6, 1))  # (Nk,ns,nv,nG,nl,na,nband)
    return np.ascontiguousarray(v.reshape(Nk, -1, nband))


def _density_Gvectors(Gvec, bvec):
    """密度的 Q 取所有 G 差矢（与围道积分原版 HFData 默认一致）。"""
    differences = Gvec[:, None] - Gvec[None, :]
    Qfrac = np.rint(differences @ np.linalg.inv(bvec))
    return np.unique(Qfrac.reshape(-1, 2), axis=0) @ bvec


def kqmap(kfrac, qfrac):
    """找 k+q 的网格索引及整数 G 平移，kfrac[index]+shift=k+q。"""
    index = np.empty((len(kfrac), len(qfrac)), dtype=int)
    shifts = np.empty((len(kfrac), len(qfrac), 2), dtype=int)
    for ik, k in enumerate(kfrac):
        for iq, q in enumerate(qfrac):
            delta = k + q - kfrac
            shift = np.rint(delta).astype(int)
            matches = np.flatnonzero(np.max(abs(delta - shift), axis=1) < 1e-8)
            if len(matches) != 1:
                raise ValueError("k 网格必须包含唯一的 k±q 折回点。")
            index[ik, iq] = matches[0]
            shifts[ik, iq] = shift[matches[0]]
    return index, shifts


def prepare_geometry(kvec, Gvec, bvec, dofs, density_Gvectors=None, *, fold=None):
    """建立与完整均匀 k 网格闭合的 q 网格；偶数方向保留边界半权。"""
    kfrac = kvec @ np.linalg.inv(bvec)
    wrapped = np.round(kfrac % 1, 10)
    wrapped[wrapped == 1] = 0
    axes = [np.unique(wrapped[:, a]) for a in (0, 1)]
    shape = tuple(len(axis) for axis in axes)
    uniform = all(np.allclose(np.diff(np.r_[axis, axis[0] + 1]), 1 / len(axis))
                  for axis in axes)
    if np.prod(shape) != len(kfrac) or not uniform:
        raise ValueError("这里采用完整均匀 k 网格，不插值 HF 波函数。")

    nodes, centers, widths = [], [], []
    for n in shape:
        x = np.arange(-(n // 2), n // 2 + 1) / n
        edges = np.r_[-.5, (x[:-1] + x[1:]) / 2, .5]
        nodes.append(x)
        centers.append((edges[:-1] + edges[1:]) / 2)
        widths.append(np.diff(edges))
    pairs = list(product(range(len(nodes[0])), range(len(nodes[1]))))
    qfrac = np.array([[nodes[0][i], nodes[1][j]] for i, j in pairs])
    qcenter = np.array([[centers[0][i], centers[1][j]] for i, j in pairs])
    qwidth = np.array([[widths[0][i], widths[1][j]] for i, j in pairs])

    # G 可以有公共半整数偏移，但所有 G 差矢及 Q 都是整数倒格矢。
    gvec = np.rint((Gvec - Gvec[0]) @ np.linalg.inv(bvec)).astype(int)
    if density_Gvectors is None:
        density_Gvectors = _density_Gvectors(Gvec, bvec)
    Qvec = np.rint(density_Gvectors @ np.linalg.inv(bvec)).astype(int)
    if fold is None:
        ik_plus, shift_plus = kqmap(kfrac, qfrac)
        ik_minus, shift_minus = kqmap(kfrac, -qfrac)
    else:
        ik_plus, shift_plus = fold(qfrac)
        ik_minus, shift_minus = fold(-qfrac)
    return dict(kfrac=kfrac, qfrac=qfrac, qcenter=qcenter, qwidth=qwidth,
                qweight=np.prod(qwidth, axis=1), shape=shape,
                gvec=gvec, Qvec=Qvec, density_Gvectors=density_Gvectors, dofs=dofs,
                glookup={tuple(g): i for i, g in enumerate(gvec)},
                ik_plus=ik_plus, shift_plus=shift_plus,
                ik_minus=ik_minus, shift_minus=shift_minus)


def shift_coefficients(Vk, shift, geometry):
    """C_unfold(G)=C_fold(G+shift)；基组外的系数置零，不重新归一化。"""
    dofs = geometry["dofs"]
    shape = (dofs["spin"], dofs["valley"], len(geometry["gvec"]),
             dofs["layer"], dofs["sublattice"], Vk.shape[-1])
    source = Vk.reshape(shape)
    shifted = np.zeros_like(source)
    for ig, g in enumerate(geometry["gvec"]):
        jg = geometry["glookup"].get(tuple(g + shift))
        if jg is not None:
            shifted[:, :, ig] = source[:, :, jg]
    shifted = shifted.reshape(Vk.shape)
    loss = np.sum(abs(Vk)**2, axis=0) - np.sum(abs(shifted)**2, axis=0)
    return shifted, float(np.max(loss, initial=0.))


def build_lam(Vleft, Vright, geometry):
    """LAM[lQ,n,m] = <n,k+q|P_l exp(i(q+Q)r)|m,k>。

    显式保留 spin、valley、layer。输入都是一个 k 点的 [系数,带] 数组。
    """
    dofs = geometry["dofs"]
    ns, nv = dofs["spin"], dofs["valley"]
    nl, na = dofs["layer"], dofs["sublattice"]
    ng, nq = len(geometry["gvec"]), len(geometry["Qvec"])
    left = Vleft.reshape(ns, nv, ng, nl, na, -1)
    right = Vright.reshape(ns, nv, ng, nl, na, -1)
    LAM = np.zeros((nl, nq, Vleft.shape[-1], Vright.shape[-1]), complex)
    for iQ, Q in enumerate(geometry["Qvec"]):
        for ig, g in enumerate(geometry["gvec"]):
            jg = geometry["glookup"].get(tuple(g + Q))
            if jg is not None:
                LAM[:, iQ] += np.einsum("svlan,svlam->lnm", left[:, :, jg].conj(),
                                         right[:, :, ig], optimize=True)
    return LAM.reshape(nl * nq, Vleft.shape[-1], Vright.shape[-1])


def self_energy_vertex(Vk, Vkq, geometry):
    """F[m,lQ,a] = <m,k-q|P_l exp(-i(q+Q)r)|a,k>。"""
    return build_lam(Vk, Vkq, geometry).conj().transpose(2, 0, 1)
