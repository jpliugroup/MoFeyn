# -*- coding: utf-8 -*-
"""能带结构绘图与带隙/带宽统计（对应 GW.py 的 bandstructure）。"""
import numpy as np
import matplotlib.pyplot as plt

from .mpi import rank


def bandstructure(Ek_QP, Ef, L, system_name, path, noccp):
    """沿 K-G-M-K' 高对称路径画出 GW 能带，并返回带隙/带宽/动能。"""
    num_k1 = L['num_k1']
    num_kpt = L['num_kpt']
    kvec = L['kvec']
    indmeshC = L['indmeshC']

    nptk = num_k1 // 3 + num_k1 // 2 + num_k1 // 6 + 1
    kline = np.zeros(nptk, float)
    ek = np.zeros((nptk, Ek_QP.shape[1]), float)
    ncn = Ek_QP.shape[1] // 2
    if indmeshC == 0:
        for ik in range(0, num_k1 // 3 + 1):  # (2/3,1/3)->(0,0) K to G
            ikr = ik
            ikt = (2 * num_k1 // 3) * num_k1 + (num_k1 // 3) - (2 * ikr * num_k1 + ikr)
            kline[ik] = np.linalg.norm(kvec[2 * ikr * num_k1 + ikr, 0:2])
            ek[ik] = Ek_QP[ikt] - Ef
        for ik in range(num_k1 // 3 + 1, num_k1 // 3 + num_k1 // 2 + 1):  # (0,0)->(0,1/2) G to M
            ikr = ik - num_k1 // 3
            ikt = 0 * num_k1 + ikr
            kline[ik] = kline[num_k1 // 3] + np.linalg.norm(kvec[0 * num_k1 + ikr, 0:2])
            ek[ik] = Ek_QP[ikt] - Ef
        for ik in range(num_k1 // 3 + num_k1 // 2 + 1, num_k1 // 3 + num_k1 // 2 + 1 + num_k1 // 6):  # M to Kp
            ikr = ik - num_k1 // 3 - num_k1 // 2
            ikt = 0 * num_k1 + (num_k1 // 2) + 2 * ikr * num_k1 + ikr
            kline[ik] = kline[num_k1 // 3 + num_k1 // 2] + np.linalg.norm(kvec[ikt, 0:2] - kvec[0 * num_k1 + (num_k1 // 2), 0:2])
            ek[ik] = Ek_QP[ikt] - Ef
    elif indmeshC == 1:
        for ik in range(0, num_k1 // 3 + 1):  # (1/6,5/6)->(1/2,1/2) K to G
            ikr = ik
            ikt = (num_k1 // 6) * num_k1 + (num_k1 // 6 * 5) + ikr * num_k1 - ikr
            kline[ik] = np.linalg.norm(kvec[ikt, 0:2] - kvec[(num_k1 // 6) * num_k1 + (num_k1 // 6 * 5), 0:2])
            ek[ik] = Ek_QP[ikt] - Ef
        for ik in range(num_k1 // 3 + 1, num_k1 // 3 + num_k1 // 2 + 1):  # (1/2,1/2)->(1/2,0) G to M
            ikr = ik - num_k1 // 3
            ikt = (num_k1 // 2) * num_k1 + (num_k1 // 2) - (0 * num_k1 + ikr)
            kline[ik] = kline[num_k1 // 3] + np.linalg.norm(kvec[ikt, 0:2] - kvec[(num_k1 // 2) * num_k1 + (num_k1 // 2), 0:2])
            ek[ik] = Ek_QP[ikt] - Ef
        for ik in range(num_k1 // 3 + num_k1 // 2 + 1, num_k1 // 3 + num_k1 // 2 + 1 + num_k1 // 6):  # M to Kp
            ikr = ik - num_k1 // 3 - num_k1 // 2
            ikt = (num_k1 // 2) * num_k1 + 0 + 2 * ikr * num_k1 + ikr
            kline[ik] = kline[num_k1 // 3 + num_k1 // 2] + np.linalg.norm(kvec[ikt, 0:2] - kvec[(num_k1 // 2) * num_k1 + 0, 0:2])
            ek[ik] = Ek_QP[ikt] - Ef
    else:
        raise ValueError(f'indmeshC must be 0 or 1, got {indmeshC}')

    plt.figure(figsize=(10, 10))
    for n in range(ncn * 2):
        plt.plot(kline, ek[:, n], 'b-')

    xlabels = [r'$K_s$', r'$\Gamma_s$', r'$M_s$', r'$\overline{K}_s$']
    plt.yticks(fontsize=22)
    plt.xticks((kline[0], kline[num_k1 // 3], kline[num_k1 // 3 + num_k1 // 2], kline[num_k1 // 3 + num_k1 // 2 + num_k1 // 6]), xlabels, fontsize=22)
    plt.xlim((kline[0], kline[-1]))
    plt.ylim((-.02, .02))
    plt.ylabel('Energy(eV)', fontsize=28)
    plt.tight_layout()
    plt.title(f'GWband of {system_name}', fontsize=22)
    plt.savefig(f"{path}/{system_name}_GWband.pdf", bbox_inches='tight')
    plt.close()

    indirGap = np.amin(Ek_QP[:, ncn + noccp]) - np.amax(Ek_QP[:, ncn + noccp - 1])
    dirGap = np.amin(Ek_QP[:, ncn + noccp] - Ek_QP[:, ncn + noccp - 1])
    bandwidth = np.amax(Ek_QP[:, ncn + noccp - 1]) - np.amin(Ek_QP[:, ncn + noccp - 1])
    print(f'Direct gap:{dirGap * 1000:.3f} meV')
    print(f'Indirect gap:{indirGap * 1000:.3f} meV')
    print(f'Bandwidth:{bandwidth * 1000:.3f} meV')

    Ek_QP_kin = 0.
    for ik in range(num_kpt):
        for ib in range(Ek_QP.shape[1]):
            enk0 = Ek_QP[ik, ib]
            if enk0 < Ef:
                Ek_QP_kin += enk0
    Ek_QP_kin = Ek_QP_kin / num_kpt
    print(f'Ek_QP kinetic energy:{Ek_QP_kin} eV for nQP={Ek_QP.shape[1]}')

    return dirGap, indirGap, bandwidth, Ek_QP_kin
