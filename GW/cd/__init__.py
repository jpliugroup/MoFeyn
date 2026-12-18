# -*- coding: utf-8 -*-
"""围道积分（CD）自能子包，输入适配为 GW.py 的数据（Ek/Vk/Ef/kvec/Gvec/bvec）。"""
from .geometry import to_cd_layout, prepare_geometry, shift_coefficients, build_lam, self_energy_vertex
from .interaction import coulomb_matrix
from .screening import pack_chi_transitions, chi_of_z, Wc_of_z, build_q_cache
from .contour import _cd_frequency_grid, _cd_state_projection, Sigma_cd
from .self_energy import prepare_cd, compute_self_energy, save_sigma, sigma_cd_diagonal_over_q

__all__ = [
    "to_cd_layout", "prepare_geometry", "shift_coefficients", "build_lam", "self_energy_vertex",
    "coulomb_matrix", "pack_chi_transitions", "chi_of_z", "Wc_of_z", "build_q_cache",
    "_cd_frequency_grid", "_cd_state_projection", "Sigma_cd",
    "prepare_cd", "compute_self_energy", "save_sigma", "sigma_cd_diagonal_over_q",
]
