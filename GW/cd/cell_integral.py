# -*- coding: utf-8 -*-
"""解析的元胞平均库仑积分（来自围道积分代码 v6，公式未变）。"""
import numpy as np


def cell_average_cart(q, reciprocal, nk, kappa):
    """mean 1/sqrt(|q+delta|^2+kappa^2) over the B/nk parallelogram."""
    q = np.asarray(q, dtype=float)
    sign = np.where((q[..., 0] < 0) | ((q[..., 0] == 0) & (q[..., 1] < 0)), -1., 1.)
    q = q * sign[..., None]
    basis = np.asarray(reciprocal, dtype=float) / nk
    corners = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]]) @ basis
    if np.linalg.det(basis) < 0:
        corners = corners[::-1]
    area = abs(np.linalg.det(basis))
    x = [q[..., 0] + v[0] for v in corners]
    y = [q[..., 1] + v[1] for v in corners]
    radius = [np.sqrt(a * a + b * b + kappa * kappa) for a, b in zip(x, y)]
    boundary = np.zeros(q.shape[:-1])
    for i in range(4):
        j = (i + 1) % 4
        edge = corners[j] - corners[i]
        length = np.linalg.norm(edge)
        tx, ty = edge / length
        normal = x[i] * ty - y[i] * tx
        tangent = x[i] * tx + y[i] * ty
        height = np.sqrt(normal * normal + kappa * kappa)
        boundary += normal * (np.arcsinh((tangent + length) / height) - np.arcsinh(tangent / height))
    solid = np.zeros_like(boundary)
    for i, j, k in ((0, 1, 2), (0, 2, 3)):
        a = corners[j] - corners[i]
        b = corners[k] - corners[i]
        numerator = kappa * (a[0] * b[1] - a[1] * b[0])
        dotij = x[i] * x[j] + y[i] * y[j] + kappa * kappa
        dotjk = x[j] * x[k] + y[j] * y[k] + kappa * kappa
        dotki = x[k] * x[i] + y[k] * y[i] + kappa * kappa
        denominator = (radius[i] * radius[j] * radius[k] + dotij * radius[k] +
                       dotjk * radius[i] + dotki * radius[j])
        solid += 2 * np.arctan2(numerator, denominator)
    result = (boundary - kappa * solid) / area
    if not np.all(np.isfinite(result)) or np.any(result <= 0):
        raise ArithmeticError('Nonpositive or nonfinite cell-integrated Coulomb kernel')
    return result
