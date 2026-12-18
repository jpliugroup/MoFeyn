"""Keep the separate layer, scalar and double-gate kernels of the reference solvers."""
import numpy as np
from numpy import pi, sqrt
from numpy.linalg import norm


class Coulomb:
    def __init__(self, space, eps_r, screening):
        self.eps_r = eps_r
        self.scale = 14.4*2*pi/space.area
        self.ds = screening
        self.threshold = 1e-7*2*pi/space.length/space.mesh[1]
        self.d0 = space.d0
        self.positions = np.arange(space.layers)*space.d0

    def layer_kernel(self):
        from numba import njit
        kappa, d0, cutoff = 1/self.ds, self.d0, self.threshold

        @njit
        def layer(q, l1, l2):
            if norm(q)>cutoff:
                if l1==l2:
                    return 1./sqrt(norm(q)**2+kappa**2)
                return 1./norm(q)*np.exp(-norm(q)*d0*np.absolute(l1-l2))
            return 0.0
        return layer

    def double_gate(self):
        from numba import njit
        ds, scale, cutoff = self.ds, self.scale, self.threshold

        @njit
        def gate(q):
            if norm(q)>cutoff:
                return scale/norm(q)*np.tanh(norm(q)*ds)
            return 0.0
        return gate

    def scalar(self, q, Gvec):
        kappa = 1/self.ds
        values = np.zeros(len(Gvec))
        for i,G in enumerate(Gvec):
            radius = norm(q+G)
            if radius > 1e-12:
                values[i] = 1./sqrt(radius**2+kappa**2)
        return values*self.scale/self.eps_r
