"""All-band plane waves. Units are eV, Å and Å⁻¹. The last axis varies fastest."""
from functools import cached_property
import numpy as np
from .basis import basis, dimension, filling, layer_count, mesh, validate_filling


def chemical_potential(Ek, target, output=True):
    """Original zero-temperature HF bisection, including the value at equality."""
    lo, hi = Ek.min(), Ek.max()
    for _ in range(100):
        mu = (lo+hi)/2.
        occ = np.sum(np.heaviside(mu-Ek, 1.))/len(Ek)
        if abs(occ-target) < 1e-7:
            return mu
        if occ > target:
            hi = mu
        else:
            lo = mu
    if output:
        print("The occupation number can't be reached!!!!!!")
        print('The filling factor is', occ)
    return mu


def partition(n, size):
    width, extra = divmod(n, size)
    edges = [i*width + min(i, extra) for i in range(size+1)]
    return [range(a,b) for a,b in zip(edges, edges[1:])]


def linear_potential(m):
    """Layer energies for top minus bottom bias, in eV."""
    n = layer_count(m)
    bias = m.get('bias',0.)
    return np.linspace(bias/2, -bias/2, n) if n>1 else np.zeros(1)


def reciprocal(m):
    return np.array([[m['b1x'],m['b1y']], [m['b2x'],m['b2y']]], dtype=float)


class PlaneWaves:
    """A common periodic gauge for all layers, spins and valleys."""

    def __init__(self, model, bvec, length=None):
        from .interaction import Coulomb
        validate_filling(model)
        if not 1 <= model['nD'] <= 21 or model['nD']%2 == 0:
            raise ValueError('The centered plane-wave grid needs odd nD between 1 and 21')
        self.bvec = np.asarray(bvec, dtype=float)
        self.mesh = mesh(model)
        self.center = model['center']
        self.nD, self.layers = model['nD'], layer_count(model)
        self.d = dimension(model)
        self.filling = filling(model)
        self.d0 = model.get('spacing', 3.35)
        self.dofs = dict(basis(model))
        del self.dofs['G']
        if length is None:
            # Match the RMG arithmetic on 120-degree equal-length lattices.
            a,b = self.bvec
            aa = np.linalg.norm(np.r_[a,0.])**2
            if np.allclose([b@b, a@b], [aa, -aa/2], rtol=1e-14, atol=0):
                r = 2*np.pi*np.array([b[1],-b[0],0.])/(aa*np.sqrt(3.)/2)
                length = np.linalg.norm(r)
            else:
                area = (2*np.pi)**2/abs(np.linalg.det(self.bvec))
                length = np.sqrt(2*area/np.sqrt(3.))
        self.length = float(length)
        self.area = self.length**2*np.sqrt(3.)/2
        self.coulomb = Coulomb(self, model['eps_r'], model.get('screening', 400.))
        self.vertex = DensityVertex(self.nD, self.layers)
        nx,ny = self.mesh
        x,y = np.indices(self.mesh).reshape(2,-1)
        x -= self.center*(nx//2)
        y -= self.center*(ny//2)
        self.kvec = x[:,None]*self.bvec[0]/nx + y[:,None]*self.bvec[1]/ny
        x,y = self.vertex.indices.T
        self.Gvec = x[:,None]*self.bvec[0] + y[:,None]*self.bvec[1]

    @classmethod
    def from_state(cls, model, geom):
        if model.get('kind') == 'tmg':
            from common.models.twisted import geometry
            space = cls(model, geometry(model)[1])
        elif model.get('kind') == 'plane-wave':
            space = cls(model, reciprocal(model))
        else:
            space = cls(model,geom['bvec'],geom['Ls'])
        for name in ('kvec', 'Gvec', 'bvec'):
            if not np.allclose(getattr(space,name),geom[name],rtol=0,atol=1e-12):
                raise ValueError(f'HF {name} disagrees with the declared grid')
        if (space.filling != geom['filling'] or space.d0 != geom['d0'] or
                not np.isclose(space.length,geom['Ls'],rtol=1e-13,atol=0)):
            raise ValueError('Inconsistent HF filling or lattice lengths')
        return space

    def fold(self, q, sign=1, difference=False):
        """Return k′, g1, g2 for k ± q = k′ + g·B. TDHF q starts at Γ."""
        nx,ny = self.mesh
        u,v = np.divmod(np.atleast_1d(q), ny)
        if self.center and not difference:
            u -= nx//2
            v -= ny//2
        return self.fold_steps(sign*u,sign*v)

    def fold_steps(self, u, v):
        nx,ny = self.mesh
        x,y = np.divmod(np.arange(nx*ny)[:,None], ny)
        gx,i = np.divmod(x+u, nx)
        gy,j = np.divmod(y+v, ny)
        return i*ny+j, gx, gy

    def fold_cd(self, qfrac):
        # CD retains both half-weight endpoints of each even axis.
        steps = qfrac*self.mesh
        if not np.allclose(steps,np.rint(steps),rtol=0,atol=1e-10):
            raise ValueError('CD transfers do not close on the model mesh')
        ids,x,y = self.fold_steps(*np.rint(steps).astype(int).T)
        return ids, np.stack([x,y],axis=-1)


class DensityVertex:
    """Unit orbital density, projected onto the finite G grid without wrapping."""

    def __init__(self, nD, layers):
        self.nD, self.layers = nD, layers
        self.indices = np.indices((nD,nD)).reshape(2,-1).T - nD//2

    @cached_property
    def plus(self):
        n = self.nD
        x,y = (self.indices[:,None]+self.indices[None,:]+n//2).transpose(2,0,1)
        return np.where((x>=0)&(x<n)&(y>=0)&(y<n), x*n+y, 1000)

    @property
    def minus(self):
        return self.plus[:,::-1].copy()

    def packed_pairs(self):
        """Preserve Q-major, G-minor order and transposed-pair energy indices."""
        n = len(self.indices)
        iq, base = np.nonzero(self.plus.T < n)
        shifted = self.plus[base, iq]
        offsets = np.r_[0,np.cumsum(np.bincount(iq, minlength=n))]
        index = np.full((n,n), -1, dtype=np.int64)
        index[shifted,base] = np.arange(len(base))
        reverse = index[base,shifted]
        if np.any(reverse < 0):
            raise ValueError('Missing transposed G pair')
        state = np.arange(8*n*self.layers).reshape(4,n,self.layers,2)
        return offsets, base, shifted, reverse, state.transpose(1,2,0,3).reshape(n,self.layers,8)

    @cached_property
    def sector_rows(self):
        width = 2*self.layers
        rows = np.arange(len(self.indices)*width).reshape(-1,width)
        return [(rows[col<len(rows)].ravel(), rows[col[col<len(rows)]].ravel())
                for col in self.plus.T]

    def shift_sector(self, U, iq):
        out = np.zeros_like(U)
        dst,src = self.sector_rows[iq]
        out[dst,:] = U[src,:]
        return out

    def unfold(self, padded, indices, gx, gy):
        """Fetch C(k′,G+g) from RPA's padded array. Both ±1 overflows read the zero edge."""
        d = padded.shape[-1]
        result = np.empty((len(indices),d,d),dtype=complex)
        axis = np.arange(self.nD)
        for k,j in enumerate(indices):
            result[k] = padded[j][:,axis+gx[k]][:,:,axis+gy[k]].reshape(d,d)
        return result

    def band_order(self, U):
        order = U.reshape(len(U),4,len(self.indices),2*self.layers,U.shape[-1])
        return np.ascontiguousarray(np.einsum('ksGan->knGsa',order))


def pauli():
    sigma=np.zeros((4, 2, 2), 'complex')
    sigma[0]=np.array([[1, 0], [0, 1]])
    sigma[1]=np.array([[0, 1], [1, 0]])
    sigma[2]=np.array([[0, -1j], [1j, 0]])
    sigma[3]=np.array([[1, 0], [0, -1]])
    return sigma


def hf_model(space, comm, path, bare, onsite):
    """Connect a plane-wave H0 to the original distributed SCF interface."""
    from types import SimpleNamespace
    nk = len(space.kvec)
    subsets = partition(nk,comm.size)
    local = subsets[comm.rank]
    return SimpleNamespace(space=space, comm=comm, rank=comm.rank, size=comm.size,
        path=path, kvec=space.kvec, bvec=space.bvec, Gvec=space.Gvec,
        num_kpt=nk, num_G=len(space.Gvec), nall=space.d, nhalf=space.d//2,
        nsub=2*space.layers, N1=space.layers, sigma=pauli(), eps_r=space.coulomb.eps_r,
        Ls=space.length, d0=space.d0, filling=float(space.filling),
        k_subset=space.kvec[local], kind_subsets=subsets,
        make_hamk_all=bare, Uinput=onsite)
