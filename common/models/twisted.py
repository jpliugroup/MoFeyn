"""Twisted graphene in the periodic plane-wave gauge of the local BM reference.

N layers above M layers. The layer index increases downwards. TBG is M=N=1.
A single-particle provider only. All interactions and iterations live in the
same modules as the other continuum models.
"""
import math


def geometry(m):
    """Return q1 and the two reciprocal rows (inverse angstrom)."""
    k = 8*math.pi/(3*m['a'])*math.sin(math.radians(m['theta'])/2)
    x = math.sqrt(3)*k/2
    return (0.,-k), ((x,1.5*k),(-x,1.5*k))


def stacking_links(m):
    """Yield (upper layer, chirality) for every untwisted bond, top to bottom."""
    for start, key in ((0,'N'),(m['N'],'M')):
        stacking = m['stack'+key]
        first = 1 if stacking in ('ABC','ABA') else -1
        for i in range(m[key]-1):
            alternate = stacking in ('ABA','BAB') and i%2
            yield start+i, -first if alternate else first


class TwistedGraphene:
    def __init__(self, m):
        import numpy as np
        from common.continuum import PlaneWaves
        self.m = m
        q1, b = geometry(m)
        self.space = PlaneWaves(m,b)
        self.q1 = np.array(q1)
        self.width = self.space.d//4
        self.onsite = np.linspace(m['bias']/2,-m['bias']/2,self.space.layers)
        self.links = list(stacking_links(m))
        self.g = np.arange(len(self.space.Gvec))
        # H(top G, bottom G+s). The opposite valley reverses s and conjugates T.
        self.tunnels = {}
        for xi in (1,-1):
            channels = []
            for j,(u,v) in enumerate(((0,0),(1,0),(0,1))):
                phase = np.exp(1j*xi*j*2*np.pi/3)
                t = np.array([[m['wAA'],m['wAB']*phase.conjugate()],
                              [m['wAB']*phase,m['wAA']]])
                q = len(self.g)//2 + xi*(u*m['nD']+v)
                shifted = self.space.vertex.plus[:,q]
                keep = shifted < len(self.g)
                channels.append((self.g[keep],shifted[keep],t))
            self.tunnels[xi] = channels

    def sector(self, k, xi):
        """One spin, one valley. Matrix rows and columns are (G, layer, A/B)."""
        import numpy as np
        if xi not in (1,-1):
            raise ValueError('Valley must be ±1')
        m, g = self.m, self.g
        n = m['N']
        nl = self.space.layers
        shape = (len(g),nl,2)
        h = np.zeros(shape+shape,complex)
        phase = np.exp(1j*xi*math.radians(m['theta'])/2)
        momenta = []
        for stack,rot in ((1,phase),(2,phase.conjugate())):
            p = k + self.space.Gvec + xi*stack*self.q1
            momenta.append(rot*(xi*p[:,0]-1j*p[:,1]))
        for l in range(nl):
            z = -m['hbar_v']*momenta[int(l>=n)]
            h[g,l,0,g,l,0] = h[g,l,1,g,l,1] = self.onsite[l]
            h[g,l,0,g,l,1] = z
            h[g,l,1,g,l,0] = z.conj()
        for l,chirality in self.links:
            p = momenta[int(l>=n)]
            block = np.empty((len(g),2,2),complex)
            block[:,0,0] = block[:,1,1] = m['hbar_v4']*p
            block[:,0,1] = m['hbar_v3']*p.conj()
            block[:,1,0] = m['gamma1']
            if chirality < 0:
                block = block.conj().swapaxes(1,2)
            h[g,l,:,g,l+1,:] = block
            h[g,l+1,:,g,l,:] = block.conj().swapaxes(1,2)
        for top,bottom,t in self.tunnels[xi]:
            h[top,n-1,:,bottom,n,:] = t
            h[bottom,n,:,top,n-1,:] = t.conj().T
        return h.reshape(self.width,self.width)

    def bare(self, points, onsite=None):
        import numpy as np
        w = self.width
        out = np.zeros((len(points),4*w,4*w),complex)
        for i,k in enumerate(points):
            for v,xi in enumerate((1,-1)):
                h = self.sector(k,xi)
                for spin in (0,1):
                    j = (2*spin+v)*w
                    out[i,j:j+w,j:j+w] = h
        return out


def build_model(m, comm, path):
    from common.continuum import hf_model
    model = TwistedGraphene(m)
    return hf_model(model.space,comm,path,model.bare,model.onsite)


def band_path(m, xi=1):
    """Eight central bands of one sector on Γ–κ1–M–κ2–Γ, in eV."""
    import numpy as np
    obj = TwistedGraphene(m)
    vertices = np.array([[0,0],[1/3,1/3],[.5,0],[2/3,-1/3],[0,0]]) @ obj.space.bvec
    path = np.vstack([np.linspace(a,b,count+1)[int(i>0):] for i,(a,b,count)
                      in enumerate(zip(vertices,vertices[1:],(12,6,6,12)))])
    distance = np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    center = obj.width//2
    bands = [np.linalg.eigvalsh(obj.sector(k,xi))[center-4:center+4] for k in path]
    return np.column_stack([distance,path,bands])


def main():
    import argparse
    import json
    from pathlib import Path
    import numpy as np
    from common.parameters import validate
    parser = argparse.ArgumentParser(description=band_path.__doc__)
    parser.add_argument('project',type=Path)
    parser.add_argument('--valley',type=int,choices=[1,-1],default=1)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    cfg = json.loads(args.project.read_text())
    if 'task' in cfg:
        from common.task import expand, hf_cases
        # Bare bands only depend on the model, shared by every HF seed.
        cfg = expand(next(iter(hf_cases(cfg).values())))
    else:
        validate(cfg)
    if cfg['model'].get('kind')!='tmg':
        parser.error('Supply a TBG or M+N graphene project')
    data = band_path(cfg['model'],args.valley)
    with args.output.open('x') as f:
        np.savetxt(f,data,delimiter=',',comments='',
                   header='distance_inv_A,kx_inv_A,ky_inv_A,v4_eV,v3_eV,v2_eV,v1_eV,c1_eV,c2_eV,c3_eV,c4_eV')


if __name__ == '__main__':
    main()
