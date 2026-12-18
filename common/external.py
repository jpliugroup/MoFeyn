"""Prepare or verify a plane-wave project with a local H0.npy or H0.npz."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from .continuum import PlaneWaves, hf_model, linear_potential, reciprocal
from .basis import basis, layer_count
from .parameters import example, validate


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def check_matrix(h, space):
    shape = (len(space.kvec), space.d, space.d)
    if h.shape != shape or h.dtype.kind not in 'fc':
        raise ValueError(f'H0 must be a real or complex array of shape {shape}')
    for i,a in enumerate(h):
        if not np.isfinite(a).all() or not np.allclose(a,a.conj().T,atol=1e-10,rtol=1e-12):
            raise ValueError(f'Non-finite or non-Hermitian H0 at k={i}')


def read_matrix(source,m,space):
    if source.suffix == '.npz':
        with np.load(source,allow_pickle=False) as z:
            if 'H0' not in z:
                raise ValueError('Expected the H0 array in the NPZ file')
            for name,arr in [('kpoints',space.kvec), ('Gvectors',space.Gvec),
                             ('kvec',space.kvec), ('Gvec',space.Gvec), ('bvec',space.bvec)]:
                if name in z and (z[name].shape!=arr.shape or
                                  not np.allclose(z[name],arr,rtol=0,atol=1e-12)):
                    raise ValueError(f'Inconsistent {name} in {source}')
            if 'labels' in z:
                labels = np.indices(tuple(dict(basis(m)).values())).reshape(5,-1).T
                if not np.array_equal(labels,z['labels']):
                    raise ValueError('Inconsistent basis order')
            h = z['H0']
        return h
    return np.load(source,mmap_mode='r',allow_pickle=False)


def load_h0(m, folder, verify=True):
    space = PlaneWaves(m, reciprocal(m))
    path = folder/m.get('matrix','H0.npy')
    if verify and digest(path) != m['sha256']:
        raise ValueError('H0 SHA-256 differs from project.json')
    h = read_matrix(path,m,space)
    if verify:
        check_matrix(h,space)
    return space,h


def build_model(m, comm, path, source):
    space,h = load_h0(m,source,verify=comm.rank==0)
    comm.barrier()
    # SCF asks for the same local chunk on each step. Export uses one k at a time.
    indices = {tuple(k):i for i,k in enumerate(space.kvec)}

    # H0 already contains the declared linear profile. Replace it only when
    # the HF layer solver supplies a different potential.
    embedded = linear_potential(m) if 'bias' in m else np.empty(0)

    def bare(points, onsite):
        block = np.asarray(h[[indices[tuple(k)] for k in points]], dtype=complex)
        if len(onsite) and not np.array_equal(onsite,embedded):
            idx = np.arange(space.d)
            shift = onsite - embedded if embedded.size else onsite
            block[:,idx,idx] += shift[(idx//2) % space.layers]
        return block

    return hf_model(space,comm,path,bare,embedded)


def from_v3(p):
    """Reuse explicit geometry and solver settings. The supplied bare matrix defines H0."""
    b, dofs, r = p['basis'], p['dofs'], p['reciprocal']
    if (p['units'] != dict(energy='eV',momentum='angstrom^-1') or
            b['order'] != 'spin,valley,G,layer,sublattice' or
            not b['orthonormal'] or b['coordinates'] != 'fractional' or
            dofs != dict(spin=2,valley=2,layer=dofs['layer'],sublattice=2)):
        raise ValueError('Expected the orthonormal spin,valley,G,layer,sublattice v3 basis')
    vectors = np.asarray(r['directions'],dtype=float)
    lengths = np.asarray(r['lengths'],dtype=float)
    norms = np.linalg.norm(vectors,axis=1)
    if (vectors.shape!=(2,2) or lengths.shape!=(2,) or np.any(norms<=0) or np.any(lengths<=0)):
        raise ValueError('Expected two nonzero reciprocal directions and positive lengths')
    a,c = (vectors/norms[:,None]*lengths[:,None]).tolist()
    grid = b['grid']
    cfg = example()
    m = cfg['model'] = dict(kind='plane-wave', layers=dofs['layer'], nD=grid['nD'],
        nk=grid['num_k1'], center=grid['indmeshC'], eps_r=p['physics']['eps_r'],
        nu=p['physics']['nufilling'], b1x=a[0], b1y=a[1], b2x=c[0], b2y=c[1],
        spacing=3.35, screening=400.)
    cfg['hf'].update({k:p['solver'][k] for k in ('Nmax','convthr','mixing')},observables=False)
    validate(dict(cfg,model=dict(m,sha256='0'*64)))
    space = PlaneWaves(m,reciprocal(m))
    for key,coords in [('k_fractional',space.kvec), ('G_fractional',space.Gvec)]:
        points = np.asarray(b[key])
        if points.shape!=coords.shape or not np.allclose(points@space.bvec,coords,rtol=0,atol=1e-12):
            raise ValueError(f'Unexpected v3 {key} ordering')
    return cfg


def pack(cfg, source, dest):
    """Import NPY or Forge v3 NPZ. Check all optional grid metadata before conversion."""
    if cfg.get('format')=='HF-Explicit-Input/v3':
        cfg = from_v3(cfg)
        print('v3 geometry imported. Review 3.35 Å spacing, 400 Å screening and HF seed (1,3,3).')
    m = cfg['model']
    m['matrix'] = 'H0.npy'
    validate(dict(cfg,model=dict(m,sha256='0'*64)))
    space = PlaneWaves(m,reciprocal(m))
    h = read_matrix(source,m,space)
    check_matrix(h,space)
    dest.mkdir(parents=True,exist_ok=False)
    np.save(dest/'H0.npy', h, allow_pickle=False)
    m['sha256'] = digest(dest/'H0.npy')
    validate(cfg)
    (dest/'project.json').write_text(json.dumps(cfg,indent=2)+'\n')


def plane_model(m, bvec, spacing):
    a,b = bvec.tolist()
    return dict(kind='plane-wave', layers=layer_count(m), nD=m['nD'],
                nk=m['nk'], center=m['center'], eps_r=m['eps_r'], nu=m.get('nu',1.),
                b1x=a[0], b1y=a[1], b2x=b[0], b2y=b[1], spacing=float(spacing),
                screening=m.get('screening',400.))


def from_hf(folder):
    cfg = json.loads((folder/'project.json').read_text())
    m = cfg['model']
    with np.load(folder/'fields.npz',allow_pickle=False) as z:
        if not z['converged']:
            raise ValueError('Expected a converged HF state')
        cfg['model'] = plane_model(m, z['bvec'], z['d0'])
    cfg['hf']['observables'] = False
    cfg['hf'].pop('Dfield', None)  # HF result H0 already includes the solved potential
    return cfg


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path,help='HF result directory or external project.json')
    parser.add_argument('destination',type=Path)
    parser.add_argument('--matrix',type=Path,help='H0.npy or h0.npz (key H0) with project.json')
    args = parser.parse_args()
    if args.matrix:
        pack(json.loads(args.source.read_text()), args.matrix, args.destination)
    else:
        pack(from_hf(args.source), args.source/'H0.npy', args.destination)
