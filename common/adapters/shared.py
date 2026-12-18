"""Shared plane-wave model, resources and diagnostics."""
import math
from common.worker import branch, inputs, plan
from . import Continuum
from common.basis import mesh, basis, filling

MODULE = 'common.worker'


def continuum(cfg, model_id, reciprocal):
    stages, nk, dimension = plan(cfg)
    if cfg['route']=='hf-gw-bse':
        raise ValueError('GW–BSE is a draft only')
    m = cfg['model']
    interactions = {'hf':'layer-resolved', 'gw':'layer-resolved' if cfg['gw']['method']=='CD' else 'total density',
                    'rpa':'total density', 'bse':'TDHF double gate'}
    model = Continuum(model_id, mesh(m), basis(m), filling(m),
                      reciprocal, {s:interactions[s] for s in stages})
    if model.shape!=(nk,dimension,dimension):
        raise ValueError('The model basis disagrees with the solver')
    return model, stages


def resources(cfg, nk):
    bse = cfg['bse']
    nq = {'gamma': 1, 'x': cfg['model']['nk']//2+1, 'all': nk}[bse['q']]
    group = bse['group_size']
    return {
        'hf': (1, nk),
        'gw': (1, nk*(nk-1) if cfg['gw']['method']=='MPA' else nk*nk),
        'rpa': (nk, nk*cfg['rpa']['n_point']),
        'bse': (group or 1, group*nq if group else None),
    }


def check_ranks(cfg, stages, nk, ranks):
    limits = resources(cfg, nk)
    if not isinstance(ranks,dict) or set(ranks)!=set(stages):
        raise ValueError('job.json must specify exactly the stages of this route')
    for stage in stages:
        low, high = limits[stage]
        n = ranks[stage]
        if (type(n) is not int or n < low or (high and n > high)
                or (stage=='bse' and n % low)):
            raise ValueError(f'Invalid MPI rank count for {stage}: {n}')


def check_grid(model, m, fields):
    """Match the ordered, row-major k and plane-wave grids required by the solver."""
    import numpy as np
    for key,shape,center in [('kvec',model.mesh,m['center']), ('Gvec',(m['nD'],)*2,1)]:
        indices = np.indices(shape).reshape(2,-1).T - center*(np.array(shape)//2)
        frac = indices/shape if key=='kvec' else indices
        actual = fields[key]
        if actual.shape!=frac.shape or not np.allclose(actual,frac@model.reciprocal,atol=1e-12,rtol=0):
            raise ValueError(f'{key} order disagrees with model geometry')


def metrics(path, stage, cfg, meta, model):
    """Use only small output fields. Never load wavefunctions or pickled objects."""
    import numpy as np
    if stage=='hf':
        if not (path/'H0.npy').is_file():
            raise ValueError('Missing H0.npy')
        with np.load(path/'fields.npz',allow_pickle=False) as z:
            model.check_state(np.load(path/'H0.npy', mmap_mode='r', allow_pickle=False), z)
            check_grid(model,cfg['model'],z)
            if not {'paramH','paramF','Ek','Ef'}<=set(z.files) or not bool(z['converged']):
                raise ValueError('Incomplete or unconverged HF state')
            summary = dict(Etot=float(z['Etot']), iterations=int(z['iterations']))
        for key in ('iteration_delta_eV','check_delta_eV','check_exceeds_threshold'):
            if key in meta:
                summary[key] = meta[key]
        return summary
    if stage=='gw':
        with np.load(path/'qp.npz',allow_pickle=False) as z:
            ids = z['qp_band_ids']
            single = bool(z['single_step'])
            if ('Ek_QP_by_hf_band' not in z or len(ids)!=cfg['gw']['nQP']
                    or single!=(cfg['gw']['Nmax_sc']==1)):
                raise ValueError('Incomplete or incompatible QP state')
            if not single and not z['band_converged'].all():
                raise ValueError('QP bands did not converge')
            return dict(single_step=single, qp_band_ids=ids.tolist(), Ef_QP=float(z['Ef_QP']))
    if stage=='rpa':
        with np.load(path/'energy.npz',allow_pickle=False) as z:
            expected = 'qp' if 'gw' in cfg['route'] else 'hf'
            if str(z['spectrum_source']) != expected or not bool(z['completed']):
                raise ValueError('Inconsistent RPA spectrum or completion flag')
            return dict(Etot=float(z['Etot']), Ecorr=float(z['Ecorr']), Etot_HF=float(z['Etot_HF']),
                        spectrum_source=expected, replace_band_ids=z['replace_band_ids'].tolist(),
                        quadrature_convergence_checked=bool(z['quadrature_convergence_checked']))
    nk = cfg['model']['nk']
    nq = {'gamma':1,'x':nk//2+1,'all':nk**2}[cfg['bse']['q']]
    peak = 0.
    for i in range(nq):
        with np.load(path/f'modes_{i}.npz',allow_pickle=False) as z:
            if not bool(z['converged']) or not np.isfinite(z['omega']).all():
                raise ValueError(f'Unverified BSE modes at q index {i}')
            residual = float(z['residuals'].max())
            if not math.isfinite(residual) or residual > cfg['bse']['tol']:
                raise ValueError(f'Invalid BSE residual at q index {i}')
            peak = max(peak,residual)
    return dict(q_count=nq, modes=cfg['bse']['modes'], max_residual_eV=peak)
