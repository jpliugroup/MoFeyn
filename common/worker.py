"""Run one stage per MPI allocation, with immutable parent directories."""
import argparse
import json
import os
from pathlib import Path
from .parameters import validate
from .task import inputs, resolve_task, select_case
from .basis import dimension, mesh, filling
from math import prod


def plan(cfg):
    stages = validate(cfg)
    m = cfg['model']
    return stages, prod(mesh(m)), dimension(m)


def branch(cfg, stage):
    return cfg['route'] if stage in ('rpa','bse') else stage


def parent(folder, cfg, stage, paths=None):
    p = (paths or {}).get(stage,folder/stage)
    meta = json.loads((p/'status.json').read_text())
    if meta['stage'] != stage or not meta['success'] or meta['inputs'] != inputs(cfg,stage):
        raise ValueError(f'{stage} output is incomplete or parameters differ. Use a matching run.')
    return p


def downstream(stage, cfg, folder, out, comm, paths=None):
    import numpy as np
    from .state import read_hf, fermi
    m = cfg['model']
    H,geom,energies = read_hf(parent(folder,cfg,'hf',paths),m)
    if stage=='bse':
        from BSE.bse import solve
        mu = fermi(np.linalg.eigvalsh(H),geom['filling'])
        # The upstream TDHF writer uses relative paths in its own working directory.
        cwd = Path.cwd()
        try:
            os.chdir(out)
            count = solve(H,mu,m,geom,cfg['bse'],comm)
        finally:
            os.chdir(cwd)
        comm.barrier()
        for i in range(count):
            with np.load(out/f'modes_{i}.npz') as modes:
                if not modes['converged'] or not np.isfinite(modes['omega']).all():
                    return False
        return True

    E,U = np.linalg.eigh(H)
    del H
    mu = fermi(E,geom['filling'])
    if stage=='gw':
        from GW.solver import solve
        return solve(E,U,mu,m,geom,cfg['gw'],out,comm)

    from RPA.stage import solve
    from .continuum import PlaneWaves
    qp = None
    if cfg['route']=='hf-gw-rpa':
        with np.load(parent(folder,cfg,'gw',paths)/'qp.npz') as z:
            qp = {k:z[k] for k in ('Ek_QP_by_hf_band','qp_band_ids')}
    return solve(E,U,energies,cfg,qp,out,comm,PlaneWaves.from_state(m,geom))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['check','prepare','hf','gw','rpa','bse'])
    parser.add_argument('project', help='Project filename or inline JSON')
    parser.add_argument('--case', help='One HF initial condition, e.g. s1_v3_a3')
    parser.add_argument('directory',type=Path,nargs='?')
    parser.add_argument('--hf-dir',type=Path)
    parser.add_argument('--gw-dir',type=Path)
    args = parser.parse_args()
    inline = args.project.startswith('{')
    root = Path.cwd() if inline else Path(args.project).parent
    cfg = json.loads(args.project if inline else Path(args.project).read_text())
    from .task import bind_matrix
    bind_matrix(cfg, root)
    preparing = args.stage == 'prepare'
    stage = 'hf' if preparing else args.stage
    paths, metadata = {}, {}
    if preparing or args.hf_dir or args.gw_dir or args.case:
        from .task import compact
        cfg = compact(cfg)
    if 'task' in cfg:
        request, _ = select_case(cfg, args.case)
        cfg = request
        target = cfg['task']
        if stage not in ('check',target):
            parser.error(f'This project runs {target} only')
        cfg,paths,metadata = resolve_task(cfg,root,args.hf_dir,args.gw_dir)
        _,nk,d = plan(cfg)
        stages = [target]
    else:
        stages,nk,d = plan(cfg)
    external = cfg['model'].get('kind') == 'plane-wave'
    if stage == 'check':
        if external:
            from .external import load_h0
            load_h0(cfg['model'], root)
        print('ν =',cfg['model'].get('nu',1.),'filling =', filling(cfg['model']))
        print(' → '.join(stages), 'Nk =',nk,'D =',d)
        if 'rpa' in stages:
            print('RPA MPI ranks:',nk,'to',nk*cfg['rpa']['n_point'])
        if cfg['route']=='hf-gw-bse':
            parser.error('GW–BSE is a planning configuration only. No GW–BSE kernel was supplied.')
        return 0
    if stage not in stages or not args.directory:
        parser.error('Supply the run directory and select a stage in the route.')
    if stage=='bse' and cfg['route']=='hf-gw-bse':
        parser.error('GW–BSE is planned. HF–TDHF cannot substitute for it.')
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    if stage=='hf' and comm.size>nk:
        parser.error('HF requires ranks <= Nk')
    if stage=='gw':
        limit = nk*(nk-1) if cfg['gw']['method']=='MPA' else nk*nk
        if comm.size>limit:
            parser.error(f'GW mesh supports at most {limit} ranks')
    if stage=='rpa' and not nk<=comm.size<=nk*cfg['rpa']['n_point']:
        parser.error('RPA requires Nk <= ranks <= Nk*n_point')
    folder = args.directory.resolve()
    out = folder if preparing else folder/branch(cfg,stage)
    if comm.rank == 0:
        out.mkdir(parents=True,exist_ok=False)
        if not preparing:
            (out/'project.json').write_text(json.dumps(cfg,indent=2))
    comm.barrier()
    if stage=='hf':
        from HF.scf import solve
        if external:
            from .external import build_model
            model = build_model(cfg['model'],comm,out,root)
        elif cfg['model'].get('kind')=='tmg':
            from common.models.twisted import build_model
            model = build_model(cfg['model'],comm,out)
        else:
            from common.models.rmg_hbn import build_model
            model = build_model(cfg['model'],comm,out)
        if preparing:
            if comm.rank == 0:
                from .prepare import export_pair
                export_pair(model,request,root)
            return 0
        # Old native projects placed Dfield in model. New projects opt in via HF.
        field = cfg['hf'].get('Dfield', cfg['model'].get('Dfield'))
        if field is not None:
            from HF.layers import solve as layer_potential
            model.Dfield = field
            model.Uinput = layer_potential(model,field)
        ok = solve(model,cfg['hf'])
    else:
        if external and paths and comm.rank==0:
            from .external import load_h0
            load_h0(cfg['model'],root)
        comm.barrier()
        ok = downstream(stage,cfg,folder,out,comm,paths)
    ok = bool(comm.allreduce(ok,op=MPI.LAND))
    if comm.rank==0:
        meta = dict(success=ok,stage=stage,inputs=inputs(cfg,stage),ranks=comm.size)
        if stage=='hf' and ok:
            from uuid import uuid4
            meta['hf_run_id'] = uuid4().hex
            import numpy as np
            with np.load(out/'fields.npz') as fields:
                delta = float(fields['check_delta'])
                meta.update(iteration_delta_eV=float(fields['iteration_delta']),
                            check_delta_eV=delta, check_exceeds_threshold=abs(delta)>cfg['hf']['convthr'])
        if stage!='hf':
            hf_meta = metadata.get('hf') or json.loads((folder/'hf/status.json').read_text())
            if 'hf_run_id' in hf_meta:
                meta['hf_run_id'] = hf_meta['hf_run_id']
        if stage=='gw':
            meta['single_step'] = cfg['gw']['Nmax_sc']==1
        (out/'status.json').write_text(json.dumps(meta,indent=2))
        print(stage,'completed' if ok else 'NOT converged', out)
    return 0 if ok else 2


if __name__ == '__main__':
    try:
        code = main()
    except (Exception,SystemExit):
        import sys
        if 'mpi4py.MPI' in sys.modules:
            from mpi4py import MPI
            if MPI.COMM_WORLD.size>1:
                import traceback
                traceback.print_exc()
                MPI.COMM_WORLD.Abort(1)
        raise
    raise SystemExit(code)
