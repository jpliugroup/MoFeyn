"""Run exactly one MoirePT task. All parent data are read-only."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import BadZipFile

from .adapters import resolve
from .task import bind_matrix, compact, resolve_task, route_of, select_case


def inspect_stage(folder, cfg, stage, adapter, model):
    name = adapter.branch(cfg,stage)
    path = folder/name
    row = dict(stage=stage, folder=name, state='pending')
    if not path.exists():
        return row
    try:
        meta = json.loads((path/'status.json').read_text())
        if meta['stage']!=stage or meta['inputs']!=adapter.inputs(cfg,stage):
            row.update(state='mismatch', reason='Stage inputs differ from the selected project')
        elif meta['success'] is not True:
            row.update(state='failed', reason='Stage did not converge')
        else:
            values = adapter.metrics(path,stage,cfg,meta,model)
            json.dumps(values,allow_nan=False)
            row.update(state='complete', ranks=meta['ranks'], values=values)
    except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile) as exc:
        row.update(state='incomplete', reason=str(exc))
    return row


def report(folder, cfg, stage, adapter, model):
    row = inspect_stage(folder,cfg,stage,adapter,model)
    data = dict(format='MoirePT-report-1',model_id=model.model_id,continuum=model.describe(),
                task=stage, project=cfg, stages=[row])
    (folder/'report.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(stage,row['state'],row.get('reason',''))
    return row


def main(only=None):
    description = f'Run a single {only.upper()} task from a Forge JSON file.' if only else __doc__
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('action',choices=['plan','prepare','run','resume','report'])
    parser.add_argument('--project',type=Path,default=Path('project.json'))
    parser.add_argument('--case', help='One HF initial condition, e.g. s1_v3_a3')
    parser.add_argument('--out',type=Path,default=Path('runs/case01'))
    resources = parser.add_mutually_exclusive_group()
    resources.add_argument('--job',type=Path,default=Path('job.json'))
    resources.add_argument('--ranks',type=int,help='MPI ranks for the selected task')
    parser.add_argument('--hf-dir',type=Path,help='Completed HF directory containing status.json')
    parser.add_argument('--gw-dir',type=Path,help='Completed GW directory containing status.json')
    args = parser.parse_args()
    raw = json.loads(args.project.read_text())
    bind_matrix(raw, args.project.parent)
    request, case = select_case(compact(raw), args.case)
    stage = request['task']
    if only and stage != only:
        parser.error(f'{only.upper()} entry received a {stage.upper()} project')
    preparing = args.action == 'prepare'
    if preparing and stage != 'hf':
        parser.error('prepare requires an HF project')
    if args.ranks is None:
        job = json.loads(args.job.read_text())
    else:
        job = dict(model_id=request['model'].get('kind','rmg-hbn'), ranks={stage:args.ranks})
    adapter = resolve(job['model_id'])
    folder = args.out/case if case else args.out
    if args.action=='report':
        name = route_of(request) if stage in ('rpa','bse') else stage
        cfg = json.loads((folder/name/'project.json').read_text())
        if compact(cfg)!=request:
            parser.error('The output belongs to a different task or project')
        model,_ = adapter.describe(cfg)
        return 0 if report(folder,cfg,stage,adapter,model)['state']=='complete' else 2

    cfg, paths, metadata = resolve_task(request,args.project.parent,args.hf_dir,args.gw_dir)
    model,_ = adapter.describe(cfg)
    nk,d,_ = model.shape
    ranks = job['ranks']
    if 'task' not in raw:
        ranks = {stage:ranks[stage]}  # legacy jobs may list the whole route
    adapter.check_ranks(cfg,[stage],nk,ranks)
    if model.model_id=='plane-wave':
        from common.external import load_h0
        load_h0(cfg['model'],args.project.parent)
    print(model.model_id,'task =',stage,'Nk =',nk,'D =',d,'filling =',model.filling)
    options = []
    for name,path in paths.items():
        adapter.metrics(path,name,cfg,metadata[name],model)
        print('Input',name,path)
        options.extend(['--'+name+'-dir',str(path)])
    if 'gw' in paths and 'hf_run_id' not in metadata['hf']:
        print('Legacy results: only parameters and geometry can be matched, no HF run ID.')
    dest = folder if preparing else folder/adapter.branch(cfg,stage)
    print('prepare' if preparing else stage,ranks[stage],'MPI →',dest)
    if args.action=='plan':
        return 0
    if dest.exists():
        if args.action=='resume':
            row = inspect_stage(folder,cfg,stage,adapter,model)
            if row['state']=='complete':
                meta = json.loads((dest/'status.json').read_text())
                if paths and meta.get('hf_run_id')!=metadata['hf'].get('hf_run_id'):
                    parser.error('Existing result uses a different HF run')
                report(folder,cfg,stage,adapter,model)
                return 0
        parser.error(f'{dest} already exists. Choose a fresh --out directory.')
    if not preparing:
        folder.mkdir(parents=True,exist_ok=True)
    env = os.environ.copy()
    # MPI workers must find this checkout even when launched from a case directory.
    base = str(Path(__file__).resolve().parents[1])
    env['PYTHONPATH'] = os.pathsep.join(filter(None, (base, env.get('PYTHONPATH'))))
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        env[key]='1'
    env.setdefault('MPLBACKEND','Agg')
    operation = 'prepare' if preparing else stage
    if args.case:
        options.extend(['--case', args.case])
    cmd = ['mpiexec','-n',str(ranks[stage]),sys.executable,'-m',adapter.MODULE,
           operation,str(args.project),str(folder),*options]
    print('Starting',operation,flush=True)
    code = subprocess.run(cmd,env=env).returncode
    if preparing:
        return code
    row = report(folder,cfg,stage,adapter,model)
    return code or (0 if row['state']=='complete' else 2)


def cli(only=None):
    try:
        sys.exit(main(only))
    except (OSError, ValueError, KeyError, TypeError, BadZipFile) as exc:
        sys.exit(str(exc))


if __name__ == '__main__':
    cli()
