"""Single-task project files. Upstream settings are recovered from completed results."""
from itertools import product
from pathlib import Path
import json

from .parameters import ROUTES, SCHEMA, example, validate


FILES = {'hf': ('status.json', 'fields.npz', 'H0.npy'), 'gw': ('status.json', 'qp.npz')}


def route_of(request):
    task = request.get('task')
    if task not in ('hf', 'gw', 'rpa', 'bse'):
        raise ValueError('Select one task: hf, gw, rpa or bse')
    keys = {'task', 'model', task}
    if task in ('rpa', 'bse'):
        keys.add('spectrum')
        if request.get('spectrum') not in ('hf','gw'):
            raise ValueError('Choose an HF or GW spectrum explicitly')
    if set(request) != keys:
        raise ValueError(f'Expected only {sorted(keys)}')
    if task == 'hf':
        return 'hf'
    if task == 'gw':
        return 'hf-gw'
    return ('hf-gw-' if request['spectrum']=='gw' else 'hf-') + task


def compact(project):
    """Accept old route files, targeting only the last task."""
    if 'task' in project:
        route_of(project)
        return project
    route = project['route']
    task = ROUTES[route][-1]
    result = {'task':task, 'model':project['model'], task:project[task]}
    if task in ('rpa','bse'):
        result['spectrum'] = 'gw' if 'gw' in ROUTES[route] else 'hf'
    return result


def hf_cases(request):
    """Map each allowed initial condition to one ordinary scalar HF task."""
    if request['task'] != 'hf':
        return {None: request}
    axes = ('ispin', 'iv', 'isub')
    choices = []
    for key in axes:
        value = request['hf'][key]
        values = value if isinstance(value, list) else [value]
        allowed = SCHEMA['hf'][key]['choices']
        if not values or any(type(i) is not int or i not in allowed for i in values):
            raise ValueError(f'{key} must select one or more of {allowed}')
        choices.append(sorted(set(values)))
    cases = {}
    for spin, valley, sub in product(*choices):
        seed = dict(request['hf'], ispin=spin, iv=valley, isub=sub)
        cases[f's{spin}_v{valley}_a{sub}'] = dict(request, hf=seed)
    return cases


def select_case(request, case):
    cases = hf_cases(request)
    if case is None and len(cases) == 1:
        return next(iter(cases.values())), None
    if case not in cases:
        if request['task'] != 'hf':
            raise ValueError('--case is only available for HF')
        raise ValueError('Choose one HF --case from: ' + ', '.join(cases))
    return cases[case], case if len(cases) > 1 else None


def expand(request, previous=None):
    """Only the numerical backend needs the historical full schema."""
    task = request['task']
    cfg = example()
    cfg.update(route=route_of(request), model=request['model'])
    cfg['hf']['observables'] = False
    if previous:
        for name in ROUTES[cfg['route']][:-1]:
            cfg[name] = previous[name]
    cfg[task] = request[task]
    validate(cfg, check_gw=previous is not None or task=='gw')
    return cfg


def inputs(cfg,stage):
    keys = ['model','hf']
    if stage=='gw' or (stage=='rpa' and cfg['route']=='hf-gw-rpa'):
        keys.append('gw')
    if stage in ('rpa','bse'):
        keys.append(stage)
    result = {k:cfg[k] for k in keys}
    if 'kind' not in cfg['model'] and cfg['model'].get('nu') == 1:
        result['model'] = {k:v for k,v in cfg['model'].items() if k!='nu'}
    return result


def upstream(path, stage):
    for name in FILES[stage]:
        if not (path/name).is_file():
            raise ValueError(f'Missing {stage.upper()} result {path/name}. Provide --{stage}-dir.')
    meta = json.loads((path/'status.json').read_text())
    if meta.get('stage')!=stage or meta.get('success') is not True:
        raise ValueError(f'{path} is not a successful {stage.upper()} calculation')
    return meta


def resolve_task(request, directory, hf_dir=None, gw_dir=None):
    route = route_of(request)
    if route == 'hf-gw-bse':
        raise ValueError('GW–BSE is planned. Only the HF–BSE kernel is available.')
    required = ROUTES[route][:-1]
    paths, metadata, previous = {}, {}, {}
    for name, override in [('hf',hf_dir), ('gw',gw_dir)]:
        if name not in required:
            if override is not None:
                raise ValueError(f'Unexpected --{name}-dir for {route}')
            continue
        path = Path(override) if override is not None else directory/'inputs'/name
        paths[name] = path.resolve()
        meta = metadata[name] = upstream(path,name)
        previous[name] = meta['inputs'][name]
    cfg = expand(request,previous)
    for name,meta in metadata.items():
        if meta['inputs'] != inputs(cfg,name):
            raise ValueError(f'{name.upper()} result does not match the model, filling or HF settings')
    if 'gw' in metadata:
        hf_id = metadata['hf'].get('hf_run_id')
        if metadata['gw'].get('hf_run_id') != hf_id:
            raise ValueError('GW and HF results have different HF run identifiers')
    return cfg, paths, metadata


def bind_matrix(project, root):
    """A handwritten task may omit the fixed filename and its generated digest."""
    model = project['model']
    if model.get('kind') == 'plane-wave' and 'sha256' not in model:
        from .external import digest
        if model.get('matrix', 'H0.npy') != 'H0.npy':
            raise ValueError('Expected H0.npy alongside the task JSON')
        model['matrix'] = 'H0.npy'
        model['sha256'] = digest(root/'H0.npy')
