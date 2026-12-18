"""Materialize the bare matrix before SCF, or export a portable HF input pair."""
import json
import shutil
import numpy as np

from .external import check_matrix, digest, plane_model
from .task import expand


def write_h0(model):
    # Same per-k construction as the original HF export. Bound RAM to one slice.
    h = np.lib.format.open_memmap(model.path/'H0.npy', mode='w+', dtype=complex,
                                 shape=(model.num_kpt, model.nall, model.nall))
    for i in range(model.num_kpt):
        h[i] = model.make_hamk_all(model.kvec[i:i+1], model.Uinput)[0]
    h.flush()


def export_pair(model, request, root):
    out = model.path
    m = request['model']
    if m.get('kind') == 'plane-wave' and m.get('matrix','H0.npy') == 'H0.npy':
        shutil.copyfile(root/'H0.npy', out/'H0.npy')
    else:
        write_h0(model)
    check_matrix(np.load(out/'H0.npy', mmap_mode='r'), model.space)
    portable = plane_model(m, model.bvec, model.d0)
    if 'bias' in m:
        portable['bias'] = m['bias']
    portable.update(matrix='H0.npy', sha256=digest(out/'H0.npy'))
    task = dict(task='hf', model=portable, hf=dict(request['hf'], observables=False))
    if 'Dfield' in m:
        task['hf']['Dfield'] = m['Dfield']
    expand(task)
    (out/'project.json').write_text(json.dumps(task,indent=2)+'\n')
    print('Prepared',out/'H0.npy','and',out/'project.json')
    if request['hf']['observables']:
        print('Portable HF input disables RMG-only observables. Native run keeps the original setting.')
