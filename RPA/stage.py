"""Bridge the MoirePT HF and QP files to the RnG RPA integrator."""
import numpy as np

from .rpa import solve_rpa
from common.state import fermi


def replacement_ids(E, filling, qp, count):
    """Check the exact column subset used by solve_rpa, without sorting."""
    updated = qp['qp_band_ids']
    eqp = qp['Ek_QP_by_hf_band']
    if (updated.ndim != 1 or updated.dtype.kind not in 'iu' or not updated.size
            or not 0 <= count <= updated.size or np.unique(updated).size != updated.size
            or np.any(updated < 0) or np.any(updated >= E.shape[1]) or eqp.shape != E.shape):
        raise ValueError('Invalid QP bands or shape for the HF spectrum')
    ids = updated[:count or None]
    if not np.isfinite(eqp[:,ids]).all():
        raise ValueError('Non-finite QP energy')
    spectrum = E.copy()
    spectrum[:,ids] = eqp[:,ids]
    mu = fermi(spectrum, filling)
    # The RnG vertex loops use the occupied count as a slice boundary.
    occupied = spectrum < mu
    gaps = np.argwhere(~occupied[:,:-1] & occupied[:,1:])
    if len(gaps):
        k, b = gaps[0]
        raise ValueError(f'RnG RPA requires occupied bands first: k={k}, HF band {b} '
                         f'is empty but band {b+1} is occupied after QP replacement')
    return ids


def solve(E, U, energies, cfg, qp, out, comm, space):
    m, options = cfg['model'], cfg['rpa']
    params = dict(N1=space.layers, nD=m['nD'], num_k1=m['nk'],
                  eps_r=m['eps_r'], indmeshC=m['center'], n_point=options['n_point'])
    ids = np.empty(0, dtype=int)
    if qp is not None:
        ids = replacement_ids(E, space.filling, qp, options['replace'])
        params['corr_replace_band_ids'] = ids
    # Pass the same HF orbitals used for GW. Supplying paramH/F would trigger
    # the standalone program's alternate Hamiltonian reconstruction path.
    result = solve_rpa(dict(E=E, U=U, **energies), params, comm=comm, qp=qp, space=space)
    if not np.isfinite(list(result.values())).all():
        raise FloatingPointError('Non-finite RnG RPA energy')
    if comm.rank == 0:
        # Preserve the six upstream energies and the workflow's existing metadata.
        np.savez(out/'energy.npz', **result, Etot_HF_plus_Ecorr=result['Etot'],
                 spectrum_source='qp' if qp is not None else 'hf',
                 replace_band_ids=ids, band_reference='hf-band',
                 n_point=params['n_point'], delta=1e-3, nlayer=space.layers,
                 nsub=2*space.layers, completed=True, quadrature_convergence_checked=False)
    return True
