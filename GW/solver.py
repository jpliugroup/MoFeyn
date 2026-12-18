"""Adapter to the MPI GW package in GW.zip. Keep the unsorted HF band labels."""
import numpy as np
from common.continuum import PlaneWaves
from GW.mpa import epsilon_mpi
from GW.scqp import scQP
from common.parameters import CD


def solve(E,U,Ef,model,geom,cfg,path,comm):
    space = PlaneWaves.from_state(model,geom)
    layers, length = space.layers, space.length
    nk, d = E.shape
    q = np.arange(nk)
    kp, px, py = space.fold(q)
    km, mx, my = space.fold(q,sign=-1)
    L = dict(fold_cd=space.fold_cd, Ls=length, nD=space.nD, num_k0=space.mesh[0], num_k1=space.mesh[1],
             num_kpt=nk, num_G=len(space.Gvec), gs=2, gv=2, gsgv=4, nsub=2*layers,
             nall=d, nband=d, nhalf=d//2, nquarter=d//4, Omega0=space.area,
             bvec=space.bvec, Gvec=space.Gvec, kvec=space.kvec,
             iGpQ=space.vertex.plus, iGmQ=space.vertex.minus, ikq=kp,
             G0shift=px, G1shift=py, ikq_minus=km, G0shift_minus=mx, G1shift_minus=my,
             Uvalue=space.coulomb.scale, kappa=1./cfg['ds'], eps_r=space.coulomb.eps_r,
             convthr_sc=1e-3*(100/length)**2, filling=space.filling, noccp=space.filling-d//2,
             gamma_index=int(np.argmin(np.linalg.norm(space.kvec,axis=1))), **cfg)
    Vk = space.vertex.band_order(U)
    cd = dict(dofs=space.dofs, layer_positions=space.coulomb.positions,
              **{k:cfg[k] for k in CD})
    if cfg['method']=='MPA':
        maximum = (E.max()-E.min())*cfg['w_max_factor']
        epsilon_mpi(E,Vk,Ef,maximum,maximum*cfg['wp_factor'],cfg['npole'],L,path,'rmg')
        comm.barrier()
    result = scQP(E.copy(),E,Vk,Ef,L,cd_params=cd,path_eps=path,
                  system_name='rmg',path=path,return_state=True)
    if not all(np.isfinite(v).all() for v in result.values()):
        raise FloatingPointError('Non-finite GW result')
    if comm.rank == 0:
        np.savez(path/'qp.npz',**result)
    return result['single_step'] or bool(result['band_converged'].all())
