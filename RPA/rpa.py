# -*- coding: utf-8 -*-
# @File : Ecorr_RnGpy
# @Author : Zhongqing Guo & Xin Lu & Yuanfan Yang
# @Time : 2025/03/09 03:33:58
#使用的总n是参数n的2倍。Gauss-Legendre用100个点时填n=50。
#num_kpt<=并行数量<=num_kpt*n


def solve_rpa(hf, cfg, *, comm=None, qp=None, output_path=None, space=None):
    """计算 RnG 的 RPA 关联能。所有 comm 进程以相同参数共同调用。

    使用 space 时由模型给出晶格与填充。旧接口的 cfg 必填 theta0（度）、N1、nD、num_k1、eps_r、n_point，indmeshC 默认 0。
    Nk = num_k1 * (20 if num_k1 == 21 else num_k1)，B = 8*N1*nD**2。
    hf 含 Etot、EHartree、EFock，以及下列一组数据：
      * E[Nk,B]、U[Nk,B,B]，U 的最后一维是能带，基底和 k 顺序须与原版一致。
      * paramH、paramF 和 Uinput（也可在 cfg 中传 Uinput），此时 cfg 还需
        indRG、hBN_type，由原版哈密顿量重建本征态。两组齐全时优先重建。
    qp 可传原版 Ek_QP 或参考接口的 Ek_QP_by_hf_band，均按 HF 列编号。
    显式给 cfg['Ecorr_cut'] 时沿用中心两侧各 cut 条带，0 表示不用 QP。
    省略 cut 且提供 qp 时用 qp['qp_band_ids']，可用 cfg['corr_replace_band_ids']
    选其中一部分。保持原版列序，调用方须保证替换后占据态仍排在未占据态前。
    返回各进程相同的能量字典（eV）。仅指定 output_path 时由 rank 0 写 NPZ。
    """
    from common.continuum import chemical_potential
    from common.density import contract_density
    import numpy as np
    import scipy as sp
    from mpi4py import MPI
    import time
    from numpy import zeros, eye, expand_dims, einsum, trace, conj, sum, pi
    from numpy.linalg import eigh
    from numba import njit

    comm = MPI.COMM_WORLD if comm is None else comm
    global_size = comm.Get_size()
    global_rank = comm.Get_rank()

    def check_inputs(error):
        # 让其他进程在进入下一次 MPI 通信前也能收到输入错误。
        for rank, message in enumerate(comm.allgather(error)):
            if message is not None:
                raise ValueError(f'rank {rank}: {message}')

    error = None
    try:
        if space is None:
            float(cfg['theta0'])
        nD = int(cfg['nD'])
        num_k1 = int(cfg['num_k1'])
        num_k0 = 20 if num_k1 == 21 else num_k1
        N1 = int(cfg['N1'])
        eps_r = float(cfg['eps_r'])
        n_point = int(cfg['n_point'])
        indmeshC = int(cfg.get('indmeshC', 0))
        num_kpt = num_k1*num_k0
        if min(N1, nD, num_k1, n_point) <= 0 or not np.isfinite(eps_r) or eps_r <= 0:
            raise ValueError('N1, nD, num_k1, n_point and eps_r must be positive')
        if indmeshC not in (0, 1):
            raise ValueError('indmeshC must be 0 or 1')
        if not num_kpt <= global_size <= num_kpt*n_point:
            raise ValueError('Require Nk <= MPI ranks <= Nk*n_point')

        # 旧 HF 文件可能还保存了本征态，命令行仍按原版重建。
        keys = getattr(hf, 'files', hf)
        direct = not ('paramH' in keys and 'paramF' in keys
                      and ('Uinput' in keys or 'Uinput' in cfg))
        if space is not None and (not direct or space.layers!=N1 or space.nD!=nD
                or space.mesh!=(num_k0,num_k1) or space.center!=indmeshC or space.coulomb.eps_r!=eps_r):
            raise ValueError('Expected direct E/U matching the supplied plane-wave model')
        if not direct:
            indRG = int(cfg['indRG'])
            hBN_type = int(cfg['hBN_type'])
            if hBN_type not in (-1, 0, 1, 2, 3, 4):
                raise ValueError('Unsupported hBN_type')
            top_hBN = int(hBN_type > 0)
        Etot, EHartree, EFock = (float(hf[key]) for key in ('Etot', 'EHartree', 'EFock'))
        if not np.isfinite([Etot, EHartree, EFock]).all():
            raise ValueError('HF energies must be finite')
    except Exception as exc:
        error = str(exc)
    check_inputs(error)

    gsgv=4
    num_G=nD**2
    nsub=2*N1
    nall=num_G*nsub*4
    nband=nall
    delta=1e-3 # infinitesimal in Green's function

    color = global_rank % num_kpt
    k_comm = comm.Split(color=color, key=global_rank)
    try:
        k_rank = k_comm.Get_rank()
        k_size = k_comm.Get_size()

        if space is None:
            from RPA.reconstruct import reconstruct
            space, make_hamk_all = reconstruct(cfg,direct)
        filling = space.filling
        kvec = space.kvec
        iq_subset = [color]
        iGpQ = space.vertex.plus
        ikq, G0shift, G1shift = space.fold(np.arange(num_kpt))

        def k2kq(iq,Ek,Vkq_cut):
            target = ikq[:,iq]
            Vkq = space.vertex.unfold(Vkq_cut,target,G0shift[:,iq],G1shift[:,iq])
            return Ek[target], Vkq, space.coulomb.scalar(kvec[iq],space.Gvec)

        @njit
        def epsilon(nu,Ek,Vk,Ekq,Vkq_conj,vqQ,Ef):
            '''
            Calculate dielectric matrix from directly numerical integration.
            '''
            ChiQQ=zeros((num_G,num_G),'complex')
            lambQ = zeros((num_G), 'complex')
            nu1=nu+1.j*delta
            nu2=nu-1.j*delta
            for ik in range(num_kpt):
                count_fermi_m=0
                for Eki in Ek[ik]:
                    if Ef-Eki>0:
                        count_fermi_m+=1
                count_fermi_n=0
                for Eki in Ekq[ik]:
                    if Ef-Eki>0:
                        count_fermi_n+=1
                Vkt=Vk[ik]
                Vkqt_conj=Vkq_conj[ik]
                for m in range(count_fermi_m): #n in Eq.(24)
                    Vkm=Vkt[m]
                    for n in range(count_fermi_n,nband):#np in Eq.(24)
                        Vkn_conj=Vkqt_conj[n]
                        denom=nu1+Ek[ik,m]-Ekq[ik,n]
                        lambQ.fill(0)#Fan:zeros会新分配一片内存???
                        contract_density(lambQ, Vkn_conj, Vkm, iGpQ)
                        ChiQQ += np.outer(conj(lambQ), lambQ)/denom#Fan:改成矩阵外积 好吧其实不重要
                for m in range(count_fermi_m,nband):#n
                    Vkm=Vkt[m]
                    for n in range(count_fermi_n):#np
                        Vkn_conj=Vkqt_conj[n]
                        denom=nu2+Ek[ik,m]-Ekq[ik,n]
                        lambQ.fill(0)
                        contract_density(lambQ, Vkn_conj, Vkm, iGpQ)
                        ChiQQ -= np.outer(conj(lambQ), lambQ) / denom
            ChiQQ*=1./num_kpt
            v_Chi=zeros((num_G,num_G),'complex')
            for iQ0 in range(num_G):
                for iQ1 in range(num_G):
                    v_Chi[iQ0,iQ1]+=vqQ[iQ0]*ChiQQ[iQ0,iQ1]
            return eye(num_G)-v_Chi,v_Chi,ChiQQ

        call_count=0

        def eps_intgrand_transformed(t,Ek,Vk,Ekq,Vkq_conj,vqQ,Ef):
            nu = t / (1-t**2)
            dnu_dt = (1 + t**2) / (1 - t**2)**2
            Chi_V=epsilon(1.j*nu,Ek,Vk,Ekq,Vkq_conj,vqQ,Ef)[1]
            return trace(sp.linalg.logm(eye(num_G)-Chi_V)+Chi_V).real * dnu_dt

        def eps_integrand_second_transformed_t1(t1,Ek,Vk,Ekq,Vkq_conj,vqQ,Ef):
            dt_dt1 = 0.5
            t = (t1 - 1) / 2
            return eps_intgrand_transformed(t,Ek,Vk,Ekq,Vkq_conj,vqQ,Ef) * dt_dt1

        def eps_integrand_second_transformed_t2(t2,Ek,Vk,Ekq,Vkq_conj,vqQ,Ef):
            dt_dt2 = 0.5
            t = (t2 + 1) / 2
            return eps_intgrand_transformed(t,Ek,Vk,Ekq,Vkq_conj,vqQ,Ef) * dt_dt2

        if global_rank == 0:
            nodes, weights = np.polynomial.legendre.leggauss(n_point)
        else:
            nodes = None
            weights = None

        nodes = comm.bcast(nodes, root=0)
        weights = comm.bcast(weights, root=0)



        def Ecorr_GL_iq(Ek,Vk,Ekq,Vkq_conj,vqQ,Ef):
            res = 0.

            nonlocal call_count

            n_per_core = (n_point - 1) // k_size +  1
            start = k_rank * n_per_core
            end = min(start + n_per_core, n_point)

            for i in range(start, end):
                time0=time.time()
                function_value1 = eps_integrand_second_transformed_t1(nodes[i], Ek, Vk, Ekq, Vkq_conj, vqQ, Ef)
                function_value2 = eps_integrand_second_transformed_t2(nodes[i], Ek, Vk, Ekq, Vkq_conj, vqQ, Ef)
                res += weights[i] * (function_value1 + function_value2)#Fan:+48MB
                time1=time.time()
                call_count+=1
                if time1-time0>20 and (color == 0 or color == 18) and k_rank == 0:
                    print(f'*Color {color}, Count {call_count}: {time1-time0}s')

            res = k_comm.allreduce(res, op=MPI.SUM)

            return res

        def Ecorr_mpi(Ek,Ef):
            '''
            Gather the correlation energy at all cores to MPI_RANK_0. (Calculate Sigma_kn before MPI_GATHER)
            '''
            ########################### MPI ###########################
            # If the size of array to be parallelized *can not be divided* by the number of cores,
            # the array will be diveded into subsets with 2 types of size:
            # {num_more} subsets have {subset_size+1} elements, lefted are the subsets with {subset_size} elements
            ###########################################################
            nonlocal Vk
            Vkq_cut = zeros((num_kpt, gsgv, nD + 1, nD + 1, nsub, gsgv * num_G * nsub), 'complex')
            Vkq_cut[:, :, :-1, :-1, :, :] = Vk.reshape((num_kpt, gsgv, nD, nD, nsub, gsgv * num_G * nsub))  # Fan:+505MB
            del Vk
            Ecorr_iq=.0
            for count,iq in enumerate(iq_subset):
                if global_rank == 0:
                    print(f'{count+1}/{len(iq_subset)}',end='\t')
                time5=time.time()
                Ekq,Vkq,vqQ=k2kq(iq,Ek,Vkq_cut)
                Vkq_cut = np.ascontiguousarray(Vkq_cut[:, :, :-1, :-1, :, :])
                Vkq = np.ascontiguousarray(Vkq)
                Vkqt_conj=conj(einsum('ksGan->knGsa',Vkq.reshape((num_kpt,gsgv,num_G,nsub,nband))))
                del Vkq
                Vkqt_conj = np.ascontiguousarray(Vkqt_conj)
                Vkt = einsum('ksGan->knGsa', Vkq_cut.reshape((num_kpt, gsgv, num_G, nsub, nband)))
                del Vkq_cut
                Vkt = np.ascontiguousarray(Vkt)
                Ecorr_iq_tmp=Ecorr_GL_iq(Ek,Vkt,Ekq,Vkqt_conj,vqQ,Ef)
                del Vkqt_conj, vqQ, Ekq, Vkt

                if global_rank == 0:
                    print(f'{Ecorr_iq_tmp/4./pi:11.8f}',end='\t')

                Ecorr_iq+=Ecorr_iq_tmp
                time6=time.time()
                print(f'* Color {color}, Total Count {call_count}: {time6-time5:13.6f}s')
            ########################### MPI ###########################
            if k_rank != 0:
                Ecorr_iq = None

            Ecorr_iq_gather = comm.gather(Ecorr_iq, root=0)
            comm.barrier()

            if global_rank==0:
                Ecorr_iq_gather = [i for i in Ecorr_iq_gather if i is not None]
                Ecorr_iq=np.array(Ecorr_iq_gather)
                Ecorr=sum(Ecorr_iq,0)
                Ecorr*=1./num_kpt/4./pi
            else:
                Ecorr=None
            Ecorr=comm.bcast(Ecorr,root=0)
            ###########################################################

            return Ecorr

        # 保留原版按 q 分组的本征态计算和分块传输。
        error = None
        try:
            if k_rank == 0:
                if direct:
                    Ek = np.asarray(hf['E'], dtype=float)
                    Vk = np.asarray(hf['U'], dtype=complex)
                    if Ek.shape != (num_kpt, nband) or Vk.shape != (num_kpt, nband, nband):
                        raise ValueError('HF E/U shapes do not match the RnG grid and basis')
                    if not np.isfinite(Ek).all() or not np.isfinite(Vk).all():
                        raise ValueError('HF E/U must be finite')
                else:
                    Uinput = cfg['Uinput'] if 'Uinput' in cfg else hf['Uinput']
                    paramH0 = expand_dims(hf['paramH'], 0)
                    paramF0 = hf['paramF']
                    Hk0=make_hamk_all(kvec,Uinput)
                    Hk=Hk0+paramH0+paramF0
                    del Hk0, paramH0, paramF0, Uinput
                    Ek,Vk=eigh(Hk)
                    del Hk
                Vk = np.asarray(Vk, 'complex')
                Vk_shape = Vk.shape
                Vk_dtype = Vk.dtype
            else:
                Ek = None
                Vk_shape = None
                Vk_dtype = None
        except Exception as exc:
            error = str(exc)
        check_inputs(error)

        Ek = k_comm.bcast(Ek, root=0)
        Vk_shape = k_comm.bcast(Vk_shape, root=0)
        Vk_dtype = k_comm.bcast(Vk_dtype, root=0)

        parent = (k_rank - 1) // 2 if k_rank != 0 else None
        children = [i for i in (2 * k_rank + 1, 2 * k_rank + 2) if i < k_size]

        if k_rank != 0:
            Vk = np.empty(np.prod(Vk_shape) * np.dtype(Vk_dtype).itemsize, dtype=np.uint8)
        else:
            Vk = Vk.ravel().view(np.uint8)#Fan：展平Vk，分块传输

        Vk_nbytes = Vk.size
        chunk_size = 100 * 1024 * 1024  # 每块传100MB
        num_chunks = (Vk_nbytes + chunk_size - 1) // chunk_size

        if k_rank != 0:
            for i in range(num_chunks):
                start = i * chunk_size
                end = min((i + 1) * chunk_size, Vk_nbytes)
                k_comm.Recv([Vk[start:end], MPI.BYTE], source=parent, tag=100 + i)
        for child in children:
            for i in range(num_chunks):
                start = i * chunk_size
                end = min((i + 1) * chunk_size, Vk_nbytes)
                k_comm.Send([Vk[start:end], MPI.BYTE], dest=child, tag=100 + i)

        Vk = Vk.view(Vk_dtype).reshape(Vk_shape)
        #Fan:这样得到的Vk在内存中应该是连续的，自身做reshape也不会额外耗费内存

        del Vk_dtype, parent, children, chunk_size, num_chunks

        Ek_corr=Ek.copy()

        del Ek


        # 只更新能量副本，沿用原版 HF 列序和填充数。
        error = None
        replace_ids = np.empty(0, dtype=int)
        try:
            if 'Ecorr_cut' in cfg:
                Ecorr_cut = int(cfg['Ecorr_cut'])
                if not 0 <= Ecorr_cut <= nband//2:
                    raise ValueError('Ecorr_cut out of range')
                replace_ids = np.arange(nband//2-Ecorr_cut, nband//2+Ecorr_cut)
            elif 'corr_replace_band_ids' in cfg:
                replace_ids = np.asarray(cfg['corr_replace_band_ids'])
            elif qp is not None:
                replace_ids = np.asarray(qp['qp_band_ids'])
            if replace_ids.size:
                if qp is None:
                    raise ValueError('QP band replacement requires qp')
                if (replace_ids.ndim != 1 or replace_ids.dtype.kind not in 'iu'
                        or np.any(replace_ids < 0) or np.any(replace_ids >= nband)
                        or np.unique(replace_ids).size != replace_ids.size):
                    raise ValueError('Invalid QP band IDs')
                if 'qp_band_ids' in qp and not np.isin(replace_ids, qp['qp_band_ids']).all():
                    raise ValueError('Requested bands not covered by qp_band_ids')
                Ek_QP = np.asarray(qp['Ek_QP_by_hf_band'] if 'Ek_QP_by_hf_band' in qp else qp['Ek_QP'])
                if Ek_QP.shape != Ek_corr.shape or not np.isfinite(Ek_QP[:, replace_ids]).all():
                    raise ValueError('QP energies must match HF shape and selected bands must be finite')
                Ek_corr[:, replace_ids] = Ek_QP[:, replace_ids]
                del Ek_QP
        except Exception as exc:
            error = str(exc)
        check_inputs(error)

        Ef_corr=chemical_potential(Ek_corr,filling,output=False)#Fan:563MB
        if global_rank==0:
            print(f'Ef_corr = {Ef_corr}')

        if global_rank==0:
            print('+==================================================================================+')
            print('Caluculating correlation energy')
            print('iq\tEcorr')

        time1=time.time()
        Ecorr=Ecorr_mpi(Ek_corr,Ef_corr)
        comm.barrier()
        time2=time.time()

        if global_rank==0:
            print('iq\tEcorr')
            print('+==================================================================================+')
            print(f'Correlation energy calculation time elapse is {time2-time1:13.6f}s')

            print(f'E_kinetic = {Etot-EHartree-EFock:11.8f} eV')
            print(f'E_Hartree = {EHartree:11.8f} eV')
            print(f'E_Fock    = {EFock:11.8f} eV')
            print(f'E_tot_HF  = {Etot:11.8f} eV')
            print(f'E_corr    = {Ecorr:11.8f} eV')
            print(f'E_tot     = {Etot+Ecorr:11.8f} eV')

            result = dict(Etot=Etot+Ecorr, Ecorr=Ecorr, Etot_HF=Etot,
                          EHartree=EHartree, EFock=EFock, Ekin=Etot-EHartree-EFock)
        else:
            result = None
        result = comm.bcast(result, root=0)
        save_error = None
        if global_rank == 0 and output_path is not None:
            try:
                np.savez(output_path, **result)
            except Exception as exc:
                save_error = str(exc)
        save_error = comm.bcast(save_error, root=0)
        if save_error is not None:
            raise OSError(save_error)
        return result

    finally:
        k_comm.Free()


def main():
    """兼容原脚本的 15 个位置参数、输入文件和输出文件名。"""
    import sys
    from contextlib import ExitStack
    from pathlib import Path
    import numpy as np

    if not __package__:
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    if len(sys.argv) != 16:
        raise SystemExit('Usage: python script.py theta0 nD num_k1 ncut indRG eps_r Dfield '
                         'hBN_type N1 indmeshC ispin iv isub Ecorr_cut n_point')
    theta0, nD, num_k1, ncut, indRG, eps_r, Dfield = (
        float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]),
        int(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7]))
    hBN_type, N1, indmeshC, ispin, iv, isub, Ecorr_cut, n_point = map(int, sys.argv[8:])
    path = Path(f'data_nD{nD}_nk{num_k1}')
    stem = (f'theta{theta0:.3f}_N{N1}_RG{indRG:d}_nk{num_k1}_nD{nD}_D{Dfield:.3f}'
            f'_eps{eps_r:.1f}_meshC{indmeshC}_init{ispin:d}{iv:d}{isub:d}')
    cfg = dict(theta0=theta0, nD=nD, num_k1=num_k1, indRG=indRG, eps_r=eps_r,
               hBN_type=hBN_type, N1=N1, indmeshC=indmeshC, Ecorr_cut=Ecorr_cut,
               n_point=n_point,
               Uinput=np.load(path / f'Uinput_N{N1}_Dfield{Dfield:.3f}_eps{eps_r:.1f}.npy'))
    with ExitStack() as stack:
        hf = stack.enter_context(np.load(path / f'paramHF_{stem}.npz'))
        qp = stack.enter_context(np.load(path / f'Ek_QP_{stem}.npz')) if Ecorr_cut else None
        solve_rpa(hf, cfg, qp=qp, output_path=f'Ecorr_{stem}_Ecut{Ecorr_cut}_n{n_point:d}.npz')


if __name__ == '__main__':
    main()
