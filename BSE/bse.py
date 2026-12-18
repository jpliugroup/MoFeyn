"""TDHF from the supplied RMG/hBN driver (BSE/bse.py), starting at HF eigenstates.

The original double-gate kernel is retained. It is not the layer-resolved
functional derivative of the distributed HF interaction.
"""
import time
import numpy as np
from numpy import zeros, zeros_like
from numpy.linalg import norm
from mpi4py import MPI
import scipy.sparse


def sectors(H, cfg):
    """Exact diagonal blocks only. No inference of spin/valley from degenerate vectors."""
    nk, d, _ = H.shape
    width = d // 4
    nv, nc = cfg['valence'], cfg['conduction']
    window = slice(width//2 - nv, width//2 + nc)
    n = nv + nc
    E = np.empty((4*n, nk))
    U = np.zeros((d, 4*n, nk), complex)
    for s in range(4):
        i = slice(s*width, (s+1)*width)
        j = slice(s*n, (s+1)*n)
        if (np.any(np.abs(H[:,i,:i.start]) > 1e-12) or
                np.any(np.abs(H[:,i,i.stop:]) > 1e-12)):
            raise ValueError("TDHF requires independent spin/valley sectors (IVC is unsupported)")
        e, u = np.linalg.eigh(H[:,i,i])
        E[j] = e[:,window].T
        U[i,j] = u[:,:,window].transpose(1,2,0)
    return E, U


def split_indices(n, n_parts):
    subset_size, num_more = divmod(n, n_parts)
    subsets = []
    start = 0
    for i in range(n_parts):
        this_size = subset_size + 1 if i < num_more else subset_size
        end = start + this_size
        subsets.append(np.arange(start, end, dtype=np.int64))
        start = end
    return subsets


def solve(H, Ef, model, geometry, cfg, comm):
    rank, size = comm.rank, comm.size
    from common.continuum import PlaneWaves
    space = PlaneWaves.from_state(model,geometry)
    kvec, bvec = space.kvec, space.bvec
    # Difference mesh starts at Gamma even for a centered HF mesh.
    qgrid = kvec - kvec[0]
    epsilon, num_k1, nD = model['eps_r'], model['nk'], model['nD']
    num_kpt, num_G = len(kvec), nD**2
    ncut_valence, ncut_conduction = cfg['valence'], cfg['conduction']
    ntarget = ncut_valence + ncut_conduction
    Ek_kkps, Wf_kkps = sectors(H, cfg)
    del H
    in_sec1, in_sec2 = cfg['initial'], cfg['final']
    bse_group_size = cfg['group_size'] or size
    options = {
        'CHANNEL': cfg['channel'], 'INCLUDE_DIRECT': int(cfg['direct']),
        'INCLUDE_EXCHANGE': int(cfg['exchange']), 'FULL_DENSITY': int(cfg['full_density']),
        'AUTO_CHARGE_SECTOR': int(cfg['auto']), 'AUTO_SPIN_SECTOR': int(cfg['auto']),
        'QRAN_MODE': cfg['q'], 'ARNOLDI_NMODES': cfg['modes'],
        'ARNOLDI_MAXITER': cfg['maxiter'], 'ARNOLDI_TOL': cfg['tol'],
        'GEN_SLICE': cfg['slices'], 'SAVE_LOCAL': int(cfg['save_csr'])
    }

    def _env(key, default=None):
        return str(options[key[9:]]) if key[9:] in options else default

    # Runtime switches for the full-density TDHF driver.
    # FULLTDHF_FULL_DENSITY=1: keep all f_initial-f_final != 0 branches (X+Y).
    # FULLTDHF_FULL_DENSITY=0: keep only the old forward/TDA branch f_initial-f_final = +1.
    full_density_mode = (_env('FULLTDHF_FULL_DENSITY', '1') != '0')

    # Channel selector.
    #   offdiag/spinflip/intervalley: one off-diagonal sector pair in_sec1 -> in_sec2, direct Hartree = 0.
    #   charge/chg/density         : diagonal density channel(s) s -> s, with direct Hartree available.
    channel_mode = _env('FULLTDHF_CHANNEL', 'offdiag').lower()
    charge_mode = channel_mode in ('charge','chg','density','dens')
    charge_all_sectors = (_env('FULLTDHF_CHARGE_ALL_SECTORS', '0') != '0')
    charge_sector_env = _env('FULLTDHF_CHARGE_SECTORS', None)
    auto_charge_sector = (_env('FULLTDHF_AUTO_CHARGE_SECTOR', '0') != '0')
    auto_spin_sector = (_env('FULLTDHF_AUTO_SPIN_SECTOR', '0') != '0')
    spin_flip_partner_xor = int(_env('FULLTDHF_SPIN_FLIP_XOR', '2'))
    if charge_sector_env is not None and charge_sector_env.strip().lower() in ('auto','filled','dominant','from_filling'):
        auto_charge_sector = True
        charge_sectors = []
    elif charge_sector_env is not None:
        charge_sectors = [int(x) for x in charge_sector_env.replace(';',',').split(',') if x.strip()!='']
    elif charge_all_sectors:
        charge_sectors = [0,1,2,3]
    elif auto_charge_sector:
        charge_sectors = []
    else:
        charge_sectors = [in_sec1]
    charge_sectors = sorted(list(dict.fromkeys(charge_sectors)))
    for _s in charge_sectors:
        if _s < 0 or _s > 3:
            raise ValueError(f'bad charge sector {_s}; expected 0..3')

    # Interaction switches.
    # In BSE language:
    #   include_exchange_kernel -> direct attraction / ladder term, coming from HF Fock variation -delta F.
    #   include_direct_kernel   -> BSE exchange/local-field term, coming from HF Hartree variation +delta H.
    # Direct Hartree is nonzero only for diagonal charge channels; for off-diagonal isospin it is forced to zero.
    include_exchange_kernel = (_env('FULLTDHF_INCLUDE_EXCHANGE', '1') != '0')
    include_direct_kernel = (_env('FULLTDHF_INCLUDE_DIRECT', '0') != '0')
    if include_direct_kernel and not charge_mode:
        print('[warning] FULLTDHF_INCLUDE_DIRECT=1 requested for an off-diagonal isospin channel; direct Hartree is zero and will be ignored.')
    # Generator for constructing/checking Goldstone-like vectors.
    # This does not change the TDHF matrix; it only changes the diagnostic vector.
    generator_op = 'spin_flip'
    if bse_group_size <= 0:
        raise ValueError(f"bse_group_size must be positive, got {bse_group_size}")
    if size % bse_group_size != 0:
        raise ValueError(f"MPI size={size} must be divisible by bse_group_size={bse_group_size}")

    bse_num_groups = size // bse_group_size
    bse_group_id = rank // bse_group_size
    bse_group_rank = rank % bse_group_size
    bse_group_comm = comm.Split(color=bse_group_id, key=bse_group_rank)
    bse_group_world_ranks = bse_group_comm.allgather(rank)

    if rank == 0:
        print(f"BSE MPI layout: {bse_num_groups} groups x {bse_group_size} ranks")

    nQ = nD
    indexQ = space.vertex.indices
    shift_cols_by_iQ = space.vertex.shift_sector

    def _auto_select_filled_charge_sector(Ek_all, Ef_used):
        occ_total = np.zeros(4, dtype=float)
        occ_cond = np.zeros(4, dtype=float)
        occ_val = np.zeros(4, dtype=float)
        for _s in range(4):
            sl = slice(_s*ntarget, (_s+1)*ntarget)
            Ek_s = Ek_all[sl, :]
            f_s = (Ek_s < Ef_used).astype(float)
            occ_total[_s] = np.sum(f_s) / num_kpt
            if ncut_valence > 0:
                occ_val[_s] = np.sum(f_s[:ncut_valence, :]) / num_kpt
            if ncut_conduction > 0:
                occ_cond[_s] = np.sum(f_s[ncut_valence:ncut_valence+ncut_conduction, :]) / num_kpt
        selected = int(np.argmax(occ_cond))
        return selected, occ_total, occ_val, occ_cond

    if charge_mode and auto_charge_sector:
        _sel_sec, _occ_tot, _occ_val, _occ_cond = _auto_select_filled_charge_sector(Ek_kkps, Ef)
        charge_sectors = [_sel_sec]
        in_sec1 = _sel_sec
        in_sec2 = _sel_sec
        if rank == 0:
            print('[auto charge sector] enabled')
            print('  occ_total per sector =', _occ_tot)
            print('  occ_valence per sector =', _occ_val)
            print('  occ_conduction per sector =', _occ_cond)
            print('  selected charge sector =', _sel_sec)

    if (not charge_mode) and auto_spin_sector:
        _sel_sec, _occ_tot, _occ_val, _occ_cond = _auto_select_filled_charge_sector(Ek_kkps, Ef)
        in_sec1 = _sel_sec
        in_sec2 = _sel_sec ^ spin_flip_partner_xor
        if in_sec2 < 0 or in_sec2 > 3:
            raise ValueError(f'bad auto spin partner sector {in_sec2}; selected={_sel_sec}, xor={spin_flip_partner_xor}')
        if rank == 0:
            print('[auto spin sector] enabled')
            print('  occ_total per sector =', _occ_tot)
            print('  occ_valence per sector =', _occ_val)
            print('  occ_conduction per sector =', _occ_cond)
            print('  selected filled sector =', _sel_sec)
            print('  selected spin-flip pair =', f'{in_sec1}->{in_sec2}', '(partner = selected ^', spin_flip_partner_xor, ')')

    #exit(0)

    # plt.show()


    Coulomb_U_doublegate = space.coulomb.double_gate()

    def basis_Qt_kkps(Qt):
        """Full density-matrix TDHF basis for off-diagonal or charge channels.

        Off-diagonal mode:
            one sector pair in_sec1 -> in_sec2, e.g. spin-flip 3->1 or intervalley 3->2.
            Direct Hartree is zero.

        Charge mode:
            diagonal density channels s -> s. If FULLTDHF_CHARGE_ALL_SECTORS=1 or
            FULLTDHF_CHARGE_SECTORS is set, multiple diagonal sectors are included in
            the same TDHF matrix so the direct Hartree term can couple their densities.

        basis columns:
          0 ik
          1 initial sector s1
          2 initial absolute band m
          3 ik+Qt folded index
          4 final sector s2
          5 final absolute band n
          6 reserved channel label
          7 occdiff = f_initial - f_final = +1 or -1
        """
        basis=[]
        iQt = np.argmin(np.linalg.norm(qgrid - (Qt+np.array([1e-15,1e-15])), axis=1))
        folded, gx, gy = space.fold(iQt, difference=True)

        Qt_G0 = []
        Qt_G1 = []

        if charge_mode:
            sector_pairs = [(s,s) for s in charge_sectors]
        else:
            sector_pairs = [(in_sec1,in_sec2)]

        for ik in range(num_kpt):
            ikQt, ikQt_G0, ikQt_G1 = folded[ik,0], gx[ik,0], gy[ik,0]

            for s1,s2 in sector_pairs:
                for m in range(ntarget*s1, ntarget*(s1+1)):
                    fm = 1 if Ek_kkps[m,ik] < Ef else 0
                    for n in range(ntarget*s2, ntarget*(s2+1)):
                        fn = 1 if Ek_kkps[n,ikQt] < Ef else 0
                        occdiff = fm - fn
                        if full_density_mode:
                            if occdiff == 0:
                                continue
                        else:
                            if occdiff != 1:
                                continue
                        basis_inf = np.zeros((8),int)
                        basis_inf[0] = ik
                        basis_inf[1] = s1
                        basis_inf[2] = m
                        basis_inf[3] = ikQt
                        basis_inf[4] = s2
                        basis_inf[5] = n
                        # For charge mode store the diagonal sector in col 6, useful for diagnostics.
                        basis_inf[6] = s1 if charge_mode else 0
                        basis_inf[7] = occdiff
                        basis.append(basis_inf)
                        Qt_G0.append(ikQt_G0)
                        Qt_G1.append(ikQt_G1)

        return np.array(basis),np.array(Qt_G0),np.array(Qt_G1)


    def build_x_path(kind='b0', nmax=None):
        """Return a 1D q path through Gamma on the discrete mesh.

        kind='b0'  : q = i*b0/nk, i=0..nk/2. This matches the first k-line used
                     in the band-plot routine and is the default x-like path.
        kind='b1'  : q = i*b1/nk, i=0..nk/2.
        kind='diag' or 'gm' : q = i*(b0+b1)/nk, i=0..nk/2, i.e. Gamma->M.
        """
        kind = str(kind).lower()
        if nmax is None:
            nmax = num_k1//2
        nmax = int(min(max(nmax, 0), num_k1-1))
        qs=[]; idx=[]
        for i in range(nmax+1):
            if kind in ('b1','y'):
                ik = i
            elif kind in ('diag','gm','gamma_m','m'):
                ik = i*num_k1 + i
            else:  # b0 / x
                ik = i*num_k1
            qs.append(qgrid[ik].copy())
            idx.append(ik)
        qs=np.array(qs)
        idx=np.array(idx,dtype=int)
        qdis=np.zeros(qs.shape[0],float)
        for ii in range(1,qs.shape[0]):
            qdis[ii]=qdis[ii-1]+norm(qs[ii]-qs[ii-1])
        labels=np.array([0.0, qdis[-1] if qdis.size else 0.0],float)
        label_index=np.array([0, max(qs.shape[0]-1,0)],int)
        return qs, idx, qdis, labels, label_index

    # kvec_Qran selector.
    #   FULLTDHF_QRAN_MODE=gamma : only Gamma q=(0,0), default.
    #   FULLTDHF_QRAN_MODE=all   : use kvec_Qran = qgrid, useful for checking full grid folding.
    #   FULLTDHF_QRAN_MODE=path  : use the high-symmetry path BZ_path.
    #   FULLTDHF_QRAN_MODE=x/path_x/xpath : use discrete x path.
    #       FULLTDHF_XPATH_KIND=b0(default), b1, or diag/gm.
    #       FULLTDHF_XPATH_NMAX defaults to nk/2.
    _qran_mode = _env('FULLTDHF_QRAN_MODE', 'gamma').lower()
    if _qran_mode == 'all':
        kvec_Qran = qgrid.copy()
        kvec_Qran_index = np.arange(num_kpt,dtype=int)
        q_dis = np.linalg.norm(kvec_Qran,axis=1)
        q_label = np.array([0.0, float(np.max(q_dis)) if q_dis.size else 0.0])
        q_label_index = np.array([0, int(np.argmax(q_dis)) if q_dis.size else 0],int)
    elif _qran_mode in ('x','path_x','xpath','x_path'):
        _xpath_kind = _env('FULLTDHF_XPATH_KIND','b0').lower()
        _xpath_nmax = int(_env('FULLTDHF_XPATH_NMAX', str(num_k1//2)))
        kvec_Qran, kvec_Qran_index, q_dis, q_label, q_label_index = build_x_path(_xpath_kind, _xpath_nmax)
    else:
        kvec_Qran = qgrid[0:1,:]
        kvec_Qran_index = np.array([0],int)
        q_dis = np.array([0.0])
        q_label = np.array([0.0])
        q_label_index = np.array([0],int)
    Qt_len = kvec_Qran.shape[0]
    if bse_num_groups > Qt_len:
        raise ValueError('More MPI groups than q points')
    if rank == 0:
        print(f'FULLTDHF_QRAN_MODE={_qran_mode}, Qt_len={Qt_len}')
        if _qran_mode in ('x','path_x','xpath','x_path'):
            print(f'FULLTDHF_XPATH_KIND={_env("FULLTDHF_XPATH_KIND","b0")}, FULLTDHF_XPATH_NMAX={_env("FULLTDHF_XPATH_NMAX", str(num_k1//2))}')
        print('q path indices:', kvec_Qran_index)
        print('q path distances:', q_dis)

    if rank == 0:
        iQtk_group_subsets = split_indices(Qt_len, bse_num_groups)
    else:
        iQtk_group_subsets = None
    iQtk_group_subsets = comm.bcast(iQtk_group_subsets, root=0)
    my_iQtk_list = iQtk_group_subsets[bse_group_id]

    # q-range restart control
    q_start = int(_env('FULLTDHF_Q_START', '0'))
    q_end = int(_env('FULLTDHF_Q_END', str(Qt_len - 1)))

    q_start = max(0, q_start)
    q_end = min(Qt_len - 1, q_end)

    if q_end < q_start:
        raise ValueError(f"Bad q range: FULLTDHF_Q_START={q_start}, FULLTDHF_Q_END={q_end}, Qt_len={Qt_len}")

    q_list_all = np.arange(q_start, q_end + 1, dtype=int)

    # distribute selected q points across BSE groups
    my_iQtk_list = [int(iq) for iq in q_list_all if (iq - q_start) % bse_num_groups == bse_group_id]

    if rank == 0:
        print(f"FULLTDHF_Q_START={q_start}, FULLTDHF_Q_END={q_end}")
        print(f"selected q indices = {q_list_all}")


    if bse_group_rank == 0:
        print(f"BSE group {bse_group_id}: {len(my_iQtk_list)} Qt points, world ranks {bse_group_world_ranks}")

    ek_collective_local = zeros((cfg['modes'],Qt_len),float)

    def check_Q_folding(Qt, basis, ikQt_G0, ikQt_G1, tag=''):
        if basis.size == 0:
            return
        seen = set()
        max_err = 0.0
        worst = None
        for ib in range(basis.shape[0]):
            ik = int(basis[ib,0])
            if ik in seen:
                continue
            seen.add(ik)
            ikQt = int(basis[ib,3])
            G0 = int(ikQt_G0[ib])
            G1 = int(ikQt_G1[ib])
            lhs = kvec[ik,0:2] + Qt[0:2]
            rhs = kvec[ikQt,0:2] + G0*bvec[0,:] + G1*bvec[1,:]
            err = np.linalg.norm(lhs-rhs)
            if err > max_err:
                max_err = err
                worst = (ik, ikQt, G0, G1, lhs, rhs)
        if max_err > 1e-10:
            raise ValueError('k+q folding mismatch')
        if bse_group_rank == 0:
            print(f'[Q-fold check {tag}] max |k+Q-(kQ+G)| = {max_err:.12e}; worst={worst[:4] if worst is not None else None}', flush=True)

    #for iQtk in range(1):
    for iQtk in my_iQtk_list:
        Qt = kvec_Qran[iQtk]

    #ek_collective = zeros((9,BZ_path.shape[0]),float)
    #for iQtk in range(0,BZ_path.shape[0]):
    #    Qt = kvec[BZ_path_index[iQtk]]
        is_q_zero = (np.linalg.norm(Qt[0:2]) < 1e-12)
        if bse_group_rank == 0:
            print(f"[BSE group {bse_group_id}] Qt index {iQtk}, Qt {Qt}, is_q_zero={is_q_zero}")
            if not is_q_zero:
                print("[note] Goldstone generator vector is only well-defined at q=0; will skip Goldstone check/plot for this Qt.", flush=True)

        # basis = basis_Qt_quarter(Qt)
        #E_{k+q} = E_{k+q-Q0};phi_{G+Q}(k+q) = phi_{G+Q+Q0}(k+q-Q0)
        basis,ikQt_G0,ikQt_G1 = basis_Qt_kkps(Qt)
        check_Q_folding(Qt, basis, ikQt_G0, ikQt_G1, tag=f'Qt{iQtk}')
        #check basis
        # print(basis[775],basis[774])
        # exit()
        num_bse = basis.shape[0]
        if not num_bse:
            raise ValueError('No particle-hole pairs in this channel')
        if cfg['modes'] > num_bse:
            raise ValueError('Requested more Arnoldi modes than particle-hole pairs')

        #print(basis)
        basis_array = np.arange(num_bse, dtype=np.int64)
        if bse_group_rank == 0:
            print("num of full-density TDHF basis" if full_density_mode else "num of forward-only/TDA TDHF basis",num_bse)
            print(f"FULLTDHF_FULL_DENSITY={int(full_density_mode)}, INCLUDE_EXCHANGE={int(include_exchange_kernel)}, INCLUDE_DIRECT={int(include_direct_kernel)}, GENERATOR_OP={generator_op}")
            print("TDHF channel sectors:", np.unique(basis[:,2]//ntarget), "->", np.unique(basis[:,5]//ntarget))
            print("TDHF initial band min/max:", np.min(basis[:,2] % ntarget), np.max(basis[:,2] % ntarget))
            print("TDHF final band min/max:", np.min(basis[:,5] % ntarget), np.max(basis[:,5] % ntarget))
            print("TDHF occdiff counts:", {int(sgn): int(np.sum(basis[:,7] == sgn)) for sgn in np.unique(basis[:,7])})
            basis_subsets = split_indices(basis.shape[0], bse_group_size)
        else:
            basis_subsets = None

        basis_subset=bse_group_comm.scatter(basis_subsets,root=0)
        basis_subset=np.asarray(basis_subset,dtype=np.int64)
        print(f"[world rank {rank}] [BSE group {bse_group_id}, local rank {bse_group_rank}] local rows {len(basis_subset)}")

        # ============================================================
        # Fast explicit local-CSR generation + distributed Arnoldi
        # Reference pattern: ED_LanczosAlgo_SaveMem_mpi.py generates a local CSR
        # Ham_mat_part for each process and performs H|v> via local dot + MPI gather.
        # Here the full TDHF matrix is non-Hermitian, so we use Arnoldi instead of
        # Hermitian Lanczos.
        # ============================================================
        time_build0 = time.time()

        sec_dim = Wf_kkps.shape[0] // 4
        g_block = sec_dim // num_G
        if bse_group_rank == 0:
            print(f"sector-local dimensions: Wf_rows={Wf_kkps.shape[0]}, sec_dim={sec_dim}, g_block={g_block}, num_G={num_G}")
            print(f"FULLTDHF_CHANNEL={channel_mode}, charge_mode={int(charge_mode)}, charge_sectors={charge_sectors}, auto_spin_sector={int(auto_spin_sector)}, sector_pair={in_sec1}->{in_sec2}")
            if charge_mode and include_direct_kernel:
                print("Direct Hartree/local-field kernel is enabled for diagonal charge sectors.")

        # Group global basis indices by ik. basis is contiguous in ik because basis_Qt_kkps loops over ik.
        basis_by_k = [np.where(basis[:,0] == ik)[0].astype(np.int64) for ik in range(num_kpt)]
        local_set = set(int(x) for x in basis_subset)
        local_by_k = []
        for ik in range(num_kpt):
            arr = basis_by_k[ik]
            if arr.size == 0:
                local_by_k.append(arr[:0])
            else:
                local_by_k.append(np.asarray([x for x in arr if int(x) in local_set], dtype=np.int64))

        # local row number map: global row -> local row, for local CSR matrix.
        row_local = {int(g): i for i,g in enumerate(basis_subset)}

        b_ik = basis[:,0].astype(np.int64)
        b_ikQt = basis[:,3].astype(np.int64)
        b_sinit = basis[:,1].astype(np.int64)
        b_sfinal = basis[:,4].astype(np.int64)
        b_mloc = (basis[:,2] % ntarget).astype(np.int64)
        b_nloc = (basis[:,5] % ntarget).astype(np.int64)
        b_occdiff = basis[:,7].astype(np.float64)
        diag_E = np.empty(num_bse, dtype=np.complex128)
        for ib in range(num_bse):
            diag_E[ib] = Ek_kkps[basis[ib,5], basis[ib,3]] - Ek_kkps[basis[ib,2], basis[ib,0]]

        iQtQ_by_k = np.zeros(num_kpt,dtype=np.int64)
        for ik in range(num_kpt):
            inds=basis_by_k[ik]
            if inds.size == 0:
                iQtQ_by_k[ik] = int(((nQ-1)//2)*nQ + ((nQ-1)//2))
            else:
                ib0=int(inds[0])
                i0=int(ikQt_G0[ib0] + (nQ-1)/2)
                i1=int(ikQt_G1[ib0] + (nQ-1)/2)
                iQtQ_by_k[ik]=int(i0*nQ+i1)

        # Precompute sector-local wavefunctions at k and k+q for all sectors that appear.
        active_sectors = sorted(list(set(basis[:,1].astype(int).tolist() + basis[:,4].astype(int).tolist())))
        U_sec = {}
        U_sec_Qt = {}
        for sec in active_sectors:
            cols = np.arange(sec*ntarget, (sec+1)*ntarget)
            sl = slice(sec*sec_dim, (sec+1)*sec_dim)
            Uk = np.empty((num_kpt, sec_dim, ntarget), dtype=np.complex128)
            Uq = np.empty((num_kpt, sec_dim, ntarget), dtype=np.complex128)
            for ik in range(num_kpt):
                Uk[ik] = Wf_kkps[sl, cols, ik]
                inds=basis_by_k[ik]
                if inds.size == 0:
                    kq=ik
                else:
                    kq=int(basis[int(inds[0]),3])
                Utmp = Wf_kkps[sl, cols, kq]
                Uq[ik] = shift_cols_by_iQ(Utmp, int(iQtQ_by_k[ik]))
            U_sec[sec] = Uk
            U_sec_Qt[sec] = Uq
        if bse_group_rank == 0:
            print(f"active sectors for wavefunctions: {active_sectors}")

        # Backward compatibility for Goldstone diagnostic in off-diagonal spin-flip runs.
        if in_sec1 in U_sec and in_sec2 in U_sec_Qt:
            U_init = U_sec[in_sec1]
            U_final_Qt = U_sec_Qt[in_sec2]
        else:
            # Dummy arrays; charge mode does not use the Goldstone diagnostic.
            U_init = np.zeros((num_kpt, sec_dim, ntarget), dtype=np.complex128)
            U_final_Qt = np.zeros((num_kpt, sec_dim, ntarget), dtype=np.complex128)

        # Split local rows into slices to keep temporary Python lists bounded.
        gen_slice = int(_env('FULLTDHF_GEN_SLICE','1'))
        if gen_slice < 1:
            gen_slice=1
        local_row_slices = split_indices(len(basis_subset), gen_slice)

        # Local row-block CSR matrix accumulated slice by slice.
        # This must be initialized before the slice loop; otherwise ranks fail when
        # the first slice tries to do Ham_mat_part += csr_matrix(...).
        Ham_mat_part = scipy.sparse.csr_matrix((len(basis_subset), num_bse), dtype=np.complex128)

        # Keep exact matrix by default. Set FULLTDHF_DROP_TOL>0 only for an intentional approximation.
        threshold = float(_env('FULLTDHF_DROP_TOL','0.0'))
        if bse_group_rank == 0:
            print(f'FULLTDHF_DROP_TOL={threshold} (default 0.0 preserves all nonzero matrix elements)', flush=True)
        for islc, rel_rows in enumerate(local_row_slices):
            if len(rel_rows)==0:
                continue
            rows_global = basis_subset[rel_rows]
            rows_global_set = set(int(x) for x in rows_global)
            local_by_k_slice=[]
            for ik in range(num_kpt):
                arr = basis_by_k[ik]
                local_by_k_slice.append(np.asarray([x for x in arr if int(x) in rows_global_set], dtype=np.int64))

            row_list=[]; col_list=[]; data_list=[]
            for ik in range(num_kpt):
                rows_g = local_by_k_slice[ik]
                if rows_g.size == 0:
                    continue
                rows_l = np.asarray([row_local[int(g)] for g in rows_g], dtype=np.int64)
                krow = kvec[ik,0:2]

                # Unique row sector-pairs inside this k block.
                row_pairs=[]
                for sr1,sr2 in zip(b_sinit[rows_g], b_sfinal[rows_g]):
                    pair=(int(sr1),int(sr2))
                    if pair not in row_pairs:
                        row_pairs.append(pair)

                for ikp in range(num_kpt):
                    cols_g = basis_by_k[ikp]
                    if cols_g.size == 0:
                        continue
                    kdiff = kvec[ikp,0:2] - krow
                    Bblk = np.zeros((rows_g.size, cols_g.size), dtype=np.complex128)

                    col_pairs=[]
                    for sc1,sc2 in zip(b_sinit[cols_g], b_sfinal[cols_g]):
                        pair=(int(sc1),int(sc2))
                        if pair not in col_pairs:
                            col_pairs.append(pair)

                    for (sr1,sr2) in row_pairs:
                        ridx = np.where((b_sinit[rows_g] == sr1) & (b_sfinal[rows_g] == sr2))[0]
                        if ridx.size == 0:
                            continue
                        rg = rows_g[ridx]
                        rn = b_nloc[rg]
                        rm = b_mloc[rg]
                        Ufr_row = U_sec_Qt[sr2][ik]
                        Uin_row = U_sec[sr1][ik]

                        for (sc1,sc2) in col_pairs:
                            cidx = np.where((b_sinit[cols_g] == sc1) & (b_sfinal[cols_g] == sc2))[0]
                            if cidx.size == 0:
                                continue
                            cg = cols_g[cidx]
                            cn = b_nloc[cg]
                            cm = b_mloc[cg]
                            Bsub = np.zeros((ridx.size, cidx.size), dtype=np.complex128)

                            # Exchange / ladder / BSE-direct-attraction term.
                            # This conserves the internal flavor on both particle and hole lines;
                            # therefore it couples only the same sector-pair (sr1,sr2)==(sc1,sc2).
                            if include_exchange_kernel and (sr1 == sc1) and (sr2 == sc2):
                                for iQ in range(nQ**2):
                                    qvec_ex = kdiff + indexQ[iQ,0]*bvec[0,:] + indexQ[iQ,1]*bvec[1,:]
                                    Udir = Coulomb_U_doublegate(qvec_ex)
                                    if Udir == 0.0:
                                        continue
                                    Ufr_col_Q = shift_cols_by_iQ(U_sec_Qt[sc2][ikp], iQ)
                                    Uin_col_Q = shift_cols_by_iQ(U_sec[sc1][ikp], iQ)
                                    Lambda_f = Ufr_col_Q.conj().T @ Ufr_row       # [n_col, n_row]
                                    Lambda_i = Uin_row.conj().T @ Uin_col_Q       # [m_row, m_col]
                                    Lf_sel = Lambda_f[cn[:,None], rn[None,:]].T   # [row, col]
                                    Li_sel = Lambda_i[rm[:,None], cm[None,:]]     # [row, col]
                                    Bsub += (-Udir/epsilon/num_kpt) * (Lf_sel * Li_sel)

                            # Direct Hartree / BSE-exchange/local-field term.
                            # Nonzero only for diagonal density channels s->s, and it couples
                            # different diagonal sectors through the total charge density.
                            if include_direct_kernel and charge_mode and (sr1 == sr2) and (sc1 == sc2):
                                for iQ in range(nQ**2):
                                    qvec_dir = Qt[0:2] + indexQ[iQ,0]*bvec[0,:] + indexQ[iQ,1]*bvec[1,:]
                                    Udir = Coulomb_U_doublegate(qvec_dir)
                                    if Udir == 0.0:
                                        continue
                                    Ufr_row_Q = shift_cols_by_iQ(Ufr_row, iQ)
                                    Ufr_col_Q = shift_cols_by_iQ(U_sec_Qt[sc2][ikp], iQ)
                                    # row form factor Lambda_{n m}(k+q,k; q+G)
                                    Lam_row = Ufr_row_Q.conj().T @ Uin_row       # [n_row_all, m_row_all]
                                    # col form factor Lambda_{n' m'}(k'+q,k'; q+G)
                                    Lam_col = Ufr_col_Q.conj().T @ U_sec[sc1][ikp] # [n_col_all, m_col_all]
                                    Lrow_sel = Lam_row[rn, rm]                  # [row]
                                    Lcol_sel = Lam_col[cn, cm]                  # [col]
                                    Bsub += (Udir/epsilon/num_kpt) * (Lrow_sel[:,None] * np.conj(Lcol_sel[None,:]))

                            if np.any(Bsub):
                                Bblk[np.ix_(ridx, cidx)] += Bsub

                    # TDHF occupation-difference row factor eta=f_initial-f_final.
                    Bblk *= b_occdiff[rows_g].astype(np.complex128)[:,None]
                    mask = np.abs(Bblk) > threshold
                    if np.any(mask):
                        rr,cc = np.nonzero(mask)
                        row_list.extend(rows_l[rr].tolist())
                        col_list.extend(cols_g[cc].astype(np.int64).tolist())
                        data_list.extend(Bblk[rr,cc].tolist())

                # diagonal D term
                row_list.extend(rows_l.tolist())
                col_list.extend(rows_g.astype(np.int64).tolist())
                data_list.extend(diag_E[rows_g].tolist())

            if len(data_list) > 0:
                Ham_mat_part += scipy.sparse.csr_matrix(
                    (np.asarray(data_list,dtype=np.complex128),
                     (np.asarray(row_list,dtype=np.int64), np.asarray(col_list,dtype=np.int64))),
                    shape=(len(basis_subset), num_bse), dtype=np.complex128
                )
            Ham_mat_part.sum_duplicates(); Ham_mat_part.eliminate_zeros()
            if bse_group_rank == 0:
                print(f"local generation slice {islc+1}/{gen_slice} done; slice nnz={len(data_list)}, accumulated CSR nnz local = {Ham_mat_part.nnz}", flush=True)
            del row_list, col_list, data_list

        # Ham_mat_part has already been accumulated slice by slice.
        Ham_mat_part.sum_duplicates(); Ham_mat_part.eliminate_zeros()

        nnz_part = Ham_mat_part.nnz
        nnz_all = bse_group_comm.allgather(nnz_part)
        if bse_group_rank == 0:
            print(f"local CSR full TDHF matrix generated for {(time.time()-time_build0)/3600:.4f} hrs")
            print(f"nnz total = {int(np.sum(nnz_all))}, per rank min/max = {int(np.min(nnz_all))}/{int(np.max(nnz_all))}")
            print("matrix is stored row-distributed; no global CSR gather is performed")
        if _env('FULLTDHF_SAVE_LOCAL','0') != '0':
            scipy.sparse.save_npz(f"fulltdhf_localcsr_group{bse_group_id}_rank{bse_group_rank}_Qt{iQtk}.npz", Ham_mat_part)

        # ============================================================
        # Distributed X/Y_sf block diagnostics without gathering the full matrix.
        # This preserves the low-memory local-CSR representation and checks whether
        # the standard-form off-diagonal blocks M_XY and M_YX are zero or not.
        # ============================================================
        def distributed_XY_block_norm_check():
            if _env('FULLTDHF_CHECK_XY_NORMS','1') == '0':
                return
            Hcoo = Ham_mat_part.tocoo()
            if Hcoo.nnz == 0:
                row_global = np.empty(0, dtype=np.int64)
                col_global = np.empty(0, dtype=np.int64)
                dat = np.empty(0, dtype=np.complex128)
            else:
                row_global = basis_subset[Hcoo.row].astype(np.int64)
                col_global = Hcoo.col.astype(np.int64)
                dat = Hcoo.data

            isX = (basis[:,7] == 1)
            isY = (basis[:,7] == -1)

            # local counts and Frobenius-norm squares for each block
            names = ['XX','XY','YX','YY']
            local_sum2 = np.zeros(4, dtype=np.float64)
            local_max = np.zeros(4, dtype=np.float64)
            local_nnz = np.zeros(4, dtype=np.int64)
            if dat.size:
                rowX = isX[row_global]; rowY = isY[row_global]
                colX = isX[col_global]; colY = isY[col_global]
                masks = [rowX & colX, rowX & colY, rowY & colX, rowY & colY]
                absdat = np.abs(dat)
                for ii,m in enumerate(masks):
                    vals = absdat[m]
                    local_nnz[ii] = vals.size
                    if vals.size:
                        local_sum2[ii] = np.sum(vals*vals)
                        local_max[ii] = np.max(vals)

            global_sum2 = np.zeros_like(local_sum2)
            global_nnz = np.zeros_like(local_nnz)
            global_max = np.zeros_like(local_max)
            bse_group_comm.Allreduce(local_sum2, global_sum2, op=MPI.SUM)
            bse_group_comm.Allreduce(local_nnz, global_nnz, op=MPI.SUM)
            bse_group_comm.Allreduce(local_max, global_max, op=MPI.MAX)

            if bse_group_rank == 0:
                norms = np.sqrt(global_sum2)
                nX = int(np.sum(isX)); nY = int(np.sum(isY))
                tag = f'Qt{iQtk}_sec{in_sec1}{in_sec2}'
                print('-----------------------------------------------------', flush=True)
                print(f'[XY block distributed {tag}] dim X = {nX}, dim Y_sf = {nY}, dim total = {basis.shape[0]}', flush=True)
                for ii,name in enumerate(names):
                    print(f'[XY block distributed {tag}] {name}: nnz={int(global_nnz[ii])}  ||M_{name}||_F={norms[ii]:.12e} eV  max|M|={global_max[ii]:.12e} eV', flush=True)
                print(f'[XY block distributed {tag}] relative ||M_XY||/||M_XX|| = {norms[1]/max(norms[0],1e-300):.12e}', flush=True)
                print(f'[XY block distributed {tag}] relative ||M_YX||/||M_YY|| = {norms[2]/max(norms[3],1e-300):.12e}', flush=True)
                print(f'[XY block distributed {tag}] relative ||M_XY||/sqrt(||XX||||YY||) = {norms[1]/max(np.sqrt(norms[0]*norms[3]),1e-300):.12e}', flush=True)
                print(f'[XY block distributed {tag}] relative ||M_YX||/sqrt(||XX||||YY||) = {norms[2]/max(np.sqrt(norms[0]*norms[3]),1e-300):.12e}', flush=True)
                np.savez(f'XY_block_norms_distributed_{tag}.npz',
                         dim_X=nX, dim_Y=nY, dim_total=basis.shape[0],
                         nnz_XX=global_nnz[0], nnz_XY=global_nnz[1], nnz_YX=global_nnz[2], nnz_YY=global_nnz[3],
                         norm_XX=norms[0], norm_XY=norms[1], norm_YX=norms[2], norm_YY=norms[3],
                         max_XX=global_max[0], max_XY=global_max[1], max_YX=global_max[2], max_YY=global_max[3])
                print(f'[XY block distributed {tag}] saved XY_block_norms_distributed_{tag}.npz', flush=True)

        distributed_XY_block_norm_check()

        def optional_block_hermiticity_check():
            if _env('FULLTDHF_CHECK_BLOCK_HERM','0') == '0':
                return
            max_nnz = int(float(_env('FULLTDHF_CHECK_BLOCK_HERM_MAX_NNZ','5e7')))
            if int(np.sum(nnz_all)) > max_nnz:
                if bse_group_rank == 0:
                    print(f'[block hermiticity] skipped because nnz_total={int(np.sum(nnz_all))} > max_nnz={max_nnz}', flush=True)
                return
            parts = bse_group_comm.gather(Ham_mat_part, root=0)
            if bse_group_rank != 0:
                return
            H = scipy.sparse.vstack(parts, format='csr')
            isX = basis[:,7] == 1
            isY = basis[:,7] == -1
            idxX = np.where(isX)[0]
            idxY = np.where(isY)[0]
            def spnorm(A):
                return np.sqrt(np.sum(np.abs(A.data)**2)) if A.nnz else 0.0
            def report(name, A, B=None, plus=False):
                if B is None:
                    R = A - A.getH()
                    denom = max(spnorm(A), 1e-300)
                else:
                    R = A + B.getH() if plus else A - B.getH()
                    denom = max(spnorm(A), spnorm(B), 1e-300)
                print(f'[block hermiticity] {name}: residual={spnorm(R):.12e}, relative={spnorm(R)/denom:.12e}, nnz_res={R.nnz}', flush=True)
            Hxx = H[idxX,:][:,idxX]
            Hyy = H[idxY,:][:,idxY]
            Hxy = H[idxX,:][:,idxY]
            Hyx = H[idxY,:][:,idxX]
            report('XX Hermitian Hxx-Hxx^dag', Hxx)
            report('YY Hermitian Hyy-Hyy^dag', Hyy)
            report('XY/YX RPA relation Hxy+Hyx^dag', Hxy, Hyx, plus=True)
            scipy.sparse.save_npz(f'fulltdhf_globalcsr_for_check_Qt{iQtk}.npz', H)
            print(f'[block hermiticity] saved fulltdhf_globalcsr_for_check_Qt{iQtk}.npz', flush=True)

        optional_block_hermiticity_check()

        # Goldstone vector for full density basis.
        def _sector_valley_spin(sec):
            # sector convention used throughout the code:
            # 0 = K up, 1 = K' up, 2 = K down, 3 = K' down
            valley = sec % 2       # 0: K, 1: K'
            spin = sec // 2        # 0: up, 1: down
            return valley, spin

        def _generator_label_factor(vsec, csec):
            """Matrix element of the requested spin/valley generator in label space.

            This function only acts on discrete spin/valley labels.  The remaining
            orbital matrix element is computed separately as <u_final|u_initial>.
            Returning zero means that the chosen generator does not connect the two
            sectors.
            """
            vv, sv = _sector_valley_spin(vsec)  # initial sector label
            vc, sc = _sector_valley_spin(csec)  # final sector label
            if generator_op == 'spin_flip':
                return 1.0 if (vv == vc and sv != sc) else 0.0
            if generator_op == 'valley_flip':
                return 1.0 if (vv != vc and sv == sc) else 0.0
            if generator_op == 'spin_valley_flip':
                return 1.0 if (vv != vc and sv != sc) else 0.0
            if generator_op == 'identity':
                return 1.0 if (vv == vc and sv == sc) else 0.0
            if generator_op == 'any':
                return 1.0
            raise ValueError(f"Unknown FULLTDHF_GENERATOR_OP={generator_op}")

        # Goldstone / generator vector for the full-density basis.
        # Do NOT use the ordinary full Hilbert-space inner product between two
        # different spin/valley sectors; that would include <spin_final|spin_initial>
        # and gives zero.  Instead, explicitly insert the spin/valley generator in
        # label space, then compute the orbital overlap in the common sector-local
        # spatial basis.  In code we use U_final_Qt/U_init, which already include the
        # correct Qt folding/G shift for the final sector.
        def build_goldstone_full(use_conjugate=True):
            A=np.zeros(num_bse,dtype=np.complex128)
            n_allowed = 0
            for ib in range(num_bse):
                ik=int(basis[ib,0])
                v=int(basis[ib,2]); c=int(basis[ib,5])
                vsec = v // ntarget
                csec = c // ntarget
                mloc = v % ntarget
                nloc = c % ntarget
                label_fac = _generator_label_factor(vsec, csec)
                if label_fac == 0.0:
                    continue
                n_allowed += 1
                # Orbital part of <final|G_label|initial>.
                # U_final_Qt[ik] is the final-sector wavefunction at k+Qt, folded to
                # the same orbital/G convention as the row kernel.  U_init[ik] is the
                # initial-sector wavefunction at k.
                val = label_fac * np.vdot(U_final_Qt[ik][:,nloc], U_init[ik][:,mloc])
                if use_conjugate:
                    val=np.conj(val)
                A[ib]=basis[ib,7]*val
            raw=np.linalg.norm(A)
            if bse_group_rank == 0:
                print(f"[generator vector] FULLTDHF_GENERATOR_OP={generator_op}, allowed basis entries={n_allowed}/{num_bse}, raw norm={raw}", flush=True)
            if raw>0:
                A=A/raw
            return A,raw

        def dist_matvec(v):
            y_part = Ham_mat_part.dot(v)
            y_parts = bse_group_comm.allgather(y_part)
            return np.concatenate(y_parts)

        def _k_weights_from_vec(vec):
            wk = np.zeros(num_kpt, dtype=float)
            for ik in range(num_kpt):
                inds = basis_by_k[ik]
                if inds.size:
                    wk[ik] = np.sum(np.abs(vec[inds])**2).real
            return wk

        def plot_k_distribution(vec, tag, title=None):
            """Single-mode k-space distribution, using the user's usual scatter-in-k style."""
            if bse_group_rank != 0 or _env('FULLTDHF_PLOT_KDIST','0') == '0':
                return
            try:
                import matplotlib
                matplotlib.use('Agg')
                import matplotlib.pyplot as plt
                wk = _k_weights_from_vec(vec)
                np.savez(f'kdist_{tag}.npz', kvec=kvec, weight=wk, basis=basis)
                plt.figure(figsize=(5.4,4.8))
                sc = plt.scatter(kvec[:,0], kvec[:,1], c=wk, s=42, marker='h')
                plt.colorbar(sc, label=r'$\sum_{basis\ at\ k}|\psi|^2$')
                plt.gca().set_aspect('equal', adjustable='box')
                plt.xlabel(r'$k_x$')
                plt.ylabel(r'$k_y$')
                plt.title(title if title is not None else tag)
                plt.tight_layout()
                plt.savefig(f'kdist_{tag}.png', dpi=240)
                plt.savefig(f'kdist_{tag}.pdf')
                plt.close()
                print(f'[k distribution] saved kdist_{tag}.png/pdf and kdist_{tag}.npz', flush=True)
            except Exception as exc:
                print(f'[k distribution] failed: {repr(exc)}', flush=True)

        def plot_k_distribution_multi(vecs, eigvals, tag, max_modes=None):
            """Plot the k-space distributions of several Arnoldi/Ritz modes in one figure.

            Each panel uses the same k-point scatter style.  This is only a plotting
            routine; it does not assume a Goldstone interpretation for finite q.
            """
            if bse_group_rank != 0 or _env('FULLTDHF_PLOT_KDIST','0') == '0':
                return
            if vecs is None:
                return
            #try:
            #    import matplotlib
            #    matplotlib.use('Agg')
            #    import matplotlib.pyplot as plt
            #    vecs = np.asarray(vecs)
            #    eigvals = np.asarray(eigvals) if eigvals is not None else np.arange(vecs.shape[0])
            #    nmode = vecs.shape[0]
            #    if max_modes is None:
            #        max_modes = int(_env('FULLTDHF_KDIST_NPLOT','6'))
            #    nplot = min(nmode, max_modes)

            #    weights = np.zeros((nplot, num_kpt), dtype=float)
            #    x_weight = np.zeros(nplot, dtype=float)
            #    y_weight = np.zeros(nplot, dtype=float)
            #    xy_norm = np.zeros(nplot, dtype=float)
            #
            #    is_X = basis[:, 7] == 1
            #    is_Y = basis[:, 7] == -1
            #
            #    for im in range(nplot):
            #        v = vecs[im]
            #
            #        weights[im] = _k_weights_from_vec(v)
            #
            #        norm_v = np.sum(np.abs(v)**2)
            #        x_weight[im] = np.sum(np.abs(v[is_X])**2)
            #        y_weight[im] = np.sum(np.abs(v[is_Y])**2)
            #        xy_norm[im] = norm_v
            #
            #        if norm_v > 0:
            #            x_weight[im] /= norm_v
            #            y_weight[im] /= norm_v
            #
            #    np.savez(
            #        f'kdist_multi_{tag}.npz',
            #        kvec=kvec,
            #        weights=weights,
            #        eigvals=eigvals[:nplot],
            #        basis=basis,
            #        x_weight=x_weight,
            #        y_weight=y_weight,
            #        xy_norm=xy_norm,
            #    )
            try:
                import matplotlib
                matplotlib.use('Agg')
                import matplotlib.pyplot as plt

                vecs = np.asarray(vecs)
                eigvals = np.asarray(eigvals) if eigvals is not None else np.arange(vecs.shape[0])
                nmode = vecs.shape[0]

                if max_modes is None:
                    max_modes = int(_env('FULLTDHF_KDIST_NPLOT', '6'))
                nplot = min(nmode, max_modes)

                weights = np.zeros((nplot, num_kpt), dtype=float)

                # Euclidean X/Y weights
                x_weight = np.zeros(nplot, dtype=float)
                y_weight = np.zeros(nplot, dtype=float)
                xy_norm = np.zeros(nplot, dtype=float)

                # RPA / TDHF metric diagnostics
                eta_norm = np.zeros(nplot, dtype=float)
                eta_ratio = np.zeros(nplot, dtype=float)
                abs_eta_ratio = np.zeros(nplot, dtype=float)

                # Eigenvalue diagnostics
                eig_real_mev = np.zeros(nplot, dtype=float)
                eig_imag_mev = np.zeros(nplot, dtype=float)

                # Branch label:
                # +1 : positive-norm branch
                # -1 : negative-norm branch
                #  0 : near-zero metric norm / strongly X-Y mixed
                branch_sign = np.zeros(nplot, dtype=int)

                eta = basis[:, 7].astype(float)
                is_X = eta > 0
                is_Y = eta < 0

                eta_tol = float(_env('FULLTDHF_ETA_RATIO_TOL', '1e-3'))

                for im in range(nplot):
                    v = vecs[im]

                    weights[im] = _k_weights_from_vec(v)

                    x_raw = np.sum(np.abs(v[is_X])**2)
                    y_raw = np.sum(np.abs(v[is_Y])**2)
                    total_xy = x_raw + y_raw

                    x_weight[im] = x_raw
                    y_weight[im] = y_raw
                    xy_norm[im] = total_xy

                    # RPA metric norm: v^\dagger eta v = |X|^2 - |Y|^2
                    eta_norm[im] = x_raw - y_raw

                    if total_xy > 0:
                        x_weight[im] /= total_xy
                        y_weight[im] /= total_xy
                        eta_ratio[im] = eta_norm[im] / total_xy
                    else:
                        x_weight[im] = 0.0
                        y_weight[im] = 0.0
                        eta_ratio[im] = 0.0

                    abs_eta_ratio[im] = abs(eta_ratio[im])

                    if abs_eta_ratio[im] < eta_tol:
                        branch_sign[im] = 0
                    elif eta_ratio[im] > 0:
                        branch_sign[im] = +1
                    else:
                        branch_sign[im] = -1

                    if np.iscomplexobj(eigvals):
                        eig_real_mev[im] = eigvals[im].real * 1000.0
                        eig_imag_mev[im] = eigvals[im].imag * 1000.0
                    else:
                        eig_real_mev[im] = float(eigvals[im]) * 1000.0
                        eig_imag_mev[im] = 0.0

                    print(
                        f"[mode metric {tag}] mode={im:3d} "
                        f"ReE={eig_real_mev[im]: .8e} meV "
                        f"ImE={eig_imag_mev[im]: .8e} meV "
                        f"Wx={x_weight[im]:.8f} "
                        f"Wy={y_weight[im]:.8f} "
                        f"eta_norm={eta_norm[im]: .8e} "
                        f"eta_ratio={eta_ratio[im]: .8e} "
                        f"branch={branch_sign[im]}"
                    )

                np.savez(
                    f'kdist_multi_{tag}.npz',
                    kvec=kvec,
                    weights=weights,
                    eigvals=eigvals[:nplot],
                    eig_real_mev=eig_real_mev,
                    eig_imag_mev=eig_imag_mev,
                    basis=basis,
                    x_weight=x_weight,
                    y_weight=y_weight,
                    xy_norm=xy_norm,
                    eta_norm=eta_norm,
                    eta_ratio=eta_ratio,
                    abs_eta_ratio=abs_eta_ratio,
                    branch_sign=branch_sign,
                )


                # Arrange panels in one figure.  Use an individual colorbar because
                # different modes can have different localization strength.
                ncol = min(3, nplot)
                nrow = int(np.ceil(nplot / ncol))
                fig, axes = plt.subplots(nrow, ncol, figsize=(4.6*ncol, 4.2*nrow), squeeze=False)
                for im in range(nplot):
                    ax = axes[im//ncol][im%ncol]
                    sc = ax.scatter(kvec[:,0], kvec[:,1], c=weights[im], s=38, marker='h')
                    ax.set_aspect('equal', adjustable='box')
                    ax.set_xlabel(r'$k_x$')
                    ax.set_ylabel(r'$k_y$')
                    ev = eigvals[im]
                    ax.set_title(f'mode {im}: {ev.real*1000:.6g} meV' + (f' {ev.imag*1000:+.2g}i' if abs(ev.imag)>1e-12 else ''))
                    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
                for im in range(nplot, nrow*ncol):
                    axes[im//ncol][im%ncol].axis('off')
                fig.suptitle(tag)
                fig.tight_layout()
                fig.savefig(f'kdist_multi_{tag}.png', dpi=240)
                fig.savefig(f'kdist_multi_{tag}.pdf')
                plt.close(fig)
                print(f'[k distribution] saved kdist_multi_{tag}.png/pdf and kdist_multi_{tag}.npz', flush=True)
            except Exception as exc:
                print(f'[k distribution multi] failed: {repr(exc)}', flush=True)

        # Goldstone generator is physically meaningful only for off-diagonal symmetry-breaking channels at q=0.
        # For charge mode or finite q, start Arnoldi from a deterministic random vector.
        if is_q_zero and (not charge_mode):
            A_gold, Araw = build_goldstone_full(use_conjugate=True)
            HA = dist_matvec(A_gold)
            ray = np.vdot(A_gold,HA)
            if bse_group_rank == 0:
                print("-----------------------------------------------------")
                print(f"[Explicit local-CSR Goldstone Qt{iQtk}] A raw norm = {Araw}")
                print(f"[Explicit local-CSR Goldstone Qt{iQtk}] Rayleigh eV = {ray}")
                print(f"[Explicit local-CSR Goldstone Qt{iQtk}] Rayleigh meV = {ray.real*1000}")
                print(f"[Explicit local-CSR Goldstone Qt{iQtk}] ||H A|| eV = {np.linalg.norm(HA)}")
                print(f"[Explicit local-CSR Goldstone Qt{iQtk}] ||H A|| meV = {np.linalg.norm(HA)*1000}")
                np.savez(f"explicit_localcsr_goldstone_Qt{iQtk}_sec{in_sec1}{in_sec2}.npz", A=A_gold, HA=HA, rayleigh=ray, basis=basis)
            plot_k_distribution(A_gold, f'goldstone_Qt{iQtk}_sec{in_sec1}{in_sec2}', title=f'Goldstone q=0 sec{in_sec1}{in_sec2}')
            v0_for_arnoldi = A_gold.copy()
        else:
            A_gold = None
            Araw = 0.0
            ray = 0.0
            rng = np.random.default_rng(1234 + int(iQtk))
            v0_for_arnoldi = rng.normal(size=num_bse) + 1j*rng.normal(size=num_bse)
            v0_for_arnoldi /= np.linalg.norm(v0_for_arnoldi)

        # Distributed Arnoldi solver, analogous to the uploaded ED code's local CSR dot + allgather pattern.
        def arnoldi_distributed(num_keep=6, maxiter=120, cauchy_tol=1e-8, ortho_tol=1e-12):
            if bse_group_rank == 0:
                print(f"Start distributed Arnoldi: keep={num_keep}, maxiter={maxiter}, cauchy_tol={cauchy_tol}")
            # More Krylov vectors than basis states create spurious zero Ritz values.
            maxiter = min(maxiter, num_bse)
            Q=[]
            Hh=np.zeros((maxiter+1,maxiter),dtype=np.complex128)
            q=v0_for_arnoldi.copy()
            if np.linalg.norm(q)<1e-14:
                rng=np.random.default_rng(1234 + int(iQtk))
                q=rng.normal(size=num_bse)+1j*rng.normal(size=num_bse)
            q=q/np.linalg.norm(q)
            Q.append(q)
            certified = False
            eig_old=None
            eig_final=None
            psi_final=None
            for it in range(maxiter):
                t0=time.time()
                w=dist_matvec(Q[it])
                # Modified Gram-Schmidt with one reorthogonalization pass.
                for j in range(it+1):
                    hij=np.vdot(Q[j],w)
                    Hh[j,it]+=hij
                    w-=hij*Q[j]
                for j in range(it+1):
                    hij=np.vdot(Q[j],w)
                    if abs(hij)>ortho_tol:
                        Hh[j,it]+=hij
                        w-=hij*Q[j]
                beta=np.linalg.norm(w)
                Hh[it+1,it]=beta
                complete = beta<1e-13 or it+1 == num_bse
                if not complete:
                    Q.append(w/beta)
                if complete or it+1 >= max(num_keep+2,6):
                    evals, evecs = np.linalg.eig(Hh[:it+1,:it+1])
                    order=np.argsort(np.abs(evals))
                    evals=evals[order]
                    evecs=evecs[:,order]
                    eig_new=evals[:num_keep]
                    eig_final=eig_new
                    # Reconstruct the lowest several Ritz vectors in the original TDHF basis.
                    nrec = min(num_keep, evecs.shape[1])
                    psi_final=np.zeros((nrec, num_bse),dtype=np.complex128)
                    for imode in range(nrec):
                        coeff=evecs[:,imode]
                        for jj in range(it+1):
                            psi_final[imode] += coeff[jj]*Q[jj]
                        npsi=np.linalg.norm(psi_final[imode])
                        if npsi>0:
                            psi_final[imode]/=npsi
                    if eig_old is not None:
                        dE=np.linalg.norm(np.sort_complex(eig_new)-np.sort_complex(eig_old))
                    else:
                        dE=np.inf
                    eig_old=eig_new.copy()
                    if bse_group_rank==0:
                        print(f"Arnoldi {it+1:4d}/{maxiter}  step_time={time.time()-t0:.2f}s  eig(meV)=", " ".join([f"{ev*1000:.8e}" for ev in eig_new]), " dE=", dE)
                    if complete or dE<cauchy_tol:
                        # Close Ritz energies alone can occur well before their vectors
                        # converge. Continue the same Krylov sequence if steps remain.
                        residuals = np.array([norm(dist_matvec(v)-w*v)
                                              for v,w in zip(psi_final,eig_final)])
                        certified = len(residuals)==num_keep and np.all(residuals <= cauchy_tol)
                        if certified or complete:
                            return eig_final, psi_final, certified, residuals
            residuals = np.array([]) if psi_final is None else np.array([
                norm(dist_matvec(v)-w*v) for v,w in zip(psi_final,eig_final)])
            return eig_final, psi_final, False, residuals

        do_arnoldi = (_env('FULLTDHF_DO_ARNOLDI','1') != '0')
        nebse=int(_env('FULLTDHF_ARNOLDI_NMODES','6'))
        if do_arnoldi:
            maxiter=int(_env('FULLTDHF_ARNOLDI_MAXITER','120'))
            cauchy_tol=float(_env('FULLTDHF_ARNOLDI_TOL','1e-8'))
            eigval, psi_modes, certified, residuals = arnoldi_distributed(
                num_keep=nebse, maxiter=maxiter, cauchy_tol=cauchy_tol)
            if bse_group_rank == 0:
                print("Arnoldi residuals (eV)", residuals, "accepted", certified)
                np.savez(f'modes_{iQtk}.npz', q=Qt, converged=certified, residuals=residuals,
                         omega=np.array([]) if eigval is None else eigval,
                         sectors=np.unique(basis[:,[1,4]],axis=0), dimension=num_bse)
            if bse_group_rank==0 and eigval is not None:
                for i,ev in enumerate(eigval):
                    print(f"distributed Arnoldi energy {i}", ev)
            if bse_group_rank == 0:
                # Retain rejected Ritz pairs in modes_i for diagnosis, not in the dispersion.
                ek_collective_local[:,iQtk] = np.real(eigval) if certified else np.nan
            if psi_modes is not None and eigval is not None:
                plot_k_distribution_multi(psi_modes, eigval, f'arnoldi_lowest_modes_Qt{iQtk}_sec{in_sec1}{in_sec2}')
        else:
            if bse_group_rank==0:
                ek_collective_local[0,iQtk]=ray.real

        bse_group_comm.barrier()

    ek_collective = zeros_like(ek_collective_local)
    comm.Allreduce(ek_collective_local, ek_collective, op=MPI.SUM)

    #nebse =3
    #if rank == 0 :
    #    plt.figure(figsize=(20,20))
    #    for n in range(nebse):
    #        plt.plot(k_dis,ek_collective[n,:],'b-')
    #    plt.savefig(f'bse_collective_Qtmax{iQtk}.pdf', dpi=300)


    if rank == 0 :
        import matplotlib
        import matplotlib.pyplot as plt
        nebse_plot = ek_collective.shape[0]
        title = ('Full TDHF' if full_density_mode else 'TDA') + ' · ' + channel_mode
        if _qran_mode == 'all' and Qt_len == num_kpt:
            plt.figure(figsize=(20,20))
            z=plt.scatter(kvec_Qran[:,0],kvec_Qran[:,1],c=ek_collective[0,:]*1000.0,cmap='viridis', s=100)
            plt.colorbar(z,label='Energy (meV)')
            plt.xlabel('$q_x$')
            plt.ylabel('$q_y$')
            plt.title(title + ' · mode 0')
            plt.tight_layout()
        else:
            plt.figure(figsize=(9,6))
            for n in range(nebse_plot):
                plt.plot(q_dis, ek_collective[n,:]*1000.0, marker='o', lw=1.5, ms=4, label=f'mode {n}')
            if q_label is not None and len(q_label)>0:
                for xlab in q_label:
                    plt.axvline(xlab, color='0.75', lw=0.8, ls='--')
            plt.xlabel('q-path distance')
            plt.ylabel('Energy (meV)')
            plt.title(f'{title} · {_qran_mode}')
            plt.legend(frameon=False, fontsize=8)
            plt.tight_layout()
        plt.savefig(f'fulltdhf_collective_{_qran_mode}_Qtmax{Qt_len-1}.pdf', dpi=300)
        plt.close()
        np.savez(f'fulltdhf_data_{_qran_mode}_Qtmax{Qt_len-1}.npz',
                 qvec=kvec_Qran, q_index=kvec_Qran_index, q_dis=q_dis,
                 ek_collective=ek_collective, qran_mode=_qran_mode,
                 q_label=q_label, q_label_index=q_label_index)

    bse_group_comm.Free()
    return Qt_len
