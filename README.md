<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="logo/lattice-dark.png">
    <img src="logo/lattice-light.png" width="225" alt="MoFeyn">
  </picture>
</p>

<h1 align="center">MoFeyn</h1>

<p align="center">
  <a href="https://jpliugroup.github.io/MoFeyn_website/"><strong>Official website ↗</strong></a>
</p>

<p align="center">
  <strong>Many-body calculations for moiré systems and artificial superlattices</strong><br>
  Hartree–Fock · GW · Random phase approximation · Bethe–Salpeter equation
</p>

## 📌 Project overview

MoFeyn is a computational toolkit based on quantum many-body theory for studying correlated electrons in moiré systems and other artificial superlattices.

It integrates Hartree–Fock (HF), GW, the random phase approximation (RPA), and the Bethe–Salpeter equation (BSE) in a unified framework. Researchers can systematically calculate correlated ground states, quasiparticle (QP) spectra, and collective excitations to predict and design new quantum phases in superlattices and heterostructures.

### Models and workflow

MoFeyn constructs the single-particle Hamiltonian H₀ for rhombohedral multilayer graphene on hexagonal boron nitride (RMG/hBN), twisted bilayer graphene (TBG) and twisted M + N graphene stacks. It also accepts an external Hamiltonian in the supported plane-wave basis.

The four solvers share a common model and file interface. A converged Hartree–Fock (HF) state provides the starting point for GW, RPA and electron–hole calculations. You can reuse that state across tasks without repeating the HF calculation.

## ✨ Features

| Solver | Method | Main results |
| --- | --- | --- |
| [HF](HF/scf.py) | Self-consistent Hartree–Fock calculations with all bands in the chosen plane-wave basis | Total energy, Hartree and Fock fields, HF spectrum and chemical potential |
| [GW](GW/solver.py) | Self-energy calculations using the multiple plasmon-pole approximation (MPA) or contour deformation (CD) | QP energies, self-energy and inverse renormalization factors (`Z_inv`) |
| [RPA](RPA/rpa.py) | Random phase approximation with imaginary-frequency integration | Correlation energy and its sum with the HF total energy |
| [BSE](BSE/bse.py) | HF-based Bethe–Salpeter equation in the time-dependent Hartree–Fock (TDHF) formulation, solved with an Arnoldi eigensolver | Electron–hole excitation energies and collective modes |

## 🛠️ Installation and dependencies

MoFeyn uses Python, MPI and the packages listed in [requirements.txt](requirements.txt). The solver has been tested with Python 3.10, Open MPI 5.0.0 and mpi4py 4.1.1.

Make sure `mpiexec` is available on your path and that mpi4py is compatible with your MPI installation. Run the following command from the repository root to install NumPy, SciPy, Matplotlib, Numba, mpi4py and pandas.

```bash
python -m pip install -r requirements.txt
```

## 🧮 Running the solvers

Each invocation runs **one task**. The input JSON specifies `task`, the shared `model` settings and a parameter block named `hf`, `gw`, `rpa` or `bse` matching the task. RPA and BSE also require `spectrum`. The [parameter definitions](common/parameters.py) list the available settings and their defaults.

| Calculation | Entry point | Spectrum | Required results | Main output files |
| --- | --- | --- | --- | --- |
| HF | [HF/run.py](HF/run.py) | — | None | `hf/H0.npy`, `hf/fields.npz` |
| HF–GW | [GW/run.py](GW/run.py) | — | HF | `gw/qp.npz` |
| HF–RPA | [RPA/run.py](RPA/run.py) | `hf` | HF | `hf-rpa/energy.npz` |
| HF–GW–RPA | [RPA/run.py](RPA/run.py) | `gw` | HF and GW | `hf-gw-rpa/energy.npz` |
| HF–BSE | [BSE/run.py](BSE/run.py) | `hf` | HF | `hf-bse/modes_*.npz` |

**HF–RPA** uses the HF energies and orbitals. **HF–GW–RPA** replaces selected HF energies with GW quasiparticle energies while preserving the HF orbitals and band indices. Comparing the two routes isolates the effect of the energy corrections on the RPA correlation energy. Setting `rpa.replace` to `0` uses all GW-corrected bands.

### Command-line interface

The four module entry points and [workflow.py](workflow.py) share the same command-line interface. Use `python workflow.py --help` to list the available arguments.

```text
python workflow.py <action> --project <task.json> --out <output-directory>
                   (--ranks <count> | --job <job.json>)
                   [--hf-dir <HF-directory>] [--gw-dir <GW-directory>]
                   [--case <initial-state>]
```

| Action | Purpose |
| --- | --- |
| `plan` | Check the task, required inputs and MPI rank count before launching the solver. |
| `prepare` | Export `H0.npy` and `project.json` from an HF project without starting the HF iteration. |
| `run` | Run the selected task in a fresh output location. |
| `resume` | Reuse a matching completed task or start the task if its output directory is absent. |
| `report` | Inspect existing results and update `report.json`. |

The launcher calls `mpiexec` and sets the numerical libraries to one thread per MPI rank. Specify the rank count with `--ranks` or supply a job configuration with `--job`. Use `--case` to select one HF initial state when the input specifies several spin, valley or sublattice choices.

The launcher writes `report.json` under `--out`. Each task subdirectory contains a `project.json` snapshot, `status.json` and the numerical outputs listed above. For downstream tasks, point `--hf-dir` and `--gw-dir` to the directories containing `status.json`. The solver checks the model and upstream settings and matches the GW results to the HF run using `hf_run_id`.

## 📥 External Hamiltonians

For an external HF calculation, place **`H0.npy` and the task JSON** in the same directory. Set `model.kind` to `"plane-wave"`. The solver constructs the k mesh, G mesh, basis labels and momentum-folding maps from the model parameters.

| Input | Convention |
| --- | --- |
| `H0.npy` | Hermitian single-particle matrices in eV with shape `[Nk, D, D]`, before adding the HF self-energy |
| `layers`, `nD` | Number of layers and odd plane-wave grid width. The dimension at each k is `D = 8 × layers × nD²`. |
| `nk`, `center` | Normally `Nk = nk²`. The special value `nk = 21` gives a 20 × 21 mesh. Set `center = 1` for a centered mesh. |
| `b1x`, `b1y`, `b2x`, `b2y` | Cartesian components of the two reciprocal vectors in Å⁻¹ |
| `nu`, `eps_r` | Filling relative to charge neutrality and relative permittivity. Total filling is `D/2 + nu` electrons per supercell. |
| `spacing`, `screening` | Uniform layer separation and screening length in Å |

The basis order is **spin → valley → G → layer → sublattice**. There are two spins, two valleys (K, K′) and two sublattices (A, B) per layer. Layers run from top to bottom, with the sublattice index varying fastest. For both k and G, the second reciprocal index varies fastest. Matrix shape and Hermiticity alone cannot establish the physical ordering.

If `model.sha256` is present, the solver verifies the matrix file against it. Otherwise the solver computes the fingerprint.

For external H₀, `model.bias` specifies the linear potential difference already present in the matrix (top minus bottom, in eV). For RMG, setting `hf.Dfield` in V/Å enables a self-consistent layer-potential calculation at neutrality and replaces the linear term. An explicit zero enables the calculation at zero field. Legacy projects may specify `model.Dfield` instead.

Keep the original `H0.npy` alongside each downstream task JSON. The separate `hf/H0.npy` contains the layer potentials used in the HF calculation.

## 🗂️ Solver structure

```text
MoFeyn/
├── HF/                 Hartree–Fock solver
├── GW/                 Self-energy and quasiparticle corrections
├── RPA/                Density response and correlation energy
├── BSE/                TDHF kernel and excitation modes
├── common/             Models, grids, input validation, file interfaces and MPI
├── workflow.py         Shared command-line entry point
├── requirements.txt    Python dependencies
└── README.md
```

## 👥 Development team

Min Li, Xin Lu, Lei Qiao, Yuanfan Yang, Chuyue Shangguan, Zhongqing Guo and Jianpeng Liu.

## 📚 References to cite

[Download BibTeX on the official website ↗](https://jpliugroup.github.io/MoFeyn_website/#cite)

<table>
  <tr>
    <th align="left" valign="top">HF</th>
    <td width="44%" valign="top">
      <strong><a href="https://jpliugroup.github.io/MoFeyn_website/#papers/2101.04711">Spin-Polarized Nematic Order, Quantum Valley Hall States, and Field-Tunable Topological Transitions in Twisted Multilayer Graphene Systems</a></strong><br>
      Shihao Zhang, Xi Dai, Jianpeng Liu<br>
      <a href="https://doi.org/10.1103/PhysRevLett.128.026403">Physical Review Letters 128, 026403 (2022) ↗</a>
    </td>
    <td width="44%" valign="top">
      <strong><a href="https://jpliugroup.github.io/MoFeyn_website/#papers/2509.19764">General many-body perturbation framework for moiré systems</a></strong><br>
      Xin Lu, Yuanfan Yang, Zhongqing Guo, Jianpeng Liu<br>
      <a href="https://doi.org/10.1103/rsqj-blv4">Physical Review B 114, L111108 (2026) ↗</a>
    </td>
  </tr>
  <tr>
    <th align="left" valign="top">GW–RPA</th>
    <td width="44%" valign="top">
      <strong><a href="https://jpliugroup.github.io/MoFeyn_website/#papers/2409.14658">Correlation stabilized anomalous Hall crystal in bilayer graphene</a></strong><br>
      Zhongqing Guo, Jianpeng Liu<br>
      <a href="https://doi.org/10.1038/s41467-025-66179-9">Nature Communications 16, 11289 (2025) ↗</a>
    </td>
    <td width="44%" valign="top">
      <strong><a href="https://jpliugroup.github.io/MoFeyn_website/#papers/2509.19764">General many-body perturbation framework for moiré systems</a></strong><br>
      Xin Lu, Yuanfan Yang, Zhongqing Guo, Jianpeng Liu<br>
      <a href="https://doi.org/10.1103/rsqj-blv4">Physical Review B 114, L111108 (2026) ↗</a>
    </td>
  </tr>
  <tr>
    <th align="left" valign="top">Review</th>
    <td colspan="2" valign="top">
      <strong><a href="https://jpliugroup.github.io/MoFeyn_website/#papers/2512.07115">A numerical perspective on moiré superlattices: From single-particle properties to many-body physics</a></strong><br>
      Xin Lu, Bo Xie, Jianpeng Liu<br>
      <a href="https://doi.org/10.1063/5.0304071">APL Computational Physics 2, 011501 (2026) ↗</a>
    </td>
  </tr>
</table>

## 🙏 Acknowledgements

We thank Shihao Zhang and Haiyang Ma for their contributions to the early development of the MoFeyn code. Jianpeng Liu especially thanks Prof. Xi Dai for early collaborations and inspiring discussions on the Hartree-Fock studies of magic angle twisted bilayer graphene.

We acknowledge funding from the National Natural Science Foundation of China (NSFC) and the Ministry of Science and Technology of the People’s Republic of China (MOST).

This project is supported by the HPC Platform of ShanghaiTech University. We thank the Digital Materials High Performance Computing cluster (DigiMat HPC) within that platform for supporting MoFeyn development and testing. We also thank the Liaoning Academy of Materials (LAM) for providing access to the LAM computing cluster for development and testing.

## 🤝 Contact

[Jianpeng Liu](https://spst.shanghaitech.edu.cn/ljp/list.htm) · [liujp@shanghaitech.edu.cn](mailto:liujp@shanghaitech.edu.cn)
