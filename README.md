<picture><source media="(prefers-color-scheme: dark)" srcset="./doc/_static/logo-dark.svg"><source media="(prefers-color-scheme: light)" srcset="./doc/_static/logo.svg"><img alt="DP-GEN logo" src="./doc/_static/logo.svg"></picture>

______________________________________________________________________

# About this fork: fp on a pool of machines, with pilot jobs

This repository is a fork of [DP-GEN](https://github.com/deepmodeling/dpgen), based on upstream `master` as of September 2026 (commit `0b9acec`). It changes only the **fp** (labelling) step of `dpgen run`: how its tasks are sent out, and, for VASP, the inputs each system's tasks get. Training, exploration and every other command are upstream DP-GEN. A `machine.json` with one machine per stage and a `param.json` with one `fp_incar` work exactly as before.

What it adds:

- **Machine pools for fp.** In `machine.json`, the `fp` stage may be a list of two or more machines (CPU clusters and GPU servers mixed). The fp tasks are cut into batches and each batch goes to whichever machine is free. Tasks can be routed by system index or atom count (`accept`). A machine whose batches keep failing is dropped while the others carry on. Progress is recorded, so a restarted run does not redo finished tasks or lose running ones.
- **Pilot jobs.** A pool entry with a `pilot` block gets long-lived jobs that hold their nodes for the whole run and take fp tasks as they arrive, so batches do not wait in the queue again at every iteration. A pilot can split its node into slots, for example one GPU per slot. Pilots free their nodes by themselves if `dpgen run` dies.
- **The `TorqueTolerant` batch type.** It behaves like dpdispatcher's `Torque`, with four differences. It retries `qstat` and `qsub` when the scheduler is busy, without ever submitting a job twice. It treats the `W`, `T` and `S` job states as waiting. It always asks for a walltime, so a queue's one-hour default walltime cannot kill long jobs.
- **`dpgen pilots status|release|resume`** shows the pilots of a running `dpgen run`, gives their nodes back, or takes them again.
- **Per-system VASP inputs.** When one run explores different kinds of structures, `param.json` can give each system its own INCAR (`fp_incar`) and its own k-point grid (`fp_kpoints`). It can also recentre slab frames along their vacuum axis before labelling (`fp_recenter`). Each fp task's command sees its system index and atom count (`DPGEN_SYS_IDX`, `DPGEN_NATOMS`), so a machine can choose settings such as `KPAR` per system.

Install it, for example in a fresh conda environment with Python 3.10 or later:

```bash
pip install "git+https://github.com/johncrosbyengr/dpgen.git@lab"
```

dpdispatcher is pinned to 1.1.x. `dpgen pilots -h` working tells you the fork is installed rather than upstream DP-GEN.

Documentation for the fork:

- [skills/dpgen-fp-pool/SKILL.md](skills/dpgen-fp-pool/SKILL.md): setting up and running a pooled fp step, step by step (written for people and AI agents alike).
- [Machine settings](skills/dpgen-fp-pool/references/machine-settings.md): every pool, dispatch and pilot setting, with an example `machine.json`.
- [Per-system VASP inputs](skills/dpgen-fp-pool/references/vasp-per-system.md): INCAR, k-point grid and recentring per system, with an example.
- [Running, restarting and failures](skills/dpgen-fp-pool/references/operations.md): where to run `dpgen run` and how to keep it running; what happens at start, stop and restart; how failures are handled; what the log messages mean; and the known limitations.

The rest of this README is upstream's.

______________________________________________________________________

# DP-GEN: A concurrent learning platform for the generation of reliable deep learning based potential energy models

[![GitHub release](https://img.shields.io/github/release/deepmodeling/dpgen.svg?maxAge=86400)](https://github.com/deepmodeling/dpgen/releases/)
[![doi:10.1016/j.cpc.2020.107206](https://img.shields.io/badge/DOI-10.1016%2Fj.cpc.2020.107206-blue)](https://doi.org/10.1016/j.cpc.2020.107206)
[![Citations](https://citations.njzjz.win/10.1016/j.cpc.2020.107206)](https://badge.dimensions.ai/details/doi/10.1016/j.cpc.2020.107206)
[![conda install](https://img.shields.io/conda/dn/conda-forge/dpgen?label=conda%20install)](https://anaconda.org/conda-forge/dpgen)
[![pip install](https://img.shields.io/pypi/dm/dpgen?label=pip%20install)](https://pypi.org/project/dpgen)

DP-GEN (Deep Potential GENerator) is a software written in Python, delicately designed to generate a deep learning based model of interatomic potential energy and force field. DP-GEN is dependent on [DeePMD-kit](https://github.com/deepmodeling/deepmd-kit/). With highly scalable interface with common softwares for molecular simulation, DP-GEN is capable to automatically prepare scripts and maintain job queues on HPC machines (High Performance Cluster) and analyze results.

If you use this software in any publication, please cite:

Yuzhi Zhang, Haidi Wang, Weijie Chen, Jinzhe Zeng, Linfeng Zhang, Han Wang, and Weinan E, DP-GEN: A concurrent learning platform for the generation of reliable deep learning based potential energy models, Computer Physics Communications, 2020, 253, 107206.

## Highlighted features

- **Accurate and efficient**: DP-GEN is capable to sample more than tens of million structures and select only a few for first principles calculation. DP-GEN will finally obtain a uniformly accurate model.
- **User-friendly and automatic**: Users may install and run DP-GEN easily. Once successfully running, DP-GEN can dispatch and handle all jobs on HPCs, and thus there's no need for any personal effort.
- **Highly scalable**: With modularized code structures, users and developers can easily extend DP-GEN for their most relevant needs. DP-GEN currently supports for HPC systems ([Slurm](https://slurm.schedmd.com/), [PBS](https://www.openpbs.org/), LSF and cloud machines), Deep Potential interface with DeePMD-kit, MD interface with [LAMMPS](https://www.lammps.org/), [Gromacs](http://www.gromacs.org/), [AMBER](https://ambermd.org/), Calypso and *ab-initio* calculation interface with [VASP](https://www.vasp.at/), [PWSCF](https://www.quantum-espresso.org/), [CP2K](https://www.cp2k.org/), [SIESTA](https://departments.icmab.es/leem/siesta/), [Gaussian](https://gaussian.com/), Abacus, [PWmat](http://www.pwmat.com/), etc. We're sincerely welcome and embraced to users' contributions, with more possibilities and cases to use DP-GEN.

## Download and Install

DP-GEN only supports Python 3.10 and above. You can [setup a conda/pip environment](https://docs.deepmodeling.com/faq/conda.html), and then use one of the following methods to install DP-GEN:

- Install via pip: `pip install dpgen`
- Install via conda: `conda install -c conda-forge dpgen`
- Install from source code: `git clone https://github.com/deepmodeling/dpgen && pip install ./dpgen`

To test if the installation is successful, you may execute

```bash
dpgen -h
```

## Workflows and usage

DP-GEN contains the following workflows:

- [`dpgen run`](https://docs.deepmodeling.com/projects/dpgen/en/latest/run/): Main process of Deep Potential Generator.
- [Init](https://docs.deepmodeling.com/projects/dpgen/en/latest/init/): Generating initial data.
  - `dpgen init_bulk`: Generating initial data for bulk systems.
  - `dpgen init_surf`: Generating initial data for surface systems.
  - `dpgen init_reaction`: Generating initial data for reactive systems.
- [`dpgen simplify`](https://docs.deepmodeling.com/projects/dpgen/en/latest/simplify/): Reducing the amount of existing dataset.
- [`dpgen autotest`](https://docs.deepmodeling.com/projects/dpgen/en/latest/autotest/): Autotest for Deep Potential.

For detailed usage and parameters, read [DP-GEN documentation](https://docs.deepmodeling.com/projects/dpgen/).

## Tutorials and examples

- [Tutorials](https://tutorials.deepmodeling.com/en/latest/Tutorials/DP-GEN/): basic tutorials for DP-GEN.
- [Examples](examples): input files in [JSON](https://docs.python.org/3/library/json.html) format.
- [Publications](https://blogs.deepmodeling.com/papers/dpgen/): Published research articles using DP-GEN.
- [User guide](https://docs.deepmodeling.com/projects/dpgen/en/latest/user-guide/): frequently asked questions listed in troubleshooting.

## License

The project dpgen is licensed under [GNU LGPLv3.0](./LICENSE).

## Contributing

DP-GEN is maintained by [DeepModeling's developers](https://docs.deepmodeling.com/projects/dpgen/en/latest/credits.html). Contributors are always welcome.
