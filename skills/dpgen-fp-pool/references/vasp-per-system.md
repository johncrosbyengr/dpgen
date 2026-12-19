# Per-system VASP inputs

When one run explores structures of different kinds, such as bulk liquids, slabs with vacuum, and periodic wires and sheets, their fp labels often need different INCAR tags and k-point grids. For `"fp_style": "vasp"`, three `param.json` keys can be given per system of `sys_configs`.

## The keys

| Key | One value for every system | Per system |
|---|---|---|
| `fp_incar` | the path of one INCAR (upstream behaviour) | a path per system: every fp task gets its own system's INCAR, copied as it is |
| `fp_kpoints` | one grid `[n1, n2, n3]` | a grid per system, or `null` to keep the k-spacing rule (`KSPACING`/`KGAMMA` in that system's INCAR, or `fp_aniso_kspacing`) |
| `fp_recenter` | one axis, `"a"`, `"b"` or `"c"` | an axis per system, or `null` for none |

"Per system" takes either of two forms, the same ones the trust levels accept:

- a **list** in `sys_configs` order, with exactly one entry per system;
- an **object keyed by system index**, `{"0": ..., "3": ...}`. For `fp_kpoints` and `fp_recenter`, a system it does not name gets `null`. For `fp_incar`, every system must be named.

The system index of an fp task is the `SSS` of its folder name `task.SSS.FFFFFF`.

Grids are Γ-centred unless that system's INCAR sets `KGAMMA = .FALSE.`, in which case they are Monkhorst-Pack.

`fp_recenter` translates each frame of the system along that lattice vector before it is labelled, so the widest gap between atoms (the vacuum) sits at the cell boundary and the slab in the middle. Use it for slabs whose frames come straight from exploration, where the slab may have drifted across the cell boundary, together with a dipole correction centred in the middle of the cell (`IDIPOL` along that axis, `DIPOL = 0.5 0.5 0.5`). It is a rigid translation, so energies and forces do not change.

## Example

Four systems: a bulk liquid, a slab with vacuum along c that needs a dipole correction, a wire periodic along a, and a sheet periodic in a and b.

```json
"sys_configs": [["liquid/*/POSCAR"], ["slab/*/POSCAR"], ["wire/*/POSCAR"], ["sheet/*/POSCAR"]],
"fp_incar":    ["INCAR", "INCAR_dipole", "INCAR", "INCAR"],
"fp_kpoints":  [[2, 2, 2], [8, 8, 1], [8, 1, 1], [8, 8, 1]],
"fp_recenter": [null, "c", null, null]
```

`INCAR_dipole` is `INCAR` plus `LDIPOL = .TRUE.`, `IDIPOL = 3` and `DIPOL = 0.5 0.5 0.5`. Neither INCAR needs `KSPACING`, because every system has a grid.

## Checks

`dpgen run` checks these keys when it starts, before it submits anything, and names the key and the system it stops on:

- a list without one entry per system;
- an object key that is not a system index;
- a missing INCAR file;
- a grid that is not three integers of at least 1;
- an axis other than `"a"`, `"b"` or `"c"`;
- a system on the k-spacing rule whose INCAR lacks `KSPACING` (unless `fp_aniso_kspacing` is set) or `KGAMMA`.

When you add systems to `sys_configs`, extend these lists too. `dpgen run` reads `param.json` when it starts, so a change applies after a restart, to fp stages prepared from then on.

## Settings that depend on the machine too

Parallelisation tags such as `NCORE` and `KPAR` belong to the machine, so they go in each pool entry's `command` (see [machine settings](machine-settings.md)). When they must also differ by system on one machine, the command can read two variables dpgen sets for every fp task:

- `DPGEN_SYS_IDX`: the task's system index;
- `DPGEN_NATOMS`: the number of atoms in its POSCAR.

For example, KPAR 1 for system 2 and KPAR 2 for the others:

```json
"command": "case $DPGEN_SYS_IDX in 2) KPAR=1 ;; *) KPAR=2 ;; esac; sed -i '/^ *NCORE/d;/^ *KPAR/d' INCAR && printf 'NCORE = 8\\nKPAR = %s\\n' $KPAR >> INCAR && mpiexec -np 64 vasp_std"
```

A setting that is the same on every machine can instead go into that system's own INCAR.
