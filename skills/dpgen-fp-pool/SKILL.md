---
name: dpgen-fp-pool
description: Set up and run DP-GEN's fp (labelling) step on a pool of machines with this fork - machine pools, accept routing, pilot jobs with per-slot GPUs, the TorqueTolerant batch type, restarts and the `dpgen pilots` command.
license: LGPL-3.0-or-later
metadata:
  version: 1.0.0
  repository: https://github.com/johncrosbyengr/dpgen
---

# DP-GEN fp on a machine pool

Use this skill when a `dpgen run` should label its fp tasks on several machines at once, or keep nodes through pilot jobs. For everything else about `dpgen run` (`param.json`, training, exploration), the upstream skill [dpgen-run](../dpgen-run/SKILL.md) applies unchanged.

## Contract

- Only the `fp` stage can be a pool. `train` and `model_devi` stay one machine each, as upstream.
- Only `dpgen run` uses pools. Every other command takes the first entry of a list and warns.
- A pool is a list of **two or more** entries under `"fp"` in `machine.json`. A single machine (an object, or a list of one) is upstream behaviour.
- Machine-specific choices (hosts, keys, queues, modules, cores, GPUs, walltimes) belong to whoever sets up the run. Nothing in this repository knows them, and nothing site-specific should be committed to it.

## Workflow

1. **Install the fork** in the environment that will run `dpgen run`: `pip install "git+https://github.com/johncrosbyengr/dpgen.git@lab"`. Check with `dpgen pilots -h`, which only the fork has.
1. **Collect each machine's facts** before writing anything:
   - how to reach it over SSH;
   - its scheduler, and so its `batch_type`: `TorqueTolerant` for Torque/PBS, otherwise dpdispatcher's own (`Slurm`, `PBS`, `LSF`, or `Shell` for a machine without a queue);
   - the queue or partition, and the cores and GPUs per node;
   - the walltime limit;
   - the modules and the VASP command;
   - a `remote_root` whose **parent folder already exists** and which the compute nodes see (a shared file system).

   dpdispatcher's SSH client (paramiko) does not read `~/.ssh/config`, so give `key_filename` and, behind a jump host, `proxy_command` in `remote_profile`.
1. **Write `machine.json`.** `fp` becomes a list of entries. Each entry is an ordinary stage (`command`, `machine`, `resources`) plus optional `name`, `max_jobs`, `accept` and `pilot`. Per-machine INCAR settings (NCORE, KPAR) go into each entry's `command`. See [machine settings](references/machine-settings.md) for every key and a full example. If the systems need different INCAR tags or k-point grids, give them per system in `param.json`: see [per-system VASP inputs](references/vasp-per-system.md).
1. **Check it without connecting anywhere.** This runs the same checks `dpgen run` runs at start, and reports the first bad key with its entry's name:

   ```bash
   python -c "import json; from dpgen.remote.decide_machine import convert_mdata, POOL_STAGES; convert_mdata(json.load(open('machine.json')), pool_stages=POOL_STAGES); print('machine.json OK')"
   ```

1. **Choose the machine that runs `dpgen run`, and start it detached.** It must stay up and reach every machine over SSH. See [operations](references/operations.md) for the requirements and for a small loop that restarts it after a crash. A plain detached start: `setsid nohup dpgen run param.json machine.json > dpgen_run.out 2>&1 < /dev/null &`.
1. **Watch the first fp stage.**
   - Each entry's first batch should end with `batch ... succeeded`.
   - Pilot entries should log `pilot p0001 submitted as job ...`, and `dpgen pilots status` should list their pilots.
   - Spot-check one finished task on each machine: the OUTCAR, and the GPU it ran on if you used `slot_env`.
1. **Stop and restart** as described in [operations](references/operations.md). A restart is the same command in the same folder.

## References

- [Machine settings](references/machine-settings.md): pool entries, `accept` routing, `dispatch` options, `pilot` blocks, `TorqueTolerant`, an example `machine.json`.
- [Operations](references/operations.md): start, stop, restart, failure handling, log messages, `dpgen pilots`, known limitations.
- [Per-system VASP inputs](references/vasp-per-system.md): `fp_incar`, `fp_kpoints` and `fp_recenter` per system in `param.json`, and the `DPGEN_SYS_IDX`/`DPGEN_NATOMS` variables for machine commands.

## Guardrails

- Never edit `iter.*/02.fp/dispatch_record.json`, `pilots/pilots.json` or the remote `dpgen_pilots_*` folders by hand while a run, or its pilots, may still be alive.
- Keep entry names stable across restarts: the record and the pilots are keyed by them.
- Changing an entry's settings before a restart is allowed.
  - A changed `machine`, `resources` or `pilot` block means its old pilots are drained and new ones are submitted.
  - A changed `command` applies to the tasks sent from then on.
  - A batch that was in flight on a changed entry may be dropped, with a warning, and its tasks run again.
- Never start two `dpgen run` processes in one folder.
- Pilots hold their nodes during training and exploration too. Use `dpgen pilots release <entry>` when the nodes are needed elsewhere.
- `user_forward_files`, `user_backward_files` and the `cvasp` resource must be the same in every entry: they hold for the whole stage.
