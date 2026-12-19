# Machine settings for a pooled fp step

Everything here lives in `machine.json`. `dpgen run` checks all of it when it starts, before it connects anywhere. The first bad key stops it with an error that names the stage, the entry and the key.

## Layout

```json
{
  "api_version": "1.0",
  "train":      { "command": "...", "machine": {...}, "resources": {...} },
  "model_devi": { "command": "...", "machine": {...}, "resources": {...} },
  "fp": [ {entry}, {entry}, ... ],
  "dispatch": { "fp": { options } }
}
```

- `train` and `model_devi` are upstream's format: one machine each.
- `fp` with **two or more** entries is a pool. An object, or a list of one, is upstream's single machine.
- `dispatch` is optional; every option has a default.

## A pool entry

| Field | Default | Meaning |
|---|---|---|
| `name` | `entry<N>` | Letters, digits, `-` and `_`; unique within the pool. It appears in logs, in the restart record, in `dpgen pilots` and in remote folder names. Keep it stable across restarts. |
| `command` | required | The fp command, run in each task folder on this machine. Per-machine INCAR settings go here (see below). |
| `machine` | required | A dpdispatcher machine: `batch_type`, `context_type`, `remote_root`, `remote_profile`. `local_root` must be absent or `"./"`. It is checked strictly against dpdispatcher's schema, so a misspelt key is an error. |
| `resources` | required | dpdispatcher resources, checked strictly for this entry's `batch_type`. It also accepts dpgen's own `cvasp` (true/false) and, for `TorqueTolerant` only, `kwargs.walltime`. |
| `max_jobs` | `1` | Without a pilot block: scheduler jobs per batch. A batch holds `max_jobs × group_size` tasks, and an entry has one batch in flight at a time. With a pilot block: the number of pilot jobs kept for this entry. |
| `group_size` | `1` | Tasks per job, as upstream. `resources.group_size` wins when it is not 1. With pilots, 1 is the sensible choice: a job runs its tasks one after another in one slot. |
| `accept` | every task | Which tasks this entry takes (see "Routing"). |
| `pilot` | none | Gives the entry pilot jobs (see "Pilot jobs"). |
| `user_forward_files`, `user_backward_files` | `[]` | As upstream. They must be identical in every entry. |

Keys that start with `_` or contain `comments` are ignored, so they can carry notes.

`cvasp` must also be the same in every entry, unless `param.json` sets `"cvasp": true`, which then applies to all.

`remote_root` needs a parent folder that already exists, because the SSH context does not create parents. It must also be on a file system the compute nodes see, as for any dpdispatcher job.

## Routing: `accept`

```json
"accept": { "sys_idx": [0, 1, 4], "natoms_min": 100, "natoms_max": 400 }
```

- `sys_idx`: system indices. A task's index is the `SSS` in its folder name `task.SSS.FFFFFF`, which is the system's position in `param.json`'s `sys_configs`.
- `natoms_min`, `natoms_max`: inclusive bounds on the task's atom count. The count is read from the task's `POSCAR` (VASP-style fp). For other fp styles the count is unknown, and only entries that set neither bound take those tasks.
- An entry takes a task only when every key it gives matches. An entry without `accept` takes everything.
- A task goes to whichever accepting entry is free first.
- If some task has no accepting entry, the stage stops before submitting anything, and the error names the task.

Typical use: large cells to CPU nodes with plenty of memory, small cells to GPUs.

## Per-machine INCAR settings

GPU and CPU runs want different `NCORE`/`KPAR`, whatever INCAR `param.json` gives each system. Set them in each entry's `command`, before VASP starts:

```json
"command": "sed -i '/^ *NCORE/d;/^ *KPAR/d' INCAR && printf 'NCORE = 8\\nKPAR = 2\\n' >> INCAR && mpiexec -np 64 vasp_std"
```

A task that is retried on another entry gets that entry's settings, because the line is rewritten every time.

Every fp task's command also sees `DPGEN_SYS_IDX` (its system index) and `DPGEN_NATOMS` (its atom count). A command can use them when a setting depends on both the machine and the system. INCAR tags and k-point grids that depend only on the system go in `param.json` instead. See [per-system VASP inputs](vasp-per-system.md).

## Stage options: `dispatch`

```json
"dispatch": { "fp": { "max_attempts": 3, "disable_after": 2, "check_interval": 30 } }
```

All values are positive integers. Unknown options are an error.

| Option | Default | Meaning |
|---|---|---|
| `max_attempts` | 3 | Failed attempts a task may have, over all entries. A task that fails this many times stops the stage, with an error naming the task and where it was tried. A restart gives every unfinished task a fresh count. |
| `disable_after` | 2 | An entry whose last this-many batches all failed is dropped for the rest of the run. Its unfinished tasks go to the other entries, and its pilots are stopped at once. |
| `check_interval` | 30 | Seconds between two polls of the batches in flight. |
| `unreachable_timeout` | 7200 | Seconds an entry may stay unreachable (SSH or scheduler errors) before it is dropped. Until then it pauses and reconnects with a growing delay, and its batches are kept. |
| `pilot_heartbeat` | 60 | Seconds between two rounds of the pilot manager. In each round it writes the heartbeat the workers watch, replaces pilots that ended and acts on `dpgen pilots` requests. |
| `pilot_head_timeout` | 21600 | Seconds a pilot waits for a silent `dpgen run` before it hands back its jobs and frees its node. It must be at least 5 × `pilot_heartbeat`. |

## Pilot jobs: `pilot`

```json
"pilot": { "slots": 2, "slot_env": [ {"CUDA_VISIBLE_DEVICES": "0"}, {"CUDA_VISIBLE_DEVICES": "1"} ] }
```

- `slots` (default 1): tasks a pilot runs at a time. With 1, each task gets the whole node.
- `slot_env` (default none): one object per slot, giving the environment variables set for the tasks of that slot. Values are strings, on one line. Give exactly `slots` objects, or none.

What a pilot is:

- When `dpgen run` starts, each entry with a pilot block gets `max_jobs` pilot jobs, submitted through the entry's own `machine` and `resources`. Any `batch_type` works. `Shell` runs the pilot as a background process on the machine itself.
- A running pilot holds its node for the rest of the run and takes fp tasks from a shared folder under `remote_root`. That includes the hours dpgen spends training and exploring.
- An entry gets fp work only while it has running pilots, at most `slots × group_size` tasks per batch.
- The entry's `resources` serve twice: the pilot job's header (cores, GPUs, walltime) comes from them, and every task the pilot runs gets the same `prepend_script`, `module_list`, `envs` and so on, plus its slot's `slot_env`.
- Request the whole allocation the slots will share, such as all the node's GPUs, in the pilot job's resources or header template.
- Compute nodes need `bash`. The login shell can be anything, because every remote command dpgen sends is wrapped in `sh -c`.
- A pilot that reaches its walltime hands its running task back, and the task is run again elsewhere. Every third such hand-back of one task counts as one failed attempt.

## `TorqueTolerant`

Use `"batch_type": "TorqueTolerant"` instead of `"Torque"` (or `"PBS"` on Torque):

- A failing `qstat` or `qsub` is tried up to 3 times, 30 s apart. Before a retry, a failed `qsub` checks whether the job was queued after all, so nothing is submitted twice.
- The `W`, `T` and `S` states count as waiting.
- Every job asks for a walltime: `resources.kwargs.walltime` if given (`"72:00:00"`), else the queue's maximum, else the server's, else `5000000:00:00`. A header template that already asks for a walltime is left alone.

## Example

A GPU server whose pilot splits two GPUs into two slots and takes small cells, plus a CPU cluster that takes large cells with plain batch jobs. All names are placeholders.

```json
{
  "api_version": "1.0",
  "train":      { "...": "as upstream" },
  "model_devi": { "...": "as upstream" },
  "fp": [
    {
      "name": "gpu_server",
      "command": "sed -i '/^ *NCORE/d;/^ *KPAR/d' INCAR && echo 'NCORE = 1' >> INCAR && mpiexec -np 1 vasp_std",
      "max_jobs": 1,
      "accept": { "natoms_max": 200 },
      "pilot": {
        "slots": 2,
        "slot_env": [ {"CUDA_VISIBLE_DEVICES": "0"}, {"CUDA_VISIBLE_DEVICES": "1"} ]
      },
      "machine": {
        "batch_type": "TorqueTolerant",
        "context_type": "SSHContext",
        "local_root": "./",
        "remote_root": "/home/me/dpgen_work/gpu_server",
        "remote_profile": {
          "hostname": "gpu-server.example.org",
          "username": "me",
          "key_filename": "/home/me/.ssh/id_ed25519_gpu",
          "proxy_command": "ssh -q -W gpu-server.example.org:22 jumphost",
          "timeout": 30
        }
      },
      "resources": {
        "number_node": 1,
        "cpu_per_node": 16,
        "gpu_per_node": 2,
        "group_size": 1,
        "queue_name": "batch",
        "module_list": ["nvhpc"],
        "envs": {"OMP_NUM_THREADS": "1"},
        "kwargs": {"walltime": "720:00:00"}
      }
    },
    {
      "name": "cpu_cluster",
      "command": "sed -i '/^ *NCORE/d;/^ *KPAR/d' INCAR && printf 'NCORE = 8\\nKPAR = 2\\n' >> INCAR && mpiexec -np 64 vasp_std",
      "max_jobs": 4,
      "accept": { "natoms_min": 201 },
      "machine": {
        "batch_type": "Slurm",
        "context_type": "SSHContext",
        "local_root": "./",
        "remote_root": "/home/me/dpgen_work/cpu_cluster",
        "remote_profile": {
          "hostname": "cpu-cluster.example.org",
          "username": "me",
          "key_filename": "/home/me/.ssh/id_ed25519_cpu"
        }
      },
      "resources": {
        "number_node": 1,
        "cpu_per_node": 64,
        "group_size": 1,
        "queue_name": "compute",
        "prepend_script": ["module load vasp/6.4"]
      }
    }
  ],
  "dispatch": { "fp": { "check_interval": 30, "pilot_heartbeat": 60 } }
}
```

Check the result with the one-line `convert_mdata` command in [SKILL.md](../SKILL.md) before starting the run.
