# Running, restarting and failures

## The machine that runs `dpgen run`

`dpgen run` is one light process that drives every stage over SSH. Run it on a machine that:

- stays on for the whole run, which can be days or weeks. Each reboot pauses the run until `dpgen run` is started again;
- can open SSH connections to every machine in `machine.json` (`train`, `model_devi` and every fp entry), with the keys for them on that machine;
- has disk space for the run folder: the initial data plus every iteration's training, exploration and labelling files;
- has Python 3.10 or later with the fork installed. `pip install "git+https://github.com/johncrosbyengr/dpgen.git@lab"` needs `git`.

A cluster login node often fits; check that cluster's rules for long-running processes. A compute node inside a long batch job also works, if compute nodes may open SSH connections to the other machines.

### Keeping it running

`dpgen run` exits with 0 when the run is finished, and with a non-zero code when it stops on an error or a signal. Started again in the same folder, it continues where it stopped. A small loop restarts it after a crash:

```bash
#!/bin/bash
# keep_dpgen.sh, in the run folder: restart dpgen run after a crash, at most
# 20 times; `touch STOP` ends the loop. Use the full path of the
# environment's dpgen if the loop runs without the environment activated.
cd "$(dirname "$0")" || exit 1
for i in $(seq 20); do
    [ -e STOP ] && break
    dpgen run param.json machine.json >> dpgen_run.out 2>&1 && break  # 0: finished
    sleep 300
done
```

- **Start it** with `setsid nohup ./keep_dpgen.sh > /dev/null 2>&1 < /dev/null &`.
- **Check `dpgen_run.out` after each restart.** An error that comes back every time, such as tasks that no entry accepts, needs a fix in the settings, not more restarts.
- **To stop on purpose,** `touch STOP` first, then `kill -INT` the `dpgen` process.
- **If the machine itself reboots,** start the loop again, or have the machine start it at boot (for example a `@reboot` cron entry, where allowed). The pilots keep their nodes for `pilot_head_timeout` in the meantime.

## Starting

```bash
setsid nohup dpgen run param.json machine.json > dpgen_run.out 2>&1 < /dev/null &
```

At start, `dpgen run` checks `machine.json` (see [machine settings](machine-settings.md)). If any fp entry has a `pilot` block, it then starts the pilot manager. The manager submits `max_jobs` pilots for each pilot entry right away, before the first training, and keeps that many for the whole run.

Files of a run:

| Where | What |
|---|---|
| `pilots/pilots.json` (run folder) | The pilot record: the pilots of each entry and their job ids. |
| `pilots/requests/` (run folder) | Requests left by `dpgen pilots release` and `resume`. |
| `iter.NNNNNN/02.fp/dispatch_record.json` | The fp stage's record: finished, rejected and in-flight tasks, and the batches in flight. |
| `<remote_root>/<hash>/` (each entry) | One folder per batch, removed once the batch's results are downloaded and judged. |
| `<remote_root>/dpgen_pilots_<run id>_<entry>/` | A pilot entry's shared folder: inbox, running, done and the workers' heartbeats. |
| `<remote_root>/<hash>/pilot.log` | One folder per pilot job, holding its worker's log. |

When the run ends normally, the pilots are stopped and the shared folders removed. The folder of a pilot that ended on its own is kept for a look, and the log names it.

## Watching

`dpgen pilots status` (run in the run folder, or with `-d RUN_DIR`) lists each pilot entry as active, released or halted, with its pilots and their scheduler job ids.

Log lines worth knowing:

| Line | Meaning |
|---|---|
| `pilots of entry 'E': pilot p0001 submitted as job 1234` | A pilot job is queued. |
| `fp: entry 'E' batch b0007 starts: 3 tasks` | A batch went out. |
| `... succeeded in 53.5s: 3 tasks` | All its tasks finished and passed the completeness check. |
| `... failed in ...: 1/3 tasks finished, 2 returned to the queue` | The unfinished tasks are counted as one failed attempt each and retried, on another entry if one accepts them. |
| `... gives 1 tasks back to the queue (pilot stopped: terminated x1; not counted)` | A pilot ended under a running task (walltime, `qdel`, a lost node). The task is queued again, with no failure counted. |
| `... task.000.000003 given back 3 times (last: ...); counted as one attempt` | The third hand-back of one task counts as one failed attempt. |
| `... N tasks ran to the end but failed the completeness check and are not run again` | Rejected: VASP ran but did not finish properly. As upstream, such tasks are counted against `ratio_failed`, not rerun. |
| `pilots of entry 'E': pilot p0002 ended (terminated); its folder, with pilot.log, is ...` | A pilot ended without being asked to. A new one is submitted unless the entry halts. |
| `pilots of entry 'E': 3 pilots in a row failed at once (...); no more pilots are submitted for it until dpgen pilots resume` | Halted: its pilots die as soon as they start. Fix the entry's settings (read `pilot.log`), then run `dpgen pilots resume E`. Pilots of that entry that are still healthy keep working. |
| `fp: entry 'E' is dropped after 2 failed batches; last error: ...` | `disable_after` reached. The entry gets no more work this run, and its pilots are stopped at once. |
| `fp: entry 'E' hit ...; pausing, retrying in N s` | SSH or scheduler trouble. The entry pauses and reconnects, and its batches are kept. |
| `fp: entry 'E' batch b0007: download failed (...); results just written may not be readable yet, trying again at the next check (1/3)` | The machine answered, but a result file could not be read yet. On a shared file system this happens for a short while after a compute node writes a file. The download is tried again at the next check. After 3 such tries it becomes the pause above. |
| `fp: N tasks have waited ... with nothing running; ...` | Nothing can take the queued tasks, and the line says why (for example, every pilot of the accepting entries is still queued). |
| `fp: entry 'E': 6 tasks run, 0 rejected, 2 batches, 0 failures` | End-of-stage summary per entry. |
| `job ... terminated; fail_cout is 1; resubmitting job` and `ERROR : job ... failed 1 times.` | dpdispatcher's own lines after a pilot hands a task back. They are noise: the pool takes the batch back itself, and nothing is resubmitted. |

## Releasing and resuming pilots

```bash
dpgen pilots release gpu_server   # its pilots finish their running tasks, then exit; no replacements
dpgen pilots resume gpu_server    # pilots again; also clears a halt
```

The manager acts within one `pilot_heartbeat`. A release lasts until a resume, across restarts too. While an entry is released it gets no new fp work, and its waiting tasks go to other entries.

## Stopping

- **The run ends normally:** the pilots are stopped and their folders removed.
- **Ctrl-C, `kill -INT`, or an error:** dpgen saves its records and exits. The pilots keep their nodes and wait for a restart. A restart within `pilot_head_timeout` (default 6 h) takes them over.
- **dpgen killed outright, or its machine rebooted:** the same. The records are written after every change, before anything is submitted, so a restart still finds every batch and pilot. Pilots notice that dpgen's heartbeat has stopped, and after `pilot_head_timeout` they hand back their tasks and free their nodes.
- **To stop and free the nodes now:** either release every pilot entry, wait until `dpgen pilots status` shows no pilots and then `kill -INT` dpgen; or `kill -INT` dpgen and cancel the pilot jobs by hand with the ids from `dpgen pilots status`. Tasks they were running are run again after a restart.

Plain (non-pilot) batch jobs keep running in their queues while dpgen is down, and a restart picks them up.

## Restarting

Run the same command in the same folder. A restart:

- continues from `record.dpgen` (upstream);
- does not rerun finished or rejected fp tasks;
- reattaches the batches that were in flight, without submitting their jobs again;
- takes over the pilots that are still alive, unless the entry's `machine`, `resources` or `pilot` block changed, in which case they are drained and replaced;
- gives every unfinished task a fresh `max_attempts` count.

Do not copy or move a run folder and restart the copy: the pilot record notices that it was written somewhere else and does not take over its pilots.

## How failures are handled

- **A failed batch:** its unfinished tasks each count one failed attempt and go back to the front of the queue. Another accepting entry gets them first. A task that fails `max_attempts` times stops the stage, with an error naming the task and the entries it was tried on.
- **A failing machine:** an entry whose last `disable_after` batches all failed is dropped for the rest of the run. An entry unreachable for `unreachable_timeout` seconds is dropped too. The stage stops only if a task is left that no remaining entry accepts.
- **A pilot ends under a task** (walltime, cancellation, a lost node): the task is handed back with no failure counted. Every third hand-back of the same task counts as one failed attempt, so a task that outlives every pilot's walltime cannot loop forever.
- **Pilots that die at once:** after 3 quick ends in a row the entry is halted until `dpgen pilots resume`. Healthy pilots keep working; with none left, its waiting tasks go back to the queue.
- **A pilot whose worker never starts, or goes silent:** it is stopped, and its tasks are handed back.

## Known limitations

- Only the fp stage can be a pool. Training and exploration run on one machine each, as upstream.
- Atom-count routing (`natoms_min`, `natoms_max`) needs VASP-style task folders, which have a `POSCAR`. For other fp styles, route with `sys_idx`.
- A pool needs at least two entries, and pilots need a pool. To use pilots on a single machine, add a second entry that accepts no task (for example `"accept": {"natoms_min": 100000000}`).
- Pilots hold their nodes while dpgen trains and explores. Release them when the nodes are needed elsewhere.
- After a hand-back, the task may wait for its own entry's replacement pilot while another entry is idle. That's a delay of minutes; the task is never lost.
- dpdispatcher logs an `ERROR ... failed 1 times` line on every hand-back (see "Watching").
- Tested on real clusters: Torque through `TorqueTolerant` on CPU nodes and on GPU servers, both with plain batches and with pilots (whole node, and one GPU per slot); `Shell` on a machine without a queue; walltime cuts, `kill -9`, Ctrl-C and restarts, dropped and halted entries. Not yet tested on real clusters: Slurm, LSF and PBS Pro (dpdispatcher's classes are used unchanged), and pilots spanning more than one node. Try a short run first on those.
