"""Work-sharing dispatcher: one stage's tasks on a pool of machines (P3a).

This module runs the tasks of a single stage (fp or model_devi) over a pool
of machines at once: the tasks are cut into batches, a free entry takes the
next batch, and each batch becomes one dpdispatcher `Submission` on that
entry's machine.  Everything a batch needs comes from the checked pool of
P2 (`dpgen/remote/decide_machine.py`, stored in mdata["dispatch_pools"])
plus the stage-level file lists DP-GEN builds today, so a batch is fully
reproducible from its record: same tasks, same entry, same machine,
resources and command.  `_PoolDispatcher._build_submission` is the one
place a submission is built; a rebuilt batch yields the identical
submission, which is what the restart record of P3b will rely on.

The loop is single-threaded: all submissions of the stage are background
dpdispatcher work, and the dispatcher polls them in turn every
`check_interval` seconds.  An entry's machine (one connection) is bound to
its batch once, when the batch starts; each entry has at most one batch in
flight, so the binding stays correct through the batch's polls, and the
binding of the SSH context, which does remote I/O, never repeats per
poll.  No code path here uses the process current directory: the absolute
local root of every submission is the stage folder, and dpdispatcher's
staging, scripts and status checks all run through that and the remote
roots.

Later packets build on this without changing it: P3b persists and replays
the batch records, P4 replaces the minimal failure rule (a failed batch
returns its unfinished tasks; after `max_attempts` failed tries of the
same task the stage stops), P5 routes tasks to chosen entries, and P7a/P7b
connect the dispatcher to the fp and model_devi steps.  `disable_after` is
carried through the pool but unused until P4.
"""

import glob
import os
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from dpdispatcher import Machine, Resources, Submission, Task
from dpdispatcher.utils.job_status import JobStatus

from dpgen import dlog

# Environment variable naming the batch inside its job scripts.  It carries
# no meaning for the tasks; it makes every batch of the stage a distinct
# dpdispatcher submission, so a retried batch cannot be mistaken for the
# remote directory of its own failed attempt.
BATCH_ENV = "DPGEN_POOL_BATCH"


def run_stage_on_pool(
    stage: str,
    tasks,
    pool: dict,
    stage_dir,
    forward_common_files: list | None = None,
    forward_files: list | None = None,
    backward_files: list | None = None,
    outlog: str | None = None,
    errlog: str | None = None,
    task_check: Callable[[str], bool] | None = None,
) -> dict:
    """Run one stage's tasks on a pool of machines; return per-entry stats.

    Parameters
    ----------
    stage : str
        Stage name, "fp" or "model_devi"; used in logs and batch labels.
    tasks : list of str
        Task folder paths, relative to `stage_dir`, in the order the
        dispatcher hands them out.
    pool : dict
        The checked pool from P2: {"entries": [...], "max_attempts",
        "disable_after", "check_interval"}; each entry has "name",
        "max_jobs", "accept", the resolved "group_size", and the entry's
        "command", "machine" and "resources" as given.
    stage_dir : str or os.PathLike
        The stage folder; it roots the task paths and becomes the absolute
        local root of every submission, never the process cwd.
    forward_common_files : list of str, optional
        Common forward files of the stage, relative to `stage_dir`, as
        today's stage passes them.
    forward_files, backward_files : list of str, optional
        Per-task forward and backward files, relative to the task folder.
        A task counts as finished only when all backward files are in its
        local folder after a succeeding batch; a backward name may also be
        a directory or, as dpdispatcher allows, a wildcard pattern that
        must match at least one path.
    outlog, errlog : str, optional
        Log names, as today's stage passes them to dpdispatcher's Task.
    task_check : callable, optional
        task_check(task) -> bool; an extra per-task check that must return
        True for the task to count as finished.  P7a passes the stage's
        own completeness checks here.

    Returns
    -------
    dict
        Per entry name: {"tasks": tasks finished on it, "batches": batches
        it ran, "failures": batches that came back with unfinished tasks}.

    Raises
    ------
    ValueError
        On a malformed pool or task list.
    RuntimeError
        When a task has failed in `max_attempts` batches; the message
        names the tasks that cannot finish.
    """
    return _PoolDispatcher(
        stage,
        pool,
        stage_dir,
        forward_common_files=forward_common_files,
        forward_files=forward_files,
        backward_files=backward_files,
        outlog=outlog,
        errlog=errlog,
        task_check=task_check,
    ).run(tasks)


@dataclass
class _Entry:
    """One pool entry, as the dispatcher needs it (machine built in run)."""

    index: int
    name: str
    command: str
    machine_dict: dict
    resources: dict
    max_jobs: int
    group_size: int
    machine: Any = field(default=None, repr=False)


@dataclass
class _Batch:
    """One batch: tasks handed to one entry; everything that defines it.

    A batch is defined by `record()` alone: rebuilding a batch with the
    same record and entry builds an identical dpdispatcher submission.
    """

    stage: str
    batch_id: int
    entry_index: int
    tasks: tuple
    submission: Any = field(default=None, repr=False)
    started: float = 0.0

    @property
    def label(self) -> str:
        return f"b{self.batch_id:04d}"

    def record(self) -> dict:
        """The batch's full definition, for the P3b restart record."""
        return {
            "stage": self.stage,
            "batch": self.batch_id,
            "entry": self.entry_index,
            "tasks": list(self.tasks),
        }


class _PoolDispatcher:
    """The loop of P3a; `run_stage_on_pool` is the public entry point."""

    def __init__(
        self,
        stage,
        pool,
        stage_dir,
        forward_common_files=None,
        forward_files=None,
        backward_files=None,
        outlog=None,
        errlog=None,
        task_check=None,
    ):
        if not isinstance(pool, dict) or not pool.get("entries"):
            raise ValueError(
                "pool should be the checked pool of the stage, with a "
                "non-empty 'entries' list"
            )
        self.stage = str(stage)
        self.stage_dir = os.path.abspath(os.fspath(stage_dir))
        self.entries = [
            self._entry_state(pos, entry) for pos, entry in enumerate(pool["entries"])
        ]
        self.max_attempts = self._positive_option(
            pool.get("max_attempts", 3), "max_attempts"
        )
        self.check_interval = self._positive_option(
            pool.get("check_interval", 30), "check_interval"
        )
        # carried for P4 (stop using an entry after repeated failures)
        self.disable_after = self._positive_option(
            pool.get("disable_after", 2), "disable_after"
        )
        self.forward_common_files = list(forward_common_files or [])
        self.forward_files = list(forward_files or [])
        self.backward_files = list(backward_files or [])
        self.outlog = outlog
        self.errlog = errlog
        if task_check is not None and not callable(task_check):
            raise ValueError("task_check should be a callable or None")
        self.task_check = task_check

    @staticmethod
    def _positive_option(value, name):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"pool option '{name}' should be a number, got {value!r}")
        if value <= 0:
            raise ValueError(f"pool option '{name}' should be positive, got {value}")
        return value

    def _entry_state(self, pos, entry):
        if not isinstance(entry, dict):
            raise ValueError(f"pool entry {pos} should be an object")
        name = entry.get("name") or f"entry{pos}"
        for required in ("command", "machine", "resources"):
            if required not in entry:
                raise ValueError(f"pool entry '{name}' is missing '{required}'")
        if not isinstance(entry["command"], str) or not entry["command"]:
            raise ValueError(f"pool entry '{name}' field 'command' should be a string")
        for key in ("machine", "resources"):
            if not isinstance(entry[key], dict):
                raise ValueError(
                    f"pool entry '{name}' field '{key}' should be an object"
                )
        max_jobs = entry.get("max_jobs", 1)
        if not _is_int(max_jobs) or max_jobs < 1:
            raise ValueError(
                f"pool entry '{name}' field 'max_jobs' should be an integer >= 1, "
                f"got {max_jobs!r}"
            )
        # the group_size rule of the stage format: resources' wins unless 1
        if not isinstance(entry["resources"].get("group_size", 1), int):
            raise ValueError(
                f"pool entry '{name}' resources 'group_size' should be an int"
            )
        group_size = entry["resources"].get("group_size", 1)
        if group_size == 1:
            group_size = entry.get("group_size", 1)
        if not _is_int(group_size) or group_size < 1:
            raise ValueError(
                f"pool entry '{name}' group_size should be an integer >= 1 for a "
                f"pool (a batch holds max_jobs x group_size tasks), got {group_size!r}"
            )
        return _Entry(
            index=pos,
            name=str(name),
            command=entry["command"],
            machine_dict=dict(entry["machine"]),
            resources=dict(entry["resources"]),
            max_jobs=max_jobs,
            group_size=group_size,
        )

    # ------------------------------------------------------------------ run

    def run(self, tasks) -> dict:
        """Hand the tasks out over the pool until all are finished."""
        tasks = [os.fspath(t) if not isinstance(t, str) else t for t in tasks]
        for task in tasks:
            if not task or not isinstance(task, str):
                raise ValueError(f"task path should be a string, got {task!r}")
        if len(set(tasks)) != len(tasks):
            raise ValueError("the task list should not repeat a task")

        stats = {
            entry.name: {"tasks": 0, "batches": 0, "failures": 0}
            for entry in self.entries
        }
        if not tasks:
            self._log_summary(stats)
            return stats

        # one machine object (one connection) per entry, for the whole stage
        for entry in self.entries:
            machine_dict = dict(entry.machine_dict)
            machine_dict["local_root"] = self.stage_dir
            entry.machine = Machine.load_from_dict(machine_dict)

        queue = deque(tasks)
        attempts = dict.fromkeys(tasks, 0)
        inflight = []
        busy = set()
        next_batch_id = 0

        while queue or inflight:
            for entry in self.entries:
                if entry.index in busy or not queue:
                    continue
                capacity = entry.max_jobs * entry.group_size
                batch_tasks = tuple(
                    queue.popleft() for _ in range(min(capacity, len(queue)))
                )
                batch = _Batch(
                    stage=self.stage,
                    batch_id=next_batch_id,
                    entry_index=entry.index,
                    tasks=batch_tasks,
                )
                next_batch_id += 1
                self._start_batch(batch, stats)
                inflight.append(batch)
                busy.add(entry.index)
            if not inflight:
                continue
            time.sleep(self.check_interval)
            for batch in list(inflight):
                if self._poll_batch(batch):
                    entry = self.entries[batch.entry_index]
                    self._finish_batch(batch, queue, attempts, stats)
                    inflight.remove(batch)
                    busy.discard(entry.index)

        self._log_summary(stats)
        return stats

    # ------------------------------------------------------------- one batch

    def _build_submission(self, batch: _Batch) -> Submission:
        """The dpdispatcher submission of a batch; deterministic.

        Same batch record and entry, same submission: the batch label goes
        into resources' envs, which takes part in the submission hash, so
        two batches of the stage never share a submission hash, and a
        rebuilt batch reproduces its predecessor exactly (P3b).
        """
        entry = self.entries[batch.entry_index]
        resources_dict = dict(entry.resources)
        resources_dict["group_size"] = entry.group_size
        envs = dict(resources_dict.get("envs") or {})
        envs[BATCH_ENV] = f"{self.stage}-{batch.label}"
        resources_dict["envs"] = envs
        task_list = [
            Task(
                command=entry.command,
                task_work_path=task,
                forward_files=self.forward_files,
                backward_files=self.backward_files,
                outlog=self.outlog,
                errlog=self.errlog,
            )
            for task in batch.tasks
        ]
        submission = Submission(
            # absolute, from the stage folder: the hash must not depend on
            # the process cwd, and the local root never does (make_submission
            # of a single machine uses abspath("./") today)
            work_base=self.stage_dir,
            machine=entry.machine,
            resources=Resources.load_from_dict(resources_dict),
            forward_common_files=self.forward_common_files,
            task_list=task_list,
            # one entry's failure must not stop the entries still running (D1)
            continue_on_failure=True,
        )
        submission.generate_jobs()
        return submission

    def _start_batch(self, batch: _Batch, stats: dict) -> None:
        entry = self.entries[batch.entry_index]
        batch.started = time.time()
        batch.submission = self._build_submission(batch)
        stats[entry.name]["batches"] += 1
        dlog.info(
            f"{self.stage}: entry '{entry.name}' batch {batch.label} starts: "
            f"{len(batch.tasks)} tasks"
        )
        # the one bind of this batch: the entry keeps at most one batch in
        # flight, so the machine's context stays bound to it until _finish_batch
        self._bind(batch)
        # the order of run_submission: ask the state first (None becomes
        # unsubmitted), then stage the files, then let the handler submit
        batch.submission.update_submission_state()
        batch.submission.upload_jobs()
        # submits the jobs (dpdispatcher's unsubmitted -> waiting)
        batch.submission.handle_unexpected_submission_state(continue_on_failure=True)
        # dpdispatcher's recovery record: the jobs' scheduler IDs in the
        # batch's remote folder, so P3b can reconnect after a restart
        batch.submission.submission_to_json()

    def _poll_batch(self, batch: _Batch) -> bool:
        """Update one batch's state; return True when it needs no more polls."""
        submission = batch.submission
        submission.update_submission_state()
        submission.handle_unexpected_submission_state(continue_on_failure=True)
        # keep the record's job IDs and states current (P3b)
        submission.submission_to_json()
        return submission.check_all_finished()

    def _finish_batch(self, batch: _Batch, queue: deque, attempts: dict, stats: dict):
        """Download and judge a finished batch; requeue what did not finish."""
        entry = self.entries[batch.entry_index]
        submission = batch.submission
        duration = time.time() - batch.started
        # results of the jobs that succeeded, partial downloads included;
        # tasks of failed jobs are reported unfinished by the check below
        try:
            submission.try_download_result()
        except Exception as e:
            # missing or unreadable results: the per-task file check below
            # turns them into unfinished tasks of this batch
            dlog.warning(
                f"{self.stage}: entry '{entry.name}' batch {batch.label}: "
                f"could not download results: {e}"
            )
        # the unfinished jobs' stderr excerpts (dpdispatcher's
        # <job_hash>_last_err_file) into the stage folder, before the
        # remote folder goes away; no-op when every job succeeded
        try:
            submission.try_download_error_info()
        except Exception as e:
            dlog.warning(
                f"{self.stage}: entry '{entry.name}' batch {batch.label}: "
                f"could not download error info: {e}"
            )
        finished, unfinished = [], []
        for task, task_obj in zip(batch.tasks, submission.belonging_tasks, strict=True):
            if (
                task_obj.task_state == JobStatus.finished
                and self._results_present(task)
                and (self.task_check is None or self.task_check(task))
            ):
                finished.append(task)
            else:
                unfinished.append(task)
        stats[entry.name]["tasks"] += len(finished)
        # the batch's remote folder is removed whether it succeeded or
        # failed, and before the entry starts its next batch: an SSH
        # context's bind_submission would otherwise rename the folder of
        # the previous batch into the next one, task tags included (or
        # raise FileExistsError when both exist).  With unique hashes and
        # the context bound to this batch since its start, clean_jobs only
        # ever touches this batch's own folder.
        submission.clean_jobs()
        if not unfinished:
            dlog.info(
                f"{self.stage}: entry '{entry.name}' batch {batch.label} succeeded "
                f"in {duration:.1f}s: {len(finished)} tasks"
            )
            return

        stats[entry.name]["failures"] += 1
        dlog.info(
            f"{self.stage}: entry '{entry.name}' batch {batch.label} failed "
            f"in {duration:.1f}s: {len(finished)}/{len(batch.tasks)} tasks finished, "
            f"{len(unfinished)} returned to the queue"
        )
        gave_up = []
        for task in unfinished:
            attempts[task] += 1
            if attempts[task] >= self.max_attempts:
                gave_up.append(task)
        if gave_up:
            raise RuntimeError(
                f"{self.stage}: task(s) {', '.join(sorted(gave_up))} did not finish "
                f"in {self.max_attempts} batches"
            )
        # unfinished tasks go back at the HEAD of the queue, so a healthy
        # entry retries them before any entry grabs fresh work again (P4
        # refines what happens between the retries)
        queue.extendleft(reversed(unfinished))

    # --------------------------------------------------------------- helpers

    def _bind(self, batch: _Batch) -> None:
        # bind the entry's one connection to its batch, once, at batch
        # start: with at most one batch in flight the binding stays correct
        # until _finish_batch, and SSHContext.bind_submission does remote
        # I/O (mkdir, and recovery moves of the previous folder), so it
        # must not repeat per poll
        self.entries[batch.entry_index].machine.context.bind_submission(
            batch.submission
        )

    def _results_present(self, task: str) -> bool:
        """Whether every declared backward file arrived in the local folder.

        Names may be directories (LAMMPS exploration's `traj`, ABACUS's
        `OUT.ABACUS`) or dpdispatcher wildcard patterns (`*.lammpstrj`);
        a pattern counts when it matches at least one path.
        """
        task_dir = os.path.join(self.stage_dir, task)
        for name in self.backward_files:
            if any(wildcard in name for wildcard in "*?["):
                matches = glob.glob(
                    os.path.join(glob.escape(task_dir), name), include_hidden=True
                )
                if not matches:
                    return False
            elif not (
                os.path.isfile(os.path.join(task_dir, name))
                or os.path.isdir(os.path.join(task_dir, name))
            ):
                return False
        return True

    def _log_summary(self, stats: dict) -> None:
        for name, entry_stats in stats.items():
            dlog.info(
                f"{self.stage}: entry '{name}': {entry_stats['tasks']} tasks run, "
                f"{entry_stats['batches']} batches, {entry_stats['failures']} failures"
            )


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)
