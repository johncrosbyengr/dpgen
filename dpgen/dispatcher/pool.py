"""Work-sharing dispatcher: one stage's tasks on a pool of machines (P3a).

This module runs the tasks of a single stage (fp) over a pool
of machines at once: the tasks are cut into batches, a free entry takes the
next batch, and each batch becomes one dpdispatcher `Submission` on that
entry's machine.  Everything a batch needs comes from the checked pool of
P2 (`dpgen/remote/decide_machine.py`, stored in mdata["dispatch_pools"])
plus the stage-level file lists DP-GEN builds today, so a batch is fully
reproducible from its record: same tasks, same entry, same machine,
resources and command.  `_PoolDispatcher._build_submission` is the one
place a submission is built; a rebuilt batch yields the identical
submission, which is what the restart of P3b relies on.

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

A stage can run for days, so the dispatcher also keeps a dispatch record,
`dispatch_record.json` in the stage folder: which tasks are finished,
which batch is in flight on which entry (its tasks, submission hash and
scheduler job IDs), and the failed attempts per task.  It is rewritten
atomically after every change, so an interruption at any moment leaves a
readable file.  Running the stage again replays it: finished tasks are
not run again, an interrupted batch is rebuilt on its entry and picked
up through dpdispatcher's own recovery, and a batch that cannot be
rebuilt is dropped with a warning naming its remote folder and job IDs
(P3b).  P4a makes one entry's failures local to that entry (finding D1):
pool machines default to dpdispatcher's `retry_count` 0, so a failing
job returns to the dispatcher at once instead of burning runs on the
same machine; a failed batch's unfinished tasks are retried on another
entry while one exists; and an entry whose last `disable_after` batches
all failed gets no more work for the rest of the run, with a warning
naming its last error.  The stage stops only when a task exhausts
`max_attempts` or every entry is dropped while tasks remain, and the
error then names the tasks, the entries they were tried on and the
dropped entries' last errors.  P4b makes connection trouble local to
its entry too: every dpdispatcher call of an entry is guarded, an
entry that hits an exception pauses with a doubling delay and
reconnects to the same machine dict, a batch whose jobs reached the
scheduler keeps its remote folder and job IDs and is picked up where
it stopped, a batch none of whose jobs arrived fails like a failed
batch, and an entry unreachable for longer than `unreachable_timeout`
is dropped as in P4a.  P5 routes tasks by the entries' `accept` rules
(finding A4): a batch carries only tasks its entry accepts, the stage
stops before its first submission when a queued task has no accepting
entry, and when every entry accepting some task is dropped, the other
tasks carry on to the end and the stage then stops naming those tasks.
P7a connects the dispatcher to the fp step.
"""

import glob
import json
import os
import shutil
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import dpdata
from dpdispatcher import Machine, Resources, Submission, Task
from dpdispatcher.utils.job_status import JobStatus
from dpdispatcher.utils.utils import RetrySignal

try:
    from paramiko import SSHException as _SSHException
except ImportError:  # paramiko comes with dpdispatcher; be safe anyway
    _SSHException = None

from dpgen import dlog
from dpgen.dispatcher.pilot import Pilot, check_pilot_block  # noqa: F401

# a stage whose queued tasks wait with nothing in flight says why, first
# after this many seconds, then every WAIT_LOG_EVERY seconds
WAIT_LOG_FIRST = 60
WAIT_LOG_EVERY = 600
# after a failed connection for taking a dropped batch's pilot jobs back, the
# same entry is not tried again for this long (one unreachable entry drops
# all its batches at once, and each try waits through the connect retries)
TAKE_BACK_RETRY_AFTER = 300

# A task's give-backs for reasons that are nobody's fault (a task that
# outlives every pilot, a job that never lands in the inbox) would return it
# to the queue for ever.  Every GIVE_BACKS_PER_ATTEMPTth of them counts as
# one failed attempt, as a failed batch does (P11c).
GIVE_BACKS_PER_ATTEMPT = 3

# give-back reasons that are free, i.e. dpgen's or the user's own doing: a
# released entry takes its waiting jobs back, and a pilot stopped through
# dpgen's control file, by dpgen going silent or by its final cleanup
# stopped nothing on its own.  Every other reason ("pilot stopped:
# terminated", "lost", "missing", "killed", anything unknown) is a strike.
_FREE_GIVE_BACK_REASONS = (
    "released",
    "pilot stopped: stopped",
    "pilot stopped: shared folder gone",
)
_FREE_GIVE_BACK_PREFIX = "pilot stopped: dpgen silent"


def _give_back_is_free(reason: str) -> bool:
    """Whether a give-back reason is free (never counted against anybody)."""
    return reason in _FREE_GIVE_BACK_REASONS or reason.startswith(
        _FREE_GIVE_BACK_PREFIX
    )


# Environment variable naming the batch inside its job scripts.  It carries
# no meaning for the tasks; it makes every batch of the stage a distinct
# dpdispatcher submission, so a retried batch cannot be mistaken for the
# remote directory of its own failed attempt.
BATCH_ENV = "DPGEN_POOL_BATCH"

# Environment variables every task's command gets: its system index (SSS of
# task.SSS.FFFFFF) and atom count, where known, so a machine's command can
# pick per-system settings (VASP's KPAR, say) on that machine.
SYS_IDX_ENV = "DPGEN_SYS_IDX"
NATOMS_ENV = "DPGEN_NATOMS"

# The stage's restart record (P3b): which tasks are finished, which batch
# is in flight where, and the failed attempts per task.
RECORD_NAME = "dispatch_record.json"

# The longest pause between two connection attempts of a troubled entry
# (P4b rule 2); the first pause is the stage's check_interval.
MAX_PAUSE = 1800.0

# How long an entry may stay unreachable before the stage gives up on
# it (P4b rule 8), unless the stage's dispatch options say otherwise.
DEFAULT_UNREACHABLE_TIMEOUT = 7200

# A finished batch whose download fails although the machine answered is
# tried again at the next checks, this many times and without pausing its
# entry, before the failure counts as trouble.  On a shared file system a
# file just written on a compute node can stay unreadable from the login
# node for a little while: an NFSv4 server that has delegated the file to
# the compute node makes tar's open fail ("Cannot open: Resource
# temporarily unavailable") until the node gives the file back.
DOWNLOAD_RETRIES = 3

# The structure file whose atom count decides routing (P5), per stage,
# with the dpdata format that reads it.  Any other stage, a task folder
# without that file, or a file dpdata cannot parse leaves the task's
# atom count unknown.
_STAGE_STRUCTURE_FILE = {
    "fp": ("POSCAR", "vasp/poscar"),
}


def task_properties(stage: str, stage_dir, task: str) -> tuple:
    """(system index, atom count) of a task folder; None where unknown.

    The system index is the first number of DP-GEN's task folder name
    (`task.SSS.FFFFFF`); a name without one has none.  The atom count
    comes from the task's structure file - `POSCAR` for VASP-style fp
    tasks - read with dpdata, the reader DP-GEN uses for it already.  Another fp style, a missing file or an unreadable one
    gives an unknown atom count.  The caller reads a file once per run
    of the stage; nothing here caches.
    """
    parts = os.path.basename(os.path.normpath(os.fspath(task))).split(".")
    sys_idx = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
    natoms = None
    structure = _STAGE_STRUCTURE_FILE.get(stage)
    if structure is not None:
        name, fmt = structure
        try:
            system = dpdata.System(os.path.join(stage_dir, task, name), fmt=fmt)
            natoms = int(system.get_natoms())
        except Exception:
            natoms = None
    return sys_idx, natoms


def accepts_task(accept: dict, sys_idx, natoms) -> bool:
    """Whether a pool entry's `accept` rule takes a task (P5 rule 1).

    An entry accepts a task when every key the rule gives matches: no
    rule accepts every task; `sys_idx` must contain the task's system
    index and `natoms_min`/`natoms_max` bound its atom count
    (inclusive).  A task with an unknown system index matches only
    entries without `sys_idx`; one with an unknown atom count matches
    only entries that set neither `natoms_min` nor `natoms_max`.
    """
    if "sys_idx" in accept and (sys_idx is None or sys_idx not in accept["sys_idx"]):
        return False
    lo = accept.get("natoms_min")
    hi = accept.get("natoms_max")
    if lo is not None and (natoms is None or natoms < lo):
        return False
    if hi is not None and (natoms is None or natoms > hi):
        return False
    return True


def _accept_text(accept: dict) -> str:
    """One line naming what an entry's rule accepts, for the stage's
    error about tasks no entry takes.
    """
    if not accept:
        return "every task"
    return ", ".join(f"{key} {value}" for key, value in sorted(accept.items()))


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
    pilots=None,
) -> dict:
    """Run one stage's tasks on a pool of machines; return per-entry stats.

    Parameters
    ----------
    stage : str
        Stage name, "fp"; used in logs and batch labels.
    tasks : list of str
        Task folder paths, relative to `stage_dir`, in the order the
        dispatcher hands them out.
    pool : dict
        The checked pool from P2: {"entries": [...], "max_attempts",
        "disable_after", "check_interval", "unreachable_timeout"}; each
        entry has "name", "max_jobs", "accept", the resolved "group_size",
        and the entry's "command", "machine" and "resources" as given.
        An entry gets only the tasks its "accept" rule matches (P5):
        "sys_idx" (a list of system indices), "natoms_min" and
        "natoms_max" (inclusive); no "accept" accepts every task.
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
    pilots : dpgen.dispatcher.pilot.PilotManager, optional
        The pilot manager of ``dpgen run``; needed when an entry has a
        "pilot" block.  Such an entry runs its batches through its
        pilots (batch type Pilot): it gets work only while some of its
        pilots run, at most their slots x group_size tasks per batch.

    Returns
    -------
    dict
        Per entry name: {"tasks": tasks finished on it, "batches": batches
        it ran, "failures": batches that came back with unfinished tasks}.
        On a restart, tasks finished before the interruption are not run
        again; they are only listed by the run that ran them.

    Raises
    ------
    ValueError
        On a malformed pool or task list, or when the stage folder's tasks
        differ from the dispatch record of an earlier run (P3b) - the
        message names the added and removed tasks.
    RuntimeError
        When tasks cannot finish: a task failed in `max_attempts`
        batches, or every entry was dropped while tasks remained (P4a).
        The message names those tasks, the entries they were tried on
        and every dropped entry's last error.  Also when a queued task
        has no entry that accepts it: before the first submission, or
        after the other tasks carried on to the end once every entry
        accepting it was dropped (P5); the message then lists those
        tasks with their system index and atom count and every entry's
        rule.  A dispatch record that cannot be read or understood
        raises this too.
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
        pilots=pilots,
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
    accept: dict = field(default_factory=dict)
    machine: Any = field(default=None, repr=False)
    pilot: dict | None = None  # the entry's checked "pilot" block, if any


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
    # set once try_download_error_info has already cost this batch a
    # reconnect attempt (P4b); its second failure is tolerated: only the
    # stderr excerpt is lost, not results
    error_info_trouble: bool = False
    # downloads that failed with the machine answering, each retried
    # quietly at the next check (DOWNLOAD_RETRIES)
    download_retries: int = 0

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
        pilots=None,
    ):
        self.pilots = pilots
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
        # an entry whose last this-many batches all failed gets no more
        # work for the rest of the run (P4a)
        self.disable_after = self._positive_option(
            pool.get("disable_after", 2), "disable_after"
        )
        # give up on an entry that has been unreachable this long (P4b)
        self.unreachable_timeout = self._positive_option(
            pool.get("unreachable_timeout", DEFAULT_UNREACHABLE_TIMEOUT),
            "unreachable_timeout",
        )
        # P4a's view of the pool, within one run only: a rerun starts
        # every entry active again (rule 5), so none of this is recorded
        self._active = {entry.name: True for entry in self.entries}
        self._failed_streak = {entry.name: 0 for entry in self.entries}
        self._dropped = {}  # entry name -> last error, dropped this run
        self._avoided = {}  # task -> indices of entries that failed it
        self._tried = {}  # task -> entry names it ran on, in order
        # P11c's view of the give-backs: strikes per task, in memory only
        # and within one run, like the attempts themselves
        self._give_back_strikes = {}
        # P4b's view of the pool, also within one run only: when each
        # paused entry retries, how long it pauses next, since when it
        # is unreachable, its last connection error, the recorded
        # batches waiting for its first machine and the folders it left
        # for its reconnect to clean
        self._retry_at = {entry.name: None for entry in self.entries}
        self._pause = {entry.name: float(self.check_interval) for entry in self.entries}
        self._since = {entry.name: None for entry in self.entries}
        self._last_conn_error = {entry.name: None for entry in self.entries}
        self._reopen_pending = {entry.name: [] for entry in self.entries}
        self._pending_clean = {}
        # P5's view of the tasks: (system index, atom count) per task, read
        # once per task when an entry's accept rule needs it, and the tasks
        # whose accepting entries all got dropped this run (rule 4); they
        # leave the queue and end the stage with an error of their own
        self._task_props_cache = {}
        self._unplaceable = set()
        self._stats = {}  # run()'s counters, set when run() starts
        # since when queued tasks wait with nothing in flight, and when that
        # was last logged (a stage waiting on released or halted pilot
        # entries says so, instead of waiting in silence)
        self._waiting_since = None
        self._waiting_logged = None
        # entry name -> when a connection to take pilot jobs back failed
        self._take_back_failed = {}
        self._queue = None  # run()'s task queue, set when the loop starts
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
        pilot = entry.get("pilot")
        if pilot is not None:
            pilot = check_pilot_block(pilot)
            if self.pilots is None or str(name) not in self.pilots:
                raise ValueError(
                    f"pool entry '{name}' has a 'pilot' block, but no pilot "
                    "manager runs its pilots; pilots work under `dpgen run` only"
                )
        return _Entry(
            index=pos,
            name=str(name),
            command=entry["command"],
            machine_dict=dict(entry["machine"]),
            resources=dict(entry["resources"]),
            max_jobs=max_jobs,
            group_size=group_size,
            accept=_checked_accept(name, entry.get("accept", {})),
            pilot=pilot,
        )

    # ------------------------------------------------------------------ run

    def run(self, tasks) -> dict:
        """Hand the tasks out over the pool until all are finished.

        When the stage folder holds a dispatch record of an earlier run,
        the stage restarts from it (P3b): finished tasks are not run
        again, a batch that was in flight is rebuilt on its entry and its
        already-submitted jobs are picked up, and a batch that cannot be
        rebuilt counts as one failed attempt and returns to the queue.
        Without a record the stage starts from scratch, as in P3a.  An
        entry whose dpdispatcher call raises pauses, reconnects and
        continues where it stopped (P4b); the other entries carry on.
        """
        tasks = [os.fspath(t) if not isinstance(t, str) else t for t in tasks]
        for task in tasks:
            if not task or not isinstance(task, str):
                raise ValueError(f"task path should be a string, got {task!r}")
        if len(set(tasks)) != len(tasks):
            raise ValueError("the task list should not repeat a task")

        stats = {
            entry.name: {"tasks": 0, "rejected": 0, "batches": 0, "failures": 0}
            for entry in self.entries
        }
        self._stats = stats  # also used when a batch reopens on a reconnect
        self._record = self._load_record(tasks)

        # a new stage gives every entry a new chance, pilot entries
        # included: this undoes a drop of an earlier stage's run, as
        # P4a rule 5 does for the entries without pilots
        for entry in self.entries:
            if entry.pilot is not None:
                self.pilots.restore(entry.name)

        if not tasks:
            self._log_summary(stats)
            return stats

        # one machine object (one connection) per entry, for the whole
        # stage; an entry whose machine cannot be built starts in
        # trouble and reconnects on its pauses, and the batches the
        # record has for it wait for that (P4b rule 7)
        for entry in self.entries:
            try:
                entry.machine = self._load_machine(entry)
            except Exception as e:
                if not _connection_error(e):
                    # a setup that fails for any other reason fails again on
                    # every retry (a remote_root whose parent folder does not
                    # exist, say); stop now, as a single machine would,
                    # instead of pausing and retrying for unreachable_timeout
                    raise RuntimeError(self._setup_error(entry, e)) from e
                self._entry_trouble(entry, None, e)

        queue, inflight, busy = self._reopen_batches(stats)
        self._queue = queue  # _batch_start_failed requeues into it
        attempts = self._record["attempts"]
        self._check_placeable(queue)  # P5 rule 3, before any submission

        while queue or inflight or self._reopen_pending_count():
            self._collect_unplaceable(queue)  # P5 rule 4, entries dropped
            if queue and not inflight and not self._has_active():
                # every entry got dropped while tasks were still waiting
                raise RuntimeError(self._no_active_error(queue))
            self._wake_paused(inflight, busy)
            started = self._dispatch_pass(queue, inflight, busy, stats)
            if not started and queue and not inflight and self._has_active():
                # every waiting task was failed by every active entry;
                # somebody must try it again rather than spin (rule 2's
                # "or waits" cannot end)
                self._dispatch_pass(queue, inflight, busy, stats, relaxed=True)
            if not inflight:
                if queue and self._has_ready_for(queue):
                    # the next pass's dispatch keeps things moving (P3a);
                    # with routing, only an entry that accepts a queued
                    # task counts as able to move it (P5 rule 5)
                    pass
                elif queue or self._reopen_pending_count():
                    # work waits on paused entries and reconnects: sleep
                    # until the earliest pause ends, not spin (rule 10)
                    self._note_waiting(queue)
                    time.sleep(self._sleep_seconds())
                continue
            self._waiting_since = None
            time.sleep(self._sleep_seconds())
            for batch in list(inflight):
                entry = self.entries[batch.entry_index]
                if self._in_trouble(entry):
                    continue  # polled again after its reconnect (P4b rule 2)
                if self._poll_batch(batch) is True and self._finish_batch(
                    batch, queue, attempts, stats
                ):
                    inflight.remove(batch)
                    busy.discard(entry.index)

        if self._unplaceable:
            # P5 rule 4: the tasks no active entry accepts waited out
            # the rest of the stage; it stops with them now
            raise RuntimeError(
                self._unplaceable_message(sorted(self._unplaceable), True)
            )
        # the loop's exit must mean every task is done: a task neither
        # finished nor rejected was dropped by a bug, and the stage's post
        # step would silently skip it
        undone = [
            task
            for task in self._record["tasks"]
            if task not in self._record["finished"]
            and task not in self._record["rejected"]
        ]
        if undone:
            raise RuntimeError(
                f"{self.stage}: the dispatcher stopped with {len(undone)} tasks "
                f"neither finished nor rejected: {', '.join(sorted(undone))}; "
                f"the dispatch record {RECORD_NAME} keeps them for a restart"
            )
        self._log_summary(stats)
        return stats

    # ------------------------------------------------------------ dispatch

    def _dispatch_pass(self, queue, inflight, busy, stats, relaxed=False) -> bool:
        """Let every free entry take its next tasks; True if a batch started.

        An entry takes only tasks it accepts (P5 rule 2) and skips the
        tasks another accepting active entry already failed (P4a rule 2):
        it takes other queued tasks instead, or waits.  A relaxed pass
        ignores the skips when a pass would otherwise start nothing, but
        never the acceptance.  A paused entry takes nothing (P4b rule 2),
        and a batch whose jobs never reached the scheduler is released by
        `_start_batch` and does not enter the loop's in-flight list
        (P4b rule 5).
        """
        started = False
        for entry in self.entries:
            if not self._active[entry.name] or entry.index in busy or not queue:
                continue
            if not self._ready(entry):
                continue
            capacity = self._capacity(entry)
            batch_tasks = self._take_tasks(entry, queue, capacity, relaxed)
            if not batch_tasks:
                continue
            batch = _Batch(
                stage=self.stage,
                batch_id=self._record["next_batch"],
                entry_index=entry.index,
                tasks=batch_tasks,
            )
            self._record["next_batch"] += 1
            for task in batch_tasks:
                self._tried.setdefault(task, []).append(entry.name)
            if self._start_batch(batch, stats):
                inflight.append(batch)
                busy.add(entry.index)
                started = True
        return started

    def _take_tasks(self, entry, queue, capacity, relaxed) -> tuple:
        """Pop this entry's next tasks from the queue, keeping order.

        Only tasks the entry accepts are taken at all (P5 rule 2; an
        entry that accepts nothing in the queue simply takes no batch).
        While another active entry that accepts a task exists the entry
        leaves tasks it already failed to that entry (P4a rule 2): it
        takes other queued tasks instead, or waits.  Without such an
        entry - or on a relaxed pass - it takes the head of the queue
        it accepts, retried tasks included, as a single-machine stage
        does.
        """
        take = []
        for task in queue:
            if not self._entry_accepts(entry, task):
                continue
            if (
                not relaxed
                and entry.index in self._avoided.get(task, ())
                and self._other_accepting_active(entry, task)
            ):
                continue
            take.append(task)
            if len(take) >= capacity:
                break
        taken = set(take)
        rest = [task for task in queue if task not in taken]
        queue.clear()
        queue.extend(rest)
        return tuple(take)

    def _other_accepting_active(self, entry, task) -> bool:
        """Another active entry that accepts this task (P4a rule 2's
        condition, read through the routing of P5).
        """
        return any(
            e.index != entry.index
            and self._active[e.name]
            and self._entry_accepts(e, task)
            for e in self.entries
        )

    def _has_active(self) -> bool:
        return any(self._active[entry.name] for entry in self.entries)

    # ------------------------------------------------- routing (P5)

    def _task_props(self, task) -> tuple:
        """(system index, atom count) of a task, its files read once per
        run of the stage (rule 1).
        """
        props = self._task_props_cache.get(task)
        if props is None:
            props = task_properties(self.stage, self.stage_dir, task)
            self._task_props_cache[task] = props
        return props

    def _entry_accepts(self, entry, task) -> bool:
        """Whether this entry accepts this task: its `accept` rule (a
        module-level dict, as P2 stores it) against the task's system
        index and atom count.  An entry without a rule accepts
        everything, and its task's files are then never read.
        """
        if not entry.accept:
            return True
        sys_idx, natoms = self._task_props(task)
        return accepts_task(entry.accept, sys_idx, natoms)

    def _any_active_accepts(self, task) -> bool:
        """Whether some active entry accepts this task.  A paused entry
        is active (P4b rule 10), so a task only it accepts waits for
        the pause to end rather than counting as unplaceable (P5 rule 2).
        """
        return any(
            self._active[entry.name] and self._entry_accepts(entry, task)
            for entry in self.entries
        )

    def _check_placeable(self, queue) -> None:
        """Rule 3: before the first submission, every queued task needs
        an entry that accepts it; a task without one stops the stage.
        Batches reattached from the record are already placed and are
        not checked.  No entry is dropped yet here (a rerun starts every
        entry active, P4a rule 5), so all entries count.
        """
        unplaceable = [task for task in queue if not self._any_active_accepts(task)]
        if unplaceable:
            raise RuntimeError(self._unplaceable_message(unplaceable, False))

    def _collect_unplaceable(self, queue) -> None:
        """Rule 4: with every entry accepting a queued task dropped, the
        task cannot run again; it leaves the queue for the stage's end,
        where it is reported, while the other tasks carry on.  With no
        active entry at all the queue is left as it is: P4a's error for
        every entry dropped still applies.
        """
        if not self._has_active():
            return
        for task in [task for task in queue if not self._any_active_accepts(task)]:
            queue.remove(task)
            self._unplaceable.add(task)

    def _unplaceable_message(self, tasks, during_run) -> str:
        """The tasks no entry accepts, with their system index and atom
        count and every entry's rule; once the run is under way (the
        entries dropped mid-run), also where each task was tried and the
        dropped entries' last errors, as P4a's message parts.
        """
        if during_run:
            lines = [
                f"{self.stage}: the stage stops with {len(tasks)} task(s) no "
                "active entry accepts"
            ]
        else:
            lines = [
                f"{self.stage}: the stage stops before the first submission: "
                f"{len(tasks)} task(s) no entry accepts"
            ]
        for task in sorted(tasks):
            sys_idx, natoms = self._task_props(task)
            line = (
                f"    {task}: system {sys_idx if sys_idx is not None else 'unknown'}, "
                f"natoms {natoms if natoms is not None else 'unknown'}"
            )
            if during_run:
                line += f"; was tried on: {self._tried_text(task)}"
            lines.append(line)
        for entry in self.entries:
            lines.append(
                f"    entry '{entry.name}' accepts: {_accept_text(entry.accept)}"
            )
        if during_run:
            lines.extend(self._dropped_lines())
        return "\n".join(lines)

    # ------------------------------------------------- entry trouble (P4b)

    def _in_trouble(self, entry) -> bool:
        """A pause is set: the entry gets no batches and no polls until
        its reconnect (P4b rule 2).  Paused entries still count as
        active for P4a's rules (rule 10).
        """
        return self._retry_at[entry.name] is not None

    def _ready(self, entry) -> bool:
        """Active, with a live machine and no pending pause."""
        return (
            self._active[entry.name]
            and entry.machine is not None
            and self._retry_at[entry.name] is None
            and (entry.pilot is None or self.pilots.ready_slots(entry.name) > 0)
        )

    def _has_ready_for(self, queue) -> bool:
        """Whether some ready entry has a task it accepts in the queue:
        a pass now can start work.  If none can, the loop sleeps for the
        paused entries instead of turning on entries that take no batch
        (P5 rule 5) - without routing an entry ready for nothing kept
        the loop from sleeping at all.
        """
        return any(
            self._ready(entry) and any(self._entry_accepts(entry, t) for t in queue)
            for entry in self.entries
        )

    def _reopen_pending_count(self) -> int:
        return sum(len(recs) for recs in self._reopen_pending.values())

    def _sleep_seconds(self) -> float:
        """The loop's nap: check_interval, or until the earliest pause
        ends when every entry able to work is paused (P4b rule 10) -
        never longer than check_interval.
        """
        active = [entry for entry in self.entries if self._active[entry.name]]
        if active and all(
            entry.machine is None or self._in_trouble(entry) for entry in active
        ):
            ends = [
                self._retry_at[entry.name]
                for entry in active
                if self._retry_at[entry.name] is not None
            ]
            if ends:
                return max(0.0, min(self.check_interval, min(ends) - time.time()))
        return self.check_interval

    def _machine_dict(self, entry) -> dict:
        """The entry's machine dict as every build of it uses it: the
        given one, with retry_count 0 (P4a rule 1) and local_root at the
        stage folder.  Rebuilding from it must not change a submission
        hash (P4b rule 3), and for an SSH machine it does not.
        """
        machine_dict = dict(entry.machine_dict)
        machine_dict.setdefault("retry_count", 0)
        machine_dict["local_root"] = self.stage_dir
        return machine_dict

    def _load_machine(self, entry):
        """Build the entry's machine; a pilot entry's runs its batches
        through the pilots' shared folder (batch type Pilot) over the
        entry's own connection.
        """
        machine_dict = self._machine_dict(entry)
        if entry.pilot is None:
            return Machine.load_from_dict(machine_dict)
        machine_dict["batch_type"] = "Pilot"
        machine = Machine.load_from_dict(machine_dict)
        machine.pilot_dir = self.pilots.shared_dir(entry.name)
        machine.dead_after = self.pilots.dead_after
        return machine

    def _note_waiting(self, queue) -> None:
        """Log, after WAIT_LOG_FIRST s and then every WAIT_LOG_EVERY s,
        which entries the queued tasks wait for, and why.  An empty queue
        needs no note: with nothing queued, a stage waiting on a reopen-
        pending batch is a restart waiting for an unreachable entry's
        reconnect, not tasks that cannot be placed - and "0 tasks have
        waited" would say the wrong thing about it.
        """
        if not queue:
            return
        now = time.time()
        if self._waiting_since is None:
            self._waiting_since, self._waiting_logged = now, None
        waited = now - self._waiting_since
        if self._waiting_logged is None:
            if waited < WAIT_LOG_FIRST:
                return
        elif now - self._waiting_logged < WAIT_LOG_EVERY:
            return
        self._waiting_logged = now
        reasons = []
        for entry in self.entries:
            if not self._active[entry.name]:
                continue
            if not any(self._entry_accepts(entry, task) for task in queue):
                continue
            if self._in_trouble(entry):
                why = "paused after a connection error"
            elif entry.machine is None:
                why = "not connected"
            elif entry.pilot is not None:
                why = self.pilots.describe(entry.name)
            else:
                why = "busy"
            reasons.append(f"entry '{entry.name}': {why}")
        dlog.warning(
            f"{self.stage}: {len(queue)} tasks have waited {waited:.0f} s with "
            f"nothing running; {'; '.join(reasons) or 'no active entry takes them'}"
        )

    def _given_back_tasks(self, entry, submission, unfinished) -> dict:
        """The unfinished tasks whose pilot jobs were taken back undone,
        each with the reason its marker gives.

        Read from the cluster, not from memory: a reconnect builds a new
        machine object, dpdispatcher never asks a failed job's state again,
        and after a restart nothing remembers the give back but the
        markers themselves.  What this machine saw in memory is merged in
        as well (a machine that read the state directly may know a marker
        this read missed, never the other way round).  A failed read is
        raised to the caller: judging on a new machine's empty memory would
        count the give-backs as failures, so the caller treats it as entry
        trouble and finishes the batch after the reconnect.
        """
        if entry.pilot is None or not unfinished:
            return {}
        job_of = {}
        for job in submission.belonging_jobs:
            for task_obj in job.job_task_list:
                job_of[os.path.normpath(task_obj.task_work_path)] = str(job.job_id)
        known = dict(getattr(entry.machine, "given_back", None) or {})
        ids = sorted(
            {job_of.get(os.path.normpath(task)) for task in unfinished} - {None, ""}
        )
        # a machine without given_back_ids (some test stubs) keeps its
        # in-memory notes as the only source
        read = getattr(entry.machine, "given_back_ids", None)
        if ids and read is not None:
            known.update(read(ids))
        return {
            task: known[job_of[os.path.normpath(task)]]
            for task in unfinished
            if job_of.get(os.path.normpath(task)) in known
        }

    def _capacity(self, entry) -> int:
        """Tasks of one batch: max_jobs x group_size, or for a pilot entry
        the slots of its running pilots x group_size.
        """
        if entry.pilot is None:
            return entry.max_jobs * entry.group_size
        return self.pilots.ready_slots(entry.name) * entry.group_size

    @staticmethod
    def _error_text(error) -> str:
        return f"{type(error).__name__}: {error}"

    def _entry_trouble(self, entry, batch, error) -> None:
        """Rule 2: the entry is in trouble.  It pauses (first
        check_interval, doubling per error in a row up to MAX_PAUSE),
        gets no batches and no polls until its reconnect, and the run's
        give-up timer starts at the first error of the trouble.  The
        warning names stage, entry, batch, error and the retry time.
        Nothing here counts an attempt or touches the failure streak.
        """
        now = time.time()
        name = entry.name
        if self._since[name] is None:
            self._since[name] = now
        pause = self._pause[name]
        self._pause[name] = min(2 * pause, MAX_PAUSE)
        self._retry_at[name] = now + pause
        self._last_conn_error[name] = self._error_text(error)
        where = f" batch {batch.label}" if batch is not None else ""
        held = ""
        if (
            batch is not None
            and batch.submission is not None
            and self._job_ids(batch.submission)
        ):
            held = "; its batch stays in flight"
        dlog.warning(
            f"{self.stage}: entry '{name}'{where} hit "
            f"{self._error_text(error)}{held}; pausing, retrying in {pause:g} s "
            f"(in trouble since {now - self._since[name]:.1f} s)"
        )

    def _entry_ok(self, entry) -> None:
        """Rule 9: one trouble-free start or poll resets the pause and
        the timer.
        """
        self._since[entry.name] = None
        self._pause[entry.name] = float(self.check_interval)
        self._retry_at[entry.name] = None

    def _close_machine(self, entry) -> None:
        """Rule 3: close the old machine's connection, ignoring errors
        from it; an entry never holds more than one machine at a time.
        """
        if entry.machine is None:
            return
        close = getattr(getattr(entry.machine, "context", None), "close", None)
        if close is not None:
            try:
                close()
            except Exception:  # noqa: S110 - rule 3: closing is best effort
                pass
        entry.machine = None

    def _wake_paused(self, inflight, busy) -> None:
        """Reconnect every active entry whose pause has ended; give up
        on entries in trouble longer than unreachable_timeout (rule 8).
        """
        now = time.time()
        for entry in self.entries:
            if not self._active[entry.name]:
                continue
            when = self._retry_at[entry.name]
            if when is None or when > now:
                continue
            since = self._since[entry.name]
            if since is not None and now - since > self.unreachable_timeout:
                self._give_up_entry(entry, inflight, busy, now - since)
                continue
            self._reconnect(entry, inflight, busy)

    def _reconnect(self, entry, inflight, busy) -> None:
        """Rule 3: one connection to pick up where the entry stopped -
        the folder it could not clean, the recorded batches that waited
        for it, the batch it still holds.  A failed rebuild just pauses
        it again with the doubling delay.
        """
        self._close_machine(entry)
        try:
            entry.machine = self._load_machine(entry)
        except Exception as e:
            self._entry_trouble(entry, None, e)
            return
        self._retry_at[entry.name] = None
        left = self._pending_clean.pop(entry.name, None)
        if left is not None and not self._clean_left_folder(entry, left):
            self._pending_clean[entry.name] = left
            return
        for rec in list(self._reopen_pending[entry.name]):
            status = self._reopen_one(entry, rec, inflight, busy)
            if status == "defer":
                return  # paused again; the rest wait for the next pause
            self._reopen_pending[entry.name].remove(rec)
            if status == "lost":
                # _lose_batch counted the attempt; the tasks are handed
                # out again, as its warning says
                self._queue.extendleft(reversed(rec["tasks"]))
        held = [b for b in inflight if b.entry_index == entry.index]
        if held:
            self._continue_batch(entry, held[0])

    # ------------------------------------------------------- restart record

    def _load_record(self, tasks) -> dict:
        """The stage's dispatch record, or a fresh one when there is none.

        A record whose task list differs from the folder's stops the
        stage: guessing which of the two lists is the real one could
        redo or skip finished work (P3b rule 3).
        """
        path = os.path.join(self.stage_dir, RECORD_NAME)
        if not os.path.exists(path):
            return {
                "version": 1,
                "tasks": list(tasks),
                "finished": set(),
                "rejected": set(),
                "attempts": dict.fromkeys(tasks, 0),
                "next_batch": 0,
                "in_flight": [],
            }
        try:
            with open(path) as fp:
                data = json.load(fp)
        except (OSError, ValueError) as e:  # json raises ValueError
            raise RuntimeError(
                f"{self.stage}: could not read the dispatch record {path}: {e}"
            ) from e
        if data.get("version", 1) != 1:
            raise RuntimeError(
                f"{self.stage}: dispatch record {path} has version "
                f"{data.get('version')!r}; this dispatcher writes version 1"
            )
        recorded = [str(task) for task in data.get("tasks", [])]
        if set(recorded) != set(tasks):
            added = sorted(set(tasks) - set(recorded))
            gone = sorted(set(recorded) - set(tasks))
            raise ValueError(
                f"{self.stage}: the stage folder's tasks differ from its dispatch "
                f"record ({RECORD_NAME}): new since the record: "
                f"{', '.join(added) if added else 'none'}; gone since the record: "
                f"{', '.join(gone) if gone else 'none'}. Tasks only change when the "
                "stage's make step is rerun; delete the record to start the stage "
                "from scratch."
            )
        in_flight = [
            {
                "batch": int(rec["batch"]),
                "entry": str(rec["entry"]),
                "tasks": [str(task) for task in rec["tasks"]],
                "hash": str(rec["hash"]),
                "job_ids": [str(job_id) for job_id in rec.get("job_ids", [])],
                # records from before P11c have no word on it: not pilot
                "pilot": bool(rec.get("pilot", False)),
            }
            for rec in data.get("in_flight", [])
        ]
        known = set(tasks)
        numbers = [rec["batch"] + 1 for rec in in_flight]
        numbers.append(int(data.get("next_batch", 0)))
        return {
            "version": 1,
            "tasks": list(tasks),
            "finished": {task for task in data.get("finished", []) if task in known},
            # ran to the end but failed the task check: done, left for the
            # stage's own post step to count (not run again on a restart)
            "rejected": {task for task in data.get("rejected", []) if task in known},
            # attempts count within one run of the stage (P4a rule 5): a
            # rerun starts every unfinished task's max_attempts budget
            # afresh, so the record's attempts are not carried over
            "attempts": dict.fromkeys(tasks, 0),
            # numbering never reuses a batch: continue after the highest
            # number the record mentions (P3b rule 6)
            "next_batch": max(numbers),
            "in_flight": in_flight,
        }

    def _write_record(self) -> None:
        """Rewrite the dispatch record atomically: tmp file plus rename,
        so an interruption leaves the old or the new file, never half
        of one (P3b rule 1).
        """
        data = {
            "version": 1,
            "stage": self.stage,
            "tasks": list(self._record["tasks"]),
            "finished": sorted(self._record["finished"]),
            "rejected": sorted(self._record["rejected"]),
            "attempts": {
                task: tries
                for task, tries in sorted(self._record["attempts"].items())
                if tries
            },
            "next_batch": self._record["next_batch"],
            "in_flight": sorted(
                self._record["in_flight"], key=lambda rec: rec["batch"]
            ),
        }
        path = os.path.join(self.stage_dir, RECORD_NAME)
        tmp_path = path + ".tmp"
        with open(tmp_path, "w") as fp:
            json.dump(data, fp, indent=1, sort_keys=True)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_path, path)

    def _reopen_batches(self, stats) -> tuple:
        """Where the loop starts after a restart: reattach every batch the
        record found in flight, drop what cannot be rebuilt, and build the
        queue around both.  An entry that is already in trouble from the
        machine builds keeps its recorded batches waiting for its first
        reconnect (P4b rule 7).
        """
        inflight, busy = [], set()
        lost = []
        for rec in list(self._record["in_flight"]):
            entry = self._entry_by_name(rec["entry"])
            if entry is None:
                self._lose_batch(rec, "the entry is no longer in the pool")
                lost.extend(rec["tasks"])
                continue
            if entry.machine is None or self._in_trouble(entry):
                self._reopen_pending[entry.name].append(rec)
                continue
            status = self._reopen_one(entry, rec, inflight, busy)
            if status == "lost":
                lost.extend(rec["tasks"])
            elif status == "defer":
                # the reattach hit trouble and paused the entry: the batch
                # waits for its reconnect, like a batch of an entry that
                # was in trouble from the start
                self._reopen_pending[entry.name].append(rec)
        running = {task for rec in self._record["in_flight"] for task in rec["tasks"]}
        lost_set = set(lost)
        queue = deque(lost)  # retried tasks at the head, as after a failure
        queue.extend(
            task
            for task in self._record["tasks"]
            if task not in self._record["finished"]
            and task not in self._record["rejected"]
            and task not in running
            and task not in lost_set
        )
        return queue, inflight, busy

    def _reopen_one(self, entry, rec: dict, inflight, busy) -> str:
        """Reattach one recorded batch on (re)connected entry: rebuild it,
        and when the hash proves it is the same batch, pick it up the way
        run_submission's recovery does - read the <hash>.json P3a-fix1
        keeps in the batch's remote folder and take over the jobs it
        lists; nothing is submitted anew.  "ok": in flight again;
        "lost": dropped via _lose_batch; "defer": a call failed, the rec
        waits in the record for the entry's next pause (P4b rules 7/11).
        """
        batch = _Batch(
            stage=self.stage,
            batch_id=rec["batch"],
            entry_index=entry.index,
            tasks=tuple(rec["tasks"]),
        )
        try:
            batch.submission = self._build_submission(batch)
        except Exception as e:
            self._entry_trouble(entry, None, e)
            return "defer"
        if batch.submission.submission_hash != rec["hash"]:
            self._lose_batch(rec, "the entry's configuration has changed")
            return "lost"
        try:
            self._bind(batch)
            batch.submission.try_recover_from_json()
            self._adopt_job_ids(batch)
            batch.submission.update_submission_state()
            if not batch.submission.check_all_finished():
                # an earlier run may have died before submitting this
                # batch; the handler then submits it now, as any fresh
                # batch
                batch.submission.upload_jobs()
                batch.submission.handle_unexpected_submission_state(
                    continue_on_failure=True
                )
            batch.submission.submission_to_json()
        except Exception as e:
            self._entry_trouble(entry, batch, e)
            return "defer"
        batch.started = time.time()
        self._entry_ok(entry)
        stats = self._stats
        stats[entry.name]["batches"] += 1
        dlog.info(
            f"{self.stage}: entry '{entry.name}' batch {batch.label} restarts: "
            f"reattaching to {len(batch.tasks)} tasks"
        )
        for task in batch.tasks:
            self._tried.setdefault(task, []).append(entry.name)
        self._inflight_rec(batch)["job_ids"] = self._job_ids(batch.submission)
        self._write_record()
        inflight.append(batch)
        busy.add(entry.index)
        return "ok"

    def _adopt_job_ids(self, batch) -> None:
        """Take over job IDs that a kill between submitting and recording lost.

        dpdispatcher writes a batch's <hash>.json only after its last job
        is submitted (P3a-fix1), while every batch type also writes each
        job's <job_hash>_job_id the moment the scheduler accepts it.  A
        kill in that short window leaves live jobs no local file names:
        the recovered submission shows them unsubmitted and the handler
        would submit them anew - the same task running twice while its
        first run is still going.  Reading the IDs the entry still
        remembers closes that window.  A failed probe is never fatal:
        the batch then flows on exactly as it did before this method.

        A kill can also fall between the scheduler accepting a job and
        the <job_hash>_job_id write.  No file names that job, but a batch
        type that can look a job up in its queue (`find_accepted_job`,
        as TorqueTolerant does) still finds it, and the job is adopted
        instead of submitted again.  When that lookup fails, it raises:
        not knowing whether the job exists must not lead to a second
        submission, so the reopen is deferred to the entry's next pause.
        """
        try:
            entry = self.entries[batch.entry_index]
            context = entry.machine.context
        except Exception:
            return
        find_accepted_job = getattr(entry.machine, "find_accepted_job", None)
        for job in batch.submission.belonging_jobs:
            try:
                if str(job.job_id).strip():
                    continue
                name = f"{job.job_hash}_job_id"
                if context.check_file_exists(name):
                    job_id = context.read_file(name).strip()
                    if job_id:
                        job.job_id = job_id
                        dlog.info(
                            f"{self.stage}: batch {batch.label} on entry "
                            f"'{entry.name}' adopted job id "
                            f"{job_id} for job {job.job_hash}"
                        )
                        continue
            except Exception as e:
                dlog.debug(f"{self.stage}: job id probe for {job.job_hash} failed: {e}")
            if find_accepted_job is None:
                continue
            job_id = find_accepted_job(job.script_file_name)
            if job_id is None:
                continue
            job.job_id = str(job_id)
            dlog.warning(
                f"{self.stage}: batch {batch.label} on entry '{entry.name}': "
                f"job {job.job_hash} was accepted by the queue as {job_id} "
                "before the last run stopped; adopting it instead of "
                "submitting it again"
            )

    def _lose_batch(self, rec: dict, reason: str) -> None:
        """Rebuild failed: the batch's jobs stay untouched on that machine
        - the warning names everything needed to cancel them - and its
        tasks count as one failed attempt and go back to the queue
        (P3b rule 7).  A pilot entry is the exception its job ids allow:
        its "jobs" are entries of the shared folder, and taking them back
        there (inbox to given_back, cancel file) is a command the
        dispatcher has and can run itself, best effort.  It runs on a
        connection of its own, so a batch whose entry has no live machine
        (the give-up after a failed reconnect) takes its jobs back too
        instead of leaving them for a returning pilot to run twice.
        """
        label = f"b{rec['batch']:04d}"
        entry = self._entry_by_name(rec["entry"])
        if entry is not None and entry.pilot is not None:
            taken = self._take_pilot_jobs_back(entry, rec["job_ids"])
            what = "its pilot jobs were taken back (stopped, and marked given back in the shared folder)"
            if not taken:
                what += ", or were to be if the entry answered; take them back by hand"
            dlog.warning(
                f"{self.stage}: batch {label} on entry '{rec['entry']}' is "
                f"dropped: {reason}. {what}; their names "
                f"({', '.join(rec['job_ids']) or 'none recorded'}) are pilot job "
                "ids, not scheduler ids to cancel. Its "
                f"{len(rec['tasks'])} tasks are handed out again, counted as one "
                "failed attempt."
            )
        elif rec.get("pilot"):
            job_ids = ", ".join(rec["job_ids"]) or "none recorded"
            dlog.warning(
                f"{self.stage}: batch {label} on entry '{rec['entry']}' is dropped: "
                f"{reason}. Its job IDs ({job_ids}) are pilot job names in that "
                "entry's shared folder, not scheduler jobs; the pilot manager "
                f"reports that entry's pilots. Its {len(rec['tasks'])} tasks are "
                "handed out again, counted as one failed attempt."
            )
        else:
            job_ids = ", ".join(rec["job_ids"]) or "none recorded"
            dlog.warning(
                f"{self.stage}: batch {label} on entry '{rec['entry']}' is dropped: "
                f"{reason}. Its jobs are not touched - remote folder {rec['hash']}, "
                f"job IDs: {job_ids}; cancel them if they are still queued. Its "
                f"{len(rec['tasks'])} tasks are handed out again, counted as one "
                "failed attempt."
            )
        self._record["in_flight"].remove(rec)
        gave_up = []
        for task in rec["tasks"]:
            self._tried.setdefault(task, []).append(rec["entry"])
            if entry is not None:
                self._avoided.setdefault(task, set()).add(entry.index)
            self._record["attempts"][task] += 1
            if self._record["attempts"][task] >= self.max_attempts:
                gave_up.append(task)
        self._write_record()
        if gave_up:
            raise RuntimeError(self._gave_up_message(gave_up))

    def _take_pilot_jobs_back(self, entry, job_ids) -> bool:
        """Ask a pilot entry to take these recorded jobs back: out of the
        inbox into given_back, with a cancel file for a worker running one
        (the kill of the batch type).  The commands run on a connection of
        their own, never the entry's bound machine: that one may be mid-
        reconnect, and commands belonging to no batch must not move any
        batch's folder - the way the pilot manager's control connection
        works.  Best effort: the entry is often exactly what went
        unreachable.
        """
        failed_at = self._take_back_failed.get(entry.name)
        if failed_at is not None and time.time() - failed_at < TAKE_BACK_RETRY_AFTER:
            return False
        try:
            machine = self._load_machine(entry)
            if not getattr(machine.context, "remote_root", None):
                # commands with absolute paths run wherever the connection
                # starts; a local context starts nowhere until bound
                machine.context.remote_root = machine.context.temp_remote_root
        except Exception as e:
            dlog.warning(
                f"{self.stage}: entry '{entry.name}': no connection to take "
                f"its pilot jobs back ({self._error_text(e)})"
            )
            self._take_back_failed[entry.name] = time.time()
            return False
        self._take_back_failed.pop(entry.name, None)
        took_all = True
        try:
            for job_id in job_ids:
                try:
                    machine.kill(SimpleNamespace(job_id=job_id))
                except Exception as e:
                    took_all = False
                    dlog.debug(
                        f"{self.stage}: entry '{entry.name}': pilot job {job_id} "
                        f"could not be taken back: {self._error_text(e)}"
                    )
        finally:
            close = getattr(getattr(machine, "context", None), "close", None)
            if close is not None:
                try:
                    close()
                except Exception:  # noqa: S110 - closing is best effort
                    pass
        return took_all

    def _setup_error(self, entry, error) -> str:
        """Why the stage stops when an entry's machine cannot be set up."""
        text = (
            f"{self.stage}: entry '{entry.name}': its machine could not be set "
            f"up: {self._error_text(error)}.  This is not a connection error, "
            "so the stage stops instead of retrying; check the entry's machine "
            "settings"
        )
        if any(isinstance(e, FileNotFoundError) for e in _error_chain(error)):
            remote_root = entry.machine_dict.get("remote_root", "")
            text += (
                f" (the parent folder of remote_root {remote_root!r} must exist "
                "on the machine)"
            )
        return text

    def _entry_by_name(self, name):
        for entry in self.entries:
            if entry.name == name:
                return entry
        return None

    def _inflight_rec(self, batch: _Batch) -> dict:
        for rec in self._record["in_flight"]:
            if rec["batch"] == batch.batch_id:
                return rec
        raise KeyError(f"{self.stage}: batch {batch.label} is not in the record")

    @staticmethod
    def _job_ids(submission) -> list:
        return [
            str(job.job_id)
            for job in submission.belonging_jobs
            if job.job_id not in ("", None)
        ]

    # ------------------------------------------------------------- one batch

    def _task_command(self, entry, task) -> str:
        """The entry's command for one task, with the task's system index
        and atom count exported as DPGEN_SYS_IDX and DPGEN_NATOMS (where
        known), so a machine's command can choose settings per system.
        dpdispatcher runs each task's command in a subshell of its own, so
        the variables stay with their task.  Deterministic: a rebuilt batch
        gets the same commands.
        """
        sys_idx, natoms = self._task_props(task)
        exports = []
        if sys_idx is not None:
            exports.append(f"{SYS_IDX_ENV}={int(sys_idx)}")
        if natoms is not None:
            exports.append(f"{NATOMS_ENV}={int(natoms)}")
        if not exports:
            return entry.command
        return f"export {' '.join(exports)}; {entry.command}"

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
                command=self._task_command(entry, task),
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

    def _start_batch(self, batch: _Batch, stats: dict) -> bool:
        """Build and submit a batch; False when P4b rule 5 released it.

        Every dpdispatcher call of the start - the submission's own bind
        of the entry's context included - is guarded (P4b rule 1): if the
        entry hit trouble and any job of the batch has a job ID, the
        batch stays in flight and the caller adds it to the loop's lists
        (rule 4); if none arrived at the scheduler, nothing runs for it
        and it ends here as a failed batch (rule 5).
        """
        entry = self.entries[batch.entry_index]
        batch.started = time.time()
        stats[entry.name]["batches"] += 1
        dlog.info(
            f"{self.stage}: entry '{entry.name}' batch {batch.label} starts: "
            f"{len(batch.tasks)} tasks"
        )
        # the submission's own constructor binds the entry's context, which
        # does remote I/O on an SSH machine, so the build is guarded too
        # (rule 1); the record bookkeeping between the two guards is the
        # dispatcher's own code and stops the stage if it fails
        try:
            batch.submission = self._build_submission(batch)
        except Exception as e:
            return self._batch_start_failed(batch, e)
        # from here the record knows the batch, with its hash: a restart
        # finds and reattaches it, or warns about the jobs it left behind
        self._record["in_flight"].append(
            {
                "batch": batch.batch_id,
                "entry": entry.name,
                "tasks": list(batch.tasks),
                "hash": batch.submission.submission_hash,
                "job_ids": [],
                # its "jobs" are pilot job names, not scheduler ids: a
                # restart that finds this entry gone warns accordingly
                "pilot": entry.pilot is not None,
            }
        )
        self._write_record()
        try:
            # the one bind of this batch: the entry keeps at most one batch
            # in flight, so the binding stays correct through the batch's
            # polls, and SSHContext.bind_submission does remote I/O
            self._bind(batch)
            # the order of run_submission: ask the state first (None becomes
            # unsubmitted), then stage the files, then let the handler submit
            batch.submission.update_submission_state()
            batch.submission.upload_jobs()
            # submits the jobs (dpdispatcher's unsubmitted -> waiting)
            batch.submission.handle_unexpected_submission_state(
                continue_on_failure=True
            )
            # dpdispatcher's recovery record: the jobs' scheduler IDs in the
            # batch's remote folder, so P3b can reconnect after a restart
            batch.submission.submission_to_json()
        except Exception as e:
            return self._batch_start_failed(batch, e)
        # and here, now that the jobs have IDs (a restart that cannot
        # reattach names them in its warning)
        self._inflight_rec(batch)["job_ids"] = self._job_ids(batch.submission)
        self._write_record()
        self._entry_ok(entry)  # a trouble-free start clears the trouble
        return True

    def _batch_start_failed(self, batch: _Batch, error) -> bool:
        """A guarded start hit trouble: rule 4 keeps the batch when a job
        of it reached the scheduler; rule 5 ends it as a failed batch
        otherwise - tasks to the queue head, one attempt, avoidance,
        failure streak - and leaves its remote folder (it may be staged
        already) for the entry's reconnect to clean.
        """
        entry = self.entries[batch.entry_index]
        if batch.submission is not None and (
            self._job_ids(batch.submission) or _submit_uncertain(error)
        ):
            # held (rules 4 and 11): a job reached the scheduler, or may
            # have (the batch type could not tell); its continuation looks
            # for the job before submitting anything
            self._entry_trouble(entry, batch, error)
            return True
        self._entry_trouble(entry, batch, error)
        if batch.submission is not None:
            # the record knows the batch (it was built): take it back out
            self._record["in_flight"].remove(self._inflight_rec(batch))
            self._write_record()
            # what it staged of a remote folder is cleaned on reconnect
            self._pending_clean[entry.name] = batch.submission
        else:
            # the constructor died at or before its bind, before the record
            # saw the batch; the folder an SSH bind may have created is
            # cleaned from the rebuilt batch when the entry reconnects
            self._pending_clean[entry.name] = batch
        queue = self._queue
        if _connection_error(error):
            # the entry could not be reached: nothing says the tasks or the
            # machine are bad.  The pause and unreachable_timeout deal with
            # the entry, as they do for an entry in trouble while polling;
            # no attempt, no avoidance, no failure streak
            queue.extendleft(reversed(batch.tasks))
            return False
        gave_up = []
        for task in batch.tasks:
            self._avoided.setdefault(task, set()).add(entry.index)
            self._record["attempts"][task] += 1
            if self._record["attempts"][task] >= self.max_attempts:
                gave_up.append(task)
        self._judge_entry(entry, self._error_text(error))
        if gave_up:
            raise RuntimeError(self._gave_up_message(gave_up))
        queue.extendleft(reversed(batch.tasks))  # retried at the head (P4a)
        return False

    def _poll_batch(self, batch: _Batch):
        """Update one batch's state; True when it needs no more polls,
        False while it runs, None when the entry hit trouble and the
        batch waits for its reconnect (P4b rule 4: the jobs stay).
        """
        entry = self.entries[batch.entry_index]
        submission = batch.submission
        try:
            submission.update_submission_state()
            submission.handle_unexpected_submission_state(continue_on_failure=True)
            # keep the record's job IDs and states current (P3b)
            submission.submission_to_json()
            finished = submission.check_all_finished()
        except Exception as e:
            self._entry_trouble(entry, batch, e)
            return None
        # an entry that sets retry_count: dpdispatcher may have resubmitted
        # a job inside this poll, under a new scheduler ID - the record
        # follows it, so a warning about jobs left behind names the jobs
        # that are really there (P4a rule 6)
        job_ids = self._job_ids(submission)
        rec = self._inflight_rec(batch)
        if job_ids != rec["job_ids"]:
            rec["job_ids"] = job_ids
            self._write_record()
        self._entry_ok(entry)  # a trouble-free poll clears the trouble
        return finished

    def _finish_batch(self, batch: _Batch, queue: deque, attempts: dict, stats: dict):
        """Download and judge a finished batch; requeue what did not
        finish.  False means a guarded dpdispatcher call failed: nothing
        was judged or recorded, the batch stays in flight and continues
        after the entry's reconnect (P4b rule 4, finish steps included).
        """
        entry = self.entries[batch.entry_index]
        submission = batch.submission
        duration = time.time() - batch.started
        # results of the jobs that succeeded, partial downloads included;
        # tasks of failed jobs are reported unfinished by the check below.
        # the plain download call, not dpdispatcher's retrying wrapper: the
        # wrapper catches every exception but FileNotFoundError itself and
        # sleeps inside its own loop for up to 24 hours, which would block
        # this single-threaded dispatcher and every other entry with it
        # (P4b-fix2 rule 1)
        for task in batch.tasks:
            self._clear_results(task)
        try:
            try:
                submission.download_jobs()
            except FileNotFoundError as e:
                # a declared file is missing on the remote side.  The plain
                # download fetches nothing then, so fetch what does exist,
                # task by task; the file check below judges each task at
                # once (the missing-results report of P3a-fix1, not trouble)
                dlog.warning(
                    f"{self.stage}: entry '{entry.name}' batch {batch.label}: "
                    f"some results are missing ({e}); downloading the rest"
                )
                submission.download_jobs(include_failed=True)
        except Exception as e:
            if not _connection_error(e) and batch.download_retries < DOWNLOAD_RETRIES:
                # the machine answered, but a result it has just written
                # could not be read yet: the batch stays in flight and its
                # download is tried again at the next check, the entry
                # untroubled, nothing judged or recorded meanwhile
                batch.download_retries += 1
                dlog.info(
                    f"{self.stage}: entry '{entry.name}' batch {batch.label}: "
                    f"download failed ({self._error_text(e).strip()}); results "
                    f"just written may not be readable yet, trying again at the "
                    f"next check ({batch.download_retries}/{DOWNLOAD_RETRIES})"
                )
                return False
            # a failing download is trouble every time (P4b-fix2 rule 3):
            # the batch waits for the entry's reconnect and downloads then,
            # nothing judged or recorded meanwhile
            self._entry_trouble(entry, batch, e)
            return False
        # the unfinished jobs' stderr excerpts (dpdispatcher's
        # <job_hash>_last_err_file) into the stage folder, before the
        # remote folder goes away; no-op when every job succeeded
        try:
            submission.try_download_error_info()
        except Exception as e:
            if batch.error_info_trouble:
                dlog.warning(
                    f"{self.stage}: entry '{entry.name}' batch {batch.label}: "
                    f"could not download error info: {e}"
                )
            else:
                batch.error_info_trouble = True
                self._entry_trouble(entry, batch, e)
                return False
        # matched by path, never by position: a recovered submission lists
        # its tasks in its (shuffled) job order, not in the batch's order
        task_objs = {
            os.path.normpath(task_obj.task_work_path): task_obj
            for task_obj in submission.belonging_tasks
        }
        finished, rejected, unfinished = [], [], []
        for task in batch.tasks:
            task_obj = task_objs.get(os.path.normpath(task))
            if (
                task_obj is None
                or task_obj.task_state != JobStatus.finished
                or not self._results_present(task)
            ):
                unfinished.append(task)
            elif self.task_check is None or self.task_check(task):
                finished.append(task)
            else:
                # the job ran to the end and delivered its files, but the
                # stage's completeness check says no (VASP that stopped
                # early, say).  That is the task's own result, not the
                # machine's fault: as on the single-machine path it is not
                # run again, and the stage's post step counts it against
                # ratio_failed
                rejected.append(task)
        # Which jobs a pilot entry took back undone, the Pilot batch type
        # reads from the markers of the jobs themselves, whatever the
        # entry's state is now.  This happens before anything is recorded:
        # the read goes to the cluster, and a failed read must not leave a
        # half-judged batch behind (the fallback to a new machine's empty
        # memory would count the give-backs as failures).
        try:
            given_back = self._given_back_tasks(entry, submission, unfinished)
        except Exception as e:
            self._entry_trouble(entry, batch, e)
            return False
        # a give-back that is nobody's fault returns the task to the queue
        # with no attempt, no avoidance, no failure streak - until it
        # happens GIVE_BACKS_PER_ATTEMPT times, when the task is treated
        # exactly like a counted unfinished task of this batch (P11c)
        struck = []
        for task, reason in sorted(given_back.items()):
            if _give_back_is_free(reason):
                continue
            self._give_back_strikes[task] = self._give_back_strikes.get(task, 0) + 1
            if self._give_back_strikes[task] % GIVE_BACKS_PER_ATTEMPT == 0:
                struck.append((task, reason))
        stats[entry.name]["tasks"] += len(finished)
        stats[entry.name]["rejected"] += len(rejected)
        if rejected:
            dlog.warning(
                f"{self.stage}: entry '{entry.name}' batch {batch.label}: "
                f"{len(rejected)} tasks ran to the end but failed the "
                f"completeness check and are not run again: "
                f"{', '.join(rejected)}"
            )
        # the batch's outcome goes to the record before the remote folder
        # is removed: a crash between the two leaves at most an unused
        # folder, never finished work that is forgotten and run again
        self._record["finished"].update(finished)
        self._record["rejected"].update(rejected)
        self._record["in_flight"].remove(self._inflight_rec(batch))
        counted = [task for task in unfinished if task not in given_back]
        counted += [task for task, _ in struck]
        gave_up = []
        for task in counted:
            attempts[task] += 1  # same dict as self._record["attempts"]
            if attempts[task] >= self.max_attempts:
                gave_up.append(task)
        self._write_record()
        # the batch's remote folder is removed whether it succeeded or
        # failed, and before the entry starts its next batch: an SSH
        # context's bind_submission would otherwise rename the folder of
        # the previous batch into the next one, task tags included (or
        # raise FileExistsError when both exist).  With unique hashes and
        # the context bound to this batch since its start, clean_jobs only
        # ever touches this batch's own folder.
        try:
            submission.clean_jobs()
        except Exception as e:
            # the outcome is already in the record, so the batch stays
            # finished (P4b rule 6); the entry removes the folder when
            # it reconnects, before it binds another batch
            self._pending_clean[entry.name] = submission
            self._entry_trouble(entry, None, e)
        if not unfinished:
            self._failed_streak[entry.name] = 0  # a success resets the count
            dlog.info(
                f"{self.stage}: entry '{entry.name}' batch {batch.label} succeeded "
                f"in {duration:.1f}s: {len(finished)} tasks"
                + (f", {len(rejected)} rejected" if rejected else "")
            )
            return True
        if given_back:
            self._log_given_back(entry, batch, given_back, struck)
        if not counted:
            queue.extendleft(reversed(unfinished))
            return True

        stats[entry.name]["failures"] += 1
        for task in counted:
            self._avoided.setdefault(task, set()).add(entry.index)
        # the entry's failure streak and its last error; a streak of
        # disable_after failed batches drops it for the rest of the run.
        # A given-back job must never become the "last error" through
        # _batch_error, so the struck tasks bring their own text.
        normal = [task for task in unfinished if task not in given_back]
        error = self._batch_error(submission, normal) if normal else ""
        if struck:
            strike_text = "; ".join(
                f"{task} given back {self._give_back_strikes[task]} times "
                f"(last: {reason})"
                for task, reason in struck
            )
            error = f"{error}; {strike_text}" if error else strike_text
        self._judge_entry(entry, error)
        dlog.info(
            f"{self.stage}: entry '{entry.name}' batch {batch.label} failed "
            f"in {duration:.1f}s: {len(finished)}/{len(batch.tasks)} tasks finished, "
            f"{len(unfinished)} returned to the queue"
        )
        if gave_up:
            raise RuntimeError(self._gave_up_message(gave_up))
        # unfinished tasks go back at the HEAD of the queue; the entry
        # that failed them skips them while another active entry exists
        # (P4a rule 2), so a healthy entry retries them before any entry
        # grabs fresh work again
        queue.extendleft(reversed(unfinished))
        return True

    def _log_given_back(self, entry, batch, given_back, struck) -> None:
        """What a batch says about the tasks its pilot gave back: the ones
        that go back for nothing name their reasons, the ones whose strikes
        reached GIVE_BACKS_PER_ATTEMPT warn by name.
        """
        struck_tasks = {task for task, _ in struck}
        counts = {}
        for task, reason in given_back.items():
            if task not in struck_tasks:
                counts[reason] = counts.get(reason, 0) + 1
        if counts:
            reasons = ", ".join(
                f"{reason} x{count}" for reason, count in sorted(counts.items())
            )
            dlog.info(
                f"{self.stage}: entry '{entry.name}' batch {batch.label} gives "
                f"{sum(counts.values())} tasks back to the queue "
                f"({reasons}; not counted)"
            )
        for task, reason in struck:
            dlog.warning(
                f"{self.stage}: entry '{entry.name}' batch {batch.label}: "
                f"{task} given back {self._give_back_strikes[task]} times "
                f"(last: {reason}); counted as one attempt"
            )

    # ------------------------------------------------- entry health (P4a)

    def _continue_batch(self, entry, batch: _Batch) -> bool:
        """Rule 4, on the entry's reconnect: bind the batch's own
        Submission object to the rebuilt machine and run the step that
        failed again - state update, submission of the jobs that never
        got an ID (the handler leaves jobs with an ID running), recovery
        file.  No attempt is counted and the failure streak is
        untouched; a hash change would rename the batch's remote folder,
        so the stage stops instead (P4b rule 3's hash check).
        """
        submission = batch.submission
        rec = self._inflight_rec(batch)
        try:
            submission.bind_machine(entry.machine)
        except Exception as e:
            self._entry_trouble(entry, batch, e)
            return False
        if submission.submission_hash != rec["hash"]:
            raise RuntimeError(
                f"{self.stage}: entry '{entry.name}' batch {batch.label}: the "
                f"rebuilt machine changed the batch's submission hash "
                f"({submission.submission_hash} != {rec['hash']}); its remote "
                "folder would be renamed, so the stage stops here"
            )
        try:
            # a job whose submission went wrong may be queued anyway: take
            # its id from the remote job id file or the queue before the
            # handler would submit it a second time
            self._adopt_job_ids(batch)
            submission.update_submission_state()
            if not submission.check_all_finished():
                submission.handle_unexpected_submission_state(continue_on_failure=True)
            submission.submission_to_json()
        except Exception as e:
            self._entry_trouble(entry, batch, e)
            return False
        job_ids = self._job_ids(submission)
        if job_ids != rec["job_ids"]:
            rec["job_ids"] = job_ids
            self._write_record()
        self._entry_ok(entry)
        return True

    def _clean_left_folder(self, entry, pending) -> bool:
        """Remove, with the rebuilt machine, a remote folder an earlier
        clean could not remove (P4b rules 5 and 6); the same hash check
        as a continuation: a different hash would clean the wrong folder.
        A pending _Batch is a start whose submission constructor died
        before finishing; it is rebuilt (on this entry's live machine)
        just to name and remove the folder the bind may have made.
        """
        if isinstance(pending, _Batch):
            try:
                pending = self._build_submission(pending)
            except Exception as e:
                self._entry_trouble(entry, None, e)
                return False
        submission = pending
        folder = submission.submission_hash
        try:
            submission.bind_machine(entry.machine)
            if submission.submission_hash != folder:
                raise RuntimeError(
                    f"the rebuilt machine changed the submission hash of the "
                    f"folder {folder} left to clean"
                )
            submission.clean_jobs()
        except Exception as e:
            self._entry_trouble(entry, None, e)
            return False
        self._entry_ok(entry)
        return True

    @staticmethod
    def _left_folder(pending) -> str:
        """What a warning calls a folder left behind: its hash, or the
        batch label when the submission was never built.
        """
        if isinstance(pending, _Batch):
            return f"of batch {pending.label}"
        return pending.submission_hash

    def _give_up_entry(self, entry, inflight, busy, seconds) -> None:
        """Rule 8: an entry in trouble longer than unreachable_timeout is
        dropped as in P4a with its last error; a batch it still holds,
        or a recorded batch that waited for it, is lost the way P3b
        loses one - the warning names the remote folder and the job IDs
        to cancel, one attempt is counted and the tasks go to the other
        entries.  A pilot entry is also dropped on the pilot manager, so
        its pilots stop at once instead of holding their nodes.
        """
        name = entry.name
        self._active[name] = False
        last = self._last_conn_error[name] or "no connection attempt succeeded"
        self._dropped[name] = (
            f"dropped after being unreachable for {seconds:.0f} s, past "
            f"unreachable_timeout {self.unreachable_timeout}; last error: {last}"
        )
        dlog.warning(f"{self.stage}: entry '{name}' is {self._dropped[name]}")
        reason = f"the entry was unreachable for {seconds:.0f} s"
        for batch in [b for b in inflight if b.entry_index == entry.index]:
            rec = self._inflight_rec(batch)
            inflight.remove(batch)
            busy.discard(entry.index)
            self._lose_batch(rec, reason)
            self._queue.extendleft(reversed(rec["tasks"]))
        for rec in self._reopen_pending[name]:
            self._lose_batch(rec, reason)
            self._queue.extendleft(reversed(rec["tasks"]))
        self._reopen_pending[name] = []
        if entry.pilot is not None:
            # its batches are lost; its pilots would sit on their nodes for
            # the rest of the run (and run what its inbox still holds), so
            # the manager is told to drop the entry now
            self.pilots.drop(name, self._dropped[name])
        left = self._pending_clean.pop(name, None)
        if left is not None:
            dlog.warning(
                f"{self.stage}: entry '{name}' left its remote folder "
                f"{self._left_folder(left)} behind; remove it by hand"
            )

    def _judge_entry(self, entry, last_error: str) -> None:
        """Count a failed batch against the entry; drop it after enough.

        An entry whose last `disable_after` batches all failed gets no
        more work for the rest of this run; the warning names it and its
        last error (P4a rule 3).  A success reset the streak in
        `_finish_batch`; dropping never touches a batch still in flight,
        because a drop happens when the entry has just finished one.  A
        folder the entry still owed a clean on is named in the warning,
        as P4b rule 6 asks.
        """
        self._failed_streak[entry.name] += 1
        if self._failed_streak[entry.name] >= self.disable_after:
            self._active[entry.name] = False
            phrase = (
                f"dropped after {self._failed_streak[entry.name]} failed "
                f"batches; last error: {last_error}"
            )
            self._dropped[entry.name] = phrase
            left = self._pending_clean.pop(entry.name, None)
            extra = ""
            if left is not None:
                extra = (
                    f"; its remote folder {self._left_folder(left)} is left "
                    "behind, remove it by hand"
                )
            dlog.warning(f"{self.stage}: entry '{entry.name}' is {phrase}{extra}")
            if entry.pilot is not None:
                # the entry gets no more batches; its pilots would keep
                # their nodes for nothing: the manager drops the entry too
                self.pilots.drop(entry.name, phrase)

    def _batch_error(self, submission, unfinished) -> str:
        """One sentence on why a batch failed, from what is on disk.

        A failing job's stderr excerpt, as P3a-fix1's
        `try_download_error_info` left it in the stage folder; for jobs
        that succeeded but delivered nothing (or whose task_check said
        no), a sentence saying so.  Only the jobs holding one of
        `unfinished`'s tasks are considered: a job given back (a release,
        a lost worker) is terminated too, and must never become the
        entry's "last error" through it.
        """
        wanted = {os.path.normpath(task) for task in unfinished}
        for job in reversed(submission.belonging_jobs):
            if not any(
                os.path.normpath(task_obj.task_work_path) in wanted
                for task_obj in job.job_task_list
            ):
                continue
            if job.job_state in (JobStatus.failed, JobStatus.terminated):
                path = os.path.join(self.stage_dir, job.job_hash + "_last_err_file")
                try:
                    with open(path) as fp:
                        content = fp.read().strip()
                except OSError:
                    content = ""
                if content:
                    return content
                return (
                    f"job {job.job_id} failed without recorded stderr "
                    "(no errlog was set)"
                )
        missing = [task for task in unfinished if not self._results_present(task)]
        if missing:
            return (
                f"the jobs finished but results are missing for: {', '.join(missing)}"
            )
        return "the jobs finished but the task check rejected their results"

    def _dropped_lines(self) -> list:
        """The run's dropped entries with their drop reasons (rule 4)."""
        return [
            f"    entry '{name}' {phrase}"
            for name, phrase in sorted(self._dropped.items())
        ]

    def _gave_up_message(self, gave_up) -> str:
        """The tasks that used up max_attempts, where they were tried."""
        lines = [
            f"{self.stage}: task(s) {', '.join(sorted(gave_up))} did not finish in "
            f"{self.max_attempts} batches"
        ]
        for task in sorted(gave_up):
            lines.append(f"    {task} was tried on: {self._tried_text(task)}")
        lines.extend(self._dropped_lines())
        return "\n".join(lines)

    def _no_active_error(self, queue) -> str:
        """Every entry dropped while tasks remain (P4a rule 4)."""
        remaining = sorted(queue)
        lines = [
            f"{self.stage}: the stage stops with {len(remaining)} tasks unfinished "
            "and every entry dropped"
        ]
        for task in remaining:
            lines.append(f"    {task} was tried on: {self._tried_text(task)}")
        lines.extend(self._dropped_lines())
        return "\n".join(lines)

    def _tried_text(self, task) -> str:
        names = self._tried.get(task)
        return ", ".join(names) if names else "no entry"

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
                    os.path.join(glob.escape(task_dir), name), recursive=True
                )
                if not matches:
                    return False
            elif not (
                os.path.isfile(os.path.join(task_dir, name))
                or os.path.isdir(os.path.join(task_dir, name))
            ):
                return False
        return True

    def _clear_results(self, task: str) -> None:
        """Remove a task's local backward files before its batch downloads.

        Files left by an earlier failed attempt would otherwise mix with
        this attempt's: an old OUTCAR next to a new vasprun.xml passes
        the file check although this attempt never wrote an OUTCAR.
        """
        task_dir = os.path.join(self.stage_dir, task)
        inputs = set(self.forward_files) | set(self.forward_common_files)
        for name in self.backward_files:
            if name in inputs:
                continue  # an input the task needs again, never a stale result
            if any(wildcard in name for wildcard in "*?["):
                paths = glob.glob(
                    os.path.join(glob.escape(task_dir), name), recursive=True
                )
            else:
                paths = [os.path.join(task_dir, name)]
            for path in paths:
                if os.path.isdir(path) and not os.path.islink(path):
                    shutil.rmtree(path)
                elif os.path.lexists(path):
                    os.remove(path)

    def _log_summary(self, stats: dict) -> None:
        for name, entry_stats in stats.items():
            dlog.info(
                f"{self.stage}: entry '{name}': {entry_stats['tasks']} tasks run, "
                f"{entry_stats['rejected']} rejected, "
                f"{entry_stats['batches']} batches, {entry_stats['failures']} failures"
            )


def _error_chain(error):
    """The error and the errors it was raised from, outermost first.

    dpdispatcher wraps a job's error in its own RuntimeError (`raise
    ... from e`), so the cause is looked at, not only the outer error.
    Only explicit causes are followed: an error merely raised while
    another was being handled says nothing about that other one.
    """
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        yield error
        error = error.__cause__


def _submit_uncertain(error) -> bool:
    """Whether the batch type said a job may be queued without an id."""
    return any(getattr(e, "submit_uncertain", False) for e in _error_chain(error))


# local file errors say something about the task's files, not the link
_LOCAL_FILE_ERRORS = (
    FileNotFoundError,
    FileExistsError,
    PermissionError,
    IsADirectoryError,
    NotADirectoryError,
)


def _connection_error(error) -> bool:
    """Whether an error is the machine being unreachable.

    SSH and socket errors (paramiko's, EOF, timeouts, dpdispatcher's
    RetrySignal and its "cannot connect ssh" error) count; errors about
    files and every other error do not.
    """
    for e in _error_chain(error):
        if isinstance(e, _LOCAL_FILE_ERRORS):
            return False
        if isinstance(e, (OSError, EOFError, RetrySignal)):
            return True
        if _SSHException is not None and isinstance(e, _SSHException):
            return True
        if isinstance(e, RuntimeError) and "cannot connect ssh" in str(e):
            return True
    return False


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _checked_accept(name, accept) -> dict:
    """The entry's routing rule, checked as P2 checks it (the dispatcher
    re-checks what it reads, as it does for `max_jobs`).
    """
    if not isinstance(accept, dict):
        raise ValueError(
            f"pool entry '{name}' field 'accept' should be an object, got {accept!r}"
        )
    checked = {}
    for key, value in accept.items():
        if key == "sys_idx":
            if not isinstance(value, list) or any(not _is_int(v) for v in value):
                raise ValueError(
                    f"pool entry '{name}' accept 'sys_idx' should be a list of "
                    f"integers, got {value!r}"
                )
        elif key in ("natoms_min", "natoms_max"):
            if not _is_int(value):
                raise ValueError(
                    f"pool entry '{name}' accept '{key}' should be an integer, "
                    f"got {value!r}"
                )
        else:
            raise ValueError(
                f"pool entry '{name}' accept key '{key}' is unknown (known keys: "
                "sys_idx, natoms_min, natoms_max)"
            )
        checked[key] = value
    if (
        _is_int(checked.get("natoms_min"))
        and _is_int(checked.get("natoms_max"))
        and checked["natoms_min"] > checked["natoms_max"]
    ):
        raise ValueError(
            f"pool entry '{name}' accept natoms_min ({checked['natoms_min']}) "
            f"is larger than natoms_max ({checked['natoms_max']})"
        )
    return checked
