"""Pilot jobs for the fp machine pool.

A queue can make every fp batch wait hours before it starts.  Pilots take
that wait out of the fp stage: when ``dpgen run`` starts, each pool entry
with a ``"pilot"`` block gets ``max_jobs`` pilot jobs, submitted through
the entry's own machine (any batch type).  A pilot that starts runs a
small worker (:data:`WORKER_SCRIPT`) that holds its node for the rest of
the run and runs the jobs dpgen drops into a shared inbox, up to
``slots`` at a time, each slot with its own environment (``slot_env``).

The pieces:

* the worker, a bash script, one per pilot job;
* :class:`Pilot`, the batch type the pool uses for a pilot entry's
  batches: "submitting" a job writes it into the inbox, and its state
  comes from the markers the workers write;
* :class:`PilotManager`, a background thread of ``dpgen run`` that keeps
  every entry at ``max_jobs`` pilots, writes the heartbeat the workers
  watch, honours release and resume requests and stops the pilots when
  the run ends.

The shared folder of an entry, on its machine, next to its batch folders::

    <remote_root>/dpgen_pilots_<run id>_<entry>/
        config            SLOTS, POLL and HEAD_TIMEOUT for the workers
        slot_env/<k>      variables set for the jobs of slot k
        head_heartbeat    dpgen's clock, written every heartbeat
        inbox/<job>       a job waiting: its folder and script, two lines
        running/<job>.<worker>.<slot>   the same, claimed by a worker
        done/<job>        the job's exit code
        cancel/<job>      ask the worker running it to stop it
        control/stop      every worker stops its jobs and exits
        control/stop.<worker>   that worker does
        control/drain     workers take no new jobs and exit when idle
        workers/<id>/     heartbeat, slots, host, exited (with the reason)

A worker exits when told to (stop, drain) or when dpgen's heartbeat is
older than ``pilot_head_timeout``: a dpgen killed outright never leaves
nodes held for longer than that.
"""

from __future__ import annotations

import hashlib
import json
import os
import posixpath
import re
import shlex
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from dargs import Argument
from dpdispatcher import Machine, Resources, Submission, Task
from dpdispatcher.utils.job_status import JobStatus

from dpgen import dlog

WORKER_NAME = "pilot_worker.sh"
# local folder of the pilots, under the folder dpgen run works in
PILOTS_DIR = "pilots"
RECORD_NAME = "pilots.json"
# local requests from `dpgen pilots release/resume`: <entry>.release
REQUESTS_DIR = "requests"

DEFAULT_HEARTBEAT = 60  # s between two rounds of the manager
DEFAULT_HEAD_TIMEOUT = 21600  # s a worker waits for a silent dpgen
DEFAULT_POLL = 10  # s between two rounds of a worker
DEFAULT_DEAD_AFTER = 300  # s without a worker heartbeat: the worker is gone
# a pilot that ends this soon after it was seen running, or before its
# worker ever wrote a heartbeat, ended "quickly"; after this many quick
# ends in a row the entry gets no more pilots (a broken setup would
# otherwise submit pilots for ever)
QUICK_END = 120
MAX_QUICK_ENDS = 3

ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

WORKER_SCRIPT = r"""#!/bin/bash
# dpgen pilot worker.  Usage: bash pilot_worker.sh SHARED_DIR WORKER_ID
# Runs the job scripts dpgen drops into SHARED_DIR/inbox, up to SLOTS at a
# time, until SHARED_DIR/control says stop or drain, or dpgen's heartbeat
# (SHARED_DIR/head_heartbeat) is older than HEAD_TIMEOUT seconds.
D=$1
ID=$2
. "$D/config" || exit 2
W="$D/workers/$ID"
mkdir -p "$W" "$D/inbox" "$D/running" "$D/done" "$D/cancel" "$D/control" || exit 2
set -m  # every job in a process group of its own, so it can be stopped whole
hostname > "$W/host" 2>/dev/null
echo "$SLOTS" > "$W/slots"
rm -f "$W/exited"
START=$(date +%s)
PIDS=()
JOBS=()
for ((k = 0; k < SLOTS; k++)); do PIDS[k]=""; JOBS[k]=""; done

log() { echo "$(date '+%F %T') worker $ID: $*"; }

finish() {  # slot exit-code
    local k=$1 code=$2 job=${JOBS[$1]}
    echo "$code" > "$D/done/.$job.tmp" && mv -f "$D/done/.$job.tmp" "$D/done/$job"
    rm -f "$D/running/$job.$ID.$k" "$D/running/.code.$job" "$D/cancel/$job"
    log "job $job (slot $k) ended with exit code $code"
    PIDS[k]=""
    JOBS[k]=""
}

stop_job() {  # slot
    local pid=${PIDS[$1]}
    [ -n "$pid" ] || return 0
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
}

busy() {
    local k
    for ((k = 0; k < SLOTS; k++)); do [ -n "${PIDS[k]}" ] && return 0; done
    return 1
}

shutdown() {  # reason
    local k
    trap '' TERM INT HUP
    for ((k = 0; k < SLOTS; k++)); do
        if [ -n "${PIDS[k]}" ]; then
            stop_job "$k"
            wait "${PIDS[k]}" 2>/dev/null
            finish "$k" 143
        fi
    done
    echo "$1" > "$W/exited"
    log "exits: $1"
    exit 0
}
trap 'shutdown terminated' TERM INT HUP

start() {  # slot job
    local k=$1 job=$2 dir script
    { read -r dir; read -r script; } < "$D/running/$job.$ID.$k"
    JOBS[k]=$job
    (
        if cd "$dir"; then
            if [ -f "$D/slot_env/$k" ]; then set -a; . "$D/slot_env/$k"; set +a; fi
            bash -l "$script"
            code=$?
        else
            code=97
        fi
        echo "$code" > "$D/running/.code.$job"
    ) < /dev/null &
    PIDS[k]=$!
    log "job $job (slot $k) started in $dir"
}

reap() {  # slot
    local k=$1 job=${JOBS[$1]} pid=${PIDS[$1]} code
    if [ -f "$D/running/.code.$job" ]; then
        wait "$pid" 2>/dev/null
        code=$(cat "$D/running/.code.$job")
        finish "$k" "${code:-255}"
    elif ! kill -0 "$pid" 2>/dev/null; then
        wait "$pid" 2>/dev/null
        if [ -e "$D/cancel/$job" ]; then finish "$k" 143; else finish "$k" 255; fi
    elif [ -e "$D/cancel/$job" ]; then
        stop_job "$k"
    fi
}

log "starts on $(hostname) with $SLOTS slots"
while :; do
    # the shared folder is gone (dpgen ended the run): nothing left to do
    [ -d "$D/control" ] || exit 0
    now=$(date +%s)
    echo "$now" > "$W/.heartbeat.tmp" && mv -f "$W/.heartbeat.tmp" "$W/heartbeat"
    for ((k = 0; k < SLOTS; k++)); do
        [ -n "${PIDS[k]}" ] && reap "$k"
    done
    if [ -e "$D/control/stop" ] || [ -e "$D/control/stop.$ID" ]; then
        shutdown stopped
    fi
    head=$(cat "$D/head_heartbeat" 2>/dev/null)
    case $head in '' | *[!0-9]*) head=$START ;; esac
    if [ $((now - head)) -gt "$HEAD_TIMEOUT" ]; then
        shutdown "dpgen silent for $((now - head)) s"
    fi
    if [ -e "$D/control/drain" ]; then
        busy || shutdown drained
    else
        for ((k = 0; k < SLOTS; k++)); do
            [ -z "${PIDS[k]}" ] || continue
            for f in $(ls "$D/inbox" 2>/dev/null); do
                case $f in .*) continue ;; esac
                if mv "$D/inbox/$f" "$D/running/$f.$ID.$k" 2>/dev/null; then
                    start "$k" "$f"
                    break
                fi
            done
        done
    fi
    sleep "$POLL"
done
"""


def run_id(run_dir) -> str:
    """A short id of a dpgen run: its folder, so a restart finds its pilots."""
    path = os.path.abspath(os.fspath(run_dir))
    return hashlib.sha1(path.encode("utf-8")).hexdigest()[:12]  # noqa: S324


def shared_dir(remote_root: str, run_dir, entry_name: str) -> str:
    """The shared folder of an entry's pilots on its machine."""
    return posixpath.join(remote_root, f"dpgen_pilots_{run_id(run_dir)}_{entry_name}")


def requests_dir(run_dir) -> str:
    return os.path.join(os.fspath(run_dir), PILOTS_DIR, REQUESTS_DIR)


def check_pilot_block(pilot) -> dict:
    """The checked ``"pilot"`` block of a pool entry, defaults filled in.

    ``slots``: jobs a pilot runs at a time (1: one job gets the whole
    node).  ``slot_env``: one object of environment variables per slot,
    set for the jobs of that slot (for example which GPUs they see).
    Raises ValueError naming the bad key.
    """
    if not isinstance(pilot, dict):
        raise ValueError("'pilot' should be an object")
    checked = {"slots": 1, "slot_env": []}
    for key, value in pilot.items():
        if isinstance(key, str) and (key.startswith("_") or "comments" in key):
            continue
        if key not in checked:
            raise ValueError(
                f"'pilot' key '{key}' is unknown (known keys: slots, slot_env)"
            )
        checked[key] = value
    slots = checked["slots"]
    if isinstance(slots, bool) or not isinstance(slots, int) or slots < 1:
        raise ValueError(f"'pilot' slots should be an integer >= 1, got {slots!r}")
    slot_env = checked["slot_env"]
    if not isinstance(slot_env, list):
        raise ValueError("'pilot' slot_env should be a list, one object per slot")
    if slot_env and len(slot_env) != slots:
        raise ValueError(
            f"'pilot' slot_env has {len(slot_env)} entries for {slots} slots; "
            "give one object per slot, or none"
        )
    for pos, env in enumerate(slot_env):
        if not isinstance(env, dict):
            raise ValueError(f"'pilot' slot_env entry {pos} should be an object")
        for name, value in env.items():
            if not isinstance(name, str) or not ENV_NAME.match(name):
                raise ValueError(
                    f"'pilot' slot_env entry {pos}: {name!r} is not a variable name"
                )
            if not isinstance(value, (str, int)) or isinstance(value, bool):
                raise ValueError(
                    f"'pilot' slot_env entry {pos} variable {name}: the value "
                    f"should be a string, got {value!r}"
                )
            if "\n" in str(value):
                raise ValueError(
                    f"'pilot' slot_env entry {pos} variable {name}: the value "
                    "should be one line"
                )
    return {"slots": slots, "slot_env": [dict(env) for env in slot_env]}


# ------------------------------------------------------------ batch type


class Pilot(Machine):
    """Run jobs through the pilot workers of one pool entry.

    Not meant for machine.json: the pool uses it for the batches of an
    entry with a ``"pilot"`` block and sets :attr:`pilot_dir` (the
    entry's shared folder) on the machine it builds.  The context is the
    entry's own, so batch folders, uploads and downloads are as for any
    batch type; only submitting and job states go through the shared
    folder.
    """

    pilot_dir: str | None = None
    dead_after: float = DEFAULT_DEAD_AFTER

    @classmethod
    def resources_subfields(cls) -> list:
        return [
            Argument(
                "kwargs",
                dict,
                optional=True,
                doc="Not read by this batch type.",
            )
        ]

    def gen_script_header(self, job) -> str:
        # the pilot job itself carries the scheduler header; a job the
        # worker runs only needs the login shell its modules expect
        return "#!/bin/bash -l\n"

    def _dir(self) -> str:
        if not self.pilot_dir:
            raise RuntimeError(
                "the Pilot batch type needs the entry's shared folder "
                "(pilot_dir); it is set by the pool dispatcher"
            )
        return self.pilot_dir

    def do_submit(self, job) -> str:
        """Write the job into the inbox; its id is its hash."""
        d = self._dir()
        script_file_name = job.script_file_name
        self.context.write_file(fname=script_file_name, write_str=self.gen_script(job))
        # the script sources the task commands from <script>.run, as for
        # every batch type; without it the job would run nothing and pass
        self.context.write_file(
            fname=f"{script_file_name}.run", write_str=self.gen_script_command(job)
        )
        job_id = job.job_hash
        # the id first: a stop between the two writes leaves an id whose
        # job is nowhere, which the next check reports as terminated,
        # never a job in the inbox that a restart submits a second time
        self.context.write_file(job.job_hash + "_job_id", job_id)
        entry = f"{self.context.remote_root}\n{script_file_name}\n"
        q = shlex.quote
        command = (
            f"mkdir -p {q(d + '/inbox')} && "
            f"rm -f {q(d + '/done/' + job_id)} {q(d + '/cancel/' + job_id)} "
            f"{q(d + '/running/.code.' + job_id)} && "
            f"printf %s {q(entry)} > {q(d + '/inbox/.' + job_id + '.tmp')} && "
            f"mv -f {q(d + '/inbox/.' + job_id + '.tmp')} {q(d + '/inbox/' + job_id)}"
        )
        ret, stdin, stdout, stderr = self.context.block_call(command)
        if ret != 0:
            raise RuntimeError(
                f"could not put job {job_id} into the pilot inbox {d}: "
                f"{stderr.read().decode('utf-8')} return code {ret}"
            )
        return job_id

    def check_status(self, job) -> JobStatus:
        """From the markers: done, running (with its worker's heartbeat
        age), waiting in the inbox, or nowhere.
        """
        job_id = str(job.job_id)
        if job_id == "":
            return JobStatus.unsubmitted
        d = shlex.quote(self._dir())
        j = shlex.quote(job_id)
        command = (
            f"d={d}; j={j}; "
            'if [ -f "$d/done/$j" ]; then echo "done $(cat "$d/done/$j")"; exit 0; fi; '
            'for f in "$d/running/$j".*; do [ -e "$f" ] || continue; '
            'w=${f##*/}; w=${w#"$j".}; w=${w%.*}; '
            'hb=$(cat "$d/workers/$w/heartbeat" 2>/dev/null); '
            'case $hb in ""|*[!0-9]*) hb=0;; esac; '
            'echo "running $(( $(date +%s) - hb ))"; exit 0; done; '
            'if [ -f "$d/inbox/$j" ]; then '
            'if [ -e "$d/control/drain" ] || [ -e "$d/control/stop" ]; then '
            'rm -f "$d/inbox/$j"; echo cancelled; else echo queued; fi; exit 0; fi; '
            "echo missing"
        )
        ret, stdin, stdout, stderr = self.context.block_call(command)
        if ret != 0:
            raise RuntimeError(
                f"could not read the state of pilot job {job_id}: "
                f"{stderr.read().decode('utf-8')} return code {ret}"
            )
        words = stdout.read().decode("utf-8").split()
        state = words[0] if words else "missing"
        if state == "done":
            if words[1:] == ["0"] and self.check_finish_tag(job):
                return JobStatus.finished
            return JobStatus.terminated
        if state == "running":
            age = (
                int(words[1])
                if len(words) > 1 and words[1].lstrip("-").isdigit()
                else 0
            )
            if age > self.dead_after:
                dlog.warning(
                    f"pilot job {job_id}: its worker has been silent for {age} s; "
                    "the job counts as terminated"
                )
                return JobStatus.terminated
            return JobStatus.running
        if state == "queued":
            return JobStatus.waiting
        return JobStatus.terminated

    def check_finish_tag(self, job) -> bool:
        return self.context.check_file_exists(job.job_hash + "_job_tag_finished")

    def kill(self, job) -> None:
        """Take the job out of the inbox, or ask its worker to stop it."""
        if not str(job.job_id):
            return
        d = self._dir()
        q = shlex.quote
        self.context.block_call(
            f"rm -f {q(d + '/inbox/' + str(job.job_id))}; "
            f"mkdir -p {q(d + '/cancel')} && touch {q(d + '/cancel/' + str(job.job_id))}"
        )


# ---------------------------------------------------------------- manager


@dataclass
class _PilotJob:
    id: str
    machine: Any = field(default=None, repr=False)
    submission: Any = field(default=None, repr=False)
    seen_running: float | None = None  # when its job was first seen running
    hash: str = ""


@dataclass
class _PilotEntry:
    name: str
    machine_dict: dict
    resources: dict
    max_jobs: int
    slots: int
    slot_env: list
    shared_dir: str
    local_dir: str
    control: Any = field(default=None, repr=False)
    pilots: dict = field(default_factory=dict)  # id -> _PilotJob
    next: int = 1
    released: bool = False
    halted: bool = False
    quick_ends: int = 0
    ready_slots: int = 0
    prepared: bool = False
    workers: dict = field(default_factory=dict)  # id -> (age, slots, exited)


_ACTIVE = None


def active_manager():
    """The pilot manager of the running ``dpgen run``, or None."""
    return _ACTIVE


class PilotManager:
    """Keep each pilot entry of a pool at ``max_jobs`` pilots for a run.

    Parameters
    ----------
    run_dir : str
        The folder ``dpgen run`` works in; the pilots' local files and
        record go to ``<run_dir>/pilots``.
    pool : dict
        The checked pool of the stage (see decide_machine); its entries
        with a ``"pilot"`` block get pilots, its ``pilot_heartbeat`` and
        ``pilot_head_timeout`` set the timing.
    poll, dead_after : float, optional
        A worker's round and how long a silent worker counts as alive;
        tests make them small.
    """

    def __init__(
        self,
        run_dir,
        pool: dict,
        poll: float = DEFAULT_POLL,
        dead_after: float = DEFAULT_DEAD_AFTER,
    ):
        self.run_dir = os.path.abspath(os.fspath(run_dir))
        self.heartbeat = pool.get("pilot_heartbeat", DEFAULT_HEARTBEAT)
        self.head_timeout = pool.get("pilot_head_timeout", DEFAULT_HEAD_TIMEOUT)
        self.poll = poll
        self.dead_after = dead_after
        self.local_root = os.path.join(self.run_dir, PILOTS_DIR)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.entries = {}
        for entry in pool["entries"]:
            if entry.get("pilot") is None:
                continue
            pilot = check_pilot_block(entry["pilot"])
            name = entry["name"]
            self.entries[name] = _PilotEntry(
                name=name,
                machine_dict=dict(entry["machine"]),
                resources=dict(entry["resources"]),
                max_jobs=entry.get("max_jobs", 1),
                slots=pilot["slots"],
                slot_env=pilot["slot_env"],
                shared_dir=shared_dir(entry["machine"]["remote_root"], run_dir, name),
                local_dir=os.path.join(self.local_root, name),
            )

    # -------------------------------------------------------- public API

    def __contains__(self, name) -> bool:
        return name in self.entries

    def shared_dir(self, name) -> str:
        return self.entries[name].shared_dir

    def is_released(self, name) -> bool:
        """Whether the entry's pilots were released by hand."""
        with self._lock:
            return self.entries[name].released

    def ready_slots(self, name) -> int:
        """Slots of this entry's running workers; 0 while it is released."""
        with self._lock:
            entry = self.entries[name]
            return 0 if entry.released else entry.ready_slots

    def start(self) -> None:
        """Load the record, adopt or submit pilots, and start the thread."""
        global _ACTIVE
        os.makedirs(self.local_root, exist_ok=True)
        os.makedirs(requests_dir(self.run_dir), exist_ok=True)
        self._load_record()
        self.tick()
        self._thread = threading.Thread(
            target=self._loop, name="dpgen-pilots", daemon=True
        )
        self._thread.start()
        _ACTIVE = self

    def stop(self, final: bool) -> None:
        """Stop the thread; when ``final``, also stop every pilot and
        remove the shared folders.  Without ``final`` (dpgen stopped on
        an error) the pilots stay, so a restart finds them; they exit by
        themselves after ``pilot_head_timeout`` otherwise.
        """
        global _ACTIVE
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        if _ACTIVE is self:
            _ACTIVE = None
        if not final:
            return
        for entry in self.entries.values():
            try:
                self._finish_entry(entry)
            except Exception as e:
                dlog.warning(
                    f"pilots of entry '{entry.name}': could not stop them all "
                    f"({type(e).__name__}: {e}); they exit by themselves within "
                    f"{self.head_timeout} s"
                )
        self._write_record(stopped=True)

    # ------------------------------------------------------------ the loop

    def _loop(self) -> None:
        while not self._stop.wait(self.heartbeat):
            try:
                self.tick()
            except Exception as e:
                # the thread must outlive any one bad round: without it
                # the workers lose dpgen's heartbeat and free their nodes
                dlog.warning(f"pilot manager: {type(e).__name__}: {e}")

    def tick(self) -> None:
        """One round over every entry: heartbeat, requests, pilots."""
        for entry in self.entries.values():
            try:
                self._tick_entry(entry)
            except Exception as e:
                dlog.warning(
                    f"pilots of entry '{entry.name}': {type(e).__name__}: {e}; "
                    f"trying again in {self.heartbeat} s"
                )
                self._close(entry.control)
                entry.control = None
        self._write_record()

    def _tick_entry(self, entry: _PilotEntry) -> None:
        if entry.control is None:
            entry.control = self._control_machine(entry)
        if not entry.prepared:
            self._prepare(entry)
            entry.prepared = True
        self._call(
            entry,
            f"date +%s > {self._q(entry, '.head_heartbeat.tmp')} && "
            f"mv -f {self._q(entry, '.head_heartbeat.tmp')} "
            f"{self._q(entry, 'head_heartbeat')}",
        )
        self._requests(entry)
        entry.workers = self._read_workers(entry)
        for pilot in list(entry.pilots.values()):
            self._check_pilot(entry, pilot)
        if not entry.released and not entry.halted:
            missing = entry.max_jobs - len(entry.pilots)
            for _ in range(max(0, missing)):
                self._submit_pilot(entry)
        ready = sum(
            slots
            for age, slots, exited in entry.workers.values()
            if not exited and age <= self.dead_after
        )
        with self._lock:
            entry.ready_slots = ready

    # ------------------------------------------------------------- pieces

    def _machine(self, entry: _PilotEntry, local_dir: str | None = None):
        """A pilot's own machine, bound later to that pilot's submission
        only.  Its context must stay unbound until then: an SSH context
        that is bound while it already has a remote root moves that
        folder into the new submission's folder.
        """
        machine_dict = dict(entry.machine_dict)
        machine_dict["local_root"] = local_dir or entry.local_dir
        machine_dict.setdefault("retry_count", 0)
        os.makedirs(machine_dict["local_root"], exist_ok=True)
        return Machine.load_from_dict(machine_dict)

    def _control_machine(self, entry: _PilotEntry):
        """The entry's control connection: commands on the shared folder.

        A context runs its commands in the folder of the submission it
        is bound to; this one is never bound, so its commands run in the
        entry's remote root (every path in them is absolute).  It never
        binds a submission: see :meth:`_machine`.
        """
        machine = self._machine(entry)
        context = machine.context
        if not getattr(context, "remote_root", None):
            context.remote_root = context.temp_remote_root
        return machine

    @staticmethod
    def _close(machine) -> None:
        close = getattr(getattr(machine, "context", None), "close", None)
        if close is not None:
            try:
                close()
            except Exception:  # noqa: S110 - closing is best effort
                pass

    @staticmethod
    def _q(entry: _PilotEntry, path: str) -> str:
        return shlex.quote(posixpath.join(entry.shared_dir, path))

    def _call(self, entry: _PilotEntry, command: str) -> str:
        ret, stdin, stdout, stderr = entry.control.context.block_call(command)
        if ret != 0:
            raise RuntimeError(
                f"command failed on the machine (return code {ret}): "
                f"{stderr.read().decode('utf-8').strip()}"
            )
        return stdout.read().decode("utf-8")

    def _prepare(self, entry: _PilotEntry) -> None:
        """Make the shared folder and write the workers' settings."""
        lines = [
            f"SLOTS={entry.slots}",
            f"POLL={self.poll}",
            f"HEAD_TIMEOUT={int(self.head_timeout)}",
        ]
        commands = [
            "mkdir -p "
            + " ".join(
                self._q(entry, sub)
                for sub in (
                    "inbox",
                    "running",
                    "done",
                    "cancel",
                    "control",
                    "workers",
                    "slot_env",
                )
            ),
            f"printf %s {shlex.quote(chr(10).join(lines) + chr(10))} > {self._q(entry, 'config')}",
            f"rm -f {self._q(entry, 'slot_env')}/*",
        ]
        for k, env in enumerate(entry.slot_env):
            text = "".join(
                f"{name}={shlex.quote(str(value))}\n" for name, value in env.items()
            )
            commands.append(
                f"printf %s {shlex.quote(text)} > {self._q(entry, 'slot_env/' + str(k))}"
            )
        if not entry.released:
            commands.append(f"rm -f {self._q(entry, 'control/drain')}")
        self._call(entry, " && ".join(commands))

    def _requests(self, entry: _PilotEntry) -> None:
        """`dpgen pilots release/resume`: a local <entry>.release file."""
        wanted = os.path.exists(
            os.path.join(requests_dir(self.run_dir), entry.name + ".release")
        )
        if wanted and not entry.released:
            self._call(entry, f"touch {self._q(entry, 'control/drain')}")
            for pilot in list(entry.pilots.values()):
                if self._job_state(pilot) == JobStatus.waiting:
                    self._kill_pilot(entry, pilot)
            with self._lock:
                entry.released = True
            dlog.info(
                f"pilots of entry '{entry.name}' released: they finish their "
                "jobs and exit, and get no replacement until resumed"
            )
        elif not wanted and entry.released:
            self._call(entry, f"rm -f {self._q(entry, 'control/drain')}")
            with self._lock:
                entry.released = False
                entry.halted = False
                entry.quick_ends = 0
            dlog.info(f"pilots of entry '{entry.name}' resumed")

    def _read_workers(self, entry: _PilotEntry) -> dict:
        """{worker id: (heartbeat age, slots, exited)} from the shared folder."""
        out = self._call(
            entry,
            f"cd {self._q(entry, 'workers')} 2>/dev/null || exit 0; now=$(date +%s); "
            'for w in *; do [ -d "$w" ] || continue; '
            'hb=$(cat "$w/heartbeat" 2>/dev/null); case $hb in ""|*[!0-9]*) hb=0;; esac; '
            's=$(cat "$w/slots" 2>/dev/null); case $s in ""|*[!0-9]*) s=1;; esac; '
            'if [ -e "$w/exited" ]; then e=1; else e=0; fi; '
            'echo "$w $((now - hb)) $s $e"; done',
        )
        workers = {}
        for line in out.splitlines():
            parts = line.split()
            if len(parts) == 4:
                workers[parts[0]] = (int(parts[1]), int(parts[2]), parts[3] == "1")
        return workers

    def _submission(self, entry: _PilotEntry, pilot: _PilotJob):
        """The pilot's dpdispatcher submission; the same for the same pilot."""
        local_dir = os.path.join(entry.local_dir, pilot.id)
        task_dir = os.path.join(local_dir, pilot.id)
        os.makedirs(task_dir, exist_ok=True)
        with open(os.path.join(task_dir, WORKER_NAME), "w") as fp:
            fp.write(WORKER_SCRIPT)
        resources = dict(entry.resources)
        resources["group_size"] = 1
        task = Task(
            command=f"bash {WORKER_NAME} {shlex.quote(entry.shared_dir)} {pilot.id}",
            task_work_path=pilot.id,
            forward_files=[WORKER_NAME],
            backward_files=[],
            outlog="pilot.log",
            errlog="pilot.log",
        )
        submission = Submission(
            work_base=local_dir,
            machine=pilot.machine,
            resources=Resources.load_from_dict(resources),
            task_list=[task],
        )
        submission.generate_jobs()
        return submission

    def _submit_pilot(self, entry: _PilotEntry) -> None:
        pilot = _PilotJob(id=f"p{entry.next:04d}")
        entry.next += 1
        pilot.machine = self._machine(entry, os.path.join(entry.local_dir, pilot.id))
        pilot.submission = self._submission(entry, pilot)
        pilot.hash = pilot.submission.submission_hash
        entry.pilots[pilot.id] = pilot
        self._write_record()
        submission = pilot.submission
        submission.update_submission_state()
        submission.upload_jobs()
        submission.handle_unexpected_submission_state(continue_on_failure=True)
        submission.submission_to_json()
        job = submission.belonging_jobs[0]
        dlog.info(
            f"pilots of entry '{entry.name}': pilot {pilot.id} submitted as job {job.job_id}"
        )

    def _adopt(self, entry: _PilotEntry, record: dict) -> None:
        """Reattach a recorded pilot after a restart, or forget it."""
        pilot = _PilotJob(id=record["id"], hash=record.get("hash", ""))
        try:
            pilot.machine = self._machine(
                entry, os.path.join(entry.local_dir, pilot.id)
            )
            pilot.submission = self._submission(entry, pilot)
            if pilot.submission.submission_hash != pilot.hash:
                dlog.warning(
                    f"pilots of entry '{entry.name}': pilot {pilot.id}'s settings "
                    "changed since it was submitted; it is not adopted (stop its "
                    "job by hand if it still runs)"
                )
                self._close(pilot.machine)
                return
            pilot.submission.try_recover_from_json()
            pilot.submission.update_submission_state()
        except Exception as e:
            dlog.warning(
                f"pilots of entry '{entry.name}': pilot {pilot.id} could not be "
                f"reattached ({type(e).__name__}: {e}); it is forgotten"
            )
            self._close(pilot.machine)
            return
        if self._job_state(pilot) in (JobStatus.waiting, JobStatus.running):
            entry.pilots[pilot.id] = pilot
            dlog.info(f"pilots of entry '{entry.name}': pilot {pilot.id} adopted")
        else:
            self._close(pilot.machine)

    @staticmethod
    def _job_state(pilot: _PilotJob):
        jobs = pilot.submission.belonging_jobs if pilot.submission else []
        return jobs[0].job_state if jobs else None

    def _check_pilot(self, entry: _PilotEntry, pilot: _PilotJob) -> None:
        pilot.submission.update_submission_state()
        state = self._job_state(pilot)
        if state == JobStatus.unsubmitted:
            # its submission failed part way (a lost connection): try again
            pilot.submission.upload_jobs()
            pilot.submission.handle_unexpected_submission_state(
                continue_on_failure=True
            )
            pilot.submission.submission_to_json()
            return
        if state == JobStatus.waiting:
            return
        if state in (JobStatus.running, JobStatus.completing):
            if pilot.seen_running is None:
                pilot.seen_running = time.time()
            return
        # the pilot's job ended
        worker = entry.workers.get(pilot.id)
        reason = ""
        if worker is not None and worker[2]:
            reason = self._call(
                entry,
                f"cat {self._q(entry, 'workers/' + pilot.id + '/exited')} 2>/dev/null || true",
            ).strip()
        expected = reason in ("stopped", "drained")
        quick = worker is None or (
            pilot.seen_running is not None
            and time.time() - pilot.seen_running < QUICK_END
        )
        del entry.pilots[pilot.id]
        try:
            pilot.submission.clean_jobs()
        except Exception:  # noqa: S110 - a leftover folder is harmless
            pass
        self._close(pilot.machine)
        if expected:
            dlog.info(
                f"pilots of entry '{entry.name}': pilot {pilot.id} ended ({reason})"
            )
            return
        dlog.warning(
            f"pilots of entry '{entry.name}': pilot {pilot.id} ended "
            f"({reason or state}); a new one replaces it"
        )
        entry.quick_ends = entry.quick_ends + 1 if quick else 0
        if entry.quick_ends >= MAX_QUICK_ENDS:
            entry.halted = True
            dlog.warning(
                f"pilots of entry '{entry.name}': {entry.quick_ends} pilots in a "
                "row ended right after they started; no more pilots are "
                "submitted for it (check its machine settings and pilot.log; "
                "`dpgen pilots resume` tries again)"
            )

    def _kill_pilot(self, entry: _PilotEntry, pilot: _PilotJob) -> None:
        job = pilot.submission.belonging_jobs[0]
        try:
            if str(job.job_id):
                pilot.machine.kill(job)
        except Exception as e:
            dlog.warning(
                f"pilots of entry '{entry.name}': could not stop pilot {pilot.id} "
                f"(job {job.job_id}): {e}"
            )
        try:
            pilot.submission.clean_jobs()
        except Exception:  # noqa: S110 - a leftover folder is harmless
            pass
        self._close(pilot.machine)
        entry.pilots.pop(pilot.id, None)

    def _finish_entry(self, entry: _PilotEntry) -> None:
        """The run is over: stop every worker and pilot, remove the folder."""
        if entry.control is None:
            entry.control = self._control_machine(entry)
        self._call(
            entry,
            f"mkdir -p {self._q(entry, 'control')} && touch {self._q(entry, 'control/stop')}",
        )
        for pilot in list(entry.pilots.values()):
            self._kill_pilot(entry, pilot)
        # the workers saw the stop file within a round; then the folder goes
        deadline = time.time() + 3 * self.poll + 5
        while time.time() < deadline:
            workers = self._read_workers(entry)
            if all(
                exited or age > self.dead_after for age, _, exited in workers.values()
            ):
                break
            time.sleep(min(self.poll, 5))
        self._call(entry, f"rm -rf {shlex.quote(entry.shared_dir)}")
        self._close(entry.control)
        entry.control = None
        with self._lock:
            entry.ready_slots = 0
        dlog.info(f"pilots of entry '{entry.name}' stopped")

    # ------------------------------------------------------------- record

    def _record_path(self) -> str:
        return os.path.join(self.local_root, RECORD_NAME)

    def _write_record(self, stopped: bool = False) -> None:
        data = {
            "version": 1,
            "run_id": run_id(self.run_dir),
            "stopped": stopped,
            "entries": {
                entry.name: {
                    "next": entry.next,
                    "released": entry.released,
                    "shared_dir": entry.shared_dir,
                    "pilots": [
                        {
                            "id": pilot.id,
                            "hash": pilot.hash,
                            "job_id": str(pilot.submission.belonging_jobs[0].job_id)
                            if pilot.submission and pilot.submission.belonging_jobs
                            else "",
                        }
                        for pilot in entry.pilots.values()
                    ],
                }
                for entry in self.entries.values()
            },
        }
        os.makedirs(self.local_root, exist_ok=True)
        tmp = self._record_path() + ".tmp"
        with open(tmp, "w") as fp:
            json.dump(data, fp, indent=1, sort_keys=True)
        os.replace(tmp, self._record_path())

    def _load_record(self) -> None:
        path = self._record_path()
        if not os.path.exists(path):
            return
        with open(path) as fp:
            data = json.load(fp)
        if data.get("stopped"):
            # the last run ended normally: its pilots are gone; numbering
            # goes on so a pilot folder is never reused
            for name, saved in data.get("entries", {}).items():
                if name in self.entries:
                    self.entries[name].next = int(saved.get("next", 1))
            return
        for name, saved in data.get("entries", {}).items():
            entry = self.entries.get(name)
            if entry is None:
                continue
            entry.next = int(saved.get("next", 1))
            for record in saved.get("pilots", []):
                self._adopt(entry, record)


# ------------------------------------------------------------ dpgen run


def start_pilots(mdata: dict, run_dir, **options):
    """Start the pilot manager of ``dpgen run`` if the fp pool has pilots."""
    pool = (mdata.get("dispatch_pools") or {}).get("fp")
    if not pool or not any(entry.get("pilot") is not None for entry in pool["entries"]):
        return None
    manager = PilotManager(run_dir, pool, **options)
    manager.start()
    return manager


def request_release(run_dir, entry_name: str, release: bool) -> str:
    """`dpgen pilots release|resume`: leave the request for the manager."""
    folder = requests_dir(run_dir)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, entry_name + ".release")
    if release:
        with open(path, "w") as fp:
            fp.write("release\n")
        return path
    if os.path.exists(path):
        os.remove(path)
    return path
