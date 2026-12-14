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
        config            SLOTS, POLL, HEAD_TIMEOUT, KILL_GRACE for the workers
        slot_env/<k>      variables set for the jobs of slot k
        head_heartbeat    changes every round of the manager
        inbox/<job>       a job waiting: its folder and script, two lines
        running/<job>.<worker>.<slot>   the same, claimed by a worker
        done/<job>        the job's exit code
        given_back/<job>  a job taken back undone (release, lost worker)
        cancel/<job>      ask the worker running it to stop it
        control/stop      every worker stops its jobs and exits
        control/drain     workers take no new jobs and exit when idle
        control/drain.<worker>   that worker does
        workers/<id>/     heartbeat, slots, host, started, ended, exited

Every submitted job gets an id of its own (its hash plus a random part),
so markers of an earlier job (an earlier iteration, an earlier attempt)
are never read for a later one.  Nobody compares clocks of different
machines: a heartbeat is alive while its content keeps changing, timed on
the reader's own clock.  A worker exits when told to (stop, drain), when
dpgen's heartbeat has not changed for ``pilot_head_timeout`` seconds, or
when the shared folder is gone: a dpgen killed outright never leaves
nodes held for longer than that.
"""

from __future__ import annotations

import hashlib
import json
import os
import posixpath
import re
import shlex
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from dargs import Argument
from dpdispatcher import Machine, Resources, Submission, Task
from dpdispatcher.utils.job_status import JobStatus

from dpgen import dlog

WORKER_NAME = "pilot_worker.sh"
# local folder of the pilots, under the folder dpgen run works in
PILOTS_DIR = "pilots"
RECORD_NAME = "pilots.json"
# local requests from `dpgen pilots`: <entry>.release (while it exists the
# entry is released) and <entry>.resume (one-off: undo a release or a halt)
REQUESTS_DIR = "requests"

DEFAULT_HEARTBEAT = 60  # s between two rounds of the manager
DEFAULT_HEAD_TIMEOUT = 21600  # s a worker waits for a silent dpgen
DEFAULT_POLL = 10  # s between two rounds of a worker
DEFAULT_DEAD_AFTER = 300  # s a heartbeat may stay unchanged: then it is gone
DEFAULT_KILL_GRACE = 30  # s between TERM and KILL of a job being stopped
DEFAULT_START_TIMEOUT = 1800  # s a running pilot may take to start its worker
# a pilot whose worker lived less than this (worker clock), or never
# started, ended "quickly"; after this many quick ends in a row the entry
# gets no more pilots until `dpgen pilots resume` (a broken setup would
# otherwise submit pilots for ever)
QUICK_END = 120
MAX_QUICK_ENDS = 3
# checks in a row that find a job in no folder before it counts as gone
# (a shared file system can show a folder's old contents for a while)
MISSING_LIMIT = 3
# after this many seconds without a finished round of an entry, its
# ready slots say 0: the workers of an entry give dpgen up after
# pilot_head_timeout, and the pool must then stop sending batches to an
# inbox nobody reads; the constructor uses max(3 * heartbeat, this)
DEFAULT_STALE_AFTER = 600  # s

ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

WORKER_SCRIPT = r"""#!/bin/bash
# dpgen pilot worker.  Usage: bash pilot_worker.sh SHARED_DIR WORKER_ID
# Runs the job scripts dpgen drops into SHARED_DIR/inbox, up to SLOTS at a
# time, until SHARED_DIR/control says stop or drain, dpgen's heartbeat
# (SHARED_DIR/head_heartbeat) has not changed for HEAD_TIMEOUT seconds,
# or the shared folder is gone.
D=$1
ID=$2
. "$D/config" || exit 2
: "${KILL_GRACE:=30}"
KILL_GRACE=${KILL_GRACE%%.*}  # whole seconds; the stop timing below is in milliseconds
W="$D/workers/$ID"
mkdir -p "$W" "$D/inbox" "$D/running" "$D/done" "$D/cancel" "$D/control" || exit 2
set -m  # every job in a process group of its own, so it can be stopped whole

log() { echo "$(date '+%F %T') worker $ID: $*"; }

# A scheduler can run a pilot job again (a Torque rerun, a node partition)
# while its first copy is still alive.  Two live workers of one id take back
# every job the other runs, so stand down when that heartbeat is still
# moving, and stand down without writing a thing: nothing of this worker may
# be left for dpgen to read.  POLL may be a fraction, hence three sleeps
# rather than arithmetic; a predecessor that stopped changing is dead and
# this worker carries on.
if [ -f "$W/heartbeat" ]; then
    beat=$(cat "$W/heartbeat" 2>/dev/null)
    sleep "$POLL"
    sleep "$POLL"
    sleep 1
    if [ "$(cat "$W/heartbeat" 2>/dev/null)" != "$beat" ]; then
        log "another worker $ID is alive (its heartbeat changes); this one exits"
        exit 0
    fi
fi

{ hostname > "$W/host"; } 2>/dev/null
{ echo "$SLOTS" > "$W/slots"; } 2>/dev/null
rm -f "$W/exited" "$W/ended"
START=$(date +%s)
{ echo "$START" > "$W/started"; } 2>/dev/null
PIDS=()
JOBS=()
TERM_AT=()
FILED=()  # a slot's job whose result is filed already, though its processes are not gone
GIVEN=()  # a slot's job given back before the worker waited for its processes
for ((k = 0; k < SLOTS; k++)); do
    PIDS[k]=""
    JOBS[k]=""
    TERM_AT[k]=""
    FILED[k]=""
    GIVEN[k]=""
done
HEAD_LAST=""      # dpgen's heartbeat as last read
HEAD_SEEN=$START  # when it last changed, by this node's clock
GONE=0            # rounds in a row the shared folder was missing
ROUND=0

# milliseconds on this node's monotonic clock, for timing a job's stop: the
# wall clock jumps (and whole seconds alone are a coarse grace), while a
# stopping slot must be watched to the tenth of a second
clock() {
    local up int frac
    if read -r up _ < /proc/uptime; then
        int=${up%.*}
        frac=${up#*.}
        frac=${frac}000
        echo $((int * 1000 + 10#${frac:0:3}))
    else
        echo $(($(date +%s) * 1000))  # not Linux: seconds will do
    fi
}

# job control gives each job a process group whose id is its pid; without
# it (an odd shell) the job's own pid is all there is to watch and stop
GROUPS_OK=0
sleep 5 &
probe=$!
if [ "$(ps -o pgid= -p "$probe" 2>/dev/null | tr -d ' ')" = "$probe" ]; then GROUPS_OK=1; fi
kill "$probe" 2>/dev/null
wait "$probe" 2>/dev/null
if [ "$GROUPS_OK" = 1 ]; then
    log "process groups: on"
else
    log "process groups: OFF (a stopped job's child processes may outlive it)"
fi

alive() {  # pid: does anything of that job still run?
    if [ "$GROUPS_OK" = 1 ]; then kill -0 -- "-$1" 2>/dev/null; else kill -0 "$1" 2>/dev/null; fi
}

signal() {  # pid signal
    if [ "$GROUPS_OK" = 1 ]; then kill "-$2" -- "-$1" 2>/dev/null; else kill "-$2" "$1" 2>/dev/null; fi
}

result() {  # job: its exit code once its script returned, else nothing
    local code
    [ -f "$D/running/.code.$1" ] || return 0
    code=$(cat "$D/running/.code.$1" 2>/dev/null)
    echo "${code:-255}"
}

file_done() {  # job exit-code: the result, once; an earlier one is kept.
    # Non-zero when it could not be written (a full disk, a balky file
    # system): the caller keeps what it has and tries again later.
    [ -e "$D/done/$1" ] && return 0
    { echo "$2" > "$D/done/.$1.tmp" && mv -f "$D/done/.$1.tmp" "$D/done/$1"; } 2>/dev/null
}

write_code() {  # job exit-code: leave the code for the next round to file, in
    # one step: a code read between a truncating open and its write is empty,
    # and an empty code is the one thing a result must never be
    { echo "$2" > "$D/running/.code.$1.tmp" && mv -f "$D/running/.code.$1.tmp" "$D/running/.code.$1"; } 2>/dev/null
}

give_back() {  # job reason: take an undone job back, once; dpgen runs it
    # again.  Non-zero when the marker could not be written.
    [ -e "$D/done/$1" ] && return 0
    [ -e "$D/given_back/$1" ] && return 0
    # never mkdir -p: when dpgen has just removed the shared folder (the
    # pool dropped the entry, or the run ended) and the scheduler's TERM
    # comes after that, -p would create the folder again for this marker
    [ -d "$D/given_back" ] || mkdir "$D/given_back" 2>/dev/null
    { echo "$2" > "$D/given_back/.$1.tmp" && mv -f "$D/given_back/.$1.tmp" "$D/given_back/$1"; } 2>/dev/null
}

file_result() {  # slot: file the job's code once its script returned, and let
    # dpgen use it; the slot itself waits for the job's processes (a process
    # stuck in the kernel must not hold the result up, nor may it be lost)
    local k=$1 job=${JOBS[$1]} code
    [ -n "$job" ] || return 0
    [ -z "${FILED[k]}" ] || return 0
    code=$(result "$job")
    [ -n "$code" ] || return 0
    if ! file_done "$job" "$code"; then
        log "could not file the result of job $job; trying again next round"
        return 1
    fi
    FILED[k]=$code
    rm -f "$D/running/$job.$ID.$k" "$D/running/.code.$job"
    log "job $job (slot $k) ended with exit code $code"
}

clear_slot() {  # slot: forget its job; whatever marks its end has been left
    local k=$1
    PIDS[k]=""
    JOBS[k]=""
    TERM_AT[k]=""
    FILED[k]=""
    GIVEN[k]=""
}

free_slot() {  # slot: its files are gone with it
    local k=$1 job=${JOBS[$1]}
    rm -f "$D/running/$job.$ID.$k" "$D/running/.code.$job" "$D/cancel/$job"
    clear_slot "$k"
}

finish() {  # slot exit-code: file the job's result and free the slot
    local k=$1 job=${JOBS[$1]}
    if file_done "$job" "$2"; then
        log "job $job (slot $k) ended with exit code $2"
        free_slot "$k"
        return 0
    fi
    # The result could not be written.  Leave the marker and the code where
    # they are -- the job still reads "running", and clean_stray finds the
    # marker in a later round, sees no slot running it, and files it then.
    # Only the slot is freed, so the worker takes new work meanwhile.
    [ -n "$(result "$job")" ] || write_code "$job" "$2"
    log "could not file the result of job $job; trying again next round"
    rm -f "$D/cancel/$job"
    clear_slot "$k"
}

stop_slot() {  # slot: TERM the job once, KILL it KILL_GRACE seconds later
    local k=$1 now
    now=$(clock)
    if [ -z "${TERM_AT[k]}" ]; then
        TERM_AT[k]=$now
        signal "${PIDS[k]}" TERM
    elif [ $((now - TERM_AT[k])) -ge $((KILL_GRACE * 1000)) ]; then
        signal "${PIDS[k]}" KILL
    fi
}

busy() {
    local k
    for ((k = 0; k < SLOTS; k++)); do [ -n "${PIDS[k]}" ] && return 0; done
    return 1
}

clean_stray() {  # settle the running markers of this worker's name no slot runs
    # A marker can outlive the job it claims: the reply to the claiming `mv`
    # was lost, or a worker of the same name (the same pilot job run again
    # after a node failure) died with its jobs.  Nobody runs them, so they
    # would read "running" for ever under a live heartbeat and hang their
    # batch: file the code the script left, else give the job back.
    local f b job k code
    for f in "$D"/running/*."$ID".*; do
        [ -e "$f" ] || continue
        b=${f##*/}
        job=${b%%.*}
        k=${b#"$job.$ID."}
        [ -n "$job" ] || continue
        # the slot part of the name is somebody's text.  Only a plain number
        # below SLOTS names a slot this worker runs; "08", "a.b" or a huge
        # number is a marker nobody runs, and an odd one used as an array
        # subscript is an arithmetic error that ends the worker here.
        case $k in '' | *[!0-9]*) k="" ;; esac
        if [ -n "$k" ] && [ ${#k} -le 6 ] && [ $((10#$k)) -lt "$SLOTS" ]; then
            k=$((10#$k))
        else
            k=""
        fi
        if [ -n "$k" ] && [ -n "${PIDS[k]}" ] && [ "${JOBS[k]}" = "$job" ]; then
            continue  # this worker does run it in that slot
        fi
        code=$(result "$job")
        if [ -n "$code" ]; then
            if ! file_done "$job" "$code"; then
                log "could not file the result of job $job; trying again next round"
                continue
            fi
            log "job $job was left in running/ by $ID: filed with its exit code $code"
        elif give_back "$job" lost; then
            log "job $job was left in running/ by $ID: given back (lost)"
        else
            log "could not give job $job back; trying again next round"
            continue  # nothing of it is removed until the marker is out there
        fi
        rm -f "$f" "$D/running/.code.$job"
    done
}

end_jobs() {  # TERM every running job, KILL the ones left KILL_GRACE later:
    # the one thing a stopping worker may never skip, or a node would go on
    # holding somebody's processes
    local k t0 left
    for ((k = 0; k < SLOTS; k++)); do
        [ -n "${PIDS[k]}" ] && signal "${PIDS[k]}" TERM
    done
    t0=$(clock)
    while :; do
        left=0
        for ((k = 0; k < SLOTS; k++)); do
            [ -n "${PIDS[k]}" ] && alive "${PIDS[k]}" && left=1
        done
        [ "$left" = 0 ] && break
        if [ $(($(clock) - t0)) -ge $((KILL_GRACE * 1000)) ]; then
            for ((k = 0; k < SLOTS; k++)); do
                [ -n "${PIDS[k]}" ] && signal "${PIDS[k]}" KILL
            done
            sleep 1
            break
        fi
        sleep 1
    done
}

shutdown() {  # reason: stop every job and exit; see below who gets its result
    local k job code
    trap '' TERM INT HUP
    if [ "$1" = "shared folder gone" ]; then
        # dpgen ended the run and removed the folder.  Nobody reads a marker
        # of a finished run, and writing one (give_back's mkdir -p) re-creates
        # the folder the run just removed, with that marker in it: so end the
        # jobs, say so on the log, and touch nothing there again.
        end_jobs
        log "exits: $1"
        exit 0
    fi
    # Give the jobs that are running and have no result back NOW, before
    # waiting for them: a scheduler that stops a pilot sends SIGKILL a few
    # seconds after its SIGTERM, and a give-back written after that wait is
    # never written at all, leaving dpgen to call the job "lost" much later.
    # A job whose result is known or filed, or one dpgen itself asked to
    # stop, is settled below exactly as before.
    for ((k = 0; k < SLOTS; k++)); do
        GIVEN[k]=""
        [ -n "${PIDS[k]}" ] || continue
        job=${JOBS[k]}
        [ -z "${FILED[k]}" ] || continue
        if [ -e "$D/done/$job" ] || [ -e "$D/cancel/$job" ]; then
            continue
        fi
        code=$(result "$job")
        [ -n "$code" ] && continue
        if give_back "$job" "pilot stopped: $1"; then
            GIVEN[k]=1
            log "job $job (slot $k) given back: pilot stopped: $1"
        fi
    done
    end_jobs
    for ((k = 0; k < SLOTS; k++)); do
        [ -n "${PIDS[k]}" ] || continue
        wait "${PIDS[k]}" 2>/dev/null
        job=${JOBS[k]}
        if [ -n "${GIVEN[k]}" ]; then
            # given back above: dpgen runs it again, so whatever its script
            # left in the meantime is not filed, only cleaned up
            free_slot "$k"
        elif [ -n "${FILED[k]}" ]; then
            free_slot "$k"  # its result is filed; only its processes lingered
        else
            code=$(result "$job")
            if [ -n "$code" ]; then
                finish "$k" "$code"
            elif [ -e "$D/cancel/$job" ]; then
                finish "$k" 143
            else
                # dpgen never asked for this job to stop: the pilot did (its
                # walltime, a qdel).  Nothing went wrong with the job or with
                # the machine, so the job is given back and runs again elsewhere.
                give_back "$job" "pilot stopped: $1"
                log "job $job (slot $k) given back: pilot stopped: $1"
                free_slot "$k"
            fi
        fi
    done
    { date +%s > "$W/ended"; } 2>/dev/null
    { echo "$1" > "$W/exited"; } 2>/dev/null
    log "exits: $1"
    exit 0
}
trap 'shutdown terminated' TERM INT HUP

start() {  # slot job
    local k=$1 job=$2 dir script
    { read -r dir; read -r script; } < "$D/running/$job.$ID.$k"
    JOBS[k]=$job
    TERM_AT[k]=""
    FILED[k]=""
    (
        if cd "$dir"; then
            if [ -f "$D/slot_env/$k" ]; then set -a; . "$D/slot_env/$k"; set +a; fi
            bash -l "$script"
            code=$?
        else
            code=97
        fi
        write_code "$job" "$code"
    ) < /dev/null &
    PIDS[k]=$!
    log "job $job (slot $k) started in $dir"
}

reap() {  # slot: file the result as soon as it is there, free the slot once
    # every process of its job is gone (a left-over process gets a TERM, then
    # a KILL after KILL_GRACE, as a cancelled job does)
    local k=$1 job=${JOBS[$1]} pid=${PIDS[$1]}
    file_result "$k"
    if alive "$pid"; then
        # cancelled, or the job's script returned and left processes behind
        if [ -e "$D/cancel/$job" ] || [ -n "${FILED[k]}" ]; then
            stop_slot "$k"
        fi
        return 0
    fi
    wait "$pid" 2>/dev/null
    [ -n "${FILED[k]}" ] || file_result "$k"
    if [ -n "${FILED[k]}" ]; then
        free_slot "$k"  # the result was filed while its processes were still there
    elif [ -e "$D/cancel/$job" ]; then
        finish "$k" 143
    else
        finish "$k" 255  # the script died without leaving a code: it never ran
    fi
}

# a job a dead worker of the same name left behind (the scheduler can run
# the same pilot job again after a node failure) is not ours: settle it, and
# keep doing it every round for the markers that turn up later
clean_stray

log "starts on $(hostname) with $SLOTS slots"
while :; do
    if [ -d "$D/control" ]; then
        GONE=0
    else
        # the shared folder is gone (dpgen ended the run), or the file
        # system hiccuped: only a folder missing three rounds in a row ends
        GONE=$((GONE + 1))
        [ "$GONE" -ge 3 ] && shutdown "shared folder gone"
        sleep "$POLL"
        continue
    fi
    now=$(date +%s)
    ROUND=$((ROUND + 1))
    {
        echo "$now $ROUND" > "$W/.heartbeat.tmp" &&
            mv -f "$W/.heartbeat.tmp" "$W/heartbeat"
    } 2>/dev/null
    for ((k = 0; k < SLOTS; k++)); do
        [ -n "${PIDS[k]}" ] && reap "$k"
    done
    clean_stray
    if [ -e "$D/control/stop" ] || [ -e "$D/control/stop.$ID" ]; then
        shutdown stopped
    fi
    # dpgen is alive while its heartbeat keeps changing; a file that cannot
    # be read this round changes nothing
    head=$(cat "$D/head_heartbeat" 2>/dev/null)
    if [ -n "$head" ] && [ "$head" != "$HEAD_LAST" ]; then
        HEAD_LAST=$head
        HEAD_SEEN=$now
    fi
    if [ $((now - HEAD_SEEN)) -gt "$HEAD_TIMEOUT" ]; then
        shutdown "dpgen silent for $((now - HEAD_SEEN)) s"
    fi
    if [ -e "$D/control/drain" ] || [ -e "$D/control/drain.$ID" ]; then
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


def posix_sh(command: str) -> str:
    """The command run by /bin/sh, whatever the account's login shell is.

    A remote context runs a command through the account's login shell
    (an SSH session does), and the commands here are POSIX sh.  A newline
    in the command is refused: csh and tcsh reject one inside quotes, so
    on such an account the command would fail every time.  Several lines
    of a file are written with printf and one argument per line.
    """
    if "\n" in command:
        raise ValueError(f"a remote command must not hold a newline: {command!r}")
    return "sh -c " + shlex.quote(command)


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


class _Beats:
    """Heartbeats judged by change, on this machine's own clock.

    A heartbeat is alive while its content keeps changing; it is gone once
    it has stayed the same for ``dead_after`` seconds of *this* process's
    clock.  The clocks of the machines involved are never compared.  The
    first sight of a heartbeat counts as a change.
    """

    def __init__(self):
        self._seen = {}  # key -> (content, monotonic time it last changed)

    def silent_for(self, key, content: str) -> float:
        now = time.monotonic()
        last = self._seen.get(key)
        if last is None or (content and content != last[0]):
            self._seen[key] = (content, now)
            return 0.0
        return now - last[1]

    def forget(self, key) -> None:
        self._seen.pop(key, None)


# ------------------------------------------------------------ batch type

# the heartbeat and missing-job timings of every shared folder, kept here
# rather than on the machine object: see _pilot_state
_PILOT_STATE: dict[str, tuple[_Beats, dict]] = {}

# a job that checks find in no folder is gone only after this many seconds
# AND missing_limit checks, so neither a file system that shows old contents
# for a moment nor a job renaming itself between folders buries it
DEFAULT_MISSING_AFTER = 120.0


def _pilot_state(pilot_dir: str) -> tuple:
    """The (_Beats, missing-dict) of one shared folder.

    A reconnect builds a new Pilot machine for the same folder, and a fresh
    machine with fresh empty timings would restart every heartbeat clock;
    with reconnects every few seconds, a dead worker's jobs would never be
    declared lost.  The timings therefore belong to the folder, not to the
    machine reading it.
    """
    state = _PILOT_STATE.get(pilot_dir)
    if state is None:
        state = (_Beats(), {})
        _PILOT_STATE[pilot_dir] = state
    return state


class Pilot(Machine):
    """Run jobs through the pilot workers of one pool entry.

    Not meant for machine.json: the pool uses it for the batches of an
    entry with a ``"pilot"`` block and sets :attr:`pilot_dir` (the
    entry's shared folder) on the machine it builds.  The context is the
    entry's own, so batch folders, uploads and downloads are as for any
    batch type; only submitting and job states go through the shared
    folder.

    :attr:`given_back` maps the id of every job this machine found taken
    back undone (by a release, or because its worker went silent) to the
    reason: the pool returns their tasks to the queue without counting a
    failure.
    """

    pilot_dir: str | None = None
    dead_after: float = DEFAULT_DEAD_AFTER
    missing_limit: int = MISSING_LIMIT
    missing_after: float = DEFAULT_MISSING_AFTER

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.given_back = {}
        # _beats and _missing are not here: they belong to the shared
        # folder and live in _pilot_state, so a reconnect's new machine
        # keeps the timings of the machine it replaced

    @property
    def _beats(self) -> _Beats:
        return _pilot_state(self._dir())[0]

    @property
    def _missing(self) -> dict:
        return _pilot_state(self._dir())[1]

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
        """Write the job into the inbox under a new id of its own."""
        d = self._dir()
        script_file_name = job.script_file_name
        self.context.write_file(fname=script_file_name, write_str=self.gen_script(job))
        # the script sources the task commands from <script>.run, as for
        # every batch type; without it the job would run nothing and pass
        self.context.write_file(
            fname=f"{script_file_name}.run", write_str=self.gen_script_command(job)
        )
        # a new id for every submission: no marker of an earlier job (an
        # earlier iteration's batch, an earlier attempt) is ever read for it
        job_id = f"{job.job_hash[:16]}-{uuid.uuid4().hex[:12]}"
        # the id first: a stop between the two writes leaves an id whose
        # job is nowhere, which counts as gone (and given back) after a
        # while, never a job in the inbox that a restart submits a second
        # time
        self.context.write_file(job.job_hash + "_job_id", job_id)
        # printf with one quoted argument per line: the entry is written
        # without a raw newline in the command, which a csh/tcsh login
        # shell would reject inside its quotes ("Unmatched '").
        q = shlex.quote
        command = (
            f"mkdir -p {q(d + '/inbox')} && "
            f"printf '%s\\n' {q(self.context.remote_root)} {q(script_file_name)} "
            f"> {q(d + '/inbox/.' + job_id + '.tmp')} && "
            f"mv -f {q(d + '/inbox/.' + job_id + '.tmp')} {q(d + '/inbox/' + job_id)}"
        )
        # torque.py owns this error class; imported here to leave this
        # module's import block as it is
        from dpgen.dispatcher.torque import SubmitUncertain

        # built before the try: a command posix_sh refuses is a bug here,
        # not a submission whose outcome is uncertain
        wrapped = posix_sh(command)
        try:
            ret, stdin, stdout, stderr = self.context.block_call(wrapped)
        except Exception as e:
            # the command may have reached the inbox before the link broke
            raise SubmitUncertain(
                f"the pilot inbox command for job {job_id} did not end cleanly "
                f"({type(e).__name__}: {e}); the job may be in the inbox {d}, "
                "so it is not reported as not submitted"
            ) from e
        if ret != 0:
            # the id file says the job exists; whether it is in the inbox,
            # the continuing batch will look that up
            raise SubmitUncertain(
                f"could not put job {job_id} into the pilot inbox {d}: "
                f"{stderr.read().decode('utf-8')} return code {ret}; the job "
                "may be in the inbox, so it is not reported as not submitted"
            )
        return job_id

    def _state_command(self, job_id: str) -> str:
        """Look for the job where it goes: inbox, given_back, running, done.

        A waiting job of a drained or stopped entry is taken back with one
        rename to given_back/; if the rename fails a worker took the job
        first, and it is looked for in running/ as usual.  given_back comes
        before running/ because a job that was given back stays given back
        even when a stalled worker's running marker is still there; it
        comes before done/ because a give back says the task goes back to
        the queue, which is safer than trusting a result that raced it.
        """
        d = shlex.quote(self._dir())
        j = shlex.quote(job_id)
        return posix_sh(
            f"d={d}; j={j}; "
            'if [ -f "$d/inbox/$j" ]; then '
            'if [ -e "$d/control/drain" ] || [ -e "$d/control/stop" ]; then '
            'mkdir -p "$d/given_back"; '
            'if mv "$d/inbox/$j" "$d/given_back/$j" 2>/dev/null; then '
            'echo released > "$d/given_back/$j"; echo "given_back released"; exit 0; fi; '
            "else echo queued; exit 0; fi; fi; "
            'if [ -f "$d/given_back/$j" ]; then echo "given_back $(cat "$d/given_back/$j")"; exit 0; fi; '
            'for f in "$d/running/$j".*; do [ -e "$f" ] || continue; '
            'w=${f##*/}; w=${w#"$j".}; w=${w%.*}; '
            'hb=$(cat "$d/workers/$w/heartbeat" 2>/dev/null | tr -s " \\n" "__"); '
            'echo "running $w ${hb:-none}"; exit 0; done; '
            'if [ -f "$d/done/$j" ]; then echo "done $(cat "$d/done/$j")"; exit 0; fi; '
            "echo missing"
        )

    def check_status(self, job) -> JobStatus:
        """The job's state from the shared folder's markers."""
        job_id = str(job.job_id)
        if job_id == "":
            return JobStatus.unsubmitted
        ret, stdin, stdout, stderr = self.context.block_call(
            self._state_command(job_id)
        )
        if ret != 0:
            raise RuntimeError(
                f"could not read the state of pilot job {job_id}: "
                f"{stderr.read().decode('utf-8')} return code {ret}"
            )
        words = stdout.read().decode("utf-8").split()
        state = words[0] if words else "missing"
        if state != "missing":
            self._missing.pop(job_id, None)
        if state == "queued":
            return JobStatus.waiting
        if state == "running":
            worker = words[1] if len(words) > 1 else ""
            beat = words[2] if len(words) > 2 and words[2] != "none" else ""
            silent = self._beats.silent_for(worker, beat)
            if silent > self.dead_after:
                self._give_back(job_id, "lost")
                dlog.warning(
                    f"pilot job {job_id}: its worker {worker} has been silent for "
                    f"{silent:.0f} s; the job is given back"
                )
                return JobStatus.terminated
            return JobStatus.running
        if state == "given_back":
            # the whole line: a worker writes "pilot stopped: <why>"
            self.given_back[job_id] = " ".join(words[1:]) or "released"
            return JobStatus.terminated
        if state == "done":
            if words[1:2] == ["0"] and self.check_finish_tag(job):
                return JobStatus.finished
            return JobStatus.terminated
        first, count = self._missing.get(job_id, (None, 0))
        now = time.monotonic()
        if first is None:
            first = now
        self._missing[job_id] = (first, count + 1)
        if count + 1 < self.missing_limit or now - first < self.missing_after:
            # not found anywhere this time: a shared file system can show a
            # folder's old contents for a while, and a job renaming itself
            # between folders is out of sight for a moment; only one that
            # stayed out of sight for missing_limit checks *and*
            # missing_after seconds is gone
            if job.job_state in (JobStatus.running, JobStatus.waiting):
                return job.job_state
            return JobStatus.waiting
        self._give_back(job_id, "missing")
        dlog.warning(
            f"pilot job {job_id}: found in no folder for {now - first:.0f} s and "
            f"{count + 1} checks; it is given back"
        )
        return JobStatus.terminated

    def given_back_ids(self, job_ids) -> dict:
        """The given_back/<id> markers of these job ids, with one command.

        The pool asks when it judges a batch, on whatever machine object
        the entry has now: which jobs were taken back undone is written on
        the cluster and must be read there, because the machine that saw
        the give back may be gone (a reconnect, a restart).  Job ids with
        no marker simply are not in the result.
        """
        ids = [str(job_id) for job_id in job_ids if str(job_id)]
        if not ids:
            return {}
        d = shlex.quote(self._dir())
        listing = " ".join(shlex.quote(job_id) for job_id in ids)
        command = (
            f"d={d}; for j in {listing}; do "
            '[ -f "$d/given_back/$j" ] && '
            'printf "%s\\t%s\\n" "$j" "$(head -n 1 "$d/given_back/$j")"; '
            "done; exit 0"
        )
        ret, stdin, stdout, stderr = self.context.block_call(posix_sh(command))
        if ret != 0:
            raise RuntimeError(
                f"could not read the give-back markers of {self._dir()}: "
                f"{stderr.read().decode('utf-8')} return code {ret}"
            )
        found = {}
        for line in stdout.read().decode("utf-8").splitlines():
            job_id, _, reason = line.partition("\t")
            if job_id:
                found[job_id.strip()] = reason.strip()
        return found

    def _give_back(self, job_id: str, reason: str) -> None:
        """Mark a running job taken back undone, and ask its worker (should
        it wake up) to stop it.
        """
        d = self._dir()
        q = shlex.quote
        ret, stdin, stdout, stderr = self.context.block_call(
            posix_sh(
                f"mkdir -p {q(d + '/given_back')} {q(d + '/cancel')} && "
                f"{{ [ -e {q(d + '/given_back/' + job_id)} ] || "
                f"echo {q(reason)} > {q(d + '/given_back/' + job_id)}; }} && "
                f"touch {q(d + '/cancel/' + job_id)}"
            )
        )
        if ret != 0:
            raise RuntimeError(
                f"could not give pilot job {job_id} back in {d}: "
                f"{stderr.read().decode('utf-8')} return code {ret}"
            )
        self.given_back[job_id] = reason

    def check_finish_tag(self, job) -> bool:
        return self.context.check_file_exists(job.job_hash + "_job_tag_finished")

    def kill(self, job) -> None:
        """Take the job out of the inbox, or ask its worker to stop it.

        A command that fails raises: the pool's take-back of a dropped
        batch says "taken back" only when the markers were really written.
        """
        job_id = str(job.job_id)
        if not job_id:
            return
        d = self._dir()
        q = shlex.quote
        ret, stdin, stdout, stderr = self.context.block_call(
            posix_sh(
                f"mkdir -p {q(d + '/given_back')} {q(d + '/cancel')}; "
                f"mv {q(d + '/inbox/' + job_id)} {q(d + '/given_back/' + job_id)} 2>/dev/null "
                f"&& echo killed > {q(d + '/given_back/' + job_id)}; "
                f"touch {q(d + '/cancel/' + job_id)}"
            )
        )
        if ret != 0:
            raise RuntimeError(
                f"could not take pilot job {job_id} back in {d}: "
                f"{stderr.read().decode('utf-8')} return code {ret}"
            )


# ---------------------------------------------------------------- manager


@dataclass
class _PilotJob:
    id: str
    machine: Any = field(default=None, repr=False)
    submission: Any = field(default=None, repr=False)
    hash: str = ""
    seen_running: float | None = None  # monotonic time its job was first running


@dataclass
class _Worker:
    """A worker as its folder shows it."""

    alive: bool
    slots: int
    exited: bool
    reason: str
    lived: float | None  # seconds from start to end, on the worker's clock
    # (its last heartbeat ends the life when it never wrote `ended`)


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
    # the count the entry halted at (the message says this, not the
    # quick_ends value, which later healthy pilots may reset to 0)
    halt_count: int = 0
    # first pilot number submitted after the last quick end: only those
    # can clear the count (an older healthy pilot must not keep a
    # failing entry alive for ever)
    quick_mark: int = 1
    ready_slots: int = 0
    # monotonic time the entry's last round ended (the pool's trust in
    # ready_slots expires with it; see DEFAULT_STALE_AFTER); a fresh
    # entry gets its creation time, so the first round has the full grace
    last_round: float = field(default_factory=time.monotonic)
    prepared: bool = False
    # dropped by the pool for the rest of its stage (drop/restore): its
    # pilots are stopped at once and none are submitted until restored
    dropped: bool = False
    drop_reason: str = ""
    # the drop is finished: the pilots are gone and the folder removed
    cleared: bool = False
    workers: dict = field(default_factory=dict)  # id -> _Worker
    # pilots a release or halt-drain could not cancel: they stay tracked
    # and retiring, their workers drain; a resume gives them back
    kept_drained: set = field(default_factory=set)
    # pilots asked to stop or drain by the manager: their end is expected
    retiring: set = field(default_factory=set)
    # live workers of no tracked pilot, already asked to drain
    orphans: set = field(default_factory=set)


_ACTIVE = None


def _foreign_record_jobs(data: dict) -> str:
    """The tail of the warning for a record from another run folder: its
    scheduler job ids by entry, for cancelling by hand if that run is
    gone.  Empty when it names no job a scheduler could still hold.
    """
    by_entry = []
    for name, saved in data.get("entries", {}).items():
        ids = ", ".join(
            str(p.get("job_id"))
            for p in saved.get("pilots", [])
            if str(p.get("job_id") or "")
        )
        if ids:
            by_entry.append(f"{name}: {ids}")
    if not by_entry:
        return ""
    return (
        " If that run is gone, cancel these jobs by hand if they still "
        "run: " + "; ".join(by_entry)
    )


def active_manager():
    """The pilot manager of the running ``dpgen run``, or None."""
    return _ACTIVE


def _pilot_job_id(pilot: _PilotJob) -> str:
    jobs = pilot.submission.belonging_jobs if pilot.submission else []
    return str(jobs[0].job_id) if jobs else ""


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
    poll, dead_after, kill_grace, start_timeout, stop_timeout : float, optional
        A worker's round; how long a heartbeat may stay unchanged; the
        workers' TERM-to-KILL grace; how long a running pilot may take to
        start its worker; how long `stop` waits for the current round.
        Tests make them small.
    """

    def __init__(
        self,
        run_dir,
        pool: dict,
        poll: float = DEFAULT_POLL,
        dead_after: float = DEFAULT_DEAD_AFTER,
        kill_grace: float = DEFAULT_KILL_GRACE,
        start_timeout: float = DEFAULT_START_TIMEOUT,
        stop_timeout: float | None = None,
        stale_after: float | None = None,
    ):
        self.run_dir = os.path.abspath(os.fspath(run_dir))
        self.heartbeat = pool.get("pilot_heartbeat", DEFAULT_HEARTBEAT)
        self.head_timeout = pool.get("pilot_head_timeout", DEFAULT_HEAD_TIMEOUT)
        self.poll = poll
        self.dead_after = dead_after
        self.kill_grace = kill_grace
        self.start_timeout = start_timeout
        self.stop_timeout = (
            stop_timeout if stop_timeout is not None else max(60.0, 3 * self.heartbeat)
        )
        # how long a round of an entry may go unfinished before its ready
        # slots say 0 (see _PilotEntry.last_round)
        self.stale_after = (
            stale_after
            if stale_after is not None
            else max(3 * self.heartbeat, DEFAULT_STALE_AFTER)
        )
        self.local_root = os.path.join(self.run_dir, PILOTS_DIR)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        # set by drop()/restore() to make the thread run a round at once
        self._wake = threading.Event()
        self._thread = None
        # the entry the current round is working on (None between rounds)
        self._round_entry = None
        self._beats = _Beats()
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
        """Slots of this entry's running workers; 0 while it is released
        or dropped, and 0 once its last round lies further back than
        stale_after: a manager hung in a round must not keep the pool
        sending batches to an inbox whose workers have given up.
        """
        with self._lock:
            entry = self.entries[name]
            if entry.released or entry.dropped:
                return 0
            if time.monotonic() - entry.last_round > self.stale_after:
                return 0
            return entry.ready_slots

    def describe(self, name) -> str:
        """Why the entry takes no work, for the pool's waiting message."""
        with self._lock:
            entry = self.entries[name]
            if entry.released:
                return "released (`dpgen pilots resume` takes it back)"
            if entry.dropped:
                return f"dropped by the pool: {entry.drop_reason}; its pilots are " + (
                    "stopped" if entry.cleared else "being stopped"
                )
            if entry.halted:
                working = sum(
                    1
                    for wid, worker in entry.workers.items()
                    if worker.alive
                    and wid in entry.pilots
                    and wid not in entry.retiring
                )
                if working:
                    return (
                        f"halted after {entry.halt_count} pilots in a row ended "
                        f"at once; its {working} running pilots keep working, "
                        "no new ones are submitted (`dpgen pilots resume` "
                        "tries again)"
                    )
                return (
                    f"halted after {entry.halt_count} pilots in a row ended at "
                    "once (`dpgen pilots resume` tries again)"
                )
            quiet = time.monotonic() - entry.last_round
            if quiet > self.stale_after:
                return f"its pilot manager has not finished a round for {int(quiet)} s"
            if entry.ready_slots:
                return f"{entry.ready_slots} slots running"
            return f"no pilot running yet ({len(entry.pilots)} submitted)"

    def drop(self, name, reason: str) -> None:
        """The pool dropped this entry for the rest of its stage: stop its
        pilots at once (cancel their scheduler jobs, stop their workers)
        and submit none until :meth:`restore`.  Returns at once; the
        manager's thread does the work in a round it starts right away.
        """
        with self._lock:
            entry = self.entries[name]
            entry.dropped = True
            entry.drop_reason = reason
            entry.cleared = False  # an earlier drop's end does not stand
            # a restore must not find the slots of the pilots this drop
            # stops: the pool would send a batch to a folder being removed
            entry.ready_slots = 0
        self._wake.set()

    def restore(self, name) -> None:
        """The pool starts a stage with this entry again: undo a drop, so
        its pilots are submitted from the next round.  Nothing happens for
        an entry that is not dropped.
        """
        with self._lock:
            entry = self.entries[name]
            if not entry.dropped:
                return
            entry.dropped = False
            entry.cleared = False
            # the next round re-creates the folder, and _prepare removes
            # the control/stop the drop left behind
            entry.prepared = False
        self._wake.set()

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

        The current round gets ``stop_timeout`` seconds to end; a round
        hung on a dead connection is left behind (the thread is a daemon)
        and the final stop then uses fresh connections only.
        """
        global _ACTIVE
        self._stop.set()
        self._wake.set()  # so a thread waiting between rounds ends now
        hung = False
        if self._thread is not None:
            self._thread.join(self.stop_timeout)
            hung = self._thread.is_alive()
            if hung:
                dlog.warning(
                    f"pilot manager: its round did not end within "
                    f"{self.stop_timeout:.0f} s; stopping without it"
                )
        if _ACTIVE is self:
            _ACTIVE = None
        if not final:
            # the pilots stay for a restart, and the restart reads them
            # from this record: write it even though the thread's own
            # writes are guarded away while stopping
            self._write_record()
            return
        stopped = True
        for entry in self.entries.values():
            if entry.cleared:
                continue  # a dropped entry is already gone with its folder
            try:
                # only the entry the hung round sits in may hold its
                # connections; the others keep the normal final stop
                self._finish_entry(entry, fresh=hung and self._round_entry is entry)
            except Exception as e:
                stopped = False
                dlog.warning(
                    f"pilots of entry '{entry.name}': could not stop them all "
                    f"({type(e).__name__}: {e}); they exit by themselves within "
                    f"{self.head_timeout} s, and the next `dpgen run` here "
                    "adopts or stops them"
                )
        if stopped:
            # requests belong to this run; the next run starts without them
            shutil.rmtree(requests_dir(self.run_dir), ignore_errors=True)
        self._write_record(stopped=stopped)

    # ------------------------------------------------------------ the loop

    def _loop(self) -> None:
        while not self._stop.is_set():
            # a drop or restore wakes the thread for a round at once;
            # otherwise this waits out the heartbeat
            self._wake.wait(self.heartbeat)
            self._wake.clear()
            if self._stop.is_set():
                break
            try:
                self.tick()
            except Exception as e:
                # the thread must outlive any one bad round: without it
                # the workers lose dpgen's heartbeat and free their nodes
                dlog.warning(f"pilot manager: {type(e).__name__}: {e}")

    def tick(self) -> None:
        """One round over every entry: heartbeat, requests, pilots."""
        for entry in self.entries.values():
            if self._stop.is_set() and self._thread is not None:
                break
            # which entry a hung round is sitting in (stop() asks, to
            # decide whose connections may be held)
            self._round_entry = entry
            try:
                self._tick_entry(entry)
            except Exception as e:
                dlog.warning(
                    f"pilots of entry '{entry.name}': {type(e).__name__}: {e}; "
                    f"trying again in {self.heartbeat} s"
                )
                self._close(entry.control)
                entry.control = None
        self._round_entry = None
        self._write_record()

    def _tick_entry(self, entry: _PilotEntry) -> None:
        # a round that wakes up during (or after) a stop must change
        # nothing: it would submit pilots the final stop has just cleared
        if self._stop.is_set():
            return
        if entry.dropped:
            self._drop_round(entry)
            return
        if entry.control is None:
            entry.control = self._control_machine(entry)
            # the connect may have outlived the run: every command below
            # writes, and one after the final rm -rf would re-create the
            # folder for a queued pilot to idle in for hours
            if self._stop.is_set():
                return
        if not entry.prepared:
            if self._stop.is_set():
                return
            self._prepare(entry)
            entry.prepared = True
        self._requests(entry)
        # the workers are read before the drain is decided: whether this
        # entry has one alive is what the drain depends on (below)
        entry.workers = self._read_workers(entry)
        # a tracked worker that has served its time washes the entry clean:
        # quick ends only count when they come in a row (and only a pilot
        # submitted after the last one can break the row)
        if any(
            wid in entry.pilots
            and worker.alive
            and (worker.lived or 0) >= QUICK_END
            and int(wid[1:]) >= entry.quick_mark
            for wid, worker in entry.workers.items()
        ):
            entry.quick_ends = 0
        # dpgen's heartbeat (it only has to change), every round, so a
        # lost write is made good the next one.  A released entry drains
        # too: its inbox jobs must come back to the pool, or a batch in
        # flight waits on them for ever.  A halted one drains only when
        # it has no worker alive any more: a halt of three failed
        # submissions next to a healthy pilot must not take that pilot's
        # node away (and ready slots would say the entry still works).
        draining = entry.released or (
            entry.halted
            and not any(
                worker.alive and wid in entry.pilots and wid not in entry.retiring
                for wid, worker in entry.workers.items()
            )
        )
        drain = self._q(entry, "control/drain")
        if self._stop.is_set():
            return
        self._call(
            entry,
            f"echo {shlex.quote(uuid.uuid4().hex)} > {self._q(entry, '.head_heartbeat.tmp')} && "
            f"mv -f {self._q(entry, '.head_heartbeat.tmp')} {self._q(entry, 'head_heartbeat')} && "
            + (f"touch {drain}" if draining else f"rm -f {drain}"),
        )
        if entry.halted and draining:
            # nothing of it works any more: cancel its queued pilots, as a
            # release does; one that cannot be cancelled keeps its worker,
            # and that worker is drained
            for pilot in list(entry.pilots.values()):
                try:
                    pilot.submission.update_submission_state()
                except Exception:  # noqa: S110 - judged as still queued below
                    pass
                if self._job_state(pilot) == JobStatus.waiting:
                    if not self._kill_pilot(
                        entry, pilot, on_failure="its worker drains instead"
                    ):
                        entry.kept_drained.add(pilot.id)
        self._drain_strangers(entry)
        self._retire_extras(entry)
        for pilot in list(entry.pilots.values()):
            if self._stop.is_set():
                return
            self._check_pilot(entry, pilot)
        if not entry.released and not entry.halted:
            for _ in range(max(0, entry.max_jobs - len(entry.pilots))):
                if self._stop.is_set() or entry.halted:
                    break
                self._submit_pilot(entry)
        ready = sum(
            worker.slots
            for wid, worker in entry.workers.items()
            if worker.alive and wid in entry.pilots and wid not in entry.retiring
        )
        with self._lock:
            entry.ready_slots = ready
            # the round is through with this entry: from here the pool
            # may trust this number for stale_after seconds (item 7)
            entry.last_round = time.monotonic()

    def _drop_round(self, entry: _PilotEntry) -> None:
        """A round of an entry the pool dropped: stop its workers, cancel
        its pilots, and once nothing is tracked remove the shared folder.
        No heartbeat, no worker read, no submissions; a cleared entry
        needs nothing at all.
        """
        if entry.cleared:
            return
        if entry.control is None:
            entry.control = self._control_machine(entry)
            if self._stop.is_set():
                return
        # the workers stop their jobs, give them back and exit; only in
        # a folder that exists (this would be its only content otherwise)
        folder = shlex.quote(entry.shared_dir)
        self._call(
            entry,
            f"if [ -d {folder} ]; then mkdir -p {self._q(entry, 'control')} && "
            f"touch {self._q(entry, 'control/stop')}; fi",
        )
        for pilot in list(entry.pilots.values()):
            # whatever the scheduler says about its state: the pool wants
            # this entry's nodes gone now; a failed cancel keeps the pilot
            # tracked and is tried again next round
            self._kill_pilot(entry, pilot)
        if entry.pilots:
            return
        self._call(entry, f"rm -rf {folder}")
        dlog.info(
            f"pilots of entry '{entry.name}' stopped: the pool dropped it "
            f"({entry.drop_reason})"
        )
        with self._lock:
            entry.cleared = True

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

    @staticmethod
    def _call_on(machine, command: str) -> str:
        # these commands are POSIX sh, and a remote context runs them in
        # the account's login shell, which need not be one
        ret, stdin, stdout, stderr = machine.context.block_call(posix_sh(command))
        if ret != 0:
            raise RuntimeError(
                f"command failed on the machine (return code {ret}): "
                f"{stderr.read().decode('utf-8').strip()}"
            )
        return stdout.read().decode("utf-8")

    def _call(self, entry: _PilotEntry, command: str, machine=None) -> str:
        return self._call_on(machine or entry.control, command)

    def _prepare(self, entry: _PilotEntry) -> None:
        """Make the shared folder and write the workers' settings.

        A run starts without the stop requests of an earlier one: a stop
        file left by an interrupted final stop would end every new pilot
        at once.  Only the id files of pilots this run adopts are cleared
        (their workers are the same ones): ids are never reused, and a
        pilot this run dropped must stay drained.  The settings files land
        atomically (a tmp file and a `mv`), so a starting worker never
        sources half of one.
        """
        lines = [
            f"SLOTS={entry.slots}",
            f"POLL={self.poll}",
            f"HEAD_TIMEOUT={int(self.head_timeout)}",
            f"KILL_GRACE={int(self.kill_grace)}",
        ]
        commands = [
            "mkdir -p "
            + " ".join(
                self._q(entry, sub)
                for sub in (
                    "inbox",
                    "running",
                    "done",
                    "given_back",
                    "cancel",
                    "control",
                    "workers",
                    "slot_env",
                )
            ),
            # one quoted argument per line: a command must never carry a
            # raw newline (the login shell of the account may be csh,
            # which cannot carry one; rule 8 of the packet)
            "printf '%s\\n' "
            + " ".join(shlex.quote(line) for line in lines)
            + f" > {self._q(entry, 'config.tmp')} && "
            f"mv -f {self._q(entry, 'config.tmp')} {self._q(entry, 'config')}",
            f"rm -f {self._q(entry, 'control')}/stop "
            + " ".join(
                f"{self._q(entry, 'control/stop.' + pid)} "
                f"{self._q(entry, 'control/drain.' + pid)}"
                for pid in sorted(entry.pilots)
            ),
        ]
        keep = []
        for k, env in enumerate(entry.slot_env):
            args = " ".join(
                shlex.quote(f"{name}={shlex.quote(str(value))}")
                for name, value in env.items()
            )
            # an empty env means an empty file: `printf '%s\n'` without
            # arguments would print one blank line instead
            body = f"printf '%s\\n' {args}" if args else "printf %s ''"
            commands.append(
                f"{body} > "
                f"{self._q(entry, 'slot_env/tmp.' + str(k))} && "
                f"mv -f {self._q(entry, 'slot_env/tmp.' + str(k))} "
                f"{self._q(entry, 'slot_env/' + str(k))}"
            )
            keep.append(str(k))
        # the new files stand before anything goes: a worker starting a
        # job between the removal and the writing would run without its
        # slot settings; only indices this round does not write are stale
        stale = "".join(f" ! -name {shlex.quote(name)}" for name in keep)
        commands.append(
            f"find {self._q(entry, 'slot_env')} -maxdepth 1 -type f{stale} "
            "-exec rm -f {} +"
        )
        self._call(entry, " && ".join(commands))

    def _requests(self, entry: _PilotEntry) -> None:
        """`dpgen pilots release/resume` (files in the requests folder).

        The released flag is set before anything is taken back, so the
        pool never judges a taken-back job as an entry that was not
        released.
        """
        folder = requests_dir(self.run_dir)
        resume = os.path.join(folder, entry.name + ".resume")
        if os.path.exists(resume):
            os.remove(resume)
            with self._lock:
                was = (entry.released, entry.halted)
                entry.released = False
                entry.halted = False
                entry.quick_ends = 0
                kept = sorted(entry.kept_drained)
                entry.kept_drained.clear()
                entry.retiring.difference_update(kept)
            if kept:
                # their cancel failed and their workers were drained:
                # they are no longer retiring and take jobs again
                self._call(
                    entry,
                    "rm -f "
                    + " ".join(self._q(entry, "control/drain." + pid) for pid in kept),
                )
            if any(was):
                dlog.info(f"pilots of entry '{entry.name}' resumed")
        wanted = os.path.exists(os.path.join(folder, entry.name + ".release"))
        if wanted and not entry.released:
            with self._lock:
                entry.released = True
            self._call(entry, f"touch {self._q(entry, 'control/drain')}")
            for pilot in list(entry.pilots.values()):
                pilot.submission.update_submission_state()
                if self._job_state(pilot) == JobStatus.waiting:
                    # a pilot that cannot be cancelled keeps its worker, and
                    # the worker is drained: it finishes its jobs and exits
                    if not self._kill_pilot(
                        entry, pilot, on_failure="its worker drains instead"
                    ):
                        entry.kept_drained.add(pilot.id)
            dlog.info(
                f"pilots of entry '{entry.name}' released: they finish their "
                "jobs and exit, and get no replacement until resumed"
            )
        elif not wanted and entry.released:
            with self._lock:
                entry.released = False
            dlog.info(f"pilots of entry '{entry.name}' resumed")

    def _read_workers(self, entry: _PilotEntry, machine=None) -> dict:
        """{worker id: _Worker} from the shared folder.

        Alive means: not exited, and its heartbeat changed within
        ``dead_after`` seconds of this process's clock.
        """
        out = self._call(
            entry,
            f"cd {self._q(entry, 'workers')} 2>/dev/null || exit 0; "
            'for w in *; do [ -d "$w" ] || continue; '
            'hb=$(cat "$w/heartbeat" 2>/dev/null | tr -s " \\n\\t" "___"); '
            's=$(cat "$w/slots" 2>/dev/null); st=$(cat "$w/started" 2>/dev/null); '
            'en=$(cat "$w/ended" 2>/dev/null); '
            'if [ -e "$w/exited" ]; then ex=1; r=$(head -c 200 "$w/exited" | tr "\\n\\t" "  "); '
            "else ex=0; r=; fi; "
            'printf "%s\\t%s\\t%s\\t%s\\t%s\\t%s\\t%s\\n" "$w" "${hb:-none}" "${s:-1}" '
            '"${st:-}" "${en:-}" "$ex" "$r"; done',
            machine,
        )
        workers = {}
        for line in out.splitlines():
            parts = line.split("\t")
            if len(parts) != 7:
                continue
            wid, beat, slots, started, ended, exited, reason = parts
            exited = exited == "1"
            silent = self._beats.silent_for(
                (entry.name, wid), "" if beat == "none" else beat
            )
            lived = None
            if started.isdigit():
                if ended.isdigit():
                    lived = int(ended) - int(started)
                elif beat.split("_", 1)[0].isdigit():
                    # a SIGKILLed worker writes no `ended`: its last
                    # heartbeat marks the end of its life, on its own clock
                    lived = int(beat.split("_", 1)[0]) - int(started)
            workers[wid] = _Worker(
                alive=not exited and silent <= self.dead_after,
                slots=int(slots) if slots.isdigit() else 1,
                exited=exited,
                reason=reason.strip(),
                lived=lived,
            )
        return workers

    def _drain_strangers(self, entry: _PilotEntry) -> None:
        """Drain live workers no tracked pilot owns (pilots the manager
        lost track of: an uncertain submission, a failed adoption): they
        finish their jobs and exit, so the entry never holds more than
        ``max_jobs`` nodes for long.
        """
        for wid, worker in entry.workers.items():
            if not worker.alive or wid in entry.pilots or wid in entry.orphans:
                continue
            self._call(entry, f"touch {self._q(entry, 'control/drain.' + wid)}")
            entry.orphans.add(wid)
            dlog.warning(
                f"pilots of entry '{entry.name}': worker {wid} belongs to no "
                "pilot this run tracks; it finishes its jobs and exits"
            )

    def _drain_now(self, entry: _PilotEntry, wid: str) -> None:
        """Ask worker ``wid`` to drain at once, best effort.  Ids are never
        reused, so the file does no harm once written; should the write
        fail, :meth:`_drain_strangers` asks again next round.  A connection
        opened here stays the entry's: several pilots are drained in a row
        (a startup that adopts none of them) and one connect is enough.
        """
        try:
            if entry.control is None:
                entry.control = self._control_machine(entry)
            self._call_on(
                entry.control, f"touch {self._q(entry, 'control/drain.' + wid)}"
            )
        except Exception:  # noqa: S110 - the stranger drain tries again
            pass

    def _submission(self, entry: _PilotEntry, pilot: _PilotJob):
        """The pilot's dpdispatcher submission; the same for the same pilot.

        The task command carries a short hash of the settings the workers
        of this round use (:meth:`_spec_hash`), so the submission hash
        changes with them and a pilot submitted with old settings is not
        adopted after a restart.
        """
        local_dir = os.path.join(entry.local_dir, pilot.id)
        task_dir = os.path.join(local_dir, pilot.id)
        os.makedirs(task_dir, exist_ok=True)
        with open(os.path.join(task_dir, WORKER_NAME), "w") as fp:
            fp.write(WORKER_SCRIPT)
        resources = dict(entry.resources)
        resources["group_size"] = 1
        task = Task(
            command=(
                f"env DPGEN_PILOT_SPEC={self._spec_hash(entry)} "
                f"bash {WORKER_NAME} {shlex.quote(entry.shared_dir)} {pilot.id}"
            ),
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

    def _spec_hash(self, entry: _PilotEntry) -> str:
        """Short hash of everything a worker reads but its own id: the
        settings that make an adopted pilot a different kind of pilot.
        The worker script itself is one of them: a pilot running an old
        version of it must not be adopted (it would keep its bugs).
        """
        spec = json.dumps(
            {
                "slots": entry.slots,
                "slot_env": entry.slot_env,
                "poll": self.poll,
                "head_timeout": int(self.head_timeout),
                "kill_grace": int(self.kill_grace),
                "worker": hashlib.sha1(WORKER_SCRIPT.encode("utf-8")).hexdigest()[:12],  # noqa: S324
            },
            sort_keys=True,
        )
        return hashlib.sha1(spec.encode("utf-8")).hexdigest()[:12]  # noqa: S324

    def _quick_end(self, entry: _PilotEntry, what: str) -> None:
        entry.quick_ends += 1
        # pilots from this number on come after the quick end: only one
        # of them may clear the count (see _PilotEntry.quick_mark)
        entry.quick_mark = entry.next
        if entry.quick_ends >= MAX_QUICK_ENDS and not entry.halted:
            entry.halt_count = entry.quick_ends
            with self._lock:
                entry.halted = True
            dlog.warning(
                f"pilots of entry '{entry.name}': {entry.quick_ends} pilots in a "
                f"row failed at once (last: {what}); no more pilots are "
                "submitted for it until `dpgen pilots resume`; check its machine "
                f"settings and the pilot folders under {entry.machine_dict.get('remote_root')}"
            )

    def _submit_pilot(self, entry: _PilotEntry) -> None:
        """Submit one new pilot.  A submission that fails is not retried
        under the same pilot: should it have reached the scheduler after
        all, its worker is a stranger and gets drained.
        """
        pilot = _PilotJob(id=f"p{entry.next:04d}")
        entry.next += 1
        try:
            pilot.machine = self._machine(
                entry, os.path.join(entry.local_dir, pilot.id)
            )
            pilot.submission = self._submission(entry, pilot)
            pilot.hash = pilot.submission.submission_hash
            entry.pilots[pilot.id] = pilot
            if self._stop.is_set():
                # dpgen is stopping while this submission was in flight:
                # nothing went to the scheduler and the write-ahead
                # record below would be skipped, so give the id back -
                # the record stop() writes must not fall behind an id
                # that was never used (a restart would reuse it)
                entry.pilots.pop(pilot.id, None)
                entry.next -= 1
                self._close(pilot.machine)
                return
            self._write_record()
            submission = pilot.submission
            submission.update_submission_state()
            submission.upload_jobs()
            submission.handle_unexpected_submission_state(continue_on_failure=True)
            submission.submission_to_json()
            job = submission.belonging_jobs[0]
            if not str(job.job_id):
                raise RuntimeError("the scheduler gave no job id")
        except Exception as e:
            entry.pilots.pop(pilot.id, None)
            self._drain_now(entry, pilot.id)
            self._close(pilot.machine)
            self._write_record()
            dlog.warning(
                f"pilots of entry '{entry.name}': pilot {pilot.id} could not be "
                f"submitted ({type(e).__name__}: {e})"
            )
            self._quick_end(entry, f"submission failed: {e}")
            return
        dlog.info(
            f"pilots of entry '{entry.name}': pilot {pilot.id} submitted as job {job.job_id}"
        )

    def _adopt(self, entry: _PilotEntry, record: dict) -> None:
        """Reattach a recorded pilot after a restart, or forget it (its
        worker, if it runs, is then a stranger and gets drained).
        """
        pilot = _PilotJob(id=record["id"], hash=record.get("hash", ""))
        try:
            pilot.machine = self._machine(
                entry, os.path.join(entry.local_dir, pilot.id)
            )
            pilot.submission = self._submission(entry, pilot)
            if pilot.submission.submission_hash != pilot.hash:
                dlog.warning(
                    f"pilots of entry '{entry.name}': pilot {pilot.id}'s settings "
                    "changed since it was submitted; it is not adopted and its "
                    "worker is drained"
                )
                self._drain_now(entry, pilot.id)
                self._close(pilot.machine)
                return
            pilot.submission.try_recover_from_json()
            pilot.submission.update_submission_state()
        except Exception as e:
            dlog.warning(
                f"pilots of entry '{entry.name}': pilot {pilot.id} could not be "
                f"reattached ({type(e).__name__}: {e}); its worker is drained"
            )
            self._drain_now(entry, pilot.id)
            self._close(pilot.machine)
            return
        if self._job_state(pilot) in (
            JobStatus.waiting,
            JobStatus.running,
            JobStatus.completing,
        ):
            entry.pilots[pilot.id] = pilot
            dlog.info(f"pilots of entry '{entry.name}': pilot {pilot.id} adopted")
        else:
            self._drain_now(entry, pilot.id)
            self._close(pilot.machine)

    @staticmethod
    def _job_state(pilot: _PilotJob):
        jobs = pilot.submission.belonging_jobs if pilot.submission else []
        return jobs[0].job_state if jobs else None

    def _check_pilot(self, entry: _PilotEntry, pilot: _PilotJob) -> None:
        pilot.submission.update_submission_state()
        state = self._job_state(pilot)
        worker = entry.workers.get(pilot.id)
        if state == JobStatus.waiting:
            return
        if state in (JobStatus.running, JobStatus.completing):
            now = time.monotonic()
            if pilot.seen_running is None:
                pilot.seen_running = now
            if worker is None and now - pilot.seen_running > self.start_timeout:
                # running for the scheduler, but no worker ever started
                self._end_stuck(entry, pilot, "its worker never started")
            elif worker is not None and not worker.alive and not worker.exited:
                # the worker went silent while its job runs (a hung node or
                # file system): replace it
                self._end_stuck(entry, pilot, "its worker went silent")
            return
        if state not in (JobStatus.finished, JobStatus.terminated, JobStatus.failed):
            # nothing certain (an `unknown` from a scheduler between states,
            # say): keep the pilot as it is and ask again next round
            return
        # the pilot's job ended
        reason = worker.reason if worker is not None and worker.exited else ""
        # JobStatus is an IntEnum: an f-string shows its number, not its name
        why = reason or state.name
        # "drained" is an end the manager asked for, whatever the entry's
        # state says now (it may have changed while the worker ended)
        expected = pilot.id in entry.retiring or reason == "drained"
        del entry.pilots[pilot.id]
        entry.retiring.discard(pilot.id)
        if expected:
            self._clean(pilot)
            dlog.info(f"pilots of entry '{entry.name}': pilot {pilot.id} ended ({why})")
            return
        # keep its folder (pilot.log) for a look; say where it is.  Whether
        # a new pilot follows is not said here: the end may halt the entry
        # (the warning of _quick_end), and a submission logs itself
        self._close(pilot.machine)
        dlog.warning(
            f"pilots of entry '{entry.name}': pilot {pilot.id} ended ({why}); "
            f"its folder, with pilot.log, is {self._remote_folder(pilot)}"
        )
        if worker is None or worker.lived is None or worker.lived < QUICK_END:
            self._quick_end(entry, f"pilot {pilot.id} ended ({why})")
        elif int(pilot.id[1:]) >= entry.quick_mark:
            entry.quick_ends = 0

    def _end_stuck(self, entry: _PilotEntry, pilot: _PilotJob, why: str) -> None:
        dlog.warning(
            f"pilots of entry '{entry.name}': pilot {pilot.id} is stopped: {why}; "
            f"its folder, with pilot.log, is {self._remote_folder(pilot)}"
        )
        if not self._kill_pilot(entry, pilot, clean=False):
            return
        worker = entry.workers.get(pilot.id)
        if worker is None or worker.lived is None or worker.lived < QUICK_END:
            self._quick_end(entry, f"pilot {pilot.id}: {why}")

    @staticmethod
    def _remote_folder(pilot: _PilotJob) -> str:
        try:
            return posixpath.join(
                pilot.machine.context.temp_remote_root,
                pilot.submission.submission_hash,
            )
        except Exception:
            return "(unknown)"

    def _clean(self, pilot: _PilotJob) -> None:
        try:
            pilot.submission.clean_jobs()
        except Exception:  # noqa: S110 - a leftover folder is harmless
            pass
        self._close(pilot.machine)

    def _kill_pilot(
        self,
        entry: _PilotEntry,
        pilot: _PilotJob,
        clean=True,
        on_failure: str = "trying again next round",
    ) -> bool:
        """Cancel the pilot's job.  It stays tracked when that fails, so
        it is neither forgotten nor replaced while it may hold a node.
        """
        job = pilot.submission.belonging_jobs[0]
        try:
            if str(job.job_id):
                pilot.machine.kill(job)
        except Exception as e:
            dlog.warning(
                f"pilots of entry '{entry.name}': could not stop pilot {pilot.id} "
                f"(job {job.job_id}): {e}; {on_failure}"
            )
            entry.retiring.add(pilot.id)
            return False
        entry.pilots.pop(pilot.id, None)
        entry.retiring.discard(pilot.id)
        entry.kept_drained.discard(pilot.id)
        if clean:
            self._clean(pilot)
        else:
            self._close(pilot.machine)
        return True

    def _kill_externally(self, entry: _PilotEntry, pilot: _PilotJob) -> bool:
        """Cancel a pilot's scheduler job through a machine of its own:
        the pilot's own connection may be held by a hung round.  A pilot
        with no job id has nothing the scheduler could still hold.
        """
        job_id = _pilot_job_id(pilot)
        if not job_id:
            return True
        machine = self._machine(
            entry,
            os.path.join(
                entry.local_dir, "stop", pilot.id + "-" + uuid.uuid4().hex[:8]
            ),
        )
        # never bound to a submission, so no folder of a still-running
        # round is moved around (the same rule as the control connection)
        if not getattr(machine.context, "remote_root", None):
            machine.context.remote_root = machine.context.temp_remote_root
        try:
            machine.kill(SimpleNamespace(job_id=job_id))
            return True
        except Exception as e:
            dlog.warning(
                f"pilots of entry '{entry.name}': could not stop pilot "
                f"{pilot.id} (job {job_id}) on a fresh connection: {e}"
            )
            return False
        finally:
            self._close(machine)

    def _finish_entry(self, entry: _PilotEntry, fresh: bool = False) -> None:
        """The run is over: stop every worker, cancel every pilot that ends
        up still queued or running, wait for the workers to exit, remove
        the shared folder.

        ``fresh``: the manager's thread may still be hung in a round of
        this very entry, possibly holding its connections, so only new
        connections are used and every tracked pilot's job is cancelled
        through one of its own.
        """
        if fresh or entry.control is None:
            control = self._control_machine(entry)
        else:
            control = entry.control
        self._call_on(
            control,
            f"mkdir -p {self._q(entry, 'control')} && touch {self._q(entry, 'control/stop')}",
        )
        failed = []  # (pilot id, job id) this stop could not cancel
        for pilot in list(entry.pilots.values()):
            entry.retiring.add(pilot.id)
            if fresh:
                if not self._kill_externally(entry, pilot):
                    failed.append((pilot.id, _pilot_job_id(pilot)))
                continue
            try:
                pilot.submission.update_submission_state()
            except Exception:  # noqa: S110 - judged as still queued below
                pass
            if self._job_state(pilot) == JobStatus.waiting:
                if not self._kill_pilot(entry, pilot):
                    failed.append((pilot.id, _pilot_job_id(pilot)))
        # running pilots: their workers stop their jobs (TERM, then KILL
        # after kill_grace) and exit within a round; their jobs then end
        deadline = time.monotonic() + self.kill_grace + 3 * self.poll + 30
        while time.monotonic() < deadline:
            workers = self._read_workers(entry, control)
            if not any(worker.alive for worker in workers.values()):
                break
            time.sleep(min(self.poll, 5))
        if not fresh:
            # the run is over: cancel every pilot that still holds a node,
            # in particular one whose worker never started, whose job would
            # go on running with nobody reading `control/stop`
            for pilot in list(entry.pilots.values()):
                try:
                    pilot.submission.update_submission_state()
                except Exception:  # noqa: S110 - the cancel below reports it
                    pass
                if self._job_state(pilot) in (JobStatus.waiting, JobStatus.running):
                    entry.retiring.add(pilot.id)
                    if not self._kill_pilot(entry, pilot):
                        failed.append((pilot.id, _pilot_job_id(pilot)))
        self._call(entry, f"rm -rf {shlex.quote(entry.shared_dir)}", control)
        if not fresh:
            for pilot in list(entry.pilots.values()):
                self._clean(pilot)
        entry.pilots.clear()
        self._close(control)
        entry.control = None
        with self._lock:
            entry.ready_slots = 0
            entry.last_round = time.monotonic()
        if failed and fresh:
            ids = ", ".join(job_id for _, job_id in failed if job_id)
            if ids:
                dlog.warning(
                    f"pilots of entry '{entry.name}': cancel these jobs by "
                    f"hand if they are still queued or running: {ids}"
                )
        dlog.info(f"pilots of entry '{entry.name}' stopped")
        if failed and not fresh:
            # everything else was cancelled and the folder is gone: name
            # them all together rather than quitting the loop at the
            # first failure (and leaving the rest of the entry's pilots
            # running on their nodes)
            names = ", ".join(
                f"{pid} (job {job_id})" if job_id else pid for pid, job_id in failed
            )
            raise RuntimeError(f"could not cancel pilot {names}")

    # ------------------------------------------------------------- record

    def _record_path(self) -> str:
        return os.path.join(self.local_root, RECORD_NAME)

    def _write_record(self, stopped: bool = False) -> None:
        if self._stop.is_set() and threading.current_thread() is self._thread:
            # a round that woke up inside the final stop must not make the
            # ended run look alive again
            return
        data = {
            "version": 2,
            "run_id": run_id(self.run_dir),
            "stopped": stopped,
            "entries": {
                entry.name: {
                    "next": entry.next,
                    "released": entry.released,
                    "halted": entry.halted,
                    "shared_dir": entry.shared_dir,
                    "pilots": [
                        {
                            "id": pilot.id,
                            "hash": pilot.hash,
                            "job_id": str(pilot.submission.belonging_jobs[0].job_id)
                            if pilot.submission and pilot.submission.belonging_jobs
                            else "",
                        }
                        for pilot in list(entry.pilots.values())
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
        stopped = data.get("stopped")
        if "run_id" in data and data["run_id"] != run_id(self.run_dir):
            # a `cp -r` of a live run folder: the record, and the pilots
            # it describes, belong to the run still working in the other
            # folder.  Its shared folder is not this run's to command:
            # touching it would stop live pilots, so the record is left
            # alone whole (numbering starts from 1, nothing is adopted)
            if not stopped:
                dlog.warning(
                    f"pilots: the record {path} was written by a run in "
                    "another folder (this one was copied or moved); its "
                    "pilots are left alone." + _foreign_record_jobs(data)
                )
            return
        version_ok = data.get("version") == 2
        if not version_ok and not stopped:
            dlog.warning(
                f"pilots: the record here is version {data.get('version')!r}, "
                "not 2; none of its pilots are adopted, and their workers are "
                "asked to stop"
            )
        for name, saved in data.get("entries", {}).items():
            entry = self.entries.get(name)
            if entry is None:
                records = saved.get("pilots", [])
                if records and not stopped:
                    ids = ", ".join(str(p.get("job_id") or "?") for p in records)
                    dlog.warning(
                        f"pilots of entry '{name}': it is no longer a pilot "
                        "entry of this run; cancel these jobs by hand if they "
                        f"still run: {ids} (shared folder "
                        f"{saved.get('shared_dir')})"
                    )
                continue
            # numbering goes on, so a pilot folder or worker id is never reused
            entry.next = int(saved.get("next", 1))
            if stopped:
                continue  # the last run ended normally: its pilots are gone
            saved_dir = saved.get("shared_dir")
            records = saved.get("pilots", [])
            if not version_ok:
                self._stop_saved_workers(
                    entry,
                    saved_dir,
                    records,
                    f"an older dpgen wrote it (version {data.get('version')!r})",
                )
                continue
            if saved_dir and saved_dir != entry.shared_dir:
                # the entry's machine changed under the run: those workers
                # watch the old folder; this run makes its own pilots
                self._stop_saved_workers(
                    entry,
                    saved_dir,
                    records,
                    "the entry's shared folder changed",
                )
                continue
            for record in records:
                self._adopt(entry, record)
            # more pilots adopted than max_jobs: drain the queued (waiting)
            # ones first, then the newest, and keep the running ones
            extra = len(entry.pilots) - entry.max_jobs
            if extra > 0:
                states = {
                    pid: self._job_state(pilot) for pid, pilot in entry.pilots.items()
                }
                waiting = sorted(
                    (
                        pid
                        for pid in entry.pilots
                        if states.get(pid) == JobStatus.waiting
                    ),
                    key=lambda pid: int(pid[1:]),
                )
                rest = sorted(
                    (
                        pid
                        for pid in entry.pilots
                        if states.get(pid) != JobStatus.waiting
                    ),
                    key=lambda pid: int(pid[1:]),
                    reverse=True,
                )
                for pid in (waiting + rest)[:extra]:
                    entry.retiring.add(pid)
                    dlog.info(
                        f"pilots of entry '{name}': pilot {pid} is more than "
                        f"max_jobs {entry.max_jobs}; it finishes its jobs and exits"
                    )

    def _stop_saved_workers(
        self, entry: _PilotEntry, saved_dir: str | None, records: list, why: str
    ) -> None:
        """Ask the workers of a record this run does not adopt to stop:
        they honour `control/stop.<id>` in the folder the record names,
        which is not necessarily the folder this run uses.
        """
        if not records:
            return
        if not saved_dir:
            dlog.warning(
                f"pilots of entry '{entry.name}': {why}; stop their workers "
                "by hand if they run"
            )
            return
        ids = ", ".join(str(record["id"]) for record in records)
        files = " ".join(
            shlex.quote(posixpath.join(saved_dir, "control", f"stop.{r['id']}"))
            for r in records
        )
        control = entry.control
        own = control is None
        try:
            if own:
                control = self._control_machine(entry)
            # the command says whether it found the folder: the entry's
            # machine may have changed, and then no worker is told
            out = self._call_on(
                control,
                f"if [ -d {shlex.quote(saved_dir)} ]; then mkdir -p "
                f"{shlex.quote(posixpath.join(saved_dir, 'control'))} && "
                f"touch {files} && echo found; else echo missing; fi",
            )
        except Exception as e:
            dlog.warning(
                f"pilots of entry '{entry.name}': could not command the "
                f"workers in {saved_dir} ({type(e).__name__}: {e}); stop "
                "those pilots by hand if they run"
            )
        else:
            if "found" in out:
                dlog.warning(
                    f"pilots of entry '{entry.name}': {why}; pilot {ids} is "
                    f"not adopted and its worker is asked to stop in {saved_dir}"
                )
            else:
                jobs = ", ".join(str(record.get("job_id") or "?") for record in records)
                dlog.warning(
                    f"pilots of entry '{entry.name}': {why}; pilot {ids} is "
                    f"not adopted and {saved_dir} is not on this entry's "
                    f"machine; cancel these jobs by hand if they still "
                    f"run: {jobs}"
                )
        finally:
            if own and control is not None:
                self._close(control)

    def _retire_extras(self, entry: _PilotEntry) -> None:
        for pid in sorted(entry.retiring):
            pilot = entry.pilots.get(pid)
            if pilot is None:
                continue
            # a pilot that still waits in the queue holds no node, yet
            # counts toward max_jobs and blocks the replacement of one
            # that ended: cancel it (one whose cancel failed on release
            # is retried here, as its network may be back)
            try:
                pilot.submission.update_submission_state()
            except Exception:  # noqa: S110 - judged as still queued below
                pass
            if self._job_state(pilot) == JobStatus.waiting and not self._kill_pilot(
                entry,
                pilot,
                on_failure="it stays retiring, the cancel is tried again next round",
            ):
                entry.kept_drained.add(pid)
            if pid in entry.pilots:  # the cancel did not take: drain the worker
                self._call(entry, f"touch {self._q(entry, 'control/drain.' + pid)}")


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
    """`dpgen pilots release|resume`: leave the request for the manager.

    A resume also undoes a halt (pilots that kept failing at once).
    """
    folder = requests_dir(run_dir)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, entry_name + ".release")
    if release:
        with open(path, "w") as fp:
            fp.write("release\n")
        return path
    if os.path.exists(path):
        os.remove(path)
    resume = os.path.join(folder, entry_name + ".resume")
    with open(resume, "w") as fp:
        fp.write("resume\n")
    return resume
