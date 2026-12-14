"""Tests for the pilot manager fixes of packet P11b (third review).

Everything runs locally, as in test_pilot.py, and the helpers come from
there (and from test_pilot_v3_manager.py).  The reproductions of the
review (reviews/v2-review3/manager/repro_r3.py) are turned around here:
each test asserts the behaviour the fix establishes, so every one of
them fails on the code before its fix.
"""

import json
import logging
import os
import shlex
import shutil
import signal
import subprocess
import threading
import time
import types
import unittest
from pathlib import Path

from dpdispatcher.utils.job_status import JobStatus

import dpgen  # noqa: F401 - registers the Pilot batch type
from dpgen.dispatcher import pilot as pilot_module
from dpgen.dispatcher.pilot import PilotManager, request_release, run_id, shared_dir

from . import test_pilot as tp
from .test_pilot import HEARTBEAT, POLL, ManagerTestBase, _alive, wait_for
from .test_pilot_v3_manager import worker_pids


def setUpModule():
    tp.setUpModule()


def tearDownModule():
    tp.tearDownModule()


def failing_after_first(real):
    """Machine loader whose pilots other than p0001 cannot be submitted."""

    class Loader:
        @staticmethod
        def load_from_dict(machine_dict):
            machine = real.load_from_dict(machine_dict)
            if not str(machine_dict.get("local_root", "")).endswith("p0001"):

                def refuse(job):
                    raise RuntimeError("qsub: Maximum number of jobs already in queue")

                machine.do_submit = refuse
            return machine

    return Loader


def failing_for(real, ids):
    """Machine loader whose pilots with one of these ids cannot be
    submitted; every other pilot is submitted normally.
    """

    class Loader:
        @staticmethod
        def load_from_dict(machine_dict):
            machine = real.load_from_dict(machine_dict)
            if any(str(machine_dict.get("local_root", "")).endswith(i) for i in ids):

                def refuse(job):
                    raise RuntimeError("qsub: Maximum number of jobs already in queue")

                machine.do_submit = refuse
            return machine

    return Loader


def worker_ids(shared):
    """The worker ids of the worker processes running on a shared folder."""
    out = subprocess.run(
        ["ps", "-eo", "pid,args"], capture_output=True, text=True
    ).stdout
    ids = set()
    for line in out.splitlines():
        _, _, args = line.strip().partition(" ")
        if "pilot_worker.sh" in args and str(shared) in args:
            ids.add(args.rsplit(None, 1)[-1])
    return ids


class TestPrepareCommands(ManagerTestBase):
    """Item 8: the commands _prepare sends during a start carry no raw
    newline (a csh/tcsh login shell cannot carry one), and the settings
    files read back exactly as before.
    """

    def test_no_start_command_carries_a_newline(self):
        recorded = []
        real = PilotManager._call_on

        def record(machine, command):
            recorded.append(command)
            return real(machine, command)

        PilotManager._call_on = staticmethod(record)
        try:
            manager = self.manager(
                [
                    self.entry(
                        "a",
                        pilot={
                            "slots": 2,
                            "slot_env": [{"SLOT_GPU": "0,1"}, {"SLOT_GPU": "2,3"}],
                        },
                    )
                ]
            )
            self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 2))
        finally:
            PilotManager._call_on = staticmethod(real)
        self.assertTrue(recorded)
        for command in recorded:
            self.assertNotIn("\n", command, command)
        # and the files are the very contents as before
        d = self.d("a")
        self.assertEqual(
            (d / "config").read_text(),
            f"SLOTS=2\nPOLL={manager.poll}\n"
            f"HEAD_TIMEOUT={int(manager.head_timeout)}\n"
            f"KILL_GRACE={int(manager.kill_grace)}\n",
        )
        self.assertEqual(
            (d / "slot_env" / "0").read_text(), "SLOT_GPU=" + shlex.quote("0,1") + "\n"
        )
        self.assertEqual(
            (d / "slot_env" / "1").read_text(), "SLOT_GPU=" + shlex.quote("2,3") + "\n"
        )
        # the worker still reads them: its heartbeats show the slots
        self.assertTrue(wait_for(lambda: (d / "workers" / "p0001").is_dir()))


class TestSmallFixes(ManagerTestBase):
    """Item 12: the halt message keeps its number; the startup drains
    share one connection; a saved folder that is gone is reported as
    gone, with the job ids.
    """

    def test_the_halt_message_keeps_its_number(self):
        """(a) quick ends may be reset after the halt; the message must
        say what it halted at, not `after 0 pilots`.
        """
        manager = self.manager([self.entry("a")])
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 1))
        entry = manager.entries["a"]
        for _ in range(3):
            manager._quick_end(entry, "a quick end")
        self.assertTrue(entry.halted)
        self.assertIn("halted after 3", manager.describe("a"))
        entry.quick_ends = 0  # as any later reset of the count would
        self.assertIn("halted after 3", manager.describe("a"))

    def test_the_startup_drains_share_one_control_connection(self):
        """(b) draining several adopted pilots must not open one
        connection per pilot.
        """
        first = self.manager([self.entry("a", max_jobs=2)])
        self.assertTrue(wait_for(lambda: first.ready_slots("a") == 2))
        first.stop(final=False)
        record = self.record()
        for pilot in record["entries"]["a"]["pilots"]:
            pilot["hash"] = "h"  # as after a settings change: none is adopted
        (self.run_dir / "pilots" / "pilots.json").write_text(json.dumps(record))
        opens = []
        real_cm = PilotManager._control_machine
        second = PilotManager(
            self.run_dir,
            self.pool([self.entry("a", max_jobs=2)]),
            poll=POLL,
            dead_after=5,
            kill_grace=2,
            start_timeout=600,
            stop_timeout=10,
        )
        try:
            PilotManager._control_machine = lambda self_, entry: (
                opens.append(entry.name),
                real_cm(self_, entry),
            )[1]
            second._load_record()  # adopts, finds the settings changed, drains
        finally:
            PilotManager._control_machine = real_cm
        self.assertEqual(len(opens), 1)
        d = self.d("a")
        self.assertTrue((d / "control" / "drain.p0001").exists())
        self.assertTrue((d / "control" / "drain.p0002").exists())
        second.start()
        self.managers.append(second)
        for worker in ("p0001", "p0002"):
            exited = d / "workers" / worker / "exited"
            self.assertTrue(wait_for(exited.exists, timeout=20))

    def test_a_saved_folder_that_is_not_there_says_so(self):
        """(c) the guard `[ -d <folder> ]` found no folder: the warning
        must not say the workers were asked to stop; the record's job
        ids are what to cancel by hand.
        """
        record = {
            "version": 2,
            "run_id": run_id(self.run_dir),
            "stopped": False,
            "entries": {
                "a": {
                    "next": 3,
                    "released": False,
                    "halted": False,
                    "shared_dir": str(self.root / "remote_elsewhere"),
                    "pilots": [
                        {"id": "p0001", "hash": "h", "job_id": "4242"},
                        {"id": "p0002", "hash": "h", "job_id": "4243"},
                    ],
                }
            },
        }
        (self.run_dir / "pilots").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "pilots" / "pilots.json").write_text(json.dumps(record))
        previous = logging.root.manager.disable
        logging.disable(logging.NOTSET)
        try:
            with self.assertLogs("dpgen", level="WARNING") as logs:
                manager = PilotManager(
                    self.run_dir,
                    self.pool([self.entry("a")]),
                    poll=POLL,
                    dead_after=5,
                    kill_grace=2,
                    start_timeout=600,
                    stop_timeout=10,
                )
                manager.start()
                self.managers.append(manager)
                time.sleep(3 * HEARTBEAT)
        finally:
            logging.disable(previous)
        joined = "\n".join(logs.output)
        self.assertNotIn("asked to stop", joined)
        self.assertIn("not on this entry's machine", joined)
        self.assertIn("4242", joined)
        self.assertIn("4243", joined)


class TestSlotEnvMoment(ManagerTestBase):
    """Item 11: _prepare must never leave a moment in which the slot
    settings files do not exist.
    """

    def test_prepare_replaces_slot_env_without_removing_it(self):
        manager = self.manager(
            [
                self.entry(
                    "a",
                    pilot={
                        "slots": 2,
                        "slot_env": [{"SLOT_GPU": "0,1"}, {"SLOT_GPU": "2,3"}],
                    },
                )
            ]
        )
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 2))
        d = self.d("a")
        (d / "slot_env" / "5").write_text("SLOT_GPU=stale\n")
        recorded = []
        real = PilotManager._call_on

        def record(machine, command):
            recorded.append(command)
            return real(machine, command)

        PilotManager._call_on = staticmethod(record)
        try:
            manager._prepare(manager.entries["a"])  # the re-prepare of a restore
        finally:
            PilotManager._call_on = staticmethod(real)
        # no command removes the live files (not even for a moment)
        for command in recorded:
            for part in command.split(" && "):
                if part.startswith("rm -f"):
                    self.assertNotIn("/slot_env/", part)
        self.assertEqual(
            (d / "slot_env" / "0").read_text(),
            "SLOT_GPU=" + shlex.quote("0,1") + "\n",
        )
        self.assertEqual(
            (d / "slot_env" / "1").read_text(),
            "SLOT_GPU=" + shlex.quote("2,3") + "\n",
        )
        self.assertFalse((d / "slot_env" / "5").exists())


class TestWorkerScriptInSettings(ManagerTestBase):
    """Item 10: a changed worker script is a changed setting: pilots
    running the old one must not be adopted.
    """

    def test_a_changed_worker_script_is_not_adopted(self):
        first = self.manager([self.entry("a")])
        self.assertTrue(wait_for(lambda: first.ready_slots("a") == 1))
        first.stop(final=False)  # the pilot keeps running
        d = self.d("a")
        real = pilot_module.WORKER_SCRIPT
        pilot_module.WORKER_SCRIPT = real + "\n# a changed worker\n"
        try:
            previous = logging.root.manager.disable
            logging.disable(logging.NOTSET)
            try:
                with self.assertLogs("dpgen", level="WARNING") as logs:
                    second = self.manager([self.entry("a")])
                    self.assertTrue(
                        wait_for(lambda: "p0001" not in second.entries["a"].pilots)
                    )
                    self.assertTrue(
                        wait_for(lambda: (d / "control" / "drain.p0001").exists())
                    )
            finally:
                logging.disable(previous)
            self.assertIn("settings changed", "\n".join(logs.output))
            # the old worker ends and the new pilot takes over
            exited = d / "workers" / "p0001" / "exited"
            self.assertTrue(wait_for(exited.exists, timeout=20))
            self.assertTrue(wait_for(lambda: second.ready_slots("a") == 1, timeout=20))
        finally:
            pilot_module.WORKER_SCRIPT = real


class TestRetiringQueuedPilots(ManagerTestBase):
    """Item 9: a retiring pilot that only waits in the queue holds no
    node, so it must be cancelled instead of blocking replacements.
    """

    def state(self, entry, pid):
        entry.pilots[pid].submission.update_submission_state()
        return PilotManager._job_state(entry.pilots[pid])

    def test_a_queued_retiring_pilot_is_cancelled(self):
        """(a) the retirement half of the rule."""
        manager = self.manager([self.entry("a")])
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 1))
        entry = manager.entries["a"]
        killed = []
        pilot = entry.pilots["p0001"]
        real_kill = pilot.machine.kill
        pilot.machine.kill = lambda job: (
            killed.append(str(job.job_id)),
            real_kill(job),
        )[1]
        real_state = PilotManager._job_state
        PilotManager._job_state = staticmethod(
            lambda p: JobStatus.waiting if p.id == "p0001" else real_state(p)
        )
        try:
            entry.retiring.add("p0001")
            self.assertTrue(wait_for(lambda: bool(killed), timeout=2 * HEARTBEAT + 0.5))
            self.assertNotIn("p0001", entry.retiring)
            self.assertNotIn("p0001", entry.pilots)
            # it does not come back
            time.sleep(3 * HEARTBEAT)
            self.assertNotIn("p0001", entry.pilots)
            self.assertNotIn("p0001", entry.retiring)
        finally:
            PilotManager._job_state = staticmethod(real_state)

    def test_resume_undoes_a_failed_release_cancel(self):
        """(b) the resume half of the rule: a release whose cancel failed
        put the pilot in `retiring` and drained its worker; a resume must
        give the pilot back to work.
        """
        manager = self.manager([self.entry("a")])
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 1))
        entry = manager.entries["a"]
        hold = self.root / "jobs" / "hold"
        hold.mkdir(parents=True)
        (hold / "run.sh").write_text("#!/bin/bash\nexec sleep 12\n")
        (self.d("a") / "inbox" / "hold").write_text(f"{hold}\nrun.sh\n")
        running = self.d("a") / "running"
        self.assertTrue(
            wait_for(lambda: list(running.glob("hold.*")))
        )  # a worker holds it
        real_state = PilotManager._job_state
        PilotManager._job_state = staticmethod(
            lambda p: JobStatus.waiting if p.id == "p0001" else real_state(p)
        )
        real_kill = entry.pilots["p0001"].machine.kill
        entry.pilots["p0001"].machine.kill = lambda job: (_ for _ in ()).throw(
            RuntimeError("ssh: connection reset")
        )
        try:
            request_release(self.run_dir, "a", True)
            self.assertTrue(wait_for(lambda: entry.retiring == {"p0001"}))
            d = self.d("a")
            self.assertTrue(wait_for(lambda: (d / "control" / "drain.p0001").exists()))
            self.assertEqual(manager.ready_slots("a"), 0)  # retiring holds it back
            request_release(self.run_dir, "a", False)
            self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 1))
            self.assertNotIn("p0001", entry.retiring)
            self.assertIn("p0001", entry.pilots)
            self.assertFalse((d / "control" / "drain.p0001").exists())
            # it really works again: a job of it finishes
            job = self.root / "jobs" / "again"
            job.mkdir(parents=True)
            (job / "run.sh").write_text("#!/bin/bash\nexit 0\n")
            (d / "inbox" / "again").write_text(f"{job}\nrun.sh\n")
            self.assertTrue(wait_for(lambda: (d / "done" / "again").exists()))
        finally:
            entry.pilots["p0001"].machine.kill = real_kill
            PilotManager._job_state = staticmethod(real_state)


class TestStaleReadySlots(ManagerTestBase):
    """Item 7: when the manager stops finishing its rounds, the pool
    must see no ready slots (integration s5).
    """

    def test_a_hung_round_stops_the_ready_slots(self):
        manager = PilotManager(
            self.run_dir,
            self.pool([self.entry("a")]),
            poll=POLL,
            dead_after=5,
            kill_grace=2,
            start_timeout=600,
            stop_timeout=10,
            stale_after=1.0,
        )
        manager.start()
        self.managers.append(manager)
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 1))
        release = threading.Event()
        gate = threading.Event()
        real = manager._read_workers

        def blocked(entry, machine=None):
            if gate.is_set():
                gate.clear()
                release.wait()  # the round hangs mid-file-system
            return real(entry, machine)

        manager._read_workers = blocked
        gate.set()
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 0, timeout=2.0))
        self.assertIn("has not finished a round", manager.describe("a"))
        release.set()
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 1, timeout=5.0))


class TestFinalStopVsCancelsAndHangs(ManagerTestBase):
    """Item 6: the final stop cancels everything it can, and a hung
    round cannot undo it.
    """

    def test_a_failed_cancel_does_not_abort_the_other_pilots(self):
        """R5CancelAborts turned around: one pilot whose qdel fails must
        not keep the others from being cancelled, and the cleanup must
        still happen.
        """
        manager = self.manager(
            [self.entry("a", max_jobs=2, prepend=["exec sleep 120"])],
            start_timeout=600,
        )
        entry = manager.entries["a"]
        self.assertTrue(
            wait_for(
                lambda: (
                    len(entry.pilots) == 2
                    and all(
                        PilotManager._job_state(p) == JobStatus.running
                        for p in entry.pilots.values()
                    )
                )
            )
        )
        pids = {
            pid: int(p.submission.belonging_jobs[0].job_id)
            for pid, p in entry.pilots.items()
        }

        def refuse(job):
            raise RuntimeError("ssh: connection reset")

        entry.pilots["p0001"].machine.kill = refuse
        try:
            manager.stop(final=True)
            self.assertTrue(
                wait_for(lambda: not _alive(pids["p0002"]), timeout=10),
                "the other pilot was not cancelled",
            )
            self.assertFalse(self.d("a").exists())  # cleanup happened
            self.assertFalse(self.record()["stopped"])  # but not clean
        finally:
            for pid in pids.values():
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    def hang_connect(self, manager):
        """Make the manager's next round hang 4 s inside the control
        connection; returns (hang_flag, entered_event).
        """
        real = PilotManager._control_machine
        hang = threading.Event()
        entered = threading.Event()

        def slow(self_, entry):
            if hang.is_set() and threading.current_thread() is self_._thread:
                hang.clear()
                entered.set()
                time.sleep(4)
            return real(self_, entry)

        manager._control_machine = types.MethodType(slow, manager)
        return hang, entered

    def test_a_round_hung_in_the_connect_keeps_the_folder_removed(self):
        """R6HungConnectRecreates turned around: a round that wakes up
        after the final stop must not re-create the removed folder.
        """
        manager = self.manager([self.entry("a")], stop_timeout=0.5)
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 1))
        hang, entered = self.hang_connect(manager)
        entry = manager.entries["a"]
        hang.set()
        entry.control = None  # as after a failed round
        entry.prepared = False  # as for an entry whose first round failed
        self.assertTrue(entered.wait(5))
        manager.stop(final=True)
        self.assertFalse(self.d("a").exists())
        time.sleep(5)  # the hung round wakes up in here
        self.assertFalse(self.d("a").exists())
        self.assertTrue(self.record()["stopped"])

    def test_the_stop_of_a_hung_round_cancels_on_connections_of_its_own(self):
        """(c): with the round hung the tracked machines may be held, so
        every pilot's job is cancelled through a new machine; only the
        ones that fail are named for cancelling by hand.
        """
        manager = self.manager(
            [self.entry("a", prepend=["exec sleep 120"])],
            stop_timeout=0.5,
            start_timeout=600,
        )
        entry = manager.entries["a"]
        self.assertTrue(
            wait_for(
                lambda: (
                    entry.pilots
                    and PilotManager._job_state(entry.pilots["p0001"])
                    == JobStatus.running
                )
            )
        )
        job_pid = int(entry.pilots["p0001"].submission.belonging_jobs[0].job_id)
        hang, entered = self.hang_connect(manager)
        hang.set()
        entry.control = None
        self.assertTrue(entered.wait(5))
        entry.pilots["p0001"].machine.kill = lambda job: (_ for _ in ()).throw(
            RuntimeError("connection held")
        )
        try:
            manager.stop(final=True)
            self.assertTrue(
                wait_for(lambda: not _alive(job_pid), timeout=10),
                "the pilot's job was not cancelled on the new connection",
            )
        finally:
            try:
                os.kill(job_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def test_only_the_entry_of_the_hung_round_is_treated_as_hung(self):
        """(d): entries the round is not sitting in keep the normal
        final stop (their pilots are cancelled, not named for hand).
        Entry a's pilot has no worker, so stopping it needs a cancel.
        """
        manager = self.manager(
            [self.entry("a", prepend=["exec sleep 120"]), self.entry("b")],
            stop_timeout=0.5,
            start_timeout=600,
        )
        self.assertTrue(wait_for(lambda: manager.entries["a"].pilots))
        self.assertTrue(wait_for(lambda: manager.ready_slots("b") == 1))
        real_tick = manager._tick_entry
        entered = threading.Event()

        def hang_on_b(entry):
            if entry.name == "b" and not entered.is_set():
                entered.set()
                time.sleep(4)
            return real_tick(entry)

        manager._tick_entry = hang_on_b
        killed = []
        pilot_a = manager.entries["a"].pilots["p0001"]
        real_kill = pilot_a.machine.kill
        pilot_a.machine.kill = lambda job: (
            killed.append(str(job.job_id)),
            real_kill(job),
        )[1]
        self.assertTrue(entered.wait(10))
        previous = logging.root.manager.disable
        logging.disable(logging.NOTSET)
        try:
            with self.assertLogs("dpgen", level="WARNING") as logs:
                manager.stop(final=True)
        finally:
            logging.disable(previous)
        joined = "\n".join(logs.output)
        self.assertTrue(killed, "entry 'a' was not stopped through its own machine")
        self.assertNotIn("pilots of entry 'a': cancel these jobs by hand", joined)
        self.assertFalse(self.d("a").exists())
        self.assertFalse(self.d("b").exists())


class TestStopDuringSubmit(ManagerTestBase):
    """Item 5: a stop (Ctrl-C) while a pilot submission is in flight must
    not leave a record whose numbering reuses that pilot's id.
    """

    def test_a_stop_during_a_submission_never_reuses_its_id(self):
        """R4StopDuringSubmit turned around."""
        manager = self.manager([self.entry("a")])
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 1))
        real = PilotManager._machine
        entered = threading.Event()

        def slow(self_, entry, local_dir=None):
            if local_dir and local_dir.endswith("p0002"):
                entered.set()
                time.sleep(1.5)  # an SSH connect
                # this job waits in the queue a while before it starts
                entry.resources["prepend_script"] = ["sleep 5"]
            return real(self_, entry, local_dir)

        manager._machine = types.MethodType(slow, manager)
        seen = set()
        watching = threading.Event()

        def watch():
            while not watching.is_set():
                seen.update(worker_ids(self.d("a")))
                time.sleep(0.05)

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        (self.d("a") / "control" / "stop.p0001").touch()  # p0001 ends
        self.assertTrue(entered.wait(10))
        manager.stop(final=False)  # Ctrl-C / error in the main loop
        time.sleep(7)  # the hung round wakes and ends itself in here
        watching.set()
        watcher.join(5)
        self.assertTrue(seen, "no worker ever ran")
        highest = max(int(wid[1:]) for wid in seen)
        self.assertGreater(self.record()["entries"]["a"]["next"], highest)
        # a restart submits only ids the first run never used
        self.assertNotIn("p0002", seen)
        second = self.manager([self.entry("a")])
        self.assertTrue(wait_for(lambda: second.ready_slots("a") == 1))
        time.sleep(2)
        self.assertEqual(len(worker_pids(self.d("a"), "p0002")), 1)


class TestCopiedRunFolder(ManagerTestBase):
    """Item 4: a record whose run_id is another folder's (this run folder
    was copied) belongs to a live run elsewhere and is left alone.
    """

    def test_a_copied_run_folder_leaves_the_original_run_alone(self):
        """R1CopiedRun turned around: the copy must neither command the
        original's workers nor adopt from its record.
        """
        first = self.manager([self.entry("a")])
        self.assertTrue(wait_for(lambda: first.ready_slots("a") == 1))
        saved_job_id = self.record()["entries"]["a"]["pilots"][0]["job_id"]
        run2 = self.root / "run_copy"
        (run2 / "pilots").mkdir(parents=True)
        shutil.copy(self.run_dir / "pilots" / "pilots.json", run2 / "pilots")
        previous = logging.root.manager.disable
        logging.disable(logging.NOTSET)
        try:
            with self.assertLogs("dpgen", level="WARNING") as logs:
                second = PilotManager(
                    run2,
                    self.pool([self.entry("a")]),
                    poll=POLL,
                    dead_after=5,
                    kill_grace=2,
                    start_timeout=600,
                    stop_timeout=10,
                )
                second.start()
                self.managers.append(second)
                time.sleep(5 * HEARTBEAT)
        finally:
            logging.disable(previous)
        joined = "\n".join(logs.output)
        self.assertIn("was written by a run in another folder", joined)
        self.assertIn(saved_job_id, joined)  # named for cancelling by hand
        # the live run keeps its worker: nothing was written to its folder
        self.assertFalse((self.d("a") / "control" / "stop.p0001").exists())
        self.assertFalse((self.d("a") / "workers" / "p0001" / "exited").exists())
        # and the copy runs its own pilot in its own shared folder
        d2 = Path(shared_dir(str(self.root / "remote_a"), run2, "a"))
        self.assertTrue(
            wait_for(lambda: (d2 / "workers" / "p0001" / "heartbeat").exists())
        )


class TestQuickEndCounting(ManagerTestBase):
    """Item 3: only a pilot submitted after the last quick end clears
    the quick-end count.
    """

    def test_failing_submissions_halt_next_to_a_healthy_pilot(self):
        """R3NeverHalts turned around: one healthy long-lived pilot must
        not wash the count clean for ever while every submission after
        it fails.
        """
        saved = pilot_module.QUICK_END
        pilot_module.QUICK_END = 1
        real = pilot_module.Machine
        pilot_module.Machine = failing_after_first(real)
        try:
            # p0001 alone first; once it has lived past QUICK_END a second
            # slot opens (as when a second pilot hits its walltime) and
            # every replacement fails
            manager = self.manager([self.entry("a", max_jobs=1)])
            self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 1))
            time.sleep(2)
            manager.entries["a"].max_jobs = 2
            self.assertTrue(wait_for(lambda: manager.entries["a"].halted, timeout=15))
            n = manager.entries["a"].next
            time.sleep(5 * HEARTBEAT)
            self.assertEqual(manager.entries["a"].next, n)  # it really stopped
        finally:
            pilot_module.Machine = real
            pilot_module.QUICK_END = saved

    def test_a_pilot_after_the_last_quick_end_clears_the_count(self):
        """Two submissions fail; the pilot submitted after them lives on,
        and that is what ends the row of quick ends.
        """
        saved = pilot_module.QUICK_END
        pilot_module.QUICK_END = 1
        real = pilot_module.Machine
        pilot_module.Machine = failing_for(real, ("p0001", "p0002"))
        try:
            manager = self.manager([self.entry("a", max_jobs=1)])
            self.assertTrue(
                wait_for(lambda: manager.entries["a"].quick_ends >= 2, timeout=15)
            )
            self.assertFalse(manager.entries["a"].halted)
            self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 1, timeout=15))
            self.assertTrue(
                wait_for(lambda: manager.entries["a"].quick_ends == 0, timeout=15)
            )
            self.assertFalse(manager.entries["a"].halted)
        finally:
            pilot_module.Machine = real
            pilot_module.QUICK_END = saved


class TestPilotEndMessages(ManagerTestBase):
    """Found in the real test on a Torque cluster: a pilot whose job
    ended before its worker started was logged as `ended (4)`, and the
    end that halted the entry still promised `a new one replaces it`.
    """

    def test_an_early_end_names_the_state_and_promises_nothing(self):
        previous = logging.root.manager.disable
        logging.disable(logging.NOTSET)
        try:
            with self.assertLogs("dpgen", level="WARNING") as logs:
                manager = self.manager([self.entry("a", prepend=["exit 1"])])
                self.assertTrue(
                    wait_for(lambda: manager.entries["a"].halted, timeout=30)
                )
        finally:
            logging.disable(previous)
        ends = [m for m in logs.output if " ended (" in m and "folder" in m]
        self.assertGreaterEqual(len(ends), 3, logs.output)
        for message in ends:
            self.assertNotRegex(message, r"ended \(\d+\)")
            self.assertNotIn("replaces it", message)
        names = {s.name for s in JobStatus}
        self.assertTrue(
            any(f"ended ({n})" in m for m in ends for n in names), logs.output
        )


class TestHaltedEntryKeepsPilots(ManagerTestBase):
    """Item 2: a halt no longer drains healthy pilots; only an entry
    whose workers are all gone drains, like a release does.
    """

    def test_halted_with_a_busy_worker_keeps_working(self):
        """R2HaltedBusy turned around: the halt came from failing
        submissions next to one healthy pilot; that pilot must keep
        working, not drain and bounce back every batch the pool sends.
        """
        d = self.d("a")
        (d / "inbox").mkdir(parents=True)
        busy = self.root / "jobs" / "long"
        busy.mkdir(parents=True)
        (busy / "run.sh").write_text("#!/bin/bash\nsleep 3\n")
        (d / "inbox" / "long").write_text(f"{busy}\nrun.sh\n")
        free = self.root / "jobs" / "later"
        free.mkdir(parents=True)
        (free / "run.sh").write_text("#!/bin/bash\nexit 0\n")
        real = pilot_module.Machine
        pilot_module.Machine = failing_after_first(real)
        try:
            manager = self.manager([self.entry("a", max_jobs=2)])
            self.assertTrue(wait_for(lambda: manager.entries["a"].halted, timeout=15))
        finally:
            pilot_module.Machine = real
        self.assertFalse((d / "control" / "drain").exists())
        self.assertEqual(manager.ready_slots("a"), 1)
        # the halt stands, but nothing drains for five heartbeats, and
        # the worker still takes and finishes a job of the halted entry
        (d / "inbox" / "later").write_text(f"{free}\nrun.sh\n")
        started = time.time()
        while time.time() - started < 5 * HEARTBEAT:
            self.assertFalse((d / "control" / "drain").exists())
            self.assertEqual(manager.ready_slots("a"), 1)
            time.sleep(HEARTBEAT / 2)
        self.assertTrue(wait_for(lambda: (d / "done" / "later").exists()))
        self.assertIn("keep working", manager.describe("a"))

    def test_halted_without_an_alive_worker_drains_and_cancels(self):
        """The drained half of the rule: no worker alive -> the inbox
        jobs come back (control/drain), ready slots are 0, and a pilot
        still waiting in the queue is cancelled.
        """
        manager = self.manager([self.entry("a")])
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 1))
        d = self.d("a")
        pilot = manager.entries["a"].pilots["p0001"]
        killed = []
        real_kill = pilot.machine.kill
        pilot.machine.kill = lambda job: (
            killed.append(str(job.job_id)),
            real_kill(job),
        )[1]
        real_state = PilotManager._job_state
        PilotManager._job_state = staticmethod(
            lambda p: JobStatus.waiting if p.id == "p0001" else real_state(p)
        )
        manager._read_workers = lambda entry, machine=None: {}  # none alive
        try:
            manager.entries["a"].halted = True
            self.assertTrue(wait_for(lambda: (d / "control" / "drain").exists()))
            self.assertEqual(manager.ready_slots("a"), 0)
            self.assertTrue(wait_for(lambda: bool(killed)))
            time.sleep(3 * HEARTBEAT)
            self.assertTrue((d / "control" / "drain").exists())  # stays drained
        finally:
            PilotManager._job_state = staticmethod(real_state)
            del manager._read_workers


class TestDropAndRestore(ManagerTestBase):
    """Item 1: a dropped entry's pilots are stopped at once, and a
    restore starts them again.
    """

    def test_drop_stops_the_entry_and_its_pilots(self):
        manager = self.manager([self.entry("a", max_jobs=2)])
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 2))
        d = self.d("a")
        # one job running in one of the pilots
        folder = self.root / "jobs" / "dropjob"
        folder.mkdir(parents=True)
        (folder / "run.sh").write_text(
            "#!/bin/bash\necho $$ > job.pid\nexec sleep 40\n"
        )
        (d / "inbox" / "dropjob").write_text(f"{folder}\nrun.sh\n")
        self.assertTrue(wait_for((folder / "job.pid").exists))
        job_pid = int((folder / "job.pid").read_text())
        entry = manager.entries["a"]

        started = time.time()
        manager.drop("a", "test")
        self.assertLess(time.time() - started, 0.5, "drop must return at once")

        # the round the wake starts removes the folder as its last step;
        # watch them in one poll so the workers' traces cannot slip in
        # between (a worker whose folder vanished re-creates given_back/)
        folder_gone = False
        deadline = time.time() + 20.0
        while time.time() < deadline:
            if entry.cleared:
                folder_gone = not d.exists()
                break
            time.sleep(0.005)
        self.assertTrue(entry.cleared, "the drop round did not clear the entry")
        self.assertTrue(folder_gone, "the shared folder was not removed")

        # workers and job gone within five heartbeats of the drop
        self.assertTrue(
            wait_for(
                lambda: not worker_pids(d) and not _alive(job_pid),
                timeout=5 * HEARTBEAT + 1,
                step=0.02,
            ),
            "the workers or the job outlived the drop",
        )
        # the job came back undone: a given_back marker naming a pilot
        # stop if it was written (or could be read before the folder went
        # away), and it never ended as done
        marker = d / "given_back" / "dropjob"
        if marker.exists():
            self.assertTrue(marker.read_text().startswith("pilot stopped"))
        self.assertFalse((d / "done" / "dropjob").exists())

        self.assertEqual(manager.ready_slots("a"), 0)
        self.assertIn("dropped", manager.describe("a"))
        next_after = entry.next
        time.sleep(5 * HEARTBEAT)
        self.assertEqual(entry.next, next_after)  # nothing submitted

    def test_restore_brings_the_pilots_back(self):
        manager = self.manager([self.entry("a", max_jobs=2)])
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 2))
        manager.drop("a", "test")
        self.assertTrue(wait_for(lambda: manager.entries["a"].cleared))
        manager.restore("a")
        # the round the wake starts re-creates the folder and submits;
        # ready_slots still shows its last value until that round ends
        self.assertTrue(
            wait_for(lambda: sorted(manager.entries["a"].pilots) == ["p0003", "p0004"])
        )
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 2))
        self.assertTrue(wait_for(lambda: self.alive_workers("a") == ["p0003", "p0004"]))

    def test_a_failed_cancel_keeps_the_pilot_tracked(self):
        manager = self.manager([self.entry("a")])
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 1))
        pilot = manager.entries["a"].pilots["p0001"]
        real_kill = pilot.machine.kill
        tries = []

        def refuse(job):
            tries.append(1)
            if len(tries) <= 2:
                raise RuntimeError("qdel: connection reset")
            return real_kill(job)

        pilot.machine.kill = refuse
        entry = manager.entries["a"]
        manager.drop("a", "why")
        time.sleep(2 * HEARTBEAT)
        self.assertIn("p0001", entry.pilots)  # the failed cancel keeps it
        self.assertTrue(self.d("a").exists())  # so the folder stays
        folder_gone = False
        deadline = time.time() + 20.0
        while time.time() < deadline:
            if entry.cleared:
                folder_gone = not self.d("a").exists()
                break
            time.sleep(0.005)
        self.assertTrue(entry.cleared, "the drop round never finished")
        self.assertTrue(
            folder_gone, "the folder was not removed once the cancel worked"
        )

    def test_a_drop_leaves_the_other_entries_alone(self):
        manager = self.manager([self.entry("a"), self.entry("b")])
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 1))
        self.assertTrue(wait_for(lambda: manager.ready_slots("b") == 1))
        manager.drop("a", "test")
        self.assertTrue(wait_for(lambda: manager.entries["a"].cleared))
        time.sleep(3 * HEARTBEAT)
        self.assertEqual(manager.ready_slots("b"), 1)
        self.assertEqual(self.alive_workers("b"), ["p0001"])
        self.assertEqual(manager.entries["b"].next, 2)
        self.assertFalse((self.d("b") / "control" / "stop").exists())
        self.assertFalse((self.d("b") / "control" / "drain").exists())


if __name__ == "__main__":
    unittest.main()
