"""Tests for the pilot manager fixes of packet P10c.

The reproductions of the second adversarial review (experiments E1-E7 of
review2_manager) as permanent tests, plus the manager and CLI items of
the packet.  Everything runs locally, as in test_pilot.py.
"""

import json
import logging
import os
import signal
import subprocess
import threading
import time
import unittest
from pathlib import Path

from dpdispatcher import Machine, Resources, Submission, Task
from dpdispatcher.utils.job_status import JobStatus

import dpgen  # noqa: F401 - registers the Pilot batch type
from dpgen.dispatcher import pilot as pilot_module
from dpgen.dispatcher.pilot import PilotManager, request_release, shared_dir

from .test_pilot import HEARTBEAT, ManagerTestBase, _alive, wait_for


def worker_pids(shared, wid=None):
    """The pids of the worker processes running on a shared folder."""
    out = subprocess.run(
        ["ps", "-eo", "pid,args"], capture_output=True, text=True
    ).stdout
    pids = []
    for line in out.splitlines():
        pid, _, args = line.strip().partition(" ")
        if "pilot_worker.sh" in args and str(shared) in args:
            if wid is None or args.rstrip().endswith(" " + wid):
                pids.append(int(pid))
    return pids


class TestPilotLifetime(ManagerTestBase):
    """Item 1: a pilot's lifetime comes from its own heartbeat."""

    def test_sigkilled_long_lived_workers_do_not_halt_the_entry(self):
        """E1: a SIGKILLed worker writes no `ended`, so its lived time was
        unknown and every such end counted as quick: a walltime that cut
        long-lived pilots three times in a row halted the entry.
        """
        saved = pilot_module.QUICK_END
        pilot_module.QUICK_END = 1
        try:
            manager = self.manager([self.entry("a", max_jobs=3)])
            self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 3))
            time.sleep(3)  # every worker has lived longer than QUICK_END
            for pid in worker_pids(self.d("a")):
                os.kill(pid, signal.SIGKILL)
            self.assertTrue(
                wait_for(lambda: manager.entries["a"].next - 1 == 6, timeout=20)
            )
            self.assertFalse(manager.entries["a"].halted)
            self.assertEqual(manager.entries["a"].quick_ends, 0)
            self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 3))
        finally:
            pilot_module.QUICK_END = saved

    def test_frozen_long_lived_workers_are_replaced_without_halting(self):
        """E5: workers whose heartbeat froze (a stalled file system) were
        ended as stuck and counted as quick ends whatever their age; three
        short stalls halted the entry.
        """
        saved = pilot_module.QUICK_END
        pilot_module.QUICK_END = 1
        manager = self.manager([self.entry("a", max_jobs=3)], dead_after=1.5)
        stopped = []
        try:
            self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 3))
            time.sleep(3)
            for pid in worker_pids(self.d("a")):
                os.kill(pid, signal.SIGSTOP)
                stopped.append(pid)
            self.assertTrue(
                wait_for(
                    lambda: all(
                        (self.d("a") / "workers" / w / "heartbeat").exists()
                        for w in ("p0004", "p0005", "p0006")
                    ),
                    timeout=20,
                )
            )
            self.assertFalse(manager.entries["a"].halted)
        finally:
            for pid in stopped:
                try:
                    os.kill(pid, signal.SIGCONT)
                except ProcessLookupError:
                    pass
        for wid in ("p0001", "p0002", "p0003"):  # the frozen ones drain away
            exited = self.d("a") / "workers" / wid / "exited"
            self.assertTrue(wait_for(exited.exists, timeout=20))
        self.assertEqual(manager.entries["a"].quick_ends, 0)
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 3))


class TestFinalStop(ManagerTestBase):
    """Item 2: the final stop cancels every pilot job still alive."""

    def test_final_stop_cancels_a_running_pilot_without_a_worker(self):
        """E2: a pilot job whose worker never started (it is stuck in its
        prepend script) only got `control/stop`, which nothing reads: the
        final stop left it holding its node.
        """
        manager = self.manager(
            [self.entry("a", prepend=["exec sleep 120"])], start_timeout=600
        )
        self.assertTrue(
            wait_for(
                lambda: (
                    manager.entries["a"].pilots
                    and PilotManager._job_state(manager.entries["a"].pilots["p0001"])
                    == JobStatus.running
                )
            )
        )
        job = manager.entries["a"].pilots["p0001"].submission.belonging_jobs[0]
        job_pid = int(job.job_id)
        try:
            manager.stop(final=True)
            self.assertTrue(self.record()["stopped"])
            self.assertFalse(self.d("a").exists())
            self.assertTrue(wait_for(lambda: not _alive(job_pid), timeout=10))
        finally:
            try:
                os.kill(job_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


class TestStopVsHungRound(ManagerTestBase):
    """Item 3: a hung round does nothing once a stop began."""

    def hang_once(self, manager, seconds):
        """Make the manager's next round sleep ``seconds`` before doing
        anything (what a connection hung on a dead machine looks like).
        Returns an event that is set the moment the round sleeps.
        """
        original = manager._tick_entry
        hang = threading.Event()
        entered = threading.Event()

        def tick_entry(entry):
            if hang.is_set():
                hang.clear()
                entered.set()
                time.sleep(seconds)
            return original(entry)

        manager._tick_entry = tick_entry
        hang.set()
        return entered

    def test_a_round_hung_through_the_final_stop_submits_nothing(self):
        """E3: stop() set _thread to None, which disabled the guard in
        tick(); a round hung longer than the final stop woke up after it,
        ran its round and rewrote the record as not stopped.
        """
        a = self.entry("a")
        b = self.entry("b", max_jobs=2)
        manager = self.manager([a, b], stop_timeout=0.5, kill_grace=4)
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 1))
        self.assertTrue(wait_for(lambda: manager.ready_slots("b") == 2))
        # a job in b that ignores TERM keeps the final stop busy for about
        # kill_grace seconds, so the round hangs through the whole of it
        folder = self.root / "jobs" / "stubborn"
        folder.mkdir(parents=True)
        (folder / "run.sh").write_text("#!/bin/bash\ntrap '' TERM\nsleep 100\n")
        (self.d("b") / "inbox" / "stubborn").write_text(f"{folder}\nrun.sh\n")
        self.assertTrue(wait_for(lambda: any((self.d("b") / "running").iterdir())))
        entered = self.hang_once(manager, 6)
        self.assertTrue(entered.wait(5 * HEARTBEAT))  # the round is hanging
        next_a = manager.entries["a"].next
        next_b = manager.entries["b"].next
        manager.stop(final=True)
        self.assertTrue(self.record()["stopped"])
        time.sleep(2)  # the hung round wakes up in here
        record = self.record()
        self.assertTrue(record["stopped"])
        self.assertEqual(manager.entries["a"].next, next_a)
        self.assertEqual(manager.entries["b"].next, next_b)
        self.assertEqual(record["entries"]["a"]["pilots"], [])
        self.assertEqual(record["entries"]["b"]["pilots"], [])

    def test_a_hung_round_leaves_the_final_record(self):
        """E3b: the woken round wrote its record after the final one, so
        the next `dpgen run` here adopted pilots that had long been stopped.
        """
        manager = self.manager([self.entry("a")], stop_timeout=0.5)
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 1))
        entered = self.hang_once(manager, 2.5)
        self.assertTrue(entered.wait(5 * HEARTBEAT))
        manager.stop(final=True)
        self.assertTrue(self.record()["stopped"])
        time.sleep(4)
        self.assertTrue(self.record()["stopped"])
        self.assertEqual(manager.entries["a"].next, 2)  # no pilot was submitted


class TestHaltedEntryDrains(ManagerTestBase):
    """Item 4: a halted entry is drained once no worker of it is alive
    any more (P11b: while one works, a halt must not drain it).
    """

    def pilot_machine(self, name):
        stage = self.root / "stage"
        (stage / "task.000").mkdir(parents=True, exist_ok=True)
        machine = Machine.load_from_dict(
            {
                "batch_type": "Pilot",
                "context_type": "LocalContext",
                "local_root": str(stage),
                "remote_root": str(self.root / f"remote_{name}"),
                "retry_count": 0,
            }
        )
        machine.pilot_dir = str(self.d(name))

        def submit(command):
            sub = Submission(
                work_base=str(stage),
                machine=machine,
                resources=Resources.load_from_dict(
                    {"number_node": 1, "cpu_per_node": 1, "group_size": 1}
                ),
                task_list=[
                    Task(
                        command=command,
                        task_work_path="task.000",
                        forward_files=[],
                        backward_files=[],
                    )
                ],
            )
            sub.generate_jobs()
            sub.update_submission_state()
            sub.upload_jobs()
            sub.handle_unexpected_submission_state(continue_on_failure=True)
            return sub

        machine.submit = submit
        return machine

    def test_a_halted_entry_drains_and_its_inbox_job_is_given_back(self):
        """A batch in flight when the halt runs dry: its job sits in the
        inbox, never taken back, and the stage waits for it for ever.
        P11b: the drain comes when no worker of the entry is alive any
        more (while one works the halt does not drain - see
        test_pilot_v4_manager.TestHaltedEntryKeepsPilots).
        """
        saved = pilot_module.QUICK_END
        pilot_module.QUICK_END = 0  # a worker of a few seconds is long-lived
        try:
            manager = self.manager([self.entry("a")])
            self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 1))
            manager.entries["a"].halted = True
            time.sleep(2 * HEARTBEAT)
            self.assertFalse((self.d("a") / "control" / "drain").exists())
            self.assertEqual(manager.ready_slots("a"), 1)  # it keeps working
            for pid in worker_pids(self.d("a")):
                os.kill(pid, signal.SIGTERM)  # its walltime
            self.assertTrue(
                wait_for(lambda: (self.d("a") / "control" / "drain").exists())
            )
            machine = self.pilot_machine("a")
            sub = machine.submit("exit 0")
            job = sub.belonging_jobs[0]
            self.assertEqual(machine.check_status(job).name, "terminated")
            self.assertTrue((self.d("a") / "given_back" / job.job_id).exists())
            self.assertEqual(machine.given_back[job.job_id], "released")
            exited = self.d("a") / "workers" / "p0001" / "exited"
            self.assertTrue(wait_for(exited.exists, timeout=10))
            self.assertEqual(exited.read_text().strip(), "terminated")
            time.sleep(3 * HEARTBEAT)
            self.assertEqual(manager.entries["a"].next, 2)  # no new pilot
            self.assertEqual(manager.entries["a"].quick_ends, 0)
            self.assertEqual(manager.ready_slots("a"), 0)
            # and a resume takes the drain back and restarts the pilot
            request_release(self.run_dir, "a", False)
            self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 1))
            self.assertFalse((self.d("a") / "control" / "drain").exists())
        finally:
            pilot_module.QUICK_END = saved


class TestOnlyClearEnds(ManagerTestBase):
    """Item 5: only clear end states end a pilot."""

    def test_an_uncertain_state_keeps_the_pilot(self):
        """E4: a status check that could not say (a scheduler that answers
        `unknown` while a job migrates) dropped a live pilot: its worker
        became a stranger, was drained, and a second pilot took its place.
        """
        manager = self.manager([self.entry("a")])
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 1))
        pilot = manager.entries["a"].pilots["p0001"]
        real = pilot.machine.check_status
        calls = []

        def once_unknown(job):
            if not calls:
                calls.append(1)
                return JobStatus.unknown
            return real(job)

        pilot.machine.check_status = once_unknown
        time.sleep(5 * HEARTBEAT)
        self.assertIn("p0001", manager.entries["a"].pilots)
        self.assertNotIn("p0002", manager.entries["a"].pilots)
        self.assertFalse((self.d("a") / "control" / "drain.p0001").exists())
        self.assertEqual(self.alive_workers("a"), ["p0001"])


class TestPilotSettingsAdoption(ManagerTestBase):
    """Item 6 (and 7): a pilot is adopted only if its pilot settings are
    unchanged, and a dropped pilot is drained right away.
    """

    def test_restart_with_changed_settings_does_not_adopt_the_old_pilot(self):
        """E7: lowering slots before a restart kept the old pilot: its
        worker went on running with the old SLOTS and the old slot_env,
        and the stale slot_env file stayed behind.
        """
        env2 = {"slots": 2, "slot_env": [{"G": "0"}, {"G": "1"}]}
        first = self.manager([self.entry("a", pilot=env2)])
        self.assertTrue(wait_for(lambda: first.ready_slots("a") == 2))
        first.stop(final=False)
        env1 = {"slots": 1, "slot_env": [{"G": "0"}]}
        second = self.manager([self.entry("a", pilot=env1)])
        # dropped by the adoption: drained right away, not one round later
        self.assertTrue((self.d("a") / "control" / "drain.p0001").exists())
        self.assertTrue(wait_for(lambda: second.ready_slots("a") == 1))
        self.assertEqual(sorted(second.entries["a"].pilots), ["p0002"])
        exited = self.d("a") / "workers" / "p0001" / "exited"
        self.assertTrue(wait_for(exited.exists, timeout=10))
        self.assertEqual(exited.read_text().strip(), "drained")
        time.sleep(3 * HEARTBEAT)
        self.assertEqual(second.entries["a"].next, 3)  # nothing else submitted
        self.assertIn("SLOTS=1", (self.d("a") / "config").read_text())
        self.assertEqual(
            sorted(p.name for p in (self.d("a") / "slot_env").iterdir()), ["0"]
        )


class TestDrainAtOnce(ManagerTestBase):
    """Item 7: strangers are drained at once, not one round later."""

    def test_failed_submissions_leave_drain_files_at_once(self):
        """A submission that fails may still have reached the scheduler;
        the worker it may start has an id this run will never track, and
        its drain file must be there before the next round.
        """
        real = pilot_module.Machine

        class FailingSubmit:
            @staticmethod
            def load_from_dict(machine_dict):
                machine = real.load_from_dict(machine_dict)

                def refuse(job):
                    raise RuntimeError("qsub: connection reset")

                machine.do_submit = refuse
                return machine

        pilot_module.Machine = FailingSubmit
        try:
            manager = self.manager([self.entry("a")])
            self.assertTrue(wait_for(lambda: manager.entries["a"].halted))
        finally:
            pilot_module.Machine = real
        for wid in ("p0001", "p0002", "p0003"):
            self.assertTrue((self.d("a") / "control" / f"drain.{wid}").exists())


class TestRecords(ManagerTestBase):
    """Item 8: record version 2, and what to do with old records."""

    def test_the_record_is_version_2(self):
        manager = self.manager([self.entry("a")])
        self.assertEqual(self.record()["version"], 2)
        manager.stop(final=True)
        self.assertEqual(self.record()["version"], 2)

    def test_a_record_of_another_version_stops_its_workers(self):
        """A record from an older dpgen describes pilots this code may not
        command; their workers must be stopped, not adopted.
        """
        first = self.manager([self.entry("a", max_jobs=2)])
        self.assertTrue(wait_for(lambda: first.ready_slots("a") == 2))
        first.stop(final=False)
        data = self.record()
        data["version"] = 1
        (self.run_dir / "pilots" / "pilots.json").write_text(json.dumps(data))
        second = self.manager([self.entry("a", max_jobs=2)])
        self.assertTrue((self.d("a") / "control" / "stop.p0001").exists())
        self.assertTrue((self.d("a") / "control" / "stop.p0002").exists())
        self.assertTrue(wait_for(lambda: second.ready_slots("a") == 2))
        self.assertEqual(sorted(second.entries["a"].pilots), ["p0003", "p0004"])

    def test_a_record_from_another_shared_folder_stops_its_workers(self):
        """The entry's remote_root changed under the run: the recorded
        workers watch the old folder, where `control/stop.<id>` is the only
        thing they honour.
        """
        first = self.manager([self.entry("a")])
        self.assertTrue(wait_for(lambda: first.ready_slots("a") == 1))
        first.stop(final=False)
        entry = self.entry("a")
        new_remote = self.root / "remote_a_new"
        entry["machine"] = dict(entry["machine"], remote_root=str(new_remote))
        new_remote.mkdir(exist_ok=True)
        second = self.manager([entry])
        self.assertTrue(wait_for(lambda: second.ready_slots("a") == 1))
        self.assertTrue((self.d("a") / "control" / "stop.p0001").exists())
        exited = self.d("a") / "workers" / "p0001" / "exited"
        self.assertTrue(wait_for(exited.exists, timeout=10))
        new_d = Path(shared_dir(str(new_remote), self.run_dir, "a"))
        self.assertTrue(
            wait_for(lambda: (new_d / "workers" / "p0002" / "heartbeat").exists())
        )

    def test_a_removed_pilot_entry_names_its_jobs(self):
        """A recorded entry that is no longer a pilot entry: nothing here
        can stop it, so the warning must name its folder and its job ids.
        """
        (self.run_dir / "pilots").mkdir(parents=True)
        record = {
            "version": 2,
            "stopped": False,
            "entries": {
                "gone": {
                    "next": 2,
                    "released": False,
                    "halted": False,
                    "shared_dir": str(self.root / "remote_gone"),
                    "pilots": [{"id": "p0001", "hash": "h", "job_id": "4242"}],
                }
            },
        }
        (self.run_dir / "pilots" / "pilots.json").write_text(json.dumps(record))
        entry = self.entry("a")
        del entry["pilot"]
        # tests/generator silences logging globally at import; undo that
        previous = logging.root.manager.disable
        logging.disable(logging.NOTSET)
        try:
            with self.assertLogs("dpgen", level="WARNING") as logs:
                manager = PilotManager(self.run_dir, self.pool([entry]))
                manager.start()
                manager.stop(final=False)
        finally:
            logging.disable(previous)
        joined = "\n".join(logs.output)
        self.assertIn("gone", joined)
        self.assertIn("4242", joined)
        self.assertIn("remote_gone", joined)


class TestAdoptedExtras(ManagerTestBase):
    """Item 9: extra pilots after a restart drain the queued ones first."""

    def test_extra_adopted_pilots_drain_the_queued_one_first(self):
        """P11b item 9 refines this: the retired pilot that only waits
        in the queue is cancelled at once, not drained.
        """
        first = self.manager([self.entry("a", max_jobs=2)])
        self.assertTrue(wait_for(lambda: first.ready_slots("a") == 2))
        first.stop(final=False)
        # p0001 has not started yet (faked): keeping the running pilot and
        # the queued one because the ids say so was the old rule
        real = PilotManager._job_state
        states = {"p0001": JobStatus.waiting, "p0002": JobStatus.running}
        PilotManager._job_state = staticmethod(
            lambda pilot: states.get(pilot.id, real(pilot))
        )
        try:
            second = self.manager([self.entry("a", max_jobs=1)])
            # of the two extras one is retired, and the queued one is
            # the candidate: p0001
            self.assertTrue(
                wait_for(
                    lambda: (
                        "p0001" not in second.entries["a"].pilots
                        and "p0002" in second.entries["a"].pilots
                    ),
                    timeout=10,
                )
            )
        finally:
            PilotManager._job_state = staticmethod(real)
        self.assertTrue(
            wait_for(lambda: self.alive_workers("a") == ["p0002"], timeout=20)
        )
        self.assertEqual(second.ready_slots("a"), 1)


class TestPosixSh(ManagerTestBase):
    """Item 10: every remote command goes through posix_sh."""

    def test_every_control_command_is_run_by_sh(self):
        """The commands run on the control connection must not depend on
        the account's login shell.
        """
        manager = self.manager([self.entry("a")])
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 1))
        control = manager.entries["a"].control
        real = control.context.block_call
        seen = []

        def spy(command, *args, **kwargs):
            seen.append(command)
            return real(command, *args, **kwargs)

        control.context.block_call = spy
        try:
            manager.tick()
        finally:
            control.context.block_call = real
        self.assertTrue(seen)
        for command in seen:
            self.assertTrue(command.startswith("sh -c "), command)


class TestPilotsCommand(ManagerTestBase):
    """Item 11: the `dpgen pilots` messages."""

    def command(self, action, entry=None, record=None):
        import argparse
        import contextlib
        import io

        from dpgen.main import pilots_command

        (self.run_dir / "pilots").mkdir(exist_ok=True)
        if record is not None:
            (self.run_dir / "pilots" / "pilots.json").write_text(json.dumps(record))
        out = io.StringIO()
        args = argparse.Namespace(ACTION=action, ENTRY=entry, run_dir=str(self.run_dir))
        with contextlib.redirect_stdout(out):
            pilots_command(args)
        return out.getvalue()

    def record(self, **entries):
        return {
            "version": 2,
            "stopped": False,
            "entries": {
                name: {"released": False, "halted": False, "pilots": [], **extra}
                for name, extra in entries.items()
            },
        }

    def test_release_and_resume_say_when_they_apply(self):
        out = self.command("release", "a", record=self.record(a={}))
        self.assertIn("dpgen is not running", out)
        self.assertIn("when the run starts again", out)

    def test_status_of_one_entry_shows_only_that_entry(self):
        out = self.command("status", "a", record=self.record(a={}, b={}))
        self.assertIn("a: active", out)
        self.assertNotIn("b:", out)

    def test_a_failed_cancel_on_release_says_the_pilot_drains(self):
        """The pilot stays tracked and its worker is drained instead; the
        message must not promise a cancel attempt that never comes.  The
        entry here is one where the cancel of a queued pilot fails.
        """
        manager = self.manager([self.entry("a")])
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 1))
        pilot = manager.entries["a"].pilots["p0001"]

        def refuse(job):
            raise RuntimeError("qdel: job is not owned by you")

        pilot.machine.kill = refuse
        real = PilotManager._job_state
        PilotManager._job_state = staticmethod(
            lambda p: JobStatus.waiting if p.id == "p0001" else real(p)
        )
        try:
            previous = logging.root.manager.disable
            logging.disable(logging.NOTSET)
            try:
                with self.assertLogs("dpgen", level="WARNING") as logs:
                    request_release(self.run_dir, "a", True)
                    self.assertTrue(wait_for(lambda: manager.is_released("a")))
                    time.sleep(2 * HEARTBEAT)  # let the round finish warning
            finally:
                logging.disable(previous)
        finally:
            PilotManager._job_state = staticmethod(real)
        joined = "\n".join(logs.output)
        self.assertIn("could not stop pilot p0001", joined)
        self.assertIn("drain", joined)
        self.assertNotIn("trying again next round", joined)


if __name__ == "__main__":
    unittest.main()
