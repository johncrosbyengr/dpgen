"""Tests for pilot jobs (dpgen/dispatcher/pilot.py).

Everything runs locally: the worker is started with bash, the pilot jobs
are dpdispatcher Shell jobs on local machines, and the pool runs on them
through the Pilot batch type.  Timings are small (rounds of 0.1-0.2 s).
Every test stops its workers in tearDown, through the control files.
"""

import glob
import json
import logging
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path

from dpdispatcher import Machine, Resources, Submission, Task

import dpgen  # noqa: F401 - registers the Pilot batch type
from dpgen.dispatcher import pilot as pilot_module
from dpgen.dispatcher.pilot import (
    WORKER_SCRIPT,
    PilotManager,
    check_pilot_block,
    request_release,
    shared_dir,
)
from dpgen.dispatcher.pool import run_stage_on_pool
from dpgen.remote.decide_machine import POOL_STAGES, convert_mdata

POLL = 0.1
HEARTBEAT = 0.2
_saved_levels = {}


def setUpModule():
    for name in ("dpgen", "dpdispatcher"):
        logger = logging.getLogger(name)
        _saved_levels[name] = logger.level
        logger.setLevel(logging.CRITICAL)


def tearDownModule():
    for name, level in _saved_levels.items():
        logging.getLogger(name).setLevel(level)


def wait_for(condition, timeout=20.0, step=0.05):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(step)
    return condition()


class PilotTestBase(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="dpgen_pilot_"))
        self.workers = []  # worker processes started directly

    def tearDown(self):
        # stop every worker this test may have left: control/stop in every
        # shared folder, then a moment for them to see it
        for folder in glob.glob(str(self.root / "**" / "control"), recursive=True):
            Path(folder, "stop").touch()
        for proc in self.workers:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        time.sleep(3 * POLL)
        shutil.rmtree(self.root, ignore_errors=True)

    # --------------------------------------------------------- the worker

    def shared(self, name="D", slots=1, slot_env=None, head_timeout=600):
        d = self.root / name
        for sub in (
            "inbox",
            "running",
            "done",
            "cancel",
            "control",
            "workers",
            "slot_env",
        ):
            (d / sub).mkdir(parents=True, exist_ok=True)
        (d / "config").write_text(
            f"SLOTS={slots}\nPOLL={POLL}\nHEAD_TIMEOUT={head_timeout}\n"
        )
        for k, env in enumerate(slot_env or []):
            (d / "slot_env" / str(k)).write_text(
                "".join(f"{key}={value}\n" for key, value in env.items())
            )
        return d

    def start_worker(self, d, worker_id="w1"):
        script = self.root / "pilot_worker.sh"
        script.write_text(WORKER_SCRIPT)
        proc = subprocess.Popen(
            ["bash", str(script), str(d), worker_id],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.workers.append(proc)
        return proc

    def job(self, d, job_id, body):
        folder = self.root / "jobs" / job_id
        folder.mkdir(parents=True)
        (folder / "run.sh").write_text("#!/bin/bash\n" + body + "\n")
        (d / "inbox" / job_id).write_text(f"{folder}\nrun.sh\n")
        return folder

    def done(self, d, job_id):
        path = d / "done" / job_id
        return path.read_text().strip() if path.exists() else None


class TestWorker(PilotTestBase):
    def test_slots_run_in_parallel_with_their_own_environment(self):
        d = self.shared(slots=2, slot_env=[{"SLOT_GPU": "0,1"}, {"SLOT_GPU": "2,3"}])
        body = 'echo "$SLOT_GPU" > seen; date +%s.%N > start; sleep 1'
        a = self.job(d, "ja", body)
        b = self.job(d, "jb", body)
        self.start_worker(d)
        self.assertTrue(wait_for(lambda: self.done(d, "ja") and self.done(d, "jb")))
        self.assertEqual(self.done(d, "ja"), "0")
        self.assertEqual(
            sorted(
                [(a / "seen").read_text().strip(), (b / "seen").read_text().strip()]
            ),
            ["0,1", "2,3"],
        )
        starts = [float((f / "start").read_text()) for f in (a, b)]
        self.assertLess(abs(starts[0] - starts[1]), 0.8)  # ran side by side

    def test_one_slot_runs_one_job_at_a_time(self):
        d = self.shared(slots=1)
        body = "date +%s.%N > start; sleep 0.5; date +%s.%N > end"
        a = self.job(d, "ja", body)
        b = self.job(d, "jb", body)
        self.start_worker(d)
        self.assertTrue(wait_for(lambda: self.done(d, "ja") and self.done(d, "jb")))
        spans = sorted(
            (float((f / "start").read_text()), float((f / "end").read_text()))
            for f in (a, b)
        )
        self.assertGreaterEqual(spans[1][0], spans[0][1])

    def test_exit_codes_are_recorded(self):
        d = self.shared()
        self.job(d, "ok", "exit 0")
        self.job(d, "bad", "exit 3")
        self.start_worker(d)
        self.assertTrue(wait_for(lambda: self.done(d, "ok") and self.done(d, "bad")))
        self.assertEqual(self.done(d, "ok"), "0")
        self.assertEqual(self.done(d, "bad"), "3")
        self.assertEqual(list((d / "running").iterdir()), [])

    def test_cancel_stops_the_whole_job(self):
        d = self.shared()
        folder = self.job(d, "long", "sleep 300 & echo $! > child.pid; wait")
        self.start_worker(d)
        self.assertTrue(wait_for(lambda: (folder / "child.pid").exists()))
        (d / "cancel" / "long").touch()
        self.assertTrue(wait_for(lambda: self.done(d, "long")))
        self.assertEqual(self.done(d, "long"), "143")
        child = int((folder / "child.pid").read_text())
        self.assertTrue(wait_for(lambda: not _alive(child), timeout=5))

    def test_term_stops_jobs_and_records_why(self):
        d = self.shared()
        folder = self.job(d, "long", "sleep 300 & echo $! > child.pid; wait")
        proc = self.start_worker(d)
        self.assertTrue(wait_for(lambda: (folder / "child.pid").exists()))
        proc.terminate()  # what a scheduler's job kill sends first
        proc.wait(timeout=10)
        self.assertEqual(self.done(d, "long"), "143")
        self.assertEqual(
            (d / "workers" / "w1" / "exited").read_text().strip(), "terminated"
        )
        child = int((folder / "child.pid").read_text())
        self.assertTrue(wait_for(lambda: not _alive(child), timeout=5))

    def test_drain_finishes_running_jobs_takes_no_new_ones(self):
        d = self.shared()
        self.job(d, "first", "sleep 0.6")
        self.start_worker(d)
        self.assertTrue(wait_for(lambda: list((d / "running").iterdir())))
        (d / "control" / "drain").touch()
        self.job(d, "second", "exit 0")
        proc = self.workers[0]
        proc.wait(timeout=10)
        self.assertEqual(self.done(d, "first"), "0")
        self.assertIsNone(self.done(d, "second"))
        self.assertTrue((d / "inbox" / "second").exists())
        self.assertEqual(
            (d / "workers" / "w1" / "exited").read_text().strip(), "drained"
        )

    def test_silent_dpgen_frees_the_node(self):
        d = self.shared(head_timeout=1)
        (d / "head_heartbeat").write_text(str(int(time.time()) - 100) + "\n")
        proc = self.start_worker(d)
        proc.wait(timeout=10)
        self.assertIn("dpgen silent", (d / "workers" / "w1" / "exited").read_text())

    def test_heartbeat_is_written(self):
        d = self.shared()
        self.start_worker(d)
        beat = d / "workers" / "w1" / "heartbeat"
        self.assertTrue(wait_for(beat.exists))
        self.assertLessEqual(abs(int(beat.read_text()) - time.time()), 5)
        self.assertEqual((d / "workers" / "w1" / "slots").read_text().strip(), "1")


def _alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    # a zombie is not alive
    try:
        with open(f"/proc/{pid}/stat") as fp:
            return fp.read().split()[2] != "Z"
    except OSError:
        return True


class TestPilotBatchType(PilotTestBase):
    """dpdispatcher submissions run through a worker by the Pilot batch type."""

    def machine(self, d, dead_after=300):
        remote = self.root / "remote"
        remote.mkdir(exist_ok=True)
        machine = Machine.load_from_dict(
            {
                "batch_type": "Pilot",
                "context_type": "LocalContext",
                "local_root": str(self.root / "stage"),
                "remote_root": str(remote),
                "retry_count": 0,
            }
        )
        machine.pilot_dir = str(d)
        machine.dead_after = dead_after
        return machine

    def submission(self, machine, commands):
        stage = self.root / "stage"
        tasks = []
        for i, command in enumerate(commands):
            folder = stage / f"task.{i:03d}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "in.txt").write_text("in\n")
            tasks.append(
                Task(
                    command=command,
                    task_work_path=f"task.{i:03d}",
                    forward_files=["in.txt"],
                    backward_files=["out.txt"],
                )
            )
        submission = Submission(
            work_base=str(stage),
            machine=machine,
            resources=Resources.load_from_dict(
                {"number_node": 1, "cpu_per_node": 1, "group_size": 1}
            ),
            task_list=tasks,
        )
        submission.generate_jobs()
        return submission

    def test_jobs_run_and_report_their_state(self):
        d = self.shared(slots=2)
        machine = self.machine(d)
        sub = self.submission(machine, ["echo ok > out.txt", "exit 4"])
        sub.update_submission_state()
        sub.upload_jobs()
        sub.handle_unexpected_submission_state(continue_on_failure=True)
        sub.update_submission_state()
        self.assertTrue(
            all(j.job_state.name == "waiting" for j in sub.belonging_jobs)
        )  # in the inbox, no worker yet
        self.start_worker(d)

        def ended():
            sub.update_submission_state()
            return all(
                j.job_state.name in ("finished", "terminated")
                for j in sub.belonging_jobs
            )

        self.assertTrue(wait_for(ended))
        by_command = {
            job.job_task_list[0].command: job.job_state.name
            for job in sub.belonging_jobs
        }
        self.assertEqual(by_command["echo ok > out.txt"], "finished")
        self.assertEqual(by_command["exit 4"], "terminated")
        for job in sub.belonging_jobs:  # the job id is the job's hash
            self.assertEqual(job.job_id, job.job_hash)

    def test_job_of_a_dead_worker_is_terminated(self):
        d = self.shared()
        machine = self.machine(d, dead_after=1)
        sub = self.submission(machine, ["echo $$ > job.pid; sleep 300"])
        sub.update_submission_state()
        sub.upload_jobs()
        sub.handle_unexpected_submission_state(continue_on_failure=True)
        proc = self.start_worker(d)
        self.assertTrue(wait_for(lambda: list((d / "running").iterdir())))
        proc.kill()  # SIGKILL: no trap, the heartbeat simply stops
        proc.wait()
        job = sub.belonging_jobs[0]

        def terminated():
            sub.update_submission_state()
            return job.job_state.name == "terminated"

        self.assertTrue(wait_for(terminated, timeout=10))
        # the worker's job outlived it (own process group): end it here
        for pid_file in self.root.glob("remote/*/task.000/job.pid"):
            try:
                os.killpg(os.getpgid(int(pid_file.read_text())), signal.SIGTERM)
            except (OSError, ValueError):
                pass

    def test_inbox_job_of_a_drained_entry_is_terminated(self):
        d = self.shared()
        machine = self.machine(d)
        sub = self.submission(machine, ["exit 0"])
        sub.update_submission_state()
        sub.upload_jobs()
        sub.handle_unexpected_submission_state(continue_on_failure=True)
        (d / "control" / "drain").touch()
        sub.update_submission_state()
        self.assertEqual(sub.belonging_jobs[0].job_state.name, "terminated")
        self.assertEqual(list((d / "inbox").iterdir()), [])

    def test_kill_takes_a_job_out_of_the_inbox(self):
        d = self.shared()
        machine = self.machine(d)
        sub = self.submission(machine, ["exit 0"])
        sub.update_submission_state()
        sub.upload_jobs()
        sub.handle_unexpected_submission_state(continue_on_failure=True)
        job = sub.belonging_jobs[0]
        machine.kill(job)
        self.assertFalse((d / "inbox" / job.job_id).exists())
        self.assertTrue((d / "cancel" / job.job_id).exists())


class ManagerTestBase(PilotTestBase):
    """A PilotManager over local Shell machines."""

    def setUp(self):
        super().setUp()
        self.run_dir = self.root / "run"
        self.run_dir.mkdir()
        self.managers = []

    def tearDown(self):
        for manager in self.managers:
            manager.stop(final=False)
        super().tearDown()

    def entry(self, name, max_jobs=1, pilot=None, prepend=None):
        remote = self.root / f"remote_{name}"
        remote.mkdir(exist_ok=True)
        resources = {"number_node": 1, "cpu_per_node": 1, "group_size": 1}
        if prepend:
            resources["prepend_script"] = list(prepend)
        return {
            "name": name,
            "max_jobs": max_jobs,
            "group_size": 1,
            "accept": {},
            "command": "true",
            "machine": {
                "batch_type": "Shell",
                "context_type": "LocalContext",
                "local_root": "./",
                "remote_root": str(remote),
            },
            "resources": resources,
            "pilot": {} if pilot is None else pilot,
        }

    def pool(self, entries):
        return {
            "entries": entries,
            "max_attempts": 3,
            "disable_after": 2,
            "check_interval": 0.1,
            "unreachable_timeout": 7200,
            "pilot_heartbeat": HEARTBEAT,
            "pilot_head_timeout": 600,
        }

    def manager(self, entries):
        manager = PilotManager(
            self.run_dir, self.pool(entries), poll=POLL, dead_after=5
        )
        manager.start()
        self.managers.append(manager)
        return manager

    def d(self, name):
        return Path(shared_dir(str(self.root / f"remote_{name}"), self.run_dir, name))

    def alive_workers(self, name, alive=True):
        folder = self.d(name) / "workers"
        if not folder.exists():
            return []
        return sorted(
            w.name
            for w in folder.iterdir()
            if (w / "heartbeat").exists() and (not alive or not (w / "exited").exists())
        )

    def record(self):
        with open(self.run_dir / "pilots" / "pilots.json") as fp:
            return json.load(fp)


class TestManager(ManagerTestBase):
    def test_pilots_start_and_report_their_slots(self):
        manager = self.manager([self.entry("a", max_jobs=2, pilot={"slots": 3})])
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 6))
        self.assertEqual(self.alive_workers("a"), ["p0001", "p0002"])
        self.assertTrue((self.d("a") / "head_heartbeat").exists())
        record = self.record()["entries"]["a"]
        self.assertEqual([p["id"] for p in record["pilots"]], ["p0001", "p0002"])

    def test_a_pilot_that_ends_is_replaced(self):
        manager = self.manager([self.entry("a")])
        self.assertTrue(wait_for(lambda: self.alive_workers("a") == ["p0001"]))
        (self.d("a") / "control" / "stop.p0001").touch()  # this worker exits
        self.assertTrue(wait_for(lambda: self.alive_workers("a") == ["p0002"]))
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 1))

    def test_release_and_resume(self):
        manager = self.manager([self.entry("a")])
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 1))
        request_release(self.run_dir, "a", True)
        self.assertTrue(wait_for(lambda: self.alive_workers("a") == []))
        self.assertEqual(manager.ready_slots("a"), 0)
        time.sleep(5 * HEARTBEAT)
        self.assertEqual(self.alive_workers("a"), [])  # not replaced while released
        request_release(self.run_dir, "a", False)
        self.assertTrue(wait_for(lambda: self.alive_workers("a") == ["p0002"]))
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 1))

    def test_final_stop_ends_every_pilot_and_removes_the_folder(self):
        manager = self.manager([self.entry("a", max_jobs=2), self.entry("b")])
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 2))
        self.assertTrue(wait_for(lambda: manager.ready_slots("b") == 1))
        folders = [self.d("a"), self.d("b")]
        manager.stop(final=True)
        for folder in folders:
            self.assertFalse(folder.exists(), folder)
        self.assertTrue(self.record()["stopped"])
        self.assertIsNone(pilot_module.active_manager())

    def test_restart_adopts_the_running_pilots(self):
        first = self.manager([self.entry("a", max_jobs=2)])
        self.assertTrue(wait_for(lambda: first.ready_slots("a") == 2))
        first.stop(final=False)  # dpgen stopped on an error
        self.assertEqual(self.alive_workers("a"), ["p0001", "p0002"])
        second = self.manager([self.entry("a", max_jobs=2)])
        self.assertTrue(wait_for(lambda: second.ready_slots("a") == 2))
        time.sleep(5 * HEARTBEAT)
        self.assertEqual(self.alive_workers("a"), ["p0001", "p0002"])  # nothing new
        self.assertEqual(sorted(second.entries["a"].pilots), ["p0001", "p0002"])

    def test_pilots_that_keep_dying_are_not_resubmitted_for_ever(self):
        manager = self.manager([self.entry("a", prepend=["exit 1"])])
        self.assertTrue(wait_for(lambda: manager.entries["a"].halted, timeout=30))
        submitted = manager.entries["a"].next - 1
        time.sleep(5 * HEARTBEAT)
        self.assertEqual(manager.entries["a"].next - 1, submitted)
        self.assertEqual(manager.ready_slots("a"), 0)

    def test_pilot_connections_are_left_unbound(self):
        """Found on a real SSH machine: binding a submission to an SSH
        context that already has a remote root moves that folder into the
        submission's.  Only the control connection gets a working folder;
        a pilot's own connection stays unbound until its submission binds.
        """
        manager = PilotManager(self.run_dir, self.pool([self.entry("a")]))
        entry = manager.entries["a"]
        pilot_machine = manager._machine(entry, str(self.root / "pilot_local"))
        self.assertFalse(getattr(pilot_machine.context, "remote_root", None))
        control = manager._control_machine(entry)
        self.assertEqual(control.context.remote_root, str(self.root / "remote_a"))

    def test_check_pilot_block(self):
        self.assertEqual(check_pilot_block({}), {"slots": 1, "slot_env": []})
        self.assertEqual(
            check_pilot_block({"slots": 2, "slot_env": [{"A": "0"}, {"A": 1}]}),
            {"slots": 2, "slot_env": [{"A": "0"}, {"A": 1}]},
        )
        for bad, needle in (
            ({"slots": 0}, "slots"),
            ({"slots": 2, "slot_env": [{"A": "0"}]}, "2 slots"),
            ({"slot_env": [{"1A": "x"}]}, "variable name"),
            ({"slot_env": [{"A": "x\ny"}]}, "one line"),
            ({"gpus": 2}, "unknown"),
        ):
            with self.assertRaises(ValueError) as ctx:
                check_pilot_block(bad)
            self.assertIn(needle, str(ctx.exception))


class TestPoolOnPilots(ManagerTestBase):
    """The fp pool runs batches of a pilot entry through its pilots."""

    def make_tasks(self, count):
        stage = self.root / "stage"
        stage.mkdir(exist_ok=True)
        tasks = []
        for i in range(count):
            name = f"task.{i:03d}"
            (stage / name).mkdir()
            (stage / name / "in.txt").write_text(name + "\n")
            tasks.append(name)
        return stage, tasks

    def counted(self, entry, tag):
        runs = self.root / f"runs_{tag}"
        runs.mkdir(exist_ok=True)
        entry["command"] = (
            f'n=$(cat "{runs}/$(basename "$PWD")" 2>/dev/null || echo 0); '
            f'echo $((n+1)) > "{runs}/$(basename "$PWD")"; '
            'echo "$SLOT_TAG" > slot.txt; echo done > result.out'
        )
        return entry

    def runs(self, tag):
        folder = self.root / f"runs_{tag}"
        return (
            {p.name: int(p.read_text()) for p in folder.iterdir()}
            if folder.exists()
            else {}
        )

    def dispatch(self, stage, tasks, entries, manager):
        return run_stage_on_pool(
            "fp",
            tasks,
            self.pool(entries),
            stage,
            forward_common_files=[],
            forward_files=["in.txt"],
            backward_files=["result.out", "slot.txt"],
            pilots=manager,
        )

    def test_tasks_run_through_the_pilots_with_their_slot_env(self):
        stage, tasks = self.make_tasks(6)
        entry = self.counted(
            self.entry(
                "gpu",
                pilot={
                    "slots": 2,
                    "slot_env": [{"SLOT_TAG": "s0"}, {"SLOT_TAG": "s1"}],
                },
            ),
            "gpu",
        )
        manager = self.manager([entry])
        self.assertTrue(wait_for(lambda: manager.ready_slots("gpu") == 2))
        stats = self.dispatch(stage, tasks, [entry], manager)
        self.assertEqual(stats["gpu"]["tasks"], 6)
        self.assertEqual(self.runs("gpu"), dict.fromkeys(tasks, 1))
        seen = {(stage / t / "slot.txt").read_text().strip() for t in tasks}
        self.assertEqual(seen, {"s0", "s1"})
        # batches were sized to the running slots: 2 tasks each
        self.assertEqual(stats["gpu"]["batches"], 3)

    def test_pilot_entry_next_to_a_normal_one(self):
        stage, tasks = self.make_tasks(6)
        pilot_entry = self.counted(self.entry("pil"), "pil")
        normal = self.counted(self.entry("norm"), "norm")
        del normal["pilot"]
        manager = self.manager([pilot_entry, normal])
        self.assertTrue(wait_for(lambda: manager.ready_slots("pil") == 1))
        stats = self.dispatch(stage, tasks, [pilot_entry, normal], manager)
        runs = {
            t: self.runs("pil").get(t, 0) + self.runs("norm").get(t, 0) for t in tasks
        }
        self.assertEqual(runs, dict.fromkeys(tasks, 1))
        self.assertGreater(stats["pil"]["tasks"], 0)
        self.assertGreater(stats["norm"]["tasks"], 0)

    def test_release_mid_stage_counts_against_nobody(self):
        """Found in the real test: a release cancels the entry's jobs that
        are still in the inbox.  Those tasks go back to the queue with no
        attempt counted and no failure against the entry, and run once the
        entry is resumed.  A stub manager makes the timing exact: the
        entry is released while its first job waits in the inbox.
        """
        stage, tasks = self.make_tasks(1)
        entry = self.counted(self.entry("rel"), "rel")
        d = self.shared("rel_shared")
        (d / "control" / "drain").touch()

        class StubManager:
            """Released, with one slot until the first batch is judged, as
            a release lands just after a batch started; then 0 slots while
            released, as the real manager reports.
            """

            dead_after = 5
            state = {"released": True, "judged": False, "resumed": False}

            def __contains__(self, name):
                return name == "rel"

            def shared_dir(self, name):
                return str(d)

            def is_released(self, name):
                self.state["judged"] = True
                return self.state["released"]

            def ready_slots(self, name):
                if self.state["resumed"]:
                    return 1
                return 0 if self.state["judged"] else 1

        stub = StubManager()
        test = self

        def resume_later():
            # the first batch's job was cancelled: resume with a worker
            wait_for(lambda: stub.state["judged"])
            (d / "control" / "drain").unlink()
            test.start_worker(d)
            stub.state["released"] = False
            stub.state["resumed"] = True

        threading.Thread(target=resume_later, daemon=True).start()
        pool = self.pool([entry])
        pool["disable_after"] = 1  # one counted failure would drop the entry
        pool["max_attempts"] = 1  # one counted attempt would stop the stage
        stats = run_stage_on_pool(
            "fp",
            tasks,
            pool,
            stage,
            forward_common_files=[],
            forward_files=["in.txt"],
            backward_files=["result.out", "slot.txt"],
            pilots=stub,
        )
        self.assertEqual(stats["rel"]["tasks"], 1)
        self.assertEqual(stats["rel"]["failures"], 0)
        self.assertEqual(stats["rel"]["batches"], 2)  # the cancelled one, then
        self.assertEqual(self.runs("rel"), dict.fromkeys(tasks, 1))
        with open(stage / "dispatch_record.json") as fp:
            self.assertEqual(json.load(fp)["attempts"], {})

    def test_work_waits_for_a_pilot_to_start(self):
        stage, tasks = self.make_tasks(2)
        entry = self.counted(self.entry("late"), "late")
        manager = PilotManager(
            self.run_dir, self.pool([entry]), poll=POLL, dead_after=5
        )
        self.managers.append(manager)
        # the manager starts its pilots a moment after the stage begins
        threading.Timer(1.0, manager.start).start()
        stats = self.dispatch(stage, tasks, [entry], manager)
        self.assertEqual(stats["late"]["tasks"], 2)
        self.assertEqual(self.runs("late"), dict.fromkeys(tasks, 1))

    def test_pilot_entry_without_a_manager_is_refused(self):
        stage, tasks = self.make_tasks(1)
        entry = self.entry("lonely")
        with self.assertRaises(ValueError) as ctx:
            run_stage_on_pool("fp", tasks, self.pool([entry]), stage, pilots=None)
        self.assertIn("dpgen run", str(ctx.exception))


class TestStartPilots(ManagerTestBase):
    """dpgen run's hook: a manager only when the fp pool has pilots."""

    def test_no_pilot_entries_no_manager(self):
        entry = self.entry("a")
        del entry["pilot"]
        mdata = {"dispatch_pools": {"fp": self.pool([entry, dict(entry, name="b")])}}
        self.assertIsNone(pilot_module.start_pilots(mdata, self.run_dir))
        self.assertIsNone(pilot_module.start_pilots({}, self.run_dir))

    def test_pilot_entries_start_a_manager(self):
        mdata = {"dispatch_pools": {"fp": self.pool([self.entry("a")])}}
        manager = pilot_module.start_pilots(
            mdata, self.run_dir, poll=POLL, dead_after=5
        )
        self.managers.append(manager)
        self.assertIs(pilot_module.active_manager(), manager)
        self.assertTrue(wait_for(lambda: manager.ready_slots("a") == 1))
        manager.stop(final=True)
        self.assertIsNone(pilot_module.active_manager())


class TestPilotConfig(unittest.TestCase):
    def entry(self, **extra):
        entry = {
            "command": "vasp_std",
            "machine": {
                "batch_type": "Shell",
                "context_type": "local",
                "local_root": "./",
                "remote_root": "/tmp/dpgen_pilot_cfg",
            },
            "resources": {"number_node": 1, "cpu_per_node": 4, "group_size": 1},
        }
        entry.update(extra)
        return entry

    def test_pilot_block_and_options_pass(self):
        converted = convert_mdata(
            {
                "fp": [
                    self.entry(
                        pilot={"slots": 2, "slot_env": [{"A": "0"}, {"A": "1"}]}
                    ),
                    self.entry(),
                ],
                "dispatch": {"fp": {"pilot_heartbeat": 30, "pilot_head_timeout": 3600}},
            },
            pool_stages=POOL_STAGES,
        )
        pool = converted["dispatch_pools"]["fp"]
        self.assertEqual(pool["entries"][0]["pilot"]["slots"], 2)
        self.assertNotIn("pilot", pool["entries"][1])
        self.assertEqual(pool["pilot_heartbeat"], 30)
        self.assertEqual(pool["pilot_head_timeout"], 3600)

    def test_bad_pilot_block_is_named(self):
        with self.assertRaises(ValueError) as ctx:
            convert_mdata(
                {
                    "fp": [
                        self.entry(),
                        self.entry(pilot={"slots": 2, "slot_env": [{}]}),
                    ]
                },
                pool_stages=POOL_STAGES,
            )
        self.assertIn("entry1", str(ctx.exception))
        self.assertIn("slot_env", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
