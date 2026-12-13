"""Tests for the pool and the Pilot batch type (packet P11c).

The third review's reproductions, turned into assertions: give-backs that
are nobody's fault count as an attempt after GIVE_BACKS_PER_ATTEMPT of
them, a dropped pilot entry's inbox jobs are taken back and its pilots
stopped, a failed read of the give-back markers is entry trouble and
judges nothing, kill() reports a failed command, the inbox write carries
no raw newline, and an inbox write that failed before anything was
written ends in a give back and a finished stage.

Everything runs locally, as in test_pilot.py.  The helpers are copied
from TestPoolOnPilotsV3, not subclassed, so these tests own their
fixtures and the parent's tests are not run twice.
"""

import io
import json
import logging
import os
import signal
import threading
import time
import unittest
from unittest import mock

import dpdispatcher
from dpdispatcher import Machine, Resources, Submission, Task

import dpgen  # noqa: F401 - registers the Pilot batch type
from dpgen.dispatcher import pool as pool_module
from dpgen.dispatcher.pilot import Pilot, posix_sh
from dpgen.dispatcher.pool import _PoolDispatcher, run_stage_on_pool

from .test_pilot import HEARTBEAT, ManagerTestBase, wait_for
from .test_pilot_v3_manager import worker_pids

# the pool constant once P11c is in; before, the give-back rule under test
GIVE_BACKS = getattr(pool_module, "GIVE_BACKS_PER_ATTEMPT", 3)


class StubPilots:
    """A PilotManager stand-in with fixed slots, recording drop and restore.

    The pool only ever asks an entry for slots, its shared folder and
    whether it is released; the calls under test are drop and restore.
    """

    dead_after = 5

    def __init__(self, dirs, slots=1):
        self.dirs = dict(dirs)
        self.slots = slots
        self.dropped = []  # (entry name, phrase) the pool dropped
        self.restored = []  # entry names a stage start restored

    def __contains__(self, name):
        return name in self.dirs

    def shared_dir(self, name):
        return str(self.dirs[name])

    def is_released(self, name):
        return False

    def describe(self, name):
        return f"{self.slots} slots running"

    def ready_slots(self, name):
        return self.slots

    def drop(self, name, reason):
        self.dropped.append((name, reason))

    def restore(self, name):
        self.restored.append(name)


class PoolPilotTestBase(ManagerTestBase):
    """The fixtures of TestPoolOnPilotsV3 (copied, see the module docstring)."""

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

    def dispatch(self, stage, tasks, entries, manager, **pool_opts):
        pool = self.pool(entries)
        pool.update(pool_opts)
        return run_stage_on_pool(
            "fp",
            tasks,
            pool,
            stage,
            forward_common_files=[],
            forward_files=["in.txt"],
            backward_files=["result.out", "slot.txt"],
            pilots=manager,
        )

    def attempts(self, stage):
        with open(stage / "dispatch_record.json") as fp:
            return json.load(fp)["attempts"]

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

    def submitted(self, d, commands, dead_after=300):
        machine = self.machine(d, dead_after=dead_after)
        sub = self.submission(machine, commands)
        sub.update_submission_state()
        sub.upload_jobs()
        sub.handle_unexpected_submission_state(continue_on_failure=True)
        return machine, sub

    def run_limited(self, call, seconds):
        """Run call() in a daemon thread, wait `seconds`; (thread, result).

        The result holds {"stats": ...} or {"error": ...}; a live thread
        after the wait is the looping stage the test is there to rule out.
        """
        result = {}

        def go():
            try:
                result["stats"] = call()
            except BaseException as e:  # noqa: BLE001
                result["error"] = e

        thread = threading.Thread(target=go, daemon=True)
        thread.start()
        thread.join(seconds)
        return thread, result


class TestGiveBackStrikes(PoolPilotTestBase):
    """A task given back again and again is eventually counted (item 1)."""

    def test_a_task_longer_than_every_pilot_gives_up(self):
        """repro_walltime_loop.py / s2_walltime_loop.py turned around: a task
        that outlives every pilot ("terminated" by its walltime each time)
        is given back, requeued and run for ever.  The 3rd give back counts
        as one attempt, so with max_attempts 1 the stage gives up after it.
        """
        stage, tasks = self.make_tasks(1)
        entry = self.counted(self.entry("wt"), "wt")
        entry["command"] = entry["command"] + "; sleep 300"  # never fits a pilot
        d = self.shared("wt_shared", kill_grace=1)
        (d / "given_back").mkdir()
        stub = StubPilots({"wt": d})
        state = {"n": 1, "proc": self.start_worker(d, "p0001"), "done": False}

        def scheduler():  # plays the scheduler: TERM the pilot at its walltime
            while not state["done"]:
                if any((d / "running").glob("*.p*.0")):
                    time.sleep(0.5)
                    state["proc"].send_signal(signal.SIGTERM)
                    state["proc"].wait(timeout=20)
                    state["n"] += 1
                    state["proc"] = self.start_worker(d, f"p{state['n']:04d}")
                time.sleep(0.1)

        watcher = threading.Thread(target=scheduler, daemon=True)
        watcher.start()
        try:
            thread, result = self.run_limited(
                lambda: self.dispatch(
                    stage, tasks, [entry], stub, max_attempts=1, disable_after=1
                ),
                120,
            )
        finally:
            state["done"] = True
        self.assertFalse(thread.is_alive(), "the stage never gave up on the task")
        self.assertIsInstance(result.get("error"), RuntimeError, result)
        self.assertIn(tasks[0], str(result["error"]))
        self.assertEqual(self.attempts(stage), {tasks[0]: 1})
        self.assertEqual(self.runs("wt"), {tasks[0]: GIVE_BACKS})
        self.assertEqual([name for name, _ in stub.dropped], ["wt"])
        self.assertIn(
            f"given back {GIVE_BACKS} times (last: pilot stopped: terminated)",
            stub.dropped[0][1],
        )

    def test_a_never_landing_inbox_write_ends_with_an_error(self):
        """s1_inbox_always_fails.py / repro_uncertain_loop.py turned around:
        the inbox write fails every time, the job is found in no folder and
        given back "missing", uncounted, for ever.  The 3rd give back counts,
        so the stage ends with an error instead.
        """
        stage, tasks = self.make_tasks(1)
        entry = self.counted(self.entry("unc"), "unc")
        d = self.shared("unc_shared")
        (d / "given_back").mkdir()
        stub = StubPilots({"unc": d})
        self.start_worker(d)  # a job that does land should run, not loop
        real_load = pool_module.Machine.load_from_dict
        starts = []
        limit = [GIVE_BACKS + 6]

        def load_broken(machine_dict):
            machine = real_load(machine_dict)
            real_call = machine.context.block_call

            def block_call(command):
                if "/inbox/." in command:  # the inbox write fails, always
                    return 1, None, io.BytesIO(b""), io.BytesIO(b"Permission denied")
                return real_call(command)

            machine.context.block_call = block_call
            return machine

        real_start = _PoolDispatcher._start_batch

        def counting_start(self_, batch, stats):
            starts.append(batch.batch_id)
            if len(starts) > limit[0]:  # a looping stage is stopped, not run out
                raise AssertionError(f"{len(starts)} batches started, no give-up")
            return real_start(self_, batch, stats)

        with (
            mock.patch.object(
                pool_module.Machine, "load_from_dict", staticmethod(load_broken)
            ),
            mock.patch.object(Pilot, "missing_after", 0.3),
            mock.patch.object(_PoolDispatcher, "_start_batch", counting_start),
        ):
            thread, result = self.run_limited(
                lambda: self.dispatch(
                    stage, tasks, [entry], stub, max_attempts=1, disable_after=1
                ),
                120,
            )
        self.assertFalse(thread.is_alive(), "the stage still loops")
        self.assertIsInstance(result.get("error"), RuntimeError, result)
        self.assertIn(tasks[0], str(result["error"]))
        self.assertEqual(self.attempts(stage), {tasks[0]: 1})

    def test_released_give_backs_are_never_counted(self):
        """Five times "released" is dpgen's own doing (a drained entry takes
        its waiting jobs back): no attempt, no failure, and the stage ends
        once the entry runs jobs again.  The give-back log line names the
        reasons, not "released or lost with their pilot".
        """
        stage, tasks = self.make_tasks(1)
        entry = self.counted(self.entry("rel5"), "rel5")
        d = self.shared("rel5_shared")
        (d / "given_back").mkdir()
        stub = StubPilots({"rel5": d})
        drain = d / "control" / "drain"
        drain.touch()  # every waiting job is taken back on the first check
        stop = threading.Event()
        test = self

        def drainer():  # keep draining, until the 5th give back
            while not stop.wait(0.05):
                drain.touch()

        def fixer():
            threading.Thread(target=drainer, daemon=True).start()
            self.assertTrue(
                wait_for(
                    lambda: len(list((d / "given_back").glob("*"))) >= GIVE_BACKS + 2
                ),
                "jobs were not given back released",
            )
            stop.set()
            drain.unlink()
            test.start_worker(d)  # from here the entry works again

        threading.Thread(target=fixer, daemon=True).start()
        previous = logging.root.manager.disable
        logging.disable(logging.NOTSET)
        try:
            with self.assertLogs("dpgen", level="INFO") as logs:
                stats = self.dispatch(stage, tasks, [entry], stub)
        finally:
            logging.disable(previous)
        self.assertEqual(stats["rel5"]["tasks"], 1)
        self.assertEqual(stats["rel5"]["failures"], 0, "released give back counted")
        self.assertEqual(self.attempts(stage), {})
        self.assertEqual(self.runs("rel5"), dict.fromkeys(tasks, 1))
        self.assertEqual(stub.dropped, [])
        joined = "\n".join(logs.output)
        self.assertNotIn("released or lost with their pilot", joined)
        self.assertRegex(
            joined, r"gives \d+ tasks back to the queue \(released x\d+; not counted\)"
        )


class TestDroppedPilotEntry(PoolPilotTestBase):
    """A dropped pilot entry: jobs taken back, pilots stopped (item 2)."""

    def test_an_unreachable_dropped_pilot_entry_takes_its_jobs_back(self):
        """s3_unreachable_pilot_dropped.py turned around: the last failed
        reconnect left the entry's machine None, so the give-up never took
        the inbox job back; when the machine came back its pilot ran the
        stale job and the task ran twice.  The take back builds its own
        connection, and the pool tells the pilot manager to drop the entry.
        """
        stage, tasks = self.make_tasks(1)
        pil = self.counted(self.entry("pil"), "pil")
        norm = self.counted(self.entry("norm"), "norm")
        del norm["pilot"]
        d = self.shared("pil_shared")
        (d / "given_back").mkdir()
        stub = StubPilots({"pil": d})
        down = threading.Event()  # every connection to "pil" fails
        answering = threading.Event()  # ... but answered at the give-up

        real_load = _PoolDispatcher._load_machine
        real_poll = _PoolDispatcher._poll_batch
        real_give_up = _PoolDispatcher._give_up_entry

        def load(self_, entry):
            if entry.name == "pil" and down.is_set() and not answering.is_set():
                raise ConnectionRefusedError("ssh: connect to host: refused")
            if entry.name == "norm" and not down.is_set():
                # keep "norm" from taking the task before "pil" has it
                raise ConnectionRefusedError("norm not yet")
            return real_load(self_, entry)

        def poll(self_, batch):
            entry = self_.entries[batch.entry_index]
            if entry.name == "pil" and any((d / "inbox").iterdir()):
                down.set()  # the batch is in flight: "pil" goes away now
                self_._entry_trouble(entry, batch, ConnectionResetError("gone"))
                return None
            return real_poll(self_, batch)

        def give_up(self_, entry, inflight, busy, seconds):
            if entry.name == "pil":
                answering.set()  # the cluster answers again by the give-up
            return real_give_up(self_, entry, inflight, busy, seconds)

        pool = self.pool([pil, norm])
        pool["unreachable_timeout"] = 2.5
        with (
            mock.patch.object(_PoolDispatcher, "_load_machine", load),
            mock.patch.object(_PoolDispatcher, "_poll_batch", poll),
            mock.patch.object(_PoolDispatcher, "_give_up_entry", give_up),
            mock.patch.object(pool_module.dlog, "warning") as warn,
        ):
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
        self.assertEqual(stats["pil"]["tasks"], 0)
        self.assertEqual(stats["norm"]["tasks"], 1)
        self.assertEqual(list((d / "inbox").iterdir()), [], "stale inbox job")
        given = {p.name: p.read_text().strip() for p in (d / "given_back").iterdir()}
        self.assertEqual(len(given), 1, given)
        self.assertEqual(next(iter(given.values())), "killed")
        self.assertEqual([name for name, _ in stub.dropped], ["pil"])
        self.assertTrue(
            stub.dropped[0][1].startswith("dropped after being unreachable")
        )
        warnings = "\n".join(c[0][0] for c in warn.call_args_list)
        self.assertNotIn("cancel them if they are still queued", warnings)
        # the entry comes back: nothing of its old batch is left to run
        self.start_worker(d, "late")
        time.sleep(2.0)
        self.assertEqual(self.runs("norm"), dict.fromkeys(tasks, 1))
        self.assertEqual(self.runs("pil"), {})

    def test_a_pilot_entry_dropped_for_failed_batches_is_dropped(self):
        """A pilot entry dropped by its failure streak keeps no pilots
        either: the pool calls the manager's drop once, with the phrase its
        warning uses.
        """
        stage, tasks = self.make_tasks(1)
        entry = self.entry("bad")
        entry["command"] = "exit 1"  # every batch comes back failed
        d = self.shared("bad_shared")
        stub = StubPilots({"bad": d})
        self.start_worker(d)
        with self.assertRaises(RuntimeError) as ctx:
            self.dispatch(stage, tasks, [entry], stub, disable_after=1)
        self.assertIn("every entry dropped", str(ctx.exception))
        self.assertEqual([name for name, _ in stub.dropped], ["bad"])
        self.assertTrue(stub.dropped[0][1].startswith("dropped after 1 failed batches"))

    def test_a_stage_start_restores_every_pilot_entry(self):
        """A rerun gives every entry a new chance, pilot entries included:
        restore is called for each of them when run() starts.
        """
        stage = self.root / "stage"
        stage.mkdir()
        d1 = self.shared("r1_shared")
        d2 = self.shared("r2_shared")
        entries = [self.entry("r1"), self.entry("r2")]
        stub = StubPilots({"r1": d1, "r2": d2})
        run_stage_on_pool("fp", [], self.pool(entries), stage, pilots=stub)
        self.assertEqual(sorted(stub.restored), ["r1", "r2"])

    def test_a_dropped_batch_of_an_entry_gone_from_the_pool_says_pilot(self):
        """A record's in-flight batch of an entry no longer in the pool is
        lost with the pilot message: its job ids are pilot job names in the
        entry's shared folder, not scheduler jobs to cancel.
        """
        stage, tasks = self.make_tasks(1)
        entry = self.counted(self.entry("pk"), "pk")
        d = self.shared("pk_shared")
        stub = StubPilots({"pk": d})
        self.start_worker(d)

        def killed(self_, *a, **k):
            raise KeyboardInterrupt("dpgen killed")

        with mock.patch.object(_PoolDispatcher, "_finish_batch", killed):
            with self.assertRaises(KeyboardInterrupt):
                self.dispatch(stage, tasks, [entry], stub)
        with open(stage / "dispatch_record.json") as fp:
            record = json.load(fp)
        self.assertTrue(record["in_flight"][0]["pilot"], "record says pilot")

        norm = self.counted(self.entry("norm"), "norm")
        del norm["pilot"]
        with mock.patch.object(pool_module.dlog, "warning") as warn:
            stats = self.dispatch(stage, tasks, [norm], None)
        warnings = "\n".join(c[0][0] for c in warn.call_args_list)
        self.assertIn("pilot job names in that entry's shared folder", warnings)
        self.assertNotIn("cancel them if they are still queued", warnings)
        self.assertEqual(stats["norm"]["tasks"], 1)


class TestMarkerReadTrouble(PoolPilotTestBase):
    """A failed read of the give-back markers is entry trouble (item 3)."""

    def released_entry(self, name):
        """A stage with one counted task and an entry whose pilots are
        released (as in TestPoolOnPilotsV3): drain first, resume when the
        first job was taken back.
        """
        stage, tasks = self.make_tasks(1)
        entry = self.counted(self.entry(name), name)
        d = self.shared(f"{name}_shared")
        (d / "given_back").mkdir()
        (d / "control" / "drain").touch()
        test = self

        class StubManager:
            dead_after = 5

            def __init__(self):
                self.state = {"resumed": False}

            def __contains__(self, other):
                return other == name

            def shared_dir(self, other):
                return str(d)

            def is_released(self, other):
                return not self.state["resumed"]

            def describe(self, other):
                return "released (`dpgen pilots resume` takes it back)"

            def ready_slots(self, other):
                if self.state["resumed"]:
                    return 1
                return 0 if any((d / "given_back").glob("*")) else 1

            def drop(self, other, reason):
                pass

            def restore(self, other):
                pass

        stub = StubManager()

        def resume_later():
            wait_for(lambda: any((d / "given_back").glob("*")))
            time.sleep(0.5)
            (d / "control" / "drain").unlink()
            test.start_worker(d)
            stub.state["resumed"] = True

        return stage, tasks, entry, d, stub, resume_later

    def test_a_failed_marker_read_judges_nothing(self):
        """s6_read_fails_after_reconnect.py turned around: the record was
        already changed when the marker read failed, so the fallback to the
        new machine's empty memory counted the release against the task and
        the entry.  The read comes before the record changes, and its
        failure is entry trouble: the batch stays in flight and is judged
        after the reconnect, with nothing against anybody.
        """
        stage, tasks, entry, d, stub, resume_later = self.released_entry("rel")
        threading.Thread(target=resume_later, daemon=True).start()
        real_dl = dpdispatcher.Submission.download_jobs
        real_read = Pilot.given_back_ids
        calls = {"dl": 0, "read": 0}

        def flaky_dl(self_, *a, **k):
            calls["dl"] += 1
            if calls["dl"] == 1:
                raise ConnectionResetError("ssh hiccup")
            return real_dl(self_, *a, **k)

        def flaky_read(self_, ids):
            calls["read"] += 1
            if calls["read"] == 1:
                raise ConnectionResetError("ssh hiccup again")
            return real_read(self_, ids)

        with (
            mock.patch.object(dpdispatcher.Submission, "download_jobs", flaky_dl),
            mock.patch.object(Pilot, "given_back_ids", flaky_read),
        ):
            stats = self.dispatch(
                stage, tasks, [entry], stub, max_attempts=3, disable_after=5
            )
        self.assertEqual(calls["read"], 2, calls)  # one failure, then the real read
        self.assertEqual(stats["rel"]["tasks"], 1)
        self.assertEqual(stats["rel"]["failures"], 0, "give back counted as failure")
        self.assertEqual(self.attempts(stage), {})
        self.assertEqual(self.runs("rel"), dict.fromkeys(tasks, 1))


class TestKillAndInboxWrite(PoolPilotTestBase):
    """kill() reports failure, do_submit sends no newline (items 4 and 5)."""

    def test_a_failing_take_back_is_reported(self):
        """Item 4: kill() threw its return code away, so the pool said a
        dropped batch's jobs were taken back when cancel/ could not be
        written at all.  kill raises, and _take_pilot_jobs_back says False.
        """
        stage, tasks = self.make_tasks(1)  # noqa: F841 (the stage is the submission root)
        d = self.shared("kill_shared")
        machine, sub = self.submitted(d, ["exit 0"])
        job = sub.belonging_jobs[0]
        os.chmod(d / "cancel", 0o555)
        try:
            with self.assertRaises(RuntimeError) as ctx:
                machine.kill(job)
            self.assertIn("return code", str(ctx.exception))
            entry = self.entry("kb")
            disp = _PoolDispatcher(
                "fp",
                self.pool([entry]),
                str(self.root / "stage"),
                forward_files=["in.txt"],
                backward_files=["result.out"],
                pilots=StubPilots({"kb": d}),
            )
            self.assertFalse(disp._take_pilot_jobs_back(disp.entries[0], [job.job_id]))
        finally:
            os.chmod(d / "cancel", 0o755)

    def test_the_inbox_write_carries_no_raw_newline(self):
        """Item 5: the inbox entry was one quoted string with a newline in
        it; a csh/tcsh login shell rejects that ("Unmatched '"'"'."'"'"'"), so
        every inbox write fails on such an account.  The two lines are two
        quoted printf arguments, and the file holds exactly its two lines.
        """
        d = self.shared()
        machine, sub = self.submitted(d, ["exit 0"])
        job = sub.belonging_jobs[0]
        recorded = []
        real_call = machine.context.block_call

        def spy(command):
            recorded.append(command)
            return real_call(command)

        machine.context.block_call = spy
        new_id = machine.do_submit(job)
        writes = [c for c in recorded if "/inbox/." in c]
        self.assertEqual(len(writes), 1, recorded)
        self.assertNotIn("\n", writes[0], "raw newline in the inbox command")
        self.assertEqual(
            (d / "inbox" / new_id).read_text().splitlines(),
            [str(machine.context.remote_root), job.script_file_name],
        )


class TestUncertainInboxNeverLanded(PoolPilotTestBase):
    """The inbox write failed before anything was written (item 6)."""

    def test_an_inbox_write_that_never_landed_is_given_back(self):
        """test_an_uncertain_inbox_write_holds_the_batch covers the job that
        reached the inbox; this is the other branch: the write fails with
        nothing written.  The batch is held, the job is found in no folder,
        given back "missing" after missing_after, its task returns to the
        queue, and the stage finishes once the inbox works.
        """
        stage, tasks = self.make_tasks(1)
        entry = self.counted(self.entry("nob"), "nob")
        d = self.shared("nob_shared")
        (d / "given_back").mkdir()
        stub = StubPilots({"nob": d})
        os.chmod(d / "inbox", 0o555)  # the first submission's write fails
        test = self
        told = {"failed_once": False}
        real_load = pool_module.Machine.load_from_dict

        def load_once_broken(machine_dict):
            machine = real_load(machine_dict)
            real_call = machine.context.block_call

            def block_call(command):
                ret, stdin, stdout, stderr = real_call(command)
                if "/inbox/." in command and ret != 0 and not told["failed_once"]:
                    # nothing was written: the inbox opens again from here,
                    # and a worker is there to take the next job
                    told["failed_once"] = True
                    os.chmod(d / "inbox", 0o755)
                    test.start_worker(d)
                return ret, stdin, stdout, stderr

            machine.context.block_call = block_call
            return machine

        try:
            with (
                mock.patch.object(
                    pool_module.Machine,
                    "load_from_dict",
                    staticmethod(load_once_broken),
                ),
                mock.patch.object(Pilot, "missing_after", 0.3),
            ):
                stats = self.dispatch(
                    stage, tasks, [entry], stub, max_attempts=3, disable_after=5
                )
        finally:
            os.chmod(d / "inbox", 0o755)
        self.assertTrue(told["failed_once"])
        self.assertEqual(stats["nob"]["tasks"], 1)
        self.assertEqual(stats["nob"]["failures"], 0)
        self.assertEqual(self.attempts(stage), {})  # one give back is not three
        self.assertEqual(self.runs("nob"), dict.fromkeys(tasks, 1))


class TestDropReachesTheManager(PoolPilotTestBase):
    """The pool's drop, end to end with the real pilot manager (the tests
    above record the call on a stub; the manager's own tests call drop by
    hand): a pilot entry the pool drops for its failed batches loses its
    pilots at once, its shared folder goes and stays gone, and nothing is
    submitted for it again while the stage finishes on the other entry.
    """

    def test_a_dropped_pilot_entry_loses_its_pilots(self):
        stage, tasks = self.make_tasks(4)
        bad = self.entry("bad", max_jobs=2)
        bad["command"] = "exit 1"  # every batch on it comes back failed
        normal = self.counted(self.entry("norm"), "norm")
        del normal["pilot"]
        manager = self.manager([bad, normal])
        self.assertTrue(wait_for(lambda: manager.ready_slots("bad") == 2))
        d = self.d("bad")
        self.assertEqual(len(worker_pids(d)), 2)

        stats = self.dispatch(stage, tasks, [bad, normal], manager, disable_after=1)
        self.assertEqual(self.runs("norm"), dict.fromkeys(tasks, 1))
        self.assertEqual(stats["bad"]["failures"], 1)

        entry = manager.entries["bad"]
        self.assertTrue(
            wait_for(lambda: entry.cleared, timeout=20),
            "the manager never stopped the dropped entry's pilots",
        )
        self.assertEqual(entry.pilots, {})
        self.assertTrue(
            wait_for(lambda: not worker_pids(d), timeout=20),
            "a worker of the dropped entry still runs",
        )
        self.assertFalse(d.exists(), "the dropped entry's shared folder is back")
        self.assertEqual(manager.ready_slots("bad"), 0)
        self.assertIn("dropped by the pool", manager.describe("bad"))
        next_after = entry.next
        time.sleep(10 * HEARTBEAT)
        self.assertEqual(entry.next, next_after, "a pilot was submitted again")
        self.assertFalse(d.exists())


class TestNoNewlineReachesTheLoginShell(unittest.TestCase):
    """Rule 8 of the packets, held by posix_sh itself: a command with a
    newline would fail on every csh or tcsh account, so it is refused
    before it is sent rather than found on such a cluster.
    """

    def test_posix_sh_refuses_a_newline(self):
        with self.assertRaises(ValueError):
            posix_sh("printf %s 'a\nb' > f")
        self.assertEqual(
            posix_sh("printf '%s\\n' a b"), "sh -c 'printf '\"'\"'%s\\n'\"'\"' a b'"
        )
