"""Tests for the P3b restart of the pool dispatcher.

Local fake machines as in P3a.  A stage is interrupted either by raising
an exception between two polls of the dispatcher loop (the module's
`time` is stubbed) or by killing the forked child process that runs the
stage; the background job scripts of a killed child go on running, as
they do when a real stage dies.  The fake command counts its runs per
task, so a test sees directly whether anything was submitted again.
"""

import json
import logging
import multiprocessing
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path

from dpgen.dispatcher import pool as pool_module
from dpgen.dispatcher.pool import RECORD_NAME, run_stage_on_pool

INTERVAL = 0.05
RESULT = "result.out"

_saved_levels = {}


def setUpModule():
    # the stage runs through dpdispatcher, whose logger would log INFO
    # records (to stdout and to ./dpdispatcher.log) for every job
    for name in ("dpgen", "dpdispatcher"):
        logger = logging.getLogger(name)
        _saved_levels[name] = logger.level
        logger.setLevel(logging.CRITICAL)


def tearDownModule():
    for name, level in _saved_levels.items():
        logging.getLogger(name).setLevel(level)


class PoolRestartTest(unittest.TestCase):
    class Interrupt(Exception):
        """Raised inside the dispatcher loop to stand for a crash."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="dpgen_pool_p3b_"))
        self.stage = self.root / "stage"
        self.stage.mkdir()
        self.runs = self.root / "runs"
        self.runs.mkdir()

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    # ------------------------------------------------------------ fixtures

    def make_tasks(self, count, stage=None):
        stage = Path(stage) if stage is not None else self.stage
        tasks = []
        for i in range(count):
            name = f"task.{i:03d}"
            folder = stage / name
            folder.mkdir()
            (folder / "in.txt").write_text(name + "\n")
            tasks.append(name)
        return tasks

    def counting_command(self, sleep=0.0, base=None):
        """Counts its own runs per task into <base>/runs/<task name>.

        The command runs in the task's remote folder, so the folder's
        name is the task name.  A task that runs twice bumps its count
        to 2, which is exactly what the restart tests look for.
        """
        runs = (Path(base) if base is not None else self.runs).as_posix()
        parts = [
            f'n=$(cat "{runs}/$(basename "$PWD")" 2>/dev/null || echo 0); '
            f'echo $((n+1)) > "{runs}/$(basename "$PWD")";'
        ]
        if sleep:
            parts.append(f"sleep {sleep};")
        parts.append("touch result.out;")
        return " ".join(parts)

    def run_count(self, task, base=None):
        runs = Path(base) / "runs" if base is not None else self.runs
        path = runs / task
        if not path.is_file():
            return 0
        return int(path.read_text().strip())

    def entry(self, name, command, max_jobs=1, group_size=1, resources=None, base=None):
        root = Path(base) if base is not None else self.root
        remote_root = root / f"remote_{name}"
        remote_root.mkdir(exist_ok=True)
        return {
            "name": name,
            "max_jobs": max_jobs,
            "group_size": group_size,
            "accept": {},
            "command": command,
            "machine": {
                "batch_type": "Shell",
                "context_type": "local",
                "local_root": "./",
                "remote_root": str(remote_root),
            },
            "resources": dict(resources or {"num_cores": 1}),
        }

    def dispatch(self, tasks, entries, stage=None, max_attempts=3, **kwargs):
        pool = {
            "entries": entries,
            "max_attempts": max_attempts,
            "disable_after": 2,
            "check_interval": kwargs.pop("check_interval", INTERVAL),
        }
        return run_stage_on_pool(
            "fp",
            tasks,
            pool,
            stage if stage is not None else self.stage,
            forward_common_files=[],
            forward_files=["in.txt"],
            backward_files=[RESULT],
            **kwargs,
        )

    def read_record(self, stage=None):
        path = (Path(stage) if stage is not None else self.stage) / RECORD_NAME
        with open(path) as fp:
            return json.load(fp)

    def assert_all_finished(self, tasks, stage=None):
        for task in tasks:
            folder = (Path(stage) if stage is not None else self.stage) / task
            self.assertTrue((folder / RESULT).is_file(), f"{task} has no result")

    # ------------------------------------------------------- interruption

    def run_interrupted(self, tasks, entries, when, **kwargs):
        """Dispatch, raising Interrupt at the first poll boundary `when`
        accepts; `when(polls)` sees the loop's poll count.  Fails if the
        stage finished before it could be interrupted.
        """
        real = pool_module.time

        class StubTime:
            def __init__(self):
                self.time = real.time
                self.polls = 0

            def sleep(self, seconds):
                real.sleep(seconds)
                self.polls += 1
                if when(self.polls):
                    raise PoolRestartTest.Interrupt

        stub = StubTime()
        pool_module.time = stub
        try:
            self.dispatch(tasks, entries, **kwargs)
        except PoolRestartTest.Interrupt:
            return stub.polls
        finally:
            pool_module.time = real
        self.fail("the stage finished before it could be interrupted")

    def inflight_of(self, record, entry):
        return [rec for rec in record["in_flight"] if rec["entry"] == entry]

    # ---------------------------------------------------------- restarts

    def test_finished_tasks_are_not_run_again(self):
        """A stage interrupted after some batches finished reruns only
        the rest; finished tasks are never touched again.
        """
        tasks = self.make_tasks(12)
        entries = [self.entry("fast", self.counting_command(sleep=0.02))]
        self.run_interrupted(
            tasks,
            entries,
            when=lambda polls: (
                (polls >= 5 and len(self.read_record()["finished"]) >= 3) or polls >= 60
            ),
        )
        record = self.read_record()
        self.assertGreaterEqual(len(record["finished"]), 3)
        self.assertLess(len(record["finished"]), len(tasks))

        self.dispatch(tasks, entries)
        self.assert_all_finished(tasks)
        for task in tasks:
            self.assertEqual(self.run_count(task), 1, f"{task} ran a second time")
        self.assertEqual(set(self.read_record()["finished"]), set(tasks))

        # a stage whose record has everything finished starts no batch at all
        stats = self.dispatch(tasks, entries)
        self.assertEqual(sum(entry_stats["tasks"] for entry_stats in stats.values()), 0)
        for task in tasks:
            self.assertEqual(self.run_count(task), 1)

    def test_inflight_batch_is_reattached_not_resubmitted(self):
        """A batch running when the stage died is picked up again: the
        same job, not a new submission, and the work completes.
        """
        tasks = self.make_tasks(4)
        slow = self.entry("slow", self.counting_command(sleep=2.0))
        fast = self.entry("fast", self.counting_command(sleep=0.02))
        self.run_interrupted(
            tasks,
            [slow, fast],
            when=lambda polls: polls >= 3 and self.run_count("task.000") >= 1,
        )
        record = self.read_record()
        inflight = self.inflight_of(record, "slow")
        self.assertEqual(len(inflight), 1)
        self.assertEqual(inflight[0]["tasks"], ["task.000"])
        self.assertTrue(inflight[0]["hash"])
        self.assertTrue(inflight[0]["job_ids"], "no job IDs were recorded")

        observed = []
        original = pool_module.Submission.try_recover_from_json

        def probing(submission):
            had_json = submission.machine.context.check_file_exists(
                f"{submission.submission_hash}.json"
            )
            original(submission)
            job_ids = sorted(str(job.job_id) for job in submission.belonging_jobs)
            observed.append((submission.submission_hash, had_json, job_ids))

        pool_module.Submission.try_recover_from_json = probing
        try:
            self.dispatch(tasks, [slow, fast])
        finally:
            pool_module.Submission.try_recover_from_json = original

        self.assert_all_finished(tasks)
        self.assertEqual(
            self.run_count("task.000"), 1, "the in-flight batch was submitted again"
        )
        recovered = [o for o in observed if o[0] == inflight[0]["hash"]]
        self.assertEqual(len(recovered), 1, "the batch was not reattached once")
        self.assertTrue(
            recovered[0][1], "the batch's <hash>.json was not there to recover from"
        )
        self.assertEqual(set(recovered[0][2]), set(inflight[0]["job_ids"]))

    def test_tasks_of_a_removed_entry_finish_elsewhere(self):
        """An in-flight batch whose entry vanished from the pool is
        dropped: its tasks count as one failed attempt and finish on
        another entry; its jobs stay untouched.
        """
        tasks = self.make_tasks(4)
        slow = self.entry("slow", self.counting_command(sleep=2.0))
        fast = self.entry("fast", self.counting_command(sleep=0.02))
        self.run_interrupted(
            tasks,
            [slow, fast],
            when=lambda polls: polls >= 3 and self.run_count("task.000") >= 1,
        )
        record = self.read_record()
        self.assertEqual(self.inflight_of(record, "slow")[0]["tasks"], ["task.000"])

        # tests/generator silences logging globally (logging.disable at
        # import); lift that for the capture and restore it right after,
        # assertLogs alone does not undo it
        previous_disable = logging.root.manager.disable
        logging.disable(logging.NOTSET)
        try:
            with self.assertLogs("dpgen", level="WARNING") as logs:
                self.dispatch(tasks, [fast])  # the slow entry is gone
        finally:
            logging.disable(previous_disable)
        joined = "\n".join(logs.output)
        self.assertIn("dropped", joined)

        self.assert_all_finished(tasks)
        self.assertEqual(self.run_count("task.000"), 2, "task was not retried")
        self.assertEqual(self.read_record()["attempts"].get("task.000"), 1)
        self.assertEqual(self.read_record()["in_flight"], [])

    def test_tasks_of_a_changed_entry_warn_and_retry(self):
        """A changed entry no longer matches its in-flight batch's hash:
        the batch is dropped with a warning that names its remote folder
        and job IDs, its tasks count as one failed attempt and finish.
        """
        tasks = self.make_tasks(4)
        slow = self.entry("slow", self.counting_command(sleep=2.0))
        fast = self.entry("fast", self.counting_command(sleep=0.02))
        self.run_interrupted(
            tasks,
            [slow, fast],
            when=lambda polls: polls >= 3 and self.run_count("task.000") >= 1,
        )
        record = self.read_record()
        rec = self.inflight_of(record, "slow")[0]

        slow_changed = self.entry(
            "slow",
            self.counting_command(sleep=0.02),
            resources={"num_cores": 1, "envs": {"DPGEN_CHANGED": "1"}},
        )
        previous_disable = logging.root.manager.disable  # as above
        logging.disable(logging.NOTSET)
        try:
            with self.assertLogs("dpgen", level="WARNING") as logs:
                self.dispatch(tasks, [slow_changed, fast])
        finally:
            logging.disable(previous_disable)
        joined = "\n".join(logs.output)
        self.assertIn("dropped", joined)
        self.assertIn(rec["hash"], joined)  # the remote folder to look in
        self.assertIn(rec["job_ids"][0], joined)  # the jobs to cancel
        self.assertIn("b0000", joined)  # the batch itself

        self.assert_all_finished(tasks)
        self.assertEqual(self.run_count("task.000"), 2)
        self.assertEqual(self.read_record()["attempts"].get("task.000"), 1)

    def test_batch_numbering_continues_after_the_record(self):
        """Batch numbers are never reused: after a restart, every new
        batch is numbered above every number the record mentioned.
        """
        tasks = self.make_tasks(6)
        slow = self.entry("slow", self.counting_command(sleep=2.0))
        fast = self.entry("fast", self.counting_command(sleep=0.02))
        self.run_interrupted(
            tasks,
            [slow, fast],
            when=lambda polls: polls >= 3 and self.run_count("task.000") >= 1,
        )
        record = self.read_record()
        recorded_numbers = [rec["batch"] for rec in record["in_flight"]]
        recorded_numbers.append(record["next_batch"] - 1)

        started = []
        original = pool_module._PoolDispatcher._start_batch

        def probing(dispatcher, batch, stats):
            started.append(batch.batch_id)
            return original(dispatcher, batch, stats)

        pool_module._PoolDispatcher._start_batch = probing
        try:
            self.dispatch(tasks, [slow, fast])
        finally:
            pool_module._PoolDispatcher._start_batch = original

        self.assert_all_finished(tasks)
        self.assertTrue(started, "the rerun started no new batch to check")
        for number in started:
            self.assertGreater(number, max(recorded_numbers))

    # ------------------------------------------------------- kill safety

    def _child_run(self, tasks, entries, stage):
        try:
            self.dispatch(tasks, entries, stage=stage)
        except Exception:  # the child is killed; anything it raises is noise
            pass

    def test_record_survives_random_kills(self):
        """SIGKILL at moments all over a running stage: the dispatch
        record is always complete JSON, never half written, and the
        stage can be brought to its end afterwards.
        """
        context = multiprocessing.get_context("fork")
        moments = [
            (0.05, False),
            (0.10, False),
            (0.20, False),
            (0.40, True),
            (0.80, False),
        ]
        for delay, run_to_end in moments:
            with self.subTest(delay=delay):
                base = self.root / f"kill_{delay:.2f}"
                stage = base / "stage"
                stage.mkdir(parents=True)
                (base / "runs").mkdir(parents=True)
                tasks = self.make_tasks(10, stage=stage)
                entries = [
                    self.entry(
                        "quick", self.counting_command(sleep=0.05, base=base), base=base
                    ),
                    self.entry(
                        "later", self.counting_command(sleep=0.05, base=base), base=base
                    ),
                ]
                child = context.Process(
                    target=self._child_run, args=(tasks, entries, stage)
                )
                child.start()
                time.sleep(delay)
                child.kill()  # SIGKILL: only atomic writes survived it
                child.join(timeout=30)

                record_file = stage / RECORD_NAME
                if record_file.exists():
                    json.loads(record_file.read_text())
                if run_to_end:
                    self.dispatch(tasks, entries, stage=stage)
                    self.assert_all_finished(tasks, stage=stage)

    def _crash_after_submit(self, tasks, entries, stage):
        """Run the stage and end the process the instant the batch's
        submit calls return: the jobs sit at the scheduler, but neither
        dpdispatcher's JSON nor the record names their IDs yet - the
        crash window of a kill there, held open in one deterministic spot.
        """
        from dpdispatcher.submission import Submission

        original = Submission.handle_unexpected_submission_state

        def crash_after_submit(submission, *args, **kwargs):
            original(submission, *args, **kwargs)
            os._exit(0)

        Submission.handle_unexpected_submission_state = crash_after_submit
        try:
            self.dispatch(tasks, entries, stage=stage)
        except Exception:  # pragma: no cover - the exit above wins
            pass

    def test_kill_between_submit_and_record_runs_the_task_once(self):
        """The gap between the scheduler taking a job and any local file
        naming its ID: a crash there reattaches through the IDs the entry
        still remembers and never submits the task a second time.
        """
        tasks = self.make_tasks(1)
        entries = [self.entry("slow", self.counting_command(sleep=1.0))]

        context = multiprocessing.get_context("fork")
        child = context.Process(
            target=self._crash_after_submit, args=(tasks, entries, self.stage)
        )
        child.start()
        # the submit returns before the job script itself begins: wait
        # for the run to show, then for the child to have ended
        deadline = time.time() + 30
        while self.run_count(tasks[0]) == 0 and time.time() < deadline:
            time.sleep(0.05)
        child.join(timeout=30)
        self.assertEqual(child.exitcode, 0)
        self.assertEqual(self.run_count(tasks[0]), 1)
        # the proof of the window: the record knows the batch, its job
        # IDs are in no local file dpdispatcher could recover
        record = self.read_record()
        self.assertEqual(record["in_flight"][0]["job_ids"], [])

        self.dispatch(tasks, entries)
        self.assert_all_finished(tasks)
        self.assertEqual(self.run_count(tasks[0]), 1)

    # ---------------------------------------------------- changed tasks

    def test_changed_task_list_stops_the_stage(self):
        """A stage folder whose tasks differ from the record's stops the
        rerun with a clear message instead of guessing.
        """
        tasks = self.make_tasks(2)
        entries = [self.entry("fast", self.counting_command(sleep=0.02))]
        self.dispatch(tasks, entries)
        self.assertEqual(set(self.read_record()["finished"]), set(tasks))

        (self.stage / "task.002").mkdir()
        (self.stage / "task.002" / "in.txt").write_text("task.002\n")
        with self.assertRaisesRegex(ValueError, "differ"):
            self.dispatch(tasks + ["task.002"], entries)
        # and the other way round: a task the folder no longer has
        with self.assertRaisesRegex(ValueError, "differ"):
            self.dispatch(tasks[1:], entries)


if __name__ == "__main__":
    unittest.main()
