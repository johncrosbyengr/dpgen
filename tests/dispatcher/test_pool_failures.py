"""Tests for the P4a failure handling of the pool dispatcher.

The local fake machines of P3a/P3b.  Every command counts its own runs
per task into a per-MACHINE counter folder, so a test can see exactly
how often a task ran where: on the failing machine, on the other one,
and how often in total.  Failing commands write one stderr line before
exiting 1; with an errlog set, dpdispatcher's failure diagnostic turns
that into the batch's <job_hash>_last_err_file (P3a-fix1), which the
dispatcher reads for the entry's last error.
"""

import json
import logging
import shutil
import tempfile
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


class PoolFailuresTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="dpgen_pool_p4a_"))
        self.stage = self.root / "stage"
        self.stage.mkdir()

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    # ------------------------------------------------------------ fixtures

    def make_tasks(self, count, boom=()):
        """Task folders; the boom ones hold the word "boom" in in.txt,
        which the machine commands can choose to fail on.
        """
        tasks = []
        for i in range(count):
            name = f"task.{i:03d}"
            folder = self.stage / name
            folder.mkdir()
            body = name + "\n" + ("boom\n" if i in boom else "")
            (folder / "in.txt").write_text(body)
            tasks.append(name)
        return tasks

    def command(
        self,
        entry,
        sleep=0.0,
        boom_fails=False,
        fail_always=False,
        stderr=None,
        lives=0.0,
    ):
        """Counts its runs per task under runs_<entry>/, then optionally
        fails - always, or on tasks marked boom.  `lives` keeps a
        failing command running first, so that a resubmission by
        dpdispatcher lands between two polls of the dispatcher.
        """
        runs = (self.root / f"runs_{entry}").as_posix()
        line = stderr or "this machine fails"
        parts = [
            f'n=$(cat "{runs}/$(basename "$PWD")" 2>/dev/null || echo 0); '
            f'echo $((n+1)) > "{runs}/$(basename "$PWD")";'
        ]
        if lives:
            parts.append(f"sleep {lives};")
        if fail_always:
            parts.append(f'echo "{line}" >&2; exit 1;')
        elif boom_fails:
            parts.append(f'if grep -q boom in.txt; then echo "{line}" >&2; exit 1; fi;')
        if sleep:
            parts.append(f"sleep {sleep};")
        parts.append("touch result.out;")
        return " ".join(parts)

    def run_count(self, entry, task):
        path = self.root / f"runs_{entry}" / task
        if not path.is_file():
            return 0
        return int(path.read_text().strip())

    def entry(self, name, command, max_jobs=1, group_size=1):
        remote_root = self.root / f"remote_{name}"
        remote_root.mkdir(exist_ok=True)
        (self.root / f"runs_{name}").mkdir(exist_ok=True)  # the counter folder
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
            "resources": {"num_cores": 1},
        }

    def dispatch(self, tasks, entries, max_attempts=3, disable_after=2, **kwargs):
        pool = {
            "entries": entries,
            "max_attempts": max_attempts,
            "disable_after": disable_after,
            "check_interval": INTERVAL,
        }
        return run_stage_on_pool(
            "fp",
            tasks,
            pool,
            self.stage,
            forward_common_files=[],
            forward_files=["in.txt"],
            backward_files=[RESULT],
            outlog=kwargs.pop("outlog", None),
            errlog=kwargs.pop("errlog", None),
            **kwargs,
        )

    def read_record(self):
        with open(self.stage / RECORD_NAME) as fp:
            return json.load(fp)

    def assert_all_finished(self, tasks):
        for task in tasks:
            self.assertTrue(
                (self.stage / task / RESULT).is_file(),
                f"{task} has no result",
            )

    def captured_warnings(self, function, *args, **kwargs):
        """Run with dpgen WARNING records captured, lifting the suite's
        global logging.disable: discovery imports tests/generator, which
        disables logging below CRITICAL, and assertLogs does not undo
        that (the disable is restored here).
        """
        previous_disable = logging.root.manager.disable
        logging.disable(logging.NOTSET)
        try:
            with self.assertLogs("dpgen", level="WARNING") as logs:
                result = function(*args, **kwargs)
        finally:
            logging.disable(previous_disable)
        return result, logs

    # --------------------------------------------- dropping a bad entry

    def test_failing_machine_is_dropped_and_tasks_finish_elsewhere(self):
        """One always-failing machine of two: dropped after disable_after
        failed batches, its stderr in the warning, all tasks on the other.
        """
        tasks = self.make_tasks(4)
        entries = [
            self.entry(
                "bad", self.command("bad", fail_always=True, stderr="bad machine broke")
            ),
            self.entry("good", self.command("good", sleep=0.02)),
        ]
        stats, logs = self.captured_warnings(
            self.dispatch, tasks, entries, errlog="err.log"
        )
        joined = "\n".join(logs.output)
        self.assertIn("dropped", joined)
        self.assertIn("bad machine broke", joined)  # the entry's last error

        self.assert_all_finished(tasks)
        self.assertEqual(stats["bad"]["batches"], 2)  # exactly disable_after
        self.assertEqual(stats["bad"]["failures"], 2)
        self.assertEqual(stats["bad"]["tasks"], 0)
        self.assertEqual(stats["good"]["tasks"], len(tasks))
        # the dropped entry ran nothing after its drop: two tasks, once each
        self.assertEqual(self.run_count("bad", "task.000"), 1)
        self.assertEqual(sum(self.run_count("bad", task) for task in tasks), 2)

    # ------------------------------------------------ retrying elsewhere

    def test_selective_failure_retries_on_the_other_entry(self):
        """A machine failing only the boom tasks: those finish on the
        other machine after exactly one failed run; what succeeded on
        the failing machine is never run again.
        """
        tasks = self.make_tasks(4, boom=[2])
        entries = [
            self.entry("flaky", self.command("flaky", boom_fails=True)),
            self.entry("steady", self.command("steady", sleep=0.02)),
        ]
        stats = self.dispatch(tasks, entries)
        self.assert_all_finished(tasks)

        self.assertEqual(stats["flaky"]["failures"], 1)
        # task.002: failed once on flaky, done once on steady, nowhere twice
        self.assertEqual(self.run_count("flaky", "task.002"), 1)
        self.assertEqual(self.run_count("steady", "task.002"), 1)
        # task.000 succeeded on flaky: no second run, on flaky or anywhere
        self.assertEqual(self.run_count("flaky", "task.000"), 1)
        self.assertEqual(self.run_count("steady", "task.000"), 0)
        # and the boom task never ran twice on the failing machine
        self.assertLessEqual(self.run_count("flaky", "task.003"), 1)

    # ------------------------------------------------------- every entry fails

    def test_all_entries_dropped_then_rerun_starts_fresh(self):
        """Both machines fail the boom task and get dropped; the stage
        error names the task, its entries and their last errors; a rerun
        with a working machine finishes the rest with a fresh budget.
        """
        tasks = self.make_tasks(2, boom=[0])
        entries = [
            self.entry(
                "bad_a",
                self.command("bad_a", boom_fails=True, stderr="error from bad_a"),
            ),
            self.entry(
                "bad_b",
                self.command("bad_b", boom_fails=True, stderr="error from bad_b"),
            ),
        ]
        with self.assertRaises(RuntimeError) as ctx:
            self.dispatch(
                tasks, entries, max_attempts=2, disable_after=1, errlog="err.log"
            )
        message = str(ctx.exception)
        self.assertIn("task.000", message)  # the task that cannot finish
        self.assertIn("was tried on: bad_a, bad_b", message)
        self.assertIn("error from bad_a", message)  # both last errors
        self.assertIn("error from bad_b", message)
        self.assertIn("2 batches", message)

        record = self.read_record()
        self.assertEqual(record["finished"], ["task.001"])  # stays recorded

        # a rerun, with a working machine and every entry active again:
        # the rest finishes without repeating the finished task, even
        # though task.000 had used up max_attempts in the failed run
        stats = self.dispatch(tasks, [self.entry("good", self.command("good"))])
        self.assert_all_finished(tasks)
        self.assertEqual(self.run_count("good", "task.000"), 1)
        self.assertEqual(self.run_count("good", "task.001"), 0)
        self.assertEqual(stats["good"]["tasks"], 1)

    def test_task_that_fails_everywhere_stops_after_max_attempts(self):
        """A task failing on both machines stops the stage after
        max_attempts, named; the other tasks finish meanwhile.
        """
        tasks = self.make_tasks(4, boom=[0])
        entries = [
            self.entry("a", self.command("a", boom_fails=True)),
            self.entry("b", self.command("b", boom_fails=True)),
        ]
        with self.assertRaises(RuntimeError) as ctx:
            self.dispatch(tasks, entries, max_attempts=3)
        message = str(ctx.exception)
        self.assertIn("task.000", message)
        self.assertIn("3 batches", message)
        self.assert_all_finished(tasks[1:])  # the healthy tasks got through
        self.assertEqual(
            self.run_count("a", "task.000") + self.run_count("b", "task.000"), 3
        )

    # ------------------------------------------------------------ retry_count

    def test_failing_job_runs_once_per_batch_without_retry_count(self):
        """No retry_count in the machine: dpdispatcher's resubmissions
        are off, so a failing task runs exactly once per batch.
        """
        tasks = self.make_tasks(2)
        entries = [
            self.entry(
                "bad", self.command("bad", fail_always=True, stderr="no retries please")
            ),
            self.entry("good", self.command("good", sleep=0.02)),
        ]
        stats = self.dispatch(tasks, entries)
        self.assert_all_finished(tasks)
        self.assertEqual(stats["bad"]["batches"], 1)
        # dpdispatcher's default retry_count (3) would have run it 4 times
        self.assertEqual(self.run_count("bad", "task.000"), 1)

    def test_retry_count_resubmits_and_record_ids_follow(self):
        """retry_count 1 in the machine: the job runs twice per batch
        and the dispatch record's job IDs change to the resubmitted
        job's ID (P4a rule 6).
        """
        tasks = self.make_tasks(2)
        bad = self.entry("bad", self.command("bad", fail_always=True, lives=0.35))
        bad["machine"]["retry_count"] = 1
        entries = [bad, self.entry("good", self.command("good", sleep=0.02))]

        observed = []
        real = pool_module.time
        record_path = self.stage / RECORD_NAME

        class ProbingTime:
            def __init__(self):
                self.time = real.time

            def sleep(self, seconds):
                real.sleep(seconds)
                observed.append(self.probe())

            @staticmethod
            def probe():
                with open(record_path) as fp:
                    data = json.load(fp)
                for rec in data["in_flight"]:
                    if rec["entry"] == "bad":
                        return rec["job_ids"]
                return []

        stub = ProbingTime()
        pool_module.time = stub
        try:
            stats = self.dispatch(tasks, entries)
        finally:
            pool_module.time = real

        self.assert_all_finished(tasks)
        self.assertEqual(self.run_count("bad", "task.000"), 2)  # twice per batch
        seen = {tuple(ids) for ids in observed if ids}
        self.assertEqual(len(seen), 2, "the record's job IDs never changed")
        self.assertEqual(stats["bad"]["failures"], 1)


if __name__ == "__main__":
    unittest.main()
