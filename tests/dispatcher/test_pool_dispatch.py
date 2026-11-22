"""Tests for the P3a work-sharing pool dispatcher.

Everything runs locally: dpdispatcher's Shell batch type with a local
context, each fake machine rooted under a temporary directory that is
removed after the test.  Fake task commands are one-liners that sleep for
a fraction of a second, stamp their job's start and end into a per-machine
log, and touch a result file; markers can make them fail or hold back
their results.
"""

import logging
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from dpgen.dispatcher import pool as pool_module
from dpgen.dispatcher.pool import run_stage_on_pool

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


class PoolDispatchTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="dpgen_pool_p3a_"))
        self.stage = self.root / "stage"
        self.stage.mkdir()

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    # ------------------------------------------------------------ fixtures

    def make_tasks(self, count):
        tasks = []
        for i in range(count):
            name = f"task.{i:03d}"
            folder = self.stage / name
            folder.mkdir()
            (folder / "in.txt").write_text(name + "\n")
            tasks.append(name)
        return tasks

    def fake_command(
        self,
        sleep=0.0,
        stamps=None,
        fail_marker=None,
        fail_exit=1,
        write_result=True,
        echo=None,
    ):
        """One line for dpdispatcher's task script.

        It runs with the task's REMOTE folder as cwd; `touch result.out`
        lands there and comes back as the backward file.
        """
        parts = []
        if echo is not None:
            parts.append(f"echo {echo};")
        if fail_marker is not None:
            parts.append(f'if [ -e "{fail_marker}" ]; then exit {fail_exit}; fi;')
        if stamps is not None:
            parts.append(
                f'echo "start $$ $(basename "$PWD") $(date +%s%N)" >>"{stamps}";'
            )
        if sleep:
            parts.append(f"sleep {sleep};")
        if write_result:
            parts.append("touch result.out;")
        if stamps is not None:
            parts.append(
                f'echo "end $$ $(basename "$PWD") $(date +%s%N)" >>"{stamps}";'
            )
        return " ".join(parts)

    def entry(self, name, command, max_jobs=1, group_size=1):
        remote_root = self.root / f"remote_{name}"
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
            "resources": {"num_cores": 1},
        }

    def dispatch(
        self, tasks, entries, max_attempts=3, check_interval=INTERVAL, **kwargs
    ):
        pool = {
            "entries": entries,
            "max_attempts": max_attempts,
            "disable_after": 2,
            "check_interval": check_interval,
        }
        return run_stage_on_pool(
            "fp",
            tasks,
            pool,
            self.stage,
            forward_common_files=kwargs.pop("forward_common_files", []),
            forward_files=kwargs.pop("forward_files", ["in.txt"]),
            backward_files=kwargs.pop("backward_files", [RESULT]),
            outlog=kwargs.pop("outlog", None),
            errlog=kwargs.pop("errlog", None),
            task_check=kwargs.pop("task_check", None),
        )

    def assert_all_finished(self, tasks):
        for task in tasks:
            self.assertTrue(
                (self.stage / task / RESULT).is_file(),
                f"{task} did not produce its result",
            )

    def stamp_log(self, name):
        return self.root / f"stamps_{name}.log"

    def max_concurrent_jobs(self, name):
        """Most jobs of one machine ever running at once, from its stamps.

        Tasks print "start/end <pid> <task> <ns>"; the pid is the one of
        their job script (subshells inherit $$), so a job's span is the
        union of its tasks' spans.
        """
        starts, ends = {}, {}
        for line in self.stamp_log(name).read_text().splitlines():
            event, pid, _task, ns = line.split()
            store = starts if event == "start" else ends
            moment = int(ns)
            if pid not in store:
                store[pid] = moment
            elif event == "start":
                store[pid] = min(store[pid], moment)
            else:
                store[pid] = max(store[pid], moment)
        spans = [(starts[pid], ends[pid]) for pid in starts if pid in ends]
        events = []
        for start, end in spans:
            events += [(start, 1), (end, -1)]
        events.sort(key=lambda moment: (moment[0], moment[1]))
        running = most = 0
        for _, delta in events:
            running += delta
            most = max(most, running)
        return most

    # ------------------------------------------------------------- sharing

    def test_sharing_two_speeds(self):
        """A machine twice as fast runs clearly more than half."""
        tasks = self.make_tasks(20)
        entries = [
            self.entry(
                "fast", self.fake_command(sleep=0.10, stamps=self.stamp_log("fast"))
            ),
            self.entry(
                "slow", self.fake_command(sleep=0.30, stamps=self.stamp_log("slow"))
            ),
        ]
        stats = self.dispatch(tasks, entries)
        self.assert_all_finished(tasks)
        self.assertEqual(sum(s["tasks"] for s in stats.values()), len(tasks))
        self.assertGreater(stats["fast"]["tasks"], stats["slow"]["tasks"] + 3)
        # every successful batch cleans its own remote folder
        for name in ("fast", "slow"):
            self.assertEqual(list((self.root / f"remote_{name}").iterdir()), [])

    def test_three_machines_job_limits(self):
        """Different max_jobs and group_size; never more jobs than max_jobs."""
        tasks = self.make_tasks(12)
        sizes = {"m1": (1, 1), "m2": (2, 1), "m3": (1, 2)}
        entries = [
            self.entry(
                name,
                self.fake_command(sleep=0.10, stamps=self.stamp_log(name)),
                max_jobs=max_jobs,
                group_size=group_size,
            )
            for name, (max_jobs, group_size) in sizes.items()
        ]
        stats = self.dispatch(tasks, entries)
        self.assert_all_finished(tasks)
        self.assertEqual(sum(s["tasks"] for s in stats.values()), len(tasks))
        for name, (max_jobs, _group_size) in sizes.items():
            self.assertGreaterEqual(stats[name]["batches"], 1)
            self.assertLessEqual(self.max_concurrent_jobs(name), max_jobs)

    def test_one_machine_object_per_entry(self):
        """The whole stage builds exactly one machine object per entry."""
        tasks = self.make_tasks(8)
        entries = [
            self.entry("a", self.fake_command(sleep=0.02)),
            self.entry("b", self.fake_command(sleep=0.02)),
        ]
        remote_roots = [str(self.root / "remote_a"), str(self.root / "remote_b")]
        created = []
        original = pool_module.Machine

        class CountingMachine:
            @staticmethod
            def load_from_dict(machine_dict):
                machine = original.load_from_dict(machine_dict)
                created.append(machine_dict["remote_root"])
                return machine

        pool_module.Machine = CountingMachine
        try:
            stats = self.dispatch(tasks, entries)
        finally:
            pool_module.Machine = original
        self.assert_all_finished(tasks)
        self.assertEqual(sorted(created), sorted(remote_roots))
        batches = sum(s["batches"] for s in stats.values())
        self.assertGreater(batches, 2)  # many batches over few connections

    # ------------------------------------------------------------- failure

    def test_failed_batch_returns_its_tasks(self):
        """A machine whose batches always fail hands its tasks back; they
        finish on the healthy machine.
        """
        tasks = self.make_tasks(5)
        always_fail = self.root / "make_it_fail"
        always_fail.touch()
        entries = [
            self.entry("ok", self.fake_command(sleep=0.02)),
            self.entry("bad", self.fake_command(sleep=0.02, fail_marker=always_fail)),
        ]
        stats = self.dispatch(tasks, entries)
        self.assert_all_finished(tasks)
        self.assertGreaterEqual(stats["bad"]["failures"], 1)
        self.assertEqual(stats["bad"]["tasks"], 0)
        self.assertEqual(stats["ok"]["tasks"], len(tasks))

    def test_missing_results_return_their_tasks(self):
        """A batch that succeeds without its result files is not finished."""
        tasks = self.make_tasks(4)
        no_results = self.root / "no_results"
        no_results.touch()
        entries = [
            self.entry("ok", self.fake_command(sleep=0.02)),
            self.entry(
                "quiet",
                self.fake_command(
                    fail_marker=no_results, fail_exit=0, write_result=False
                ),
            ),
        ]
        stats = self.dispatch(tasks, entries)
        self.assert_all_finished(tasks)
        self.assertGreaterEqual(stats["quiet"]["failures"], 1)
        self.assertEqual(stats["quiet"]["tasks"], 0)

    def test_stops_after_max_attempts(self):
        """The stage stops when the same tasks fail in max_attempts batches."""
        tasks = self.make_tasks(2)
        always_fail = self.root / "make_it_fail"
        always_fail.touch()
        entries = [self.entry("bad", self.fake_command(fail_marker=always_fail))]
        with self.assertRaises(RuntimeError) as ctx:
            self.dispatch(tasks, entries, max_attempts=2)
        message = str(ctx.exception)
        self.assertIn("fp:", message)
        self.assertIn("task.000", message)
        self.assertIn("2 batches", message)

    # ------------------------------------------------------------ checking

    def test_task_check_hook(self):
        """task_check can hold a task back; the dispatcher re-runs it."""
        tasks = self.make_tasks(3)
        seen = set()

        def task_check(task):
            if task in seen:
                return True
            seen.add(task)
            return False

        entries = [
            self.entry(
                "single", self.fake_command(sleep=0.01), max_jobs=1, group_size=3
            )
        ]
        stats = self.dispatch(tasks, entries, task_check=task_check)
        self.assert_all_finished(tasks)
        self.assertEqual(stats["single"]["tasks"], 3)
        self.assertEqual(stats["single"]["failures"], 1)
        self.assertEqual(stats["single"]["batches"], 2)
        self.assertEqual(len(seen), 3)

    def test_outlog_names(self):
        """The log names go to dpdispatcher's Task and come back down."""
        tasks = self.make_tasks(2)
        entries = [self.entry("a", self.fake_command(sleep=0.01, echo="hello_task"))]
        self.dispatch(
            tasks,
            entries,
            backward_files=[RESULT, "task.log"],
            outlog="task.log",
            errlog="task.log",
        )
        for task in tasks:
            self.assertIn("hello_task", (self.stage / task / "task.log").read_text())

    # ---------------------------------------------------------- robustness

    def test_other_current_directory(self):
        """The stage folder, not the process cwd, roots everything."""
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir()
        tasks = self.make_tasks(6)
        entries = [
            self.entry("a", self.fake_command(sleep=0.02)),
            self.entry("b", self.fake_command(sleep=0.04)),
        ]
        cwd = os.getcwd()
        os.chdir(elsewhere)
        try:
            stats = self.dispatch(tasks, entries)
        finally:
            os.chdir(cwd)
        self.assert_all_finished(tasks)
        self.assertEqual(sum(s["tasks"] for s in stats.values()), len(tasks))

    # ------------------------------------------------------------- details

    def test_empty_task_list(self):
        stats = self.dispatch([], [self.entry("a", self.fake_command(sleep=0.01))])
        self.assertEqual(stats, {"a": {"tasks": 0, "batches": 0, "failures": 0}})

    def test_pool_validation(self):
        tasks = self.make_tasks(1)
        with self.assertRaises(ValueError):
            run_stage_on_pool("fp", tasks, {"entries": []}, self.stage)
        broken = self.entry("a", "true")
        broken.pop("command")
        with self.assertRaises(ValueError):
            run_stage_on_pool("fp", tasks, {"entries": [broken]}, self.stage)
        zero_group = self.entry("a", "true")
        zero_group["group_size"] = 0
        with self.assertRaises(ValueError):
            run_stage_on_pool("fp", tasks, {"entries": [zero_group]}, self.stage)
        with self.assertRaises(ValueError):
            self.dispatch([tasks[0], tasks[0]], [self.entry("a", "true")])


if __name__ == "__main__":
    unittest.main()
