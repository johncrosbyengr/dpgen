"""Tests for the P3a work-sharing pool dispatcher.

Everything runs locally: dpdispatcher's Shell batch type with a local
context, each fake machine rooted under a temporary directory that is
removed after the test.  Fake task commands are one-liners that sleep for
a fraction of a second, stamp their job's start and end into a per-machine
log, and touch a result file; markers can make them fail or hold back
their results.
"""

import json
import logging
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
        fail_runs=None,
        fail_exit=1,
        write_result=True,
        echo=None,
        stderr=None,
    ):
        """One line for dpdispatcher's task script.

        It runs with the task's REMOTE folder as cwd; `touch result.out`
        lands there and comes back as the backward file.
        """
        parts = []
        if echo is not None:
            parts.append(f"echo {echo};")
        if stderr is not None:
            parts.append(f"echo {stderr} >&2;")
        if fail_marker is not None:
            parts.append(f'if [ -e "{fail_marker}" ]; then exit {fail_exit}; fi;')
        if fail_runs is not None:
            # a counter file: the first `count` RUNS of the command fail.
            # dpdispatcher reruns a failing job's script retry_count+1
            # times (4 by default) before marking it failed, so failing
            # exactly that many runs sinks one whole batch and spares
            # every batch after it
            counter, count = fail_runs
            parts.append(
                f'n=$(cat "{counter}" 2>/dev/null || echo 0); '
                f'if [ "$n" -lt {count} ]; then echo $((n+1)) > "{counter}"; '
                f"exit {fail_exit}; fi;"
            )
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
        """A task whose job ran to the end but that task_check says no to
        is rejected: done, not run again, and not the machine's fault
        (the stage's post step counts it, as on the single-machine path).
        """
        tasks = self.make_tasks(3)
        seen = []

        def task_check(task):
            seen.append(task)
            return task != "task.001"

        entries = [
            self.entry(
                "single", self.fake_command(sleep=0.01), max_jobs=1, group_size=3
            )
        ]
        stats = self.dispatch(tasks, entries, task_check=task_check)
        self.assert_all_finished(tasks)
        self.assertEqual(stats["single"]["tasks"], 2)
        self.assertEqual(stats["single"]["rejected"], 1)
        self.assertEqual(stats["single"]["failures"], 0)
        self.assertEqual(stats["single"]["batches"], 1)
        self.assertEqual(sorted(seen), tasks)  # each judged once
        with open(self.stage / RECORD_NAME) as fp:
            record = json.load(fp)
        self.assertEqual(record["rejected"], ["task.001"])
        self.assertEqual(record["finished"], ["task.000", "task.002"])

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
        self.assertEqual(
            stats, {"a": {"tasks": 0, "rejected": 0, "batches": 0, "failures": 0}}
        )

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

    def run_wrapped(self, tasks, entries, on_machine=None, **kwargs):
        """dispatch() with a hook on every machine object as it is created."""
        original = pool_module.Machine
        created = []

        class WrappingMachine:
            @staticmethod
            def load_from_dict(machine_dict):
                machine = original.load_from_dict(machine_dict)
                if on_machine is not None:
                    on_machine(machine, machine_dict)
                created.append(machine)
                return machine

        pool_module.Machine = WrappingMachine
        try:
            stats = self.dispatch(tasks, entries, **kwargs)
        finally:
            pool_module.Machine = original
        return stats, created

    # ------------------------------------------------- batch folders/binding

    def test_bind_never_sees_a_stale_remote_folder(self):
        """When an entry rebinds for a new batch, no batch folder of that
        entry is left on its remote root (an SSH context would rename the
        stale folder into the new batch, task tags included).
        """
        tasks = self.make_tasks(8)
        entries = [
            self.entry(
                "flaky",
                self.fake_command(sleep=0.05, fail_runs=(self.root / "flaky_runs", 4)),
            ),
            self.entry("steady", self.fake_command(sleep=0.05)),
        ]
        records = []  # (entry, submission hash, directories, stale directories)
        seen = {}

        def on_machine(machine, machine_dict):
            name = machine_dict["remote_root"].rsplit("remote_", 1)[1]
            root = Path(machine_dict["remote_root"])
            original_bind = machine.context.bind_submission

            def bind_submission(submission):
                hash_value = submission.submission_hash
                directories = sorted(p.name for p in root.iterdir() if p.is_dir())
                stale = [d for d in directories if d in seen.get(name, set())]
                records.append((name, hash_value, directories, stale))
                seen.setdefault(name, set()).add(hash_value)
                return original_bind(submission)

            machine.context.bind_submission = bind_submission

        stats, _ = self.run_wrapped(tasks, entries, on_machine=on_machine)
        self.assert_all_finished(tasks)
        self.assertGreaterEqual(stats["flaky"]["failures"], 1)
        self.assertGreaterEqual(stats["flaky"]["batches"], 2)
        self.assertEqual(
            sum(entry_stats["tasks"] for entry_stats in stats.values()), len(tasks)
        )
        self.assertTrue(records)
        for name, _hash, _directories, stale in records:
            self.assertEqual(stale, [], f"{name}: earlier batch folder at bind")

    def test_bind_once_per_batch_not_per_poll(self):
        """Slow batches span many polls; binding does not repeat per poll.

        dpdispatcher binds inside Submission.__init__ and inside
        generate_jobs, so a batch sees two binds from the library plus the
        dispatcher's own one at batch start; a leak would add one per poll.
        """
        tasks = self.make_tasks(2)
        entries = [self.entry("slow", self.fake_command(sleep=0.5))]
        binds = {}

        def on_machine(machine, _machine_dict):
            original_bind = machine.context.bind_submission

            def bind_submission(submission):
                binds[submission.submission_hash] = (
                    binds.get(submission.submission_hash, 0) + 1
                )
                return original_bind(submission)

            machine.context.bind_submission = bind_submission

        started = time.monotonic()
        stats, _ = self.run_wrapped(tasks, entries, on_machine=on_machine)
        elapsed = time.monotonic() - started
        self.assert_all_finished(tasks)
        self.assertEqual(stats["slow"]["batches"], 2)
        self.assertGreaterEqual(len(binds), 2)
        # every batch was polled at least four times over its lifetime
        self.assertGreaterEqual(elapsed, 4 * INTERVAL * stats["slow"]["batches"])
        for hash_value, count in binds.items():
            self.assertGreaterEqual(count, 1)
            self.assertLessEqual(count, 3, f"binds repeat per poll for {hash_value}")

    # ---------------------------------------------------------- cleaning

    def test_remote_roots_empty_after_failures(self):
        """Failed batches are cleaned from the remote roots as well."""
        tasks = self.make_tasks(4)
        always_fail = self.root / "make_it_fail"
        always_fail.touch()
        entries = [
            self.entry("ok", self.fake_command(sleep=0.02)),
            self.entry("bad", self.fake_command(fail_marker=always_fail)),
        ]
        stats = self.dispatch(tasks, entries)
        self.assert_all_finished(tasks)
        self.assertGreaterEqual(stats["bad"]["failures"], 1)
        for name in ("ok", "bad"):
            self.assertEqual(list((self.root / f"remote_{name}").iterdir()), [])

    def test_error_info_of_failed_batch(self):
        """A failed batch leaves its stderr excerpt in the stage folder."""
        tasks = self.make_tasks(1)
        always_fail = self.root / "make_it_fail"
        always_fail.touch()
        entries = [
            self.entry(
                "bad",
                self.fake_command(stderr="known_failure_line", fail_marker=always_fail),
            )
        ]
        with self.assertRaises(RuntimeError):
            self.dispatch(
                tasks, entries, max_attempts=1, errlog="err.log", outlog="out.log"
            )
        excerpts = list(self.stage.glob("*_last_err_file"))
        self.assertTrue(excerpts, "no <job_hash>_last_err_file in the stage folder")
        self.assertTrue(
            any("known_failure_line" in path.read_text() for path in excerpts),
            f"none of {excerpts} carries the stderr of the failing command",
        )

    # ------------------------------------------------------- the record

    def test_submission_json_records_job_ids(self):
        """While a batch runs, its remote folder holds <hash>.json with the
        job IDs, for dpdispatcher's recovery (P3b).
        """
        tasks = self.make_tasks(1)
        entries = [self.entry("slow", self.fake_command(sleep=0.4))]
        remote_root = self.root / "remote_slow"
        observed = []

        real_time = pool_module.time

        class ProbingTime:
            def __init__(self):
                self.time = real_time.time
                self.probed = False

            def sleep(self, seconds):
                real_time.sleep(seconds)
                if not self.probed:
                    self.probed = True
                    observed.append(self.probe())

            @staticmethod
            def probe():
                folders = [p for p in remote_root.iterdir() if p.is_dir()]
                assert len(folders) == 1, folders
                folder = folders[0]
                json_path = folder / (folder.name + ".json")
                assert json_path.is_file(), json_path
                with open(json_path) as fp:
                    record = json.load(fp)
                jobs = record["belonging_jobs"]
                assert jobs, record
                for job in jobs:
                    (job_data,) = job.values()
                    assert job_data["job_id"] not in ("", None), job_data
                return True

        stub = ProbingTime()
        pool_module.time = stub
        try:
            stats = self.dispatch(tasks, entries)
        finally:
            pool_module.time = real_time
        self.assert_all_finished(tasks)
        self.assertEqual(stats["slow"]["batches"], 1)
        self.assertEqual(observed, [True])

    # ------------------------------------------------- backward file kinds

    def test_backward_directory_counts_as_result(self):
        """A backward name may be a directory (exploration's `traj`)."""
        tasks = self.make_tasks(1)
        command = "mkdir traj; echo frame > traj/0.dump; echo done > model_devi.out;"
        entries = [self.entry("md", command)]
        stats = self.dispatch(
            tasks,
            entries,
            backward_files=["model_devi.out", "traj"],
        )
        self.assertEqual(stats["md"]["tasks"], 1)
        self.assertTrue((self.stage / tasks[0] / "traj").is_dir())
        self.assertTrue((self.stage / tasks[0] / "traj" / "0.dump").is_file())

    def test_backward_pattern_counts_as_result(self):
        """A backward name may be a wildcard pattern (`*.lammpstrj`)."""
        tasks = self.make_tasks(1)
        entries = [self.entry("md", "touch 0.lammpstrj;")]
        stats = self.dispatch(tasks, entries, backward_files=["*.lammpstrj"])
        self.assertEqual(stats["md"]["tasks"], 1)
        self.assertTrue((self.stage / tasks[0] / "0.lammpstrj").is_file())

    def test_backward_recursive_pattern_counts_as_result(self):
        """A `**` name matches as dpdispatcher's glob matches it: here it
        finds a trajectory in a subdirectory (Python 3.10's glob, the
        recursive flag, nothing newer).
        """
        tasks = self.make_tasks(1)
        entries = [self.entry("md", "mkdir -p traj/sub; touch traj/sub/0.lammpstrj;")]
        stats = self.dispatch(tasks, entries, backward_files=["traj/**/*.lammpstrj"])
        self.assertEqual(stats["md"]["tasks"], 1)
        self.assertTrue(
            (self.stage / tasks[0] / "traj" / "sub" / "0.lammpstrj").is_file()
        )

    def test_backward_pattern_without_match_returns_task(self):
        """A pattern matching nothing means no results; the task returns."""
        tasks = self.make_tasks(1)
        entries = [self.entry("md", "touch unrelated.txt;")]
        with self.assertRaises(RuntimeError):
            self.dispatch(tasks, entries, max_attempts=1, backward_files=["*.nope"])


if __name__ == "__main__":
    unittest.main()
