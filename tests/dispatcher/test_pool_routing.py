"""Tests for the P5 routing of the pool dispatcher.

The local fake machines of P3a..P4b, with pool entries carrying `accept`
rules.  Task folders are named DP-GEN's `task.SSS.FFFFFF` and hold a
POSCAR with a known atom count (the fp structure file the dispatcher
reads); the commands count their runs per task under runs_<entry>/, so
every test can see exactly where each task ran.
"""

import logging
import shutil
import tempfile
import time
import unittest
from pathlib import Path

from dpdispatcher import Submission

from dpgen.dispatcher import pool as pool_module
from dpgen.dispatcher.pool import accepts_task, run_stage_on_pool, task_properties

INTERVAL = 0.05
RESULT = "result.out"
REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_POSCAR = REPO_ROOT / "tests" / "auto_test" / "confs" / "hp-Li" / "POSCAR"
REPO_CONF_LMP = (
    REPO_ROOT
    / "tests"
    / "auto_test"
    / "output"
    / "gamma_00"
    / "task.000000"
    / "conf.lmp"
)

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


class PoolRoutingTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="dpgen_pool_p5_"))
        self.stage = self.root / "stage"
        self.stage.mkdir()

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    # ------------------------------------------------------------ fixtures

    def make_tasks(self, specs, boom=()):
        """Task folders for (system index, atom count) pairs, named as
        DP-GEN names them; the boom ones hold the word "boom" in in.txt,
        which the machine commands can choose to fail on.
        """
        tasks = []
        for i, (sys_idx, natoms) in enumerate(specs):
            name = f"task.{sys_idx:03d}.{i:06d}"
            folder = self.stage / name
            folder.mkdir()
            body = name + "\n" + ("boom\n" if i in boom else "")
            (folder / "in.txt").write_text(body)
            (folder / "POSCAR").write_text(self.poscar(natoms))
            tasks.append(name)
        return tasks

    @staticmethod
    def poscar(natoms):
        """A minimal VASP structure with that many atoms, as dpdata reads it."""
        lines = [
            "routed task",
            "1.0",
            "10.0 0.0 0.0",
            "0.0 10.0 0.0",
            "0.0 0.0 10.0",
            "Si",
            str(natoms),
            "Direct",
        ]
        lines += [f"{0.1 * (i % 10):.6f} 0.0 0.0" for i in range(natoms)]
        return "\n".join(lines) + "\n"

    def command(
        self, entry, sleep=0.0, boom_fails=False, fail_always=False, stderr=None
    ):
        """Counts its runs per task under runs_<entry>/, then optionally
        fails - always, or on tasks marked boom (P4a's harness).
        """
        runs = (self.root / f"runs_{entry}").as_posix()
        line = stderr or "this machine fails"
        parts = [
            f'n=$(cat "{runs}/$(basename "$PWD")" 2>/dev/null || echo 0); '
            f'echo $((n+1)) > "{runs}/$(basename "$PWD")";'
        ]
        if fail_always:
            parts.append(f'echo "{line}" >&2; exit 1;')
        elif boom_fails:
            parts.append(f'if grep -q boom in.txt; then echo "{line}" >&2; exit 1; fi;')
        if sleep:
            parts.append(f"sleep {sleep};")
        parts.append("touch result.out;")
        return " ".join(parts)

    def entry(self, name, command, accept=None, max_jobs=1, group_size=1):
        remote_root = self.root / f"remote_{name}"
        remote_root.mkdir(exist_ok=True)
        (self.root / f"runs_{name}").mkdir(exist_ok=True)  # the counter folder
        return {
            "name": name,
            "max_jobs": max_jobs,
            "group_size": group_size,
            "accept": dict(accept or {}),
            "command": command,
            "machine": {
                "batch_type": "Shell",
                "context_type": "local",
                "local_root": "./",
                "remote_root": str(remote_root),
            },
            "resources": {"num_cores": 1},
        }

    def fault_submission(self, plans):
        """A Submission that faults the listed methods of the batch bound
        to the named entry (P4b's harness): an int raises for its first
        that-many calls.
        """
        calls = {}

        class FaultySubmission(Submission):
            pass

        def make(method_name):

            def call(self, *args, **kwargs):
                machine = kwargs.get("machine") or self.machine
                root = str(machine.context.temp_remote_root)
                for entry, methods in plans.items():
                    if f"remote_{entry}" not in root:
                        continue
                    behavior = methods.get(method_name)
                    if behavior is not None:
                        key = (entry, method_name)
                        calls[key] = calls.get(key, 0) + 1
                        if isinstance(behavior, int) and calls[key] <= behavior:
                            raise RuntimeError("cannot connect ssh after 10 failures")
                    break
                return getattr(super(FaultySubmission, self), method_name)(
                    *args, **kwargs
                )

            return call

        for method_name in (
            "__init__",
            "update_submission_state",
            "upload_jobs",
            "handle_unexpected_submission_state",
            "submission_to_json",
            "try_recover_from_json",
            "check_all_finished",
            "download_jobs",
            "try_download_error_info",
            "clean_jobs",
        ):
            setattr(FaultySubmission, method_name, make(method_name))
        return FaultySubmission

    def dispatch(
        self,
        tasks,
        entries,
        max_attempts=3,
        disable_after=2,
        faults=None,
        **kwargs,
    ):
        pool = {
            "entries": entries,
            "max_attempts": max_attempts,
            "disable_after": disable_after,
            "check_interval": INTERVAL,
        }
        real_submission = pool_module.Submission
        if faults is not None:
            pool_module.Submission = self.fault_submission(faults)
        try:
            return run_stage_on_pool(
                "fp",
                tasks,
                pool,
                self.stage,
                forward_common_files=[],
                forward_files=kwargs.pop("forward_files", ["in.txt"]),
                backward_files=kwargs.pop("backward_files", [RESULT]),
                outlog=kwargs.pop("outlog", None),
                errlog=kwargs.pop("errlog", None),
                **kwargs,
            )
        finally:
            pool_module.Submission = real_submission

    def run_count(self, entry, task):
        path = self.root / f"runs_{entry}" / task
        if not path.is_file():
            return 0
        return int(path.read_text().strip())

    def assert_all_finished(self, tasks):
        for task in tasks:
            self.assertTrue(
                (self.stage / task / RESULT).is_file(),
                f"{task} has no result",
            )

    # ------------------------------------------------ routing of a mixed stage

    def test_mixed_tasks_run_only_where_accepted(self):
        """Two system indices, two sizes, three accept rules: every task
        runs once, on the machine that accepts it and nowhere else.
        """
        specs = [(0, 4)] * 4 + [(0, 24)] * 2 + [(1, 4)] * 2 + [(1, 24)] * 4
        tasks = self.make_tasks(specs)
        entries = [
            self.entry(
                "small", self.command("small", sleep=0.02), accept={"natoms_max": 10}
            ),
            self.entry(
                "big", self.command("big", sleep=0.02), accept={"natoms_min": 20}
            ),
            # accepts nothing this stage holds; it must stay idle (rule 5)
            self.entry("odd", self.command("odd", sleep=0.02), accept={"sys_idx": [9]}),
        ]
        stats = self.dispatch(tasks, entries)
        self.assert_all_finished(tasks)
        self.assertEqual(sum(s["tasks"] for s in stats.values()), len(tasks))
        for i, (sys_idx, natoms) in enumerate(specs):
            task = f"task.{sys_idx:03d}.{i:06d}"
            where = "small" if natoms <= 10 else "big"
            other = "big" if where == "small" else "small"
            self.assertEqual(self.run_count(where, task), 1, f"{task} on {where}")
            self.assertEqual(self.run_count(other, task), 0, f"{task} on {other}")
            self.assertEqual(self.run_count("odd", task), 0, f"{task} on odd")
        self.assertEqual(stats["odd"]["batches"], 0)

    # --------------------------------------------------- no entry accepts it

    def test_unplaceable_task_stops_before_any_submission(self):
        """Rule 3: the stage stops before the first submission, naming
        the task with its system index and atom count and listing every
        entry's rule; nothing ran anywhere.
        """
        tasks = self.make_tasks([(0, 4), (1, 24)])
        entries = [
            self.entry("sys0_only", self.command("sys0_only"), accept={"sys_idx": [0]})
        ]
        with self.assertRaises(RuntimeError) as ctx:
            self.dispatch(tasks, entries)
        message = str(ctx.exception)
        self.assertIn(tasks[1], message)  # the task no entry accepts
        self.assertIn("system 1", message)
        self.assertIn("natoms 24", message)
        self.assertIn("entry 'sys0_only' accepts: sys_idx [0]", message)
        # nothing was submitted: no run, no remote batch folder, no result
        for task in tasks:
            self.assertEqual(self.run_count("sys0_only", task), 0)
            self.assertFalse((self.stage / task / RESULT).exists())
        self.assertEqual(list((self.root / "remote_sys0_only").iterdir()), [])

    def test_dropped_accepting_entry_leaves_the_rest_to_finish(self):
        """Rule 4: the only entry accepting the sys-0 tasks is dropped;
        the sys-1 tasks still finish, and the stage then stops naming
        the unplaceable tasks, where they were tried, both entries'
        rules and the dropped entry's last error.
        """
        specs = [(0, 4), (1, 4), (1, 4), (0, 4)]
        tasks = self.make_tasks(specs)
        entries = [
            self.entry(
                "only0",
                self.command("only0", fail_always=True, stderr="sys0 machine down"),
                accept={"sys_idx": [0]},
            ),
            self.entry(
                "sys1", self.command("sys1", sleep=0.02), accept={"sys_idx": [1]}
            ),
        ]
        with self.assertRaises(RuntimeError) as ctx:
            self.dispatch(tasks, entries, disable_after=1, errlog="err.log")
        message = str(ctx.exception)
        # the tasks another active entry accepts carried on to the end
        self.assert_all_finished([tasks[1], tasks[2]])
        self.assertEqual(self.run_count("sys1", tasks[3]), 0)
        # both sys-0 tasks are listed with their properties; the one that
        # ran names the entry it was tried on, the never-tried one not
        self.assertIn(tasks[0], message)
        self.assertIn(tasks[3], message)
        self.assertIn("system 0", message)
        self.assertIn("natoms 4", message)
        self.assertIn("was tried on: only0", message)
        self.assertIn("was tried on: no entry", message)
        # every entry's rule, and the dropped entry's last error
        self.assertIn("entry 'only0' accepts: sys_idx [0]", message)
        self.assertIn("entry 'sys1' accepts: sys_idx [1]", message)
        self.assertIn("sys0 machine down", message)
        # the unplaceable tasks produced no results
        self.assertFalse((self.stage / tasks[0] / RESULT).exists())
        self.assertFalse((self.stage / tasks[3] / RESULT).exists())

    # ------------------------------------------------- retrying with routing

    def test_retry_never_goes_to_a_non_accepting_entry(self):
        """Rule 2 with P4a: the task that failed on `flaky` is retried on
        the other accepting entry, and never on the entry that does not
        accept it - which stayed idle the whole time.
        """
        specs = [(0, 4)] * 4
        tasks = self.make_tasks(specs, boom=[0])
        entries = [
            self.entry("flaky", self.command("flaky", boom_fails=True)),
            self.entry("steady", self.command("steady", sleep=0.02)),
            self.entry(
                "narrow", self.command("narrow", sleep=0.02), accept={"sys_idx": [7]}
            ),
        ]
        stats = self.dispatch(tasks, entries)
        self.assert_all_finished(tasks)
        boom = tasks[0]
        # once where it failed, once where it was retried - never twice
        self.assertEqual(self.run_count("flaky", boom), 1)
        self.assertEqual(self.run_count("steady", boom), 1)
        self.assertLessEqual(stats["flaky"]["failures"], 1)
        # the non-accepting entry ran nothing, and never took a batch
        for task in tasks:
            self.assertEqual(self.run_count("narrow", task), 0, f"{task} on narrow")
        self.assertEqual(stats["narrow"]["batches"], 0)

    # -------------------------------------------- an entry that takes nothing

    def test_idle_entry_takes_no_batch_and_is_not_waited_on(self):
        """Rule 5: an entry that accepts nothing in the queue takes no
        batch and does not hold the stage up; all tasks finish on the
        entry that accepts them.
        """
        tasks = self.make_tasks([(0, 4)] * 6)
        entries = [
            self.entry(
                "picky", self.command("picky", sleep=0.02), accept={"sys_idx": [7]}
            ),
            self.entry("work", self.command("work", sleep=0.02)),
        ]
        started = time.monotonic()
        stats = self.dispatch(tasks, entries)
        self.assert_all_finished(tasks)
        self.assertLess(time.monotonic() - started, 30.0)  # never waited on picky
        self.assertEqual(stats["picky"]["batches"], 0)
        self.assertEqual(stats["work"]["tasks"], len(tasks))
        for task in tasks:
            self.assertEqual(self.run_count("picky", task), 0)

    def test_paused_accepting_entry_does_not_spin_the_loop(self):
        """Rule 5 with P4b: the accepting entry is paused with the queue
        full and the non-accepting entry ready; the loop sleeps through
        the pause instead of turning on an entry that can take nothing.
        """
        tasks = self.make_tasks([(0, 4)] * 3)
        entries = [
            self.entry("work", self.command("work", sleep=0.02)),
            self.entry(
                "idle", self.command("idle", sleep=0.02), accept={"sys_idx": [7]}
            ),
        ]
        # work's first batch never reaches the scheduler: released, and
        # the entry pauses with the queue behind it
        faults = {"work": {"handle_unexpected_submission_state": 1}}
        real_pass = pool_module._PoolDispatcher._dispatch_pass
        calls = []

        def counting(self, *args, **kwargs):
            calls.append(1)
            return real_pass(self, *args, **kwargs)

        pool_module._PoolDispatcher._dispatch_pass = counting
        try:
            stats = self.dispatch(tasks, entries, faults=faults)
        finally:
            pool_module._PoolDispatcher._dispatch_pass = real_pass
        self.assert_all_finished(tasks)
        self.assertEqual(stats["idle"]["batches"], 0)
        for task in tasks:
            self.assertEqual(self.run_count("idle", task), 0, f"{task} on idle")
            self.assertEqual(self.run_count("work", task), 1, f"{task} on work")
        # with the entry that takes no batch ready, an unsleeping loop
        # would dispatch thousands of times during the ~0.05 s pause
        self.assertLess(len(calls), 100, "the loop spun instead of sleeping")

    # ------------------------------------------------- properties and rules

    def test_sys_index_and_natoms_from_repo_files(self):
        """The system index comes from the folder name, the atom count
        from dpdata's readers: the repository's own POSCAR and conf.lmp.
        """
        stage = self.root / "stage_repo"
        task = "task.003.000012"
        (stage / task).mkdir(parents=True)
        shutil.copy(REPO_POSCAR, stage / task / "POSCAR")
        self.assertEqual(task_properties("fp", str(stage), task), (3, 40))
        task2 = "task.012.000005"
        (stage / task2).mkdir()
        shutil.copy(REPO_CONF_LMP, stage / task2 / "conf.lmp")
        self.assertEqual(task_properties("model_devi", str(stage), task2), (12, 500))

    def test_unknown_properties_match_only_open_rules(self):
        """An unreadable structure file gives an unknown atom count, a
        name without a number no system index; such a task matches only
        entries that give no rule for what is unknown.
        """
        stage = self.root / "stage_bad"
        task = "task.001.000000"
        (stage / task).mkdir(parents=True)
        (stage / task / "POSCAR").write_text("this is not a structure\n")
        sys_idx, natoms = task_properties("fp", str(stage), task)
        self.assertEqual(sys_idx, 1)
        self.assertIsNone(natoms)
        self.assertFalse(accepts_task({"natoms_min": 1}, sys_idx, natoms))
        self.assertFalse(accepts_task({"natoms_max": 100}, sys_idx, natoms))
        self.assertTrue(accepts_task({"sys_idx": [1]}, sys_idx, natoms))
        self.assertTrue(accepts_task({}, sys_idx, natoms))
        # a folder name without a system index behaves the same way
        self.assertEqual(task_properties("train", str(stage), "task.b7.000")[0], None)
        self.assertEqual(task_properties("train", str(stage), "task")[0], None)
        self.assertFalse(accepts_task({"sys_idx": [0]}, None, 4))
        self.assertTrue(accepts_task({"natoms_max": 10}, None, 4))

    def test_entry_accept_validation(self):
        """A malformed accept rule stops the stage at startup, naming
        the entry and the key (as P2 does for machine.json).
        """
        tasks = self.make_tasks([(0, 4)])
        for bad in (
            {"sys_idx": 0},
            {"sys_idx": [0, "1"]},
            {"natoms_min": 1.5},
            {"natoms_max": "big"},
            {"natoms_min": 10, "natoms_max": 5},
            {"memory_gb": 128},
        ):
            entry = self.entry("a", "true", accept=bad)
            with self.subTest(accept=bad):
                with self.assertRaises(ValueError) as ctx:
                    run_stage_on_pool("fp", tasks, {"entries": [entry]}, self.stage)
                self.assertIn("entry 'a'", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
