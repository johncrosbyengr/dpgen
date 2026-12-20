"""Tests for the P4b connection-error handling of the pool dispatcher.

The local fake machines of P3a..P4a.  Faults are injected by wrapping
a batch's Submission methods (and, in two tests, Machine.load_from_dict
itself): the wrapper raises the RuntimeError of an ssh outage for the
first N calls of a method, or whenever a test's callable says so.  The
fake commands count their runs per task and per machine, so a test sees
directly whether a job ran twice across an outage.
"""

import json
import logging
import os
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from dpdispatcher import Submission

from dpgen.dispatcher import pool as pool_module
from dpgen.dispatcher.pool import RECORD_NAME, run_stage_on_pool

INTERVAL = 0.05
RESULT = "result.out"
OUTAGE = "cannot connect ssh after 10 failures at interval 10 s"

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


class PoolConnectionTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="dpgen_pool_p4b_"))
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

    def command(self, entry, sleep=0.0, result=RESULT):
        """Counts its runs per task under runs_<entry>/, then waits and
        writes the result - like the P4a commands, but never failing.
        """
        runs = (self.root / f"runs_{entry}").as_posix()
        parts = [
            f'n=$(cat "{runs}/$(basename "$PWD")" 2>/dev/null || echo 0); '
            f'echo $((n+1)) > "{runs}/$(basename "$PWD")";'
        ]
        if sleep:
            parts.append(f"sleep {sleep};")
        parts.append(f"touch {result};")
        return " ".join(parts)

    def run_count(self, entry, task):
        path = self.root / f"runs_{entry}" / task
        if not path.is_file():
            return 0
        return int(path.read_text().strip())

    def entry(self, name, command, max_jobs=1, group_size=1):
        remote_root = self.root / f"remote_{name}"
        remote_root.mkdir(exist_ok=True)
        (self.root / f"runs_{name}").mkdir(exist_ok=True)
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

    def fault_submission(self, plans):
        """A Submission that faults the listed methods of the batch bound
        to the named entry: an int raises the outage RuntimeError for its
        first that-many calls, a callable(self, call_number) may raise
        itself.  All other calls pass through to dpdispatcher.
        """
        calls = {}

        class FaultySubmission(Submission):
            pass

        def make(method_name):
            def call(self, *args, **kwargs):
                # during __init__ the submission has no machine yet; the
                # constructor's machine kwarg identifies the entry
                machine = kwargs.get("machine") or self.machine
                root = str(machine.context.temp_remote_root)
                for entry, methods in plans.items():
                    if f"remote_{entry}" not in root:
                        continue
                    behavior = methods.get(method_name)
                    if behavior is not None:
                        key = (entry, method_name)
                        calls[key] = calls.get(key, 0) + 1
                        if isinstance(behavior, int):
                            if calls[key] <= behavior:
                                raise RuntimeError(OUTAGE)
                        else:
                            behavior(self, calls[key])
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
        FaultySubmission.calls = calls
        return FaultySubmission

    def dispatch(
        self,
        tasks,
        entries,
        max_attempts=3,
        disable_after=2,
        unreachable_timeout=None,
        faults=None,
        machine_class=None,
        check_interval=INTERVAL,
        backward_files=None,
        **kwargs,
    ):
        pool = {
            "entries": entries,
            "max_attempts": max_attempts,
            "disable_after": disable_after,
            "check_interval": check_interval,
        }
        if unreachable_timeout is not None:
            pool["unreachable_timeout"] = unreachable_timeout
        real_submission = pool_module.Submission
        real_machine = pool_module.Machine
        if faults is not None:
            pool_module.Submission = self.fault_submission(faults)
        if machine_class is not None:
            pool_module.Machine = machine_class
        try:
            return run_stage_on_pool(
                "fp",
                tasks,
                pool,
                self.stage,
                forward_common_files=[],
                forward_files=["in.txt"],
                backward_files=[RESULT] if backward_files is None else backward_files,
                outlog=kwargs.pop("outlog", None),
                errlog=kwargs.pop("errlog", None),
                **kwargs,
            )
        finally:
            pool_module.Submission = real_submission
            pool_module.Machine = real_machine

    def read_record(self):
        with open(self.stage / RECORD_NAME) as fp:
            return json.load(fp)

    def assert_all_finished(self, tasks):
        for task in tasks:
            self.assertTrue(
                (self.stage / task / RESULT).is_file(),
                f"{task} has no result",
            )

    def captured_warnings(self, function, *args, level="WARNING", **kwargs):
        """Run with dpgen records captured, lifting the suite's global
        logging.disable: discovery imports tests/generator, which disables
        logging below CRITICAL, and assertLogs does not undo that.
        """
        previous_disable = logging.root.manager.disable
        logging.disable(logging.NOTSET)
        try:
            with self.assertLogs("dpgen", level=level) as logs:
                result = function(*args, **kwargs)
        finally:
            logging.disable(previous_disable)
        return result, logs

    class StubTime:
        """Replacement for pool.py's `time`: real time and sleep, with
        every sleep's duration and a probe of the dispatch record after
        it recorded for the test to inspect.
        """

        def __init__(self, real, probe=None):
            self.real = real
            self.probe = probe
            self.time = real.time
            self.slept = []
            self.observed = []

        def sleep(self, seconds):
            self.slept.append(seconds)
            self.real.sleep(seconds)
            if self.probe is not None:
                self.observed.append(self.probe())

    def record_probe(self, entry):
        def probe():
            with open(self.stage / RECORD_NAME) as fp:
                data = json.load(fp)
            return [rec for rec in data["in_flight"] if rec["entry"] == entry]

        return probe

    def outage_scenario(self):
        """One entry whose update_submission_state raises the outage
        RuntimeError for its calls 2, 3 and 4 (the batch start's call 1
        passes) while its two jobs keep running; a second, healthy entry
        with quick tasks carries on meanwhile.
        """
        tasks = self.make_tasks(4)
        entries = [
            self.entry("dark", self.command("dark", sleep=0.4), max_jobs=2),
            self.entry("lit", self.command("lit", sleep=0.02)),
        ]

        def update(submission, call_n):
            if 2 <= call_n <= 4:
                raise RuntimeError(OUTAGE)

        faults = {"dark": {"update_submission_state": update}}
        return tasks, entries, faults

    # ---------------------------------------------- an outage during jobs

    def test_outage_while_jobs_run_keeps_the_batch(self):
        tasks, entries, faults = self.outage_scenario()
        real = pool_module.time
        stub = self.StubTime(real, self.record_probe("dark"))
        pool_module.time = stub
        try:
            stats, logs = self.captured_warnings(
                self.dispatch, tasks, entries, faults=faults, level="INFO"
            )
        finally:
            pool_module.time = real

        self.assert_all_finished(tasks)
        self.assertEqual(stats["dark"]["batches"], 1)  # never restarted
        self.assertEqual(stats["dark"]["failures"], 0)
        # every task ran exactly once - no job was lost and redone
        self.assertEqual(self.run_count("dark", "task.000"), 1)
        self.assertEqual(self.run_count("dark", "task.001"), 1)
        self.assertEqual(self.run_count("lit", "task.002"), 1)
        self.assertEqual(self.run_count("lit", "task.003"), 1)

        # the pauses grew from check_interval, doubling per error
        joined = "\n".join(logs.output)
        pauses = [float(m) for m in re.findall(r"retrying in ([0-9.e-]+) s", joined)]
        self.assertGreaterEqual(len(pauses), 2)
        self.assertAlmostEqual(pauses[0], INTERVAL)
        for earlier, later in zip(pauses, pauses[1:], strict=False):
            self.assertGreaterEqual(later, earlier)
        self.assertGreater(pauses[-1], pauses[0])

        # the batch kept its hash and its job IDs through the outage
        seen = [
            (rec["hash"], tuple(rec["job_ids"])) for obs in stub.observed for rec in obs
        ]
        self.assertGreaterEqual(len(seen), 2)
        self.assertEqual(len(set(seen)), 1)
        self.assertEqual(len(seen[0][1]), 2)  # two jobs, both still there

        # the other entry finished batches while dark was paused
        joined = "\n".join(logs.output)
        last_trouble = joined.rfind("pausing, retrying")
        lit_done = joined.find("'lit' batch b0001 succeeded")
        self.assertGreater(lit_done, -1)
        self.assertLess(lit_done, last_trouble)

    def test_one_machine_object_per_entry_across_reconnects(self):
        tasks, entries, faults = self.outage_scenario()
        real = pool_module.Machine
        state = {"builds": {}, "closes": {}, "max_gap": 0}

        class CountingMachine:
            @staticmethod
            def load_from_dict(machine_dict):
                machine = real.load_from_dict(machine_dict)
                key = machine_dict["remote_root"]
                state["builds"][key] = state["builds"].get(key, 0) + 1
                gap = state["builds"][key] - state["closes"].get(key, 0)
                state["max_gap"] = max(state["max_gap"], gap)
                context = machine.context
                if not hasattr(context, "close"):
                    # stand in for an SSH context's close()

                    def close(_key=key, _state=state):
                        _state["closes"][_key] = _state["closes"].get(_key, 0) + 1

                    context.close = close
                return machine

        stats = self.dispatch(
            tasks, entries, faults=faults, machine_class=CountingMachine
        )
        self.assert_all_finished(tasks)
        # at no moment did any entry hold more than one built machine
        self.assertLessEqual(state["max_gap"], 1)
        dark_root = str(self.root / "remote_dark")
        self.assertGreaterEqual(state["builds"][dark_root], 2)  # reconnected
        self.assertEqual(
            state["closes"].get(dark_root, 0), state["builds"][dark_root] - 1
        )

    # ------------------------------------------------ errors at submission

    def test_error_at_submission_fails_the_batch_and_streaks_the_entry(self):
        tasks = self.make_tasks(4)
        entries = [
            self.entry("weak", self.command("weak", sleep=0.02)),
            self.entry("sound", self.command("sound", sleep=0.02)),
        ]

        # a scheduler that refuses the job, not an outage: that is the
        # entry's failure (connection errors are tested below)
        def refused(submission, call_number):
            if call_number <= 3:
                raise RuntimeError("qsub: Bad UID for job execution")

        faults = {"weak": {"handle_unexpected_submission_state": refused}}
        stats, logs = self.captured_warnings(
            self.dispatch, tasks, entries, disable_after=2, faults=faults
        )
        self.assert_all_finished(tasks)
        joined = "\n".join(logs.output)
        self.assertIn("hit RuntimeError", joined)
        self.assertIn("'weak' is dropped after 2 failed batches", joined)

        # the weak entry's batches never reached the scheduler: no run
        self.assertEqual(stats["weak"]["batches"], 2)
        self.assertEqual(stats["weak"]["failures"], 0)  # not a job failure
        for i in range(4):
            self.assertEqual(self.run_count("weak", f"task.00{i}"), 0)
        # one attempt counted for the tasks that were tried there, none
        # twice; the other tasks carry no attempts
        attempts = self.read_record()["attempts"]
        tried = [task for task, count in attempts.items() if count]
        self.assertEqual(len(tried), 2)
        for task in tried:
            self.assertEqual(attempts[task], 1)

        # the half-staged folders: the first was cleaned on the entry's
        # reconnect; the drop names the one it left behind
        self.assertIn("is left behind", joined)
        weak_root = self.root / "remote_weak"
        self.assertEqual(len(list(weak_root.iterdir())), 1)
        self.assertEqual(len(list((self.root / "remote_sound").iterdir())), 0)

    # ------------------------------------------- error mid-submission

    def test_submission_build_failure_releases_and_cleans_later(self):
        """The guarded start covers the Submission constructor's own
        bind (remote I/O on an SSH machine); such a batch never entered
        the record, releases under rule 5, and the folder the bind may
        have made is cleaned from the rebuilt batch on reconnect.
        """
        tasks = self.make_tasks(3)
        entries = [
            self.entry("crash", self.command("crash", sleep=0.02)),
            self.entry("sound", self.command("sound", sleep=0.02)),
        ]
        faults = {"crash": {"__init__": 1}}  # constructor dies at the bind
        stats, logs = self.captured_warnings(
            self.dispatch, tasks, entries, faults=faults
        )
        self.assert_all_finished(tasks)
        self.assertIn("hit RuntimeError", "\n".join(logs.output))
        self.assertEqual(stats["crash"]["batches"], 2)  # released, then worked
        self.assertEqual(stats["crash"]["failures"], 0)
        self.assertEqual(self.run_count("crash", "task.000"), 0)  # never ran
        # the bind failed on an outage: no attempt is counted (the
        # task ran elsewhere) and the entry carries no failure streak
        self.assertEqual(self.read_record()["attempts"], {})
        # the deferred clean ran on the reconnect (no folder locally was
        # made, and crash's remote root is empty after the run)
        self.assertEqual(len(list((self.root / "remote_crash").iterdir())), 0)

    def test_partial_submission_completes_after_reconnect(self):
        tasks = self.make_tasks(3)
        entries = [
            self.entry("half", self.command("half", sleep=0.2), max_jobs=2),
            self.entry("ok", self.command("ok", sleep=0.02)),
        ]

        def submit_first_job_only(submission, call_n):
            if call_n == 1:
                # the outage arrives after the first job got its ID
                submission.belonging_jobs[0].handle_unexpected_job_state(
                    continue_on_failure=True
                )
                raise RuntimeError(OUTAGE)

        faults = {"half": {"handle_unexpected_submission_state": submit_first_job_only}}
        stats = self.dispatch(tasks, entries, faults=faults)
        self.assert_all_finished(tasks)
        self.assertEqual(stats["half"]["batches"], 1)  # never restarted
        # job 1 ran once, job 2 was submitted after the reconnect - and
        # neither ran a second time, here or on the other entry
        self.assertEqual(self.run_count("half", "task.000"), 1)
        self.assertEqual(self.run_count("half", "task.001"), 1)
        self.assertEqual(self.run_count("ok", "task.000"), 0)
        self.assertEqual(self.run_count("ok", "task.001"), 0)
        self.assertEqual(self.read_record()["attempts"], {})  # nothing failed

    # ----------------------------------------------------- download fails

    def test_download_failure_finishes_after_reconnect(self):
        tasks = self.make_tasks(2)
        entries = [
            self.entry("slow_dl", self.command("slow_dl", sleep=0.1)),
            self.entry("ok", self.command("ok", sleep=0.02)),
        ]
        faults = {"slow_dl": {"download_jobs": 1}}  # raises once
        stats = self.dispatch(tasks, entries, faults=faults)
        self.assert_all_finished(tasks)
        self.assertEqual(stats["slow_dl"]["batches"], 1)
        self.assertEqual(stats["slow_dl"]["tasks"], 1)
        self.assertEqual(self.run_count("slow_dl", "task.000"), 1)  # no rerun
        self.assertEqual(self.read_record()["attempts"], {})  # nothing failed

    def test_download_failure_twice_still_holds_the_batch(self):
        # P4b-fix2 rule 3: a failing download is trouble every time, not
        # once per batch - the second failure must hold the batch again,
        # not judge its results missing
        tasks = self.make_tasks(2)
        entries = [
            self.entry("slow_dl", self.command("slow_dl", sleep=0.1)),
            self.entry("ok", self.command("ok", sleep=0.02)),
        ]

        def twice_offline(submission, call_n):
            if call_n <= 2:
                # paramiko's own report of a transport that died mid-call
                raise EOFError("Connection closed by server.")

        faults = {"slow_dl": {"download_jobs": twice_offline}}
        stats, logs = self.captured_warnings(
            self.dispatch, tasks, entries, faults=faults
        )
        self.assert_all_finished(tasks)
        self.assertEqual(stats["slow_dl"]["batches"], 1)  # held, never restarted
        self.assertEqual(stats["slow_dl"]["tasks"], 1)
        self.assertEqual(stats["ok"]["tasks"], 1)
        # each task ran exactly once, and the outage never sent its work
        # to the other entry (a DFT rerun of a finished task)
        self.assertEqual(self.run_count("slow_dl", "task.000"), 1)
        self.assertEqual(self.run_count("ok", "task.000"), 0)
        self.assertEqual(self.run_count("ok", "task.001"), 1)
        self.assertEqual(self.run_count("slow_dl", "task.001"), 0)
        self.assertEqual(self.read_record()["attempts"], {})  # no attempt counted
        # the failure streak is untouched: two holds are not two failures
        self.assertEqual(stats["slow_dl"]["failures"], 0)
        joined = "\n".join(logs.output)
        # both failures paused the entry with the batch still in flight
        self.assertEqual(joined.count("hit EOFError"), 2)
        self.assertEqual(joined.count("its batch stays in flight"), 2)
        self.assertNotIn("is dropped", joined)
        self.assertNotIn("some results are missing", joined)

    def unreadable_download(self, failures):
        """A download_jobs fault: for its first `failures` calls, the
        error of a remote tar that cannot open a result yet (an NFSv4
        delegation still held by the compute node that wrote it).
        """

        def fault(submission, call_n):
            if call_n <= failures:
                raise RuntimeError(
                    "Get error code 2 in calling tar czfh x.tar.gz "
                    "task.000/result.out with job: x . message: tar: "
                    "task.000/result.out: Cannot open: Resource temporarily "
                    "unavailable\ntar: Exiting with failure status due to "
                    "previous errors\n"
                )

        return fault

    def test_download_unreadable_at_first_is_retried_quietly(self):
        # the machine answered, so the entry is not in trouble: the
        # download is tried again at the next checks, at INFO, with no
        # pause and no reconnect, and nothing is rerun or counted
        tasks = self.make_tasks(1)
        entries = [self.entry("nfs", self.command("nfs", sleep=0.05))]
        faults = {"nfs": {"download_jobs": self.unreadable_download(2)}}
        stats, logs = self.captured_warnings(
            self.dispatch, tasks, entries, faults=faults, level="INFO"
        )
        self.assert_all_finished(tasks)
        self.assertEqual(stats["nfs"]["batches"], 1)
        self.assertEqual(stats["nfs"]["tasks"], 1)
        self.assertEqual(stats["nfs"]["failures"], 0)
        self.assertEqual(self.run_count("nfs", "task.000"), 1)
        self.assertEqual(self.read_record()["attempts"], {})
        joined = "\n".join(logs.output)
        self.assertEqual(joined.count("trying again at the next check"), 2)
        self.assertIn("(2/3)", joined)
        self.assertNotIn("WARNING", joined)
        self.assertNotIn("pausing", joined)

    def test_download_unreadable_past_the_retries_is_trouble(self):
        # past DOWNLOAD_RETRIES quiet tries the failure is trouble as
        # before: the entry pauses with its batch in flight, then finishes
        tasks = self.make_tasks(1)
        entries = [self.entry("nfs", self.command("nfs", sleep=0.05))]
        retries = pool_module.DOWNLOAD_RETRIES
        faults = {"nfs": {"download_jobs": self.unreadable_download(retries + 1)}}
        stats, logs = self.captured_warnings(
            self.dispatch, tasks, entries, faults=faults, level="INFO"
        )
        self.assert_all_finished(tasks)
        self.assertEqual(stats["nfs"]["tasks"], 1)
        self.assertEqual(self.run_count("nfs", "task.000"), 1)
        self.assertEqual(self.read_record()["attempts"], {})
        joined = "\n".join(logs.output)
        self.assertEqual(joined.count("trying again at the next check"), retries)
        self.assertEqual(joined.count("its batch stays in flight; pausing"), 1)

    def test_missing_results_are_judged_at_once(self):
        # P4b-fix2 rule 2: FileNotFoundError is the one exception dpdispatcher
        # never retries - a backward pattern matching nothing is its report
        # that the results are missing.  The tasks are judged where they
        # stand: no pause, no trouble, no reconnect for the entry.
        tasks = self.make_tasks(1)
        entries = [
            self.entry("ghost", self.command("ghost", result="unrelated.txt")),
            self.entry("ok", self.command("ok", result="run.trj", sleep=0.02)),
        ]
        stats, logs = self.captured_warnings(
            self.dispatch, tasks, entries, backward_files=["*.trj"]
        )
        self.assertTrue((self.stage / "task.000" / "run.trj").is_file())
        joined = "\n".join(logs.output)
        # named as missing results once, and the entry was not paused: the
        # task went straight back to the queue, where the other entry took it
        self.assertEqual(joined.count("some results are missing"), 1)
        self.assertNotIn("pausing", joined)
        self.assertEqual(self.run_count("ghost", "task.000"), 1)
        self.assertEqual(self.run_count("ok", "task.000"), 1)
        self.assertEqual(self.read_record()["attempts"], {"task.000": 1})
        self.assertEqual(stats["ghost"]["failures"], 1)
        self.assertEqual(stats["ok"]["tasks"], 1)

    # ------------------------------------------------------- clean fails

    def test_clean_failure_removes_the_folder_on_reconnect(self):
        tasks = self.make_tasks(2)
        entries = [self.entry("solo", self.command("solo", sleep=0.02))]
        faults = {"solo": {"clean_jobs": 1}}  # the first batch's clean fails
        binds = []
        real = pool_module.Machine

        class ProbingMachine:
            @staticmethod
            def load_from_dict(machine_dict):
                machine = real.load_from_dict(machine_dict)
                remote = machine_dict["remote_root"]
                original = machine.context.bind_submission

                def bind_submission(sub, _r=remote, _b=binds, _o=original):
                    _b.append(
                        sorted(
                            d
                            for d in os.listdir(_r)
                            if os.path.isdir(os.path.join(_r, d))
                        )
                    )
                    return _o(sub)

                machine.context.bind_submission = bind_submission
                return machine

        stats = self.dispatch(
            tasks, entries, faults=faults, machine_class=ProbingMachine
        )
        self.assert_all_finished(tasks)
        self.assertEqual(self.run_count("solo", "task.000"), 1)
        self.assertEqual(self.run_count("solo", "task.001"), 1)
        self.assertEqual(stats["solo"]["failures"], 0)
        # the failed clean really left the folder, and the next batch's
        # bind happened only after the reconnect had removed it
        self.assertTrue(any(dirs for dirs in binds))  # folder seen once
        self.assertEqual(binds[-1], [])  # nothing left at the last bind
        self.assertEqual(len(list((self.root / "remote_solo").iterdir())), 0)

    # ------------------------------------------------- unreachable at start

    def test_entry_unreachable_at_start_joins_later(self):
        tasks = self.make_tasks(4)
        entries = [
            self.entry("slow", self.command("slow", sleep=0.02)),
            self.entry("fast", self.command("fast", sleep=0.02)),
        ]
        real = pool_module.Machine
        attempts = {"slow": 0}

        class LaterMachine:
            @staticmethod
            def load_from_dict(machine_dict):
                if "remote_slow" in machine_dict["remote_root"]:
                    attempts["slow"] += 1
                    if attempts["slow"] <= 2:
                        raise ConnectionError("ssh: connect to host failed")
                return real.load_from_dict(machine_dict)

        stats = self.dispatch(tasks, entries, machine_class=LaterMachine)
        self.assert_all_finished(tasks)
        self.assertGreaterEqual(stats["slow"]["tasks"], 1)  # it joined and worked
        self.assertGreaterEqual(attempts["slow"], 3)

    # ----------------------------------------------------------- give up

    def test_entry_unreachable_past_the_timeout_is_dropped(self):
        tasks = self.make_tasks(4)
        entries = [
            self.entry("gone", self.command("gone", sleep=0.3), max_jobs=2),
            self.entry("alive", self.command("alive", sleep=0.02)),
        ]

        def update_never_again(submission, call_n):
            if call_n >= 2:
                raise RuntimeError(OUTAGE)

        faults = {"gone": {"update_submission_state": update_never_again}}
        stats, logs = self.captured_warnings(
            self.dispatch,
            tasks,
            entries,
            faults=faults,
            unreachable_timeout=1.0,
        )
        joined = "\n".join(logs.output)
        self.assertIn("'gone' is dropped after being unreachable", joined)
        self.assertIn("remote folder", joined)  # the held batch's warning
        self.assertIn("job IDs:", joined)
        self.assert_all_finished(tasks)
        self.assertEqual(stats["gone"]["batches"], 1)
        self.assertEqual(stats["gone"]["failures"], 0)
        attempts = self.read_record()["attempts"]
        self.assertEqual([attempts["task.000"], attempts["task.001"]], [1, 1])
        self.assertEqual(
            [attempts.get("task.002", 0), attempts.get("task.003", 0)], [0, 0]
        )

    def test_giving_up_the_only_entry_stops_the_stage(self):
        tasks = self.make_tasks(2)
        entries = [self.entry("gone", self.command("gone", sleep=0.3))]

        def update_never_again(submission, call_n):
            if call_n >= 2:
                raise RuntimeError(OUTAGE)

        faults = {"gone": {"update_submission_state": update_never_again}}
        with self.assertRaises(RuntimeError) as ctx:
            self.dispatch(tasks, entries, faults=faults, unreachable_timeout=1.0)
        message = str(ctx.exception)
        self.assertIn("every entry dropped", message)
        self.assertIn("unreachable", message)
        self.assertIn("was tried on: gone", message)
        self.assertFalse((self.stage / "task.000" / RESULT).exists())

    # ------------------------------------------------------------ no spin

    def test_paused_entry_sleeps_instead_of_spinning(self):
        tasks = self.make_tasks(1)
        entries = [self.entry("lone", self.command("lone", sleep=0.05))]

        def update(submission, call_n):
            if 2 <= call_n <= 4:
                raise RuntimeError(OUTAGE)

        faults = {"lone": {"update_submission_state": update}}
        real = pool_module.time
        stub = self.StubTime(real)
        pool_module.time = stub
        try:
            stats = self.dispatch(tasks, entries, faults=faults, check_interval=0.3)
        finally:
            pool_module.time = real
        self.assert_all_finished(tasks)
        self.assertEqual(self.run_count("lone", "task.000"), 1)
        # the outage lasts ~2 s of doubling pauses; the loop slept through
        # it instead of spinning: far below one iteration per interval
        self.assertLess(len(stub.slept), 20)
        self.assertTrue(any(seconds >= 0.2 for seconds in stub.slept))

    # ----------------------------------------------- bugs still stop the stage

    def test_task_check_bug_stops_the_stage(self):
        tasks = self.make_tasks(1)
        entries = [self.entry("ok", self.command("ok", sleep=0.02))]

        def bad_check(task):
            raise ValueError("task check exploded")

        with self.assertRaises(ValueError) as ctx:
            self.dispatch(tasks, entries, task_check=bad_check)
        self.assertIn("task check exploded", str(ctx.exception))

    # ------------------------------------------------ record during outage

    def test_record_keeps_the_batch_during_the_outage(self):
        tasks, entries, faults = self.outage_scenario()
        real = pool_module.time
        stub = self.StubTime(real, self.record_probe("dark"))
        pool_module.time = stub
        try:
            stats = self.dispatch(tasks, entries, faults=faults)
        finally:
            pool_module.time = real
        self.assert_all_finished(tasks)
        observations = [rec for obs in stub.observed for rec in obs]
        self.assertGreaterEqual(len(observations), 2)
        for rec in observations:
            self.assertEqual(sorted(rec["tasks"]), ["task.000", "task.001"])
            self.assertEqual(len(rec["job_ids"]), 2)
            self.assertTrue(rec["hash"])
        self.assertEqual(self.read_record()["in_flight"], [])

    # ------------------------------------------- adversarial review fixes

    class Interrupt(Exception):
        """Raised from the dispatcher's sleep: a crash with a batch in flight."""

    def interrupted(self, tasks, entries, **kwargs):
        """Run the stage until its first sleep, then crash it: the batch
        it just started stays in flight (its jobs keep running) and in
        the record.
        """
        real = pool_module.time
        test = self

        class Crash:
            time = real.time

            @staticmethod
            def sleep(seconds):
                raise test.Interrupt()

        pool_module.time = Crash
        try:
            with self.assertRaises(self.Interrupt):
                self.dispatch(tasks, entries, **kwargs)
        finally:
            pool_module.time = real
        self.assertEqual(len(self.read_record()["in_flight"]), 1)

    def test_restart_whose_reattach_defers_finishes_the_batch(self):
        """Review #1: a reattach that hits trouble at startup waits for the
        entry's reconnect; before, its tasks were dropped and the stage
        returned as if done.
        """
        tasks = self.make_tasks(2)
        entries = [self.entry("solo", self.command("solo", sleep=0.3), max_jobs=2)]
        self.interrupted(tasks, entries)
        faults = {"solo": {"try_recover_from_json": 1}}
        stats, logs = self.captured_warnings(
            self.dispatch, tasks, entries, faults=faults
        )
        self.assert_all_finished(tasks)
        for task in tasks:
            self.assertEqual(self.run_count("solo", task), 1, task)  # reattached
        record = self.read_record()
        self.assertEqual(record["finished"], tasks)
        self.assertEqual(record["in_flight"], [])

    def test_batch_lost_on_reconnect_is_handed_out_again(self):
        """Review #2: an entry unreachable at restart whose configuration
        changed loses its recorded batch on reconnect; the tasks go back
        to the queue and run, as the warning says.
        """
        tasks = self.make_tasks(2)
        entries = [self.entry("solo", self.command("solo", sleep=0.3), max_jobs=2)]
        self.interrupted(tasks, entries)
        # a new submission hash
        entries[0]["resources"] = {"num_cores": 1, "envs": {"CHANGED": "1"}}
        real = pool_module.Machine
        builds = []

        class FlakyMachine:
            @staticmethod
            def load_from_dict(machine_dict):
                builds.append(1)
                if len(builds) == 1:
                    raise RuntimeError(OUTAGE)
                return real.load_from_dict(machine_dict)

        stats, logs = self.captured_warnings(
            self.dispatch, tasks, entries, machine_class=FlakyMachine
        )
        self.assert_all_finished(tasks)
        joined = "\n".join(logs.output)
        self.assertIn("the entry's configuration has changed", joined)
        record = self.read_record()
        self.assertEqual(record["finished"], tasks)
        self.assertEqual(record["attempts"], dict.fromkeys(tasks, 1))
        for task in tasks:
            # the old job ran out in its old folder, then the task ran anew
            self.assertEqual(self.run_count("solo", task), 2, task)

    def test_tasks_are_judged_by_path_not_position(self):
        """Review #4: dpdispatcher lists a recovered submission's tasks in
        job order, not the batch's.  Here the list is reversed before the
        download; the task that succeeded must still count as finished.
        """
        tasks = self.make_tasks(2)
        root = self.root.as_posix()
        (self.root / "fail_task.001").touch()
        command = self.command("solo") + (
            f' f="{root}/fail_$(basename "$PWD")"; '
            'if [ -e "$f" ]; then rm "$f"; exit 1; fi'
        )
        entries = [self.entry("solo", command, max_jobs=2)]

        def reverse(submission, call_number):
            submission.belonging_tasks = list(reversed(submission.belonging_tasks))

        faults = {"solo": {"download_jobs": reverse}}
        stats = self.dispatch(tasks, entries, faults=faults)
        self.assert_all_finished(tasks)
        self.assertEqual(self.run_count("solo", "task.000"), 1)  # not rerun
        self.assertEqual(self.run_count("solo", "task.001"), 2)
        self.assertEqual(self.read_record()["attempts"], {"task.001": 1})

    def test_uncertain_submission_is_held_not_released(self):
        """Review #5: when the batch type cannot tell whether the job was
        queued, the batch stays (no attempt, no clean of its folder) and
        its continuation looks for the job before submitting.
        """
        from dpgen.dispatcher.torque import SubmitUncertain

        tasks = self.make_tasks(2)
        entries = [self.entry("solo", self.command("solo"), max_jobs=2)]

        def uncertain(submission, call_number):
            if call_number == 1:
                raise SubmitUncertain("qsub printed no job id")

        faults = {"solo": {"handle_unexpected_submission_state": uncertain}}
        stats, logs = self.captured_warnings(
            self.dispatch, tasks, entries, faults=faults
        )
        self.assert_all_finished(tasks)
        for task in tasks:
            self.assertEqual(self.run_count("solo", task), 1, task)
        self.assertEqual(self.read_record()["attempts"], {})
        self.assertEqual(stats["solo"]["batches"], 1)  # the same batch went on
        self.assertEqual(stats["solo"]["failures"], 0)
        self.assertIn("hit SubmitUncertain", "\n".join(logs.output))

    def test_connection_error_at_submission_neither_counts_nor_streaks(self):
        """Review #6: an outage while starting a batch pauses the entry;
        it counts no attempt and no failed batch, so short outages never
        drop the entry (unreachable_timeout does that).
        """
        tasks = self.make_tasks(4)
        entries = [
            self.entry("weak", self.command("weak", sleep=0.02)),
            self.entry("sound", self.command("sound", sleep=0.02)),
        ]
        faults = {"weak": {"handle_unexpected_submission_state": 3}}
        stats, logs = self.captured_warnings(
            self.dispatch, tasks, entries, disable_after=2, faults=faults
        )
        self.assert_all_finished(tasks)
        joined = "\n".join(logs.output)
        self.assertIn("hit RuntimeError", joined)
        self.assertNotIn("is dropped", joined)
        self.assertEqual(self.read_record()["attempts"], {})
        for task in tasks:
            runs = self.run_count("weak", task) + self.run_count("sound", task)
            self.assertEqual(runs, 1, task)

    def test_one_missing_file_keeps_the_batch_other_results(self):
        """Review #7: one task's missing backward file no longer throws
        away the batch's other results.  And a result file left by an
        earlier attempt never counts for a later one.
        """
        tasks = self.make_tasks(2)
        root = self.root.as_posix()
        (self.root / "skip_task.001").touch()
        # a stale extra.txt from an earlier attempt of task.001
        (self.stage / "task.001" / "extra.txt").write_text("old\n")
        command = self.command("solo") + (
            f' f="{root}/skip_$(basename "$PWD")"; '
            'if [ -e "$f" ]; then rm "$f"; else touch extra.txt; fi'
        )
        entries = [self.entry("solo", command, max_jobs=2)]
        stats, logs = self.captured_warnings(
            self.dispatch, tasks, entries, backward_files=[RESULT, "extra.txt"]
        )
        self.assert_all_finished(tasks)
        self.assertIn("some results are missing", "\n".join(logs.output))
        self.assertEqual(self.run_count("solo", "task.000"), 1)  # kept
        self.assertEqual(self.run_count("solo", "task.001"), 2)  # stale ignored
        self.assertEqual(self.read_record()["attempts"], {"task.001": 1})

    def test_machine_setup_error_stops_the_stage_at_once(self):
        """Found on a real GPU host: a remote_root whose parent folder is
        missing makes the SSH context's mkdir raise FileNotFoundError at
        setup.  That is a configuration error, not an outage: the stage
        stops at once with a hint instead of retrying for
        unreachable_timeout.  An outage at setup still pauses the entry.
        """
        tasks = self.make_tasks(1)
        entries = [
            self.entry("lost", self.command("lost")),
            self.entry("ok", self.command("ok")),
        ]
        real = pool_module.Machine

        class MissingParent:
            @staticmethod
            def load_from_dict(machine_dict):
                if "remote_lost" in machine_dict["remote_root"]:
                    raise FileNotFoundError(2, "No such file")
                return real.load_from_dict(machine_dict)

        with self.assertRaises(RuntimeError) as ctx:
            self.dispatch(tasks, entries, machine_class=MissingParent)
        message = str(ctx.exception)
        self.assertIn("entry 'lost'", message)
        self.assertIn("not a connection error", message)
        self.assertIn("parent folder of remote_root", message)
        self.assertEqual(self.run_count("ok", "task.000"), 0)  # nothing ran


if __name__ == "__main__":
    unittest.main()
