"""Tests for P7b: the model_devi step running on a pool of machines.

Every pool test builds mdata with convert_mdata(..., pool_stages=POOL_STAGES)
from a machine dict whose `model_devi` stage is a pool, so the test goes
through the real configuration path.  The fake machines are dpdispatcher
`Shell` batch types with a local context; their commands count their runs
per task under runs_<entry>/ and stand in for LAMMPS by writing a plausible
model_devi.out, model_devi.log and a traj/ folder of frames (rule: there is
no check_fin for model_devi - a task counts as finished when its job
succeeded and its backward files came back).  Task folders are built the way
make_model_devi builds them: conf.lmp, input.lammps and a traj seed folder.

The generator's post_model_devi is `pass`; "post_model_devi sees every task"
is checked as the files it and the next stage read: every task folder holds
the results a single-machine run would have left there.
"""

import json
import logging
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from dpdispatcher import Submission

from dpgen.dispatcher import pool as pool_module
from dpgen.generator.run import (
    _model_devi_commands,
    post_model_devi,
    run_md_model_devi,
    run_train_dp,
)
from dpgen.remote.decide_machine import POOL_STAGES, convert_mdata

LAB_FIXTURE = json.loads(
    (Path(__file__).parent / "lab_model_devi_submission.json").read_text()
)
INTERVAL = 1  # the smallest check_interval machine.json allows

JDATA_LAMMPS = {"model_devi_engine": "lammps", "model_devi_jobs": [{"nsteps": 1000}]}
JDATA_NBEADS = {
    "model_devi_engine": "lammps",
    "model_devi_jobs": [{"nbeads": 3, "nsteps": 1000}],
}
JDATA_GROMACS = {"model_devi_engine": "gromacs", "model_devi_jobs": [{}]}
JDATA_AMBER = {"model_devi_engine": "amber", "model_devi_jobs": [{}]}

# the machine the one-machine tests submit with (the fixture's)
LAB_STAGE = {
    "machine": {
        "batch_type": "Shell",
        "context_type": "local",
        "local_root": "./",
        "remote_root": "/tmp/dpgen_p7b_fixture",
    },
    "resources": {
        "number_node": 1,
        "cpu_per_node": 4,
        "gpu_per_node": 0,
        "queue_name": "cpu-queue",
        "group_size": 2,
    },
}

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


class _StopAfterBuild(BaseException):
    """Raised out of the dispatcher once every entry's first submission
    has been built: the command tests compare command texts, so nothing
    must actually run, and this BaseException bypasses the dispatcher's
    except-Exception guards and unwinds the stage.
    """


class ModelDeviOnPoolTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="dpgen_md_p7b_"))
        self.old_cwd = os.getcwd()
        os.chdir(self.root)
        self.stage = self.root / "iter.000000" / "01.model_devi"
        self.stage.mkdir(parents=True)
        (self.stage / "cur_job.json").write_text(
            json.dumps({"sys_idx": [0, 1], "nsteps": 1000, "trj_freq": 10})
        )
        for n in (0, 1):
            (self.stage / f"graph.{n:03d}.pb").write_text("model\n")

    def tearDown(self):
        os.chdir(self.old_cwd)
        shutil.rmtree(self.root, ignore_errors=True)

    # ------------------------------------------------------------ fixtures

    def make_tasks(self, n, systems=(0, 1)):
        """Task folders as make_model_devi builds them: conf.lmp,
        input.lammps and a traj/ folder holding a seed frame (the stage
        forwards traj and brings it back).
        """
        names = []
        for i in range(n):
            sys_idx = systems[i % len(systems)]
            name = f"task.{sys_idx:03d}.{i:06d}"
            task = self.stage / name
            (task / "traj").mkdir(parents=True)
            (task / "conf.lmp").write_text("4 atoms\n\n1 Si\n0.0 0.0 0.0\n")
            (task / "input.lammps").write_text("units metal\n")
            (task / "traj" / "seed.lammpstrj").write_text("ITEM: TIMESTEP\n0\n")
            names.append(name)
        return names

    def counter(self, name):
        """The command part counting runs per task under runs_<name>/."""
        runs = self.root / f"runs_{name}"
        runs.mkdir(exist_ok=True)
        return (
            f'n=$(cat "{runs}/$(basename "$PWD")" 2>/dev/null || echo 0); '
            f'echo $((n+1)) > "{runs}/$(basename "$PWD")"; '
        )

    @staticmethod
    def result_tail():
        """What a finished LAMMPS model_devi leaves in the task folder:
        model_devi.out (header plus one frame line), model_devi.log and
        traj frames.
        """
        return (
            "printf '# frame step temp pe eke pke enthalpy\\n0 0 1 2 3 4 5\\n'"
            " > model_devi.out; "
            "echo 'model_devi ran' > model_devi.log; "
            "printf 'ITEM: TIMESTEP\\n10\\n' > traj/000010.lammpstrj"
        )

    def entry(self, name, tail=None, sleep=0.0):
        """One pool entry: a Shell/local fake machine with the run
        counter and the results-writing tail.  `sleep` delays the results
        (the kill test needs jobs that outlive a poll); it sits before the
        tail so the LAMMPS wrapper's trailing arguments, which follow the
        whole command, reach the argument-ignoring printf, not sleep.
        """
        remote = self.root / f"remote_{name}"
        remote.mkdir()
        if tail is None:
            tail = self.result_tail()
        entry = {
            "name": name,
            "command": self.counter(name)
            + (f"sleep {sleep}; " if sleep else "")
            + tail,
            "machine": {
                "batch_type": "Shell",
                "context_type": "local",
                "local_root": "./",
                "remote_root": str(remote),
            },
            "resources": {"number_node": 1, "cpu_per_node": 1, "group_size": 1},
        }
        return entry

    def machine(self, entries, **dispatch):
        """convert_mdata of a machine dict whose model_devi stage is this pool."""
        mdata = {
            "model_devi": entries,
            "dispatch": {"model_devi": {"check_interval": INTERVAL, **dispatch}},
        }
        return convert_mdata(mdata, pool_stages=POOL_STAGES)

    # -------------------------------------------------------- reading back

    def counters(self, entry):
        folder = self.root / f"runs_{entry}"
        return {p.name: int(p.read_text()) for p in folder.iterdir()}

    def runs(self, task):
        """How often this task ran, over all entries."""
        total = 0
        for folder in self.root.glob("runs_*"):
            counter = folder / task
            if counter.is_file():
                total += int(counter.read_text())
        return total

    def assert_results(self, task):
        """The task folder holds what a single-machine run leaves: the
        model_devi.out and the traj frames.
        """
        for name in ("model_devi.out", "model_devi.log"):
            self.assertTrue(
                (self.stage / task / name).is_file(), f"{task} lacks {name}"
            )
        self.assertTrue((self.stage / task / "traj").is_dir(), task)
        self.assertTrue(
            (self.stage / task / "traj" / "000010.lammpstrj").is_file(), task
        )

    def assert_nothing_ran(self, tasks):
        for name in ("alpha", "beta"):
            self.assertEqual(self.counters(name), {}, f"{name} ran tasks")
            self.assertEqual(
                list((self.root / f"remote_{name}").iterdir()),
                [],
                f"{name} has a batch folder",
            )
        for task in tasks:
            self.assertFalse((self.stage / task / "model_devi.out").exists())

    # -------------------------------------------------- model_devi end to end

    def test_model_devi_end_to_end_on_two_machines(self):
        """A LAMMPS model_devi stage on a pool of two fake machines:
        every task runs once, both machines ran tasks, and afterwards
        post_model_devi runs without error and finds every task's results
        where a single-machine run would have left them.
        """
        tasks = self.make_tasks(4)
        mdata = self.machine([self.entry("aa"), self.entry("bb")])
        run_md_model_devi(0, JDATA_LAMMPS, mdata)
        for task in tasks:
            self.assertEqual(self.runs(task), 1, task)
            self.assert_results(task)
        self.assertGreater(sum(self.counters("aa").values()), 0, "aa ran nothing")
        self.assertGreater(sum(self.counters("bb").values()), 0, "bb ran nothing")
        post_model_devi(0, JDATA_LAMMPS, mdata)

    # ------------------------------------------------------------- commands

    def single_command(self, stage_command, jdata):
        """The command the single-machine path puts into its submission
        when `model_devi_command` is this text (run_submission mocked).
        """
        stage = dict(LAB_STAGE, command=stage_command)
        remote = self.root / "remote_one"
        remote.mkdir(exist_ok=True)
        stage["machine"] = dict(LAB_STAGE["machine"], remote_root=str(remote))
        mdata = convert_mdata({"model_devi": stage}, pool_stages=POOL_STAGES)
        built = []
        with mock.patch.object(
            Submission, "run_submission", lambda self: built.append(self)
        ):
            run_md_model_devi(0, jdata, mdata)
        self.assertEqual(len(built), 1)
        spec = built[0].serialize(if_static=True)
        return spec["belonging_tasks"][0]["command"]

    def assert_pool_commands_match(self, jdata, model_names):
        """Every entry's command, as it reaches the built submissions, is
        the single-machine command built with that entry's `command` in
        place of model_devi_command - and the stored pool still holds the
        commands as configured.  Nothing runs: the stage is unwound by
        _StopAfterBuild as soon as both entries' first batch is built;
        the one job a submitted-by-then batch may have started exits at
        once (its executable is /bin/false).
        """
        self.make_tasks(2)
        entries = []
        for name in ("aa", "bb"):
            entry = self.entry(name)
            entry["command"] = "/bin/false --" + name
            entries.append(entry)
        mdata = self.machine(entries)

        built = {}
        real_submission = pool_module.Submission

        class RecordingSubmission(real_submission):
            def generate_jobs(self, *args, **kwargs):
                out = super().generate_jobs(*args, **kwargs)
                for task in self.belonging_tasks:
                    built[task.command] = task.command
                if len(built) == len(entries):
                    raise _StopAfterBuild
                return out

        pool_module.Submission = RecordingSubmission
        try:
            with self.assertRaises(_StopAfterBuild):
                run_md_model_devi(0, jdata, mdata)
        finally:
            pool_module.Submission = real_submission

        self.assertEqual(len(built), len(entries))
        for entry in entries:
            expected = self.single_command(entry["command"], jdata)
            self.assertIn(expected, built, entry["name"])
            helper = _model_devi_commands(
                entry["command"],
                jdata.get("model_devi_engine", "lammps"),
                jdata,
                0,
                {"trj_freq": 10},
                model_names,
            )
            self.assertEqual(helper, [expected], entry["name"])
        for entry in mdata["dispatch_pools"]["model_devi"]["entries"]:
            self.assertEqual(
                entry["command"],
                f"/bin/false --{entry['name']}",
                "the pool was rewritten",
            )

    def test_commands_lammps(self):
        self.assert_pool_commands_match(JDATA_LAMMPS, ["graph.000.pb", "graph.001.pb"])

    def test_commands_lammps_nbeads(self):
        self.assert_pool_commands_match(JDATA_NBEADS, ["graph.000.pb", "graph.001.pb"])

    def test_commands_gromacs(self):
        self.assert_pool_commands_match(JDATA_GROMACS, ["graph.000.pb", "graph.001.pb"])

    def test_commands_amber(self):
        self.assert_pool_commands_match(JDATA_AMBER, ["graph.000.pb", "graph.001.pb"])

    # -------------------------------------------------------------- restart

    def _batch_being_submitted(self) -> bool:
        """True when the dispatch record holds a batch between its first
        listing and its job IDs: the pool lists a batch before submitting
        it, so an in-flight entry with empty job_ids may be inside
        dpdispatcher's submit right now - and the Shell engine launches a
        job before writing its id file, so a SIGKILL then leaves a live
        job no restart can find (the dispatcher could only re-run it;
        escalated).  The kill is timed for a moment without that window;
        everything else about the restart is tested unchanged.
        """
        record = json.loads((self.stage / "dispatch_record.json").read_text())
        return any(not rec["job_ids"] for rec in record.get("in_flight", []))

    def test_restart_after_sigkill_runs_every_task_once(self):
        """run_md_model_devi on a pool, SIGKILLed when about half the
        tasks have finished, and called again: the restart record lets
        the second run take up what is left without running any task
        twice, and every task's results are in place afterwards.
        """
        tasks = self.make_tasks(8)
        mdata = self.machine([self.entry("aa", sleep=0.4), self.entry("bb", sleep=0.4)])
        payload = self.root / "payload.pkl"
        with open(payload, "wb") as fp:
            pickle.dump(
                {"root": str(self.root), "jdata": JDATA_LAMMPS, "mdata": mdata}, fp
            )
        child_py = self.root / "child.py"
        child_py.write_text(
            "import logging, os, pickle, sys\n"
            "logging.disable(logging.CRITICAL)\n"
            "p = pickle.load(open(sys.argv[1], 'rb'))\n"
            "os.chdir(p['root'])\n"
            "from dpgen.generator.run import run_md_model_devi\n"
            "run_md_model_devi(0, p['jdata'], p['mdata'])\n"
        )
        child = subprocess.Popen(
            [sys.executable, str(child_py), str(payload)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        done = 0
        deadline = time.time() + 120
        while time.time() < deadline:
            done = sum(
                1 for t in tasks if (self.stage / t / "model_devi.out").is_file()
            )
            if done >= len(tasks) // 2 and not self._batch_being_submitted():
                break
            time.sleep(0.05)
        child.kill()  # SIGKILL, as on a node failure
        child.wait()
        self.assertLess(done, len(tasks), "the stage finished before it could be cut")
        self.assertGreaterEqual(done, len(tasks) // 2)

        run_md_model_devi(0, JDATA_LAMMPS, mdata)
        for task in tasks:
            self.assertEqual(self.runs(task), 1, task)
            self.assert_results(task)
        post_model_devi(0, JDATA_LAMMPS, mdata)

    # ------------------------------------------------- disagreeing entries

    def test_entries_disagreeing_on_user_forward_files_stop_the_stage(self):
        """Two entries with different user_forward_files: the step stops
        before any submission, naming the setting and the entries.
        """
        tasks = self.make_tasks(2)
        a = self.entry("alpha")
        b = self.entry("beta")
        a["user_forward_files"] = ["a.dat"]
        b["user_forward_files"] = ["b.dat"]
        mdata = self.machine([a, b])
        with self.assertRaises(ValueError) as ctx:
            run_md_model_devi(0, JDATA_LAMMPS, mdata)
        message = str(ctx.exception)
        self.assertIn("model_devi", message)
        self.assertIn("user_forward_files", message)
        self.assertIn("alpha", message)
        self.assertIn("beta", message)
        self.assertIn("['a.dat']", message)
        self.assertIn("['b.dat']", message)
        self.assert_nothing_ran(tasks)

    def test_entries_disagreeing_on_user_backward_files_stop_the_stage(self):
        """The same for user_backward_files."""
        tasks = self.make_tasks(2)
        a = self.entry("alpha")
        b = self.entry("beta")
        a["user_backward_files"] = ["a.out"]
        b["user_backward_files"] = ["b.out"]
        mdata = self.machine([a, b])
        with self.assertRaises(ValueError) as ctx:
            run_md_model_devi(0, JDATA_LAMMPS, mdata)
        message = str(ctx.exception)
        self.assertIn("user_backward_files", message)
        self.assertIn("alpha", message)
        self.assertIn("beta", message)
        self.assert_nothing_ran(tasks)


class SingleMachineUnchangedTest(unittest.TestCase):
    """For an object model_devi stage and a one-entry-list stage,
    run_md_model_devi must build exactly the submission the lab branch
    builds (P0 rule 6), for LAMMPS and for Gromacs.  The static
    serialization is the one recorded from lab's own run_md_model_devi;
    the two cwd-dependent fields are normalized as in P2's tests.
    """

    ENGINES = {
        "lammps": ("lmp_mpi", JDATA_LAMMPS, {"sys_idx": [0, 1], "nsteps": 1000}),
        "gromacs": ("gmx_d", JDATA_GROMACS, {"trj_freq": 5}),
    }

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="dpgen_md_p7b_one_"))
        self.old_cwd = os.getcwd()
        os.chdir(self.root)
        self.stage = self.root / "iter.000000" / "01.model_devi"
        for name in ("task.000.000000", "task.000.000001", "task.001.000000"):
            (self.stage / name).mkdir(parents=True)
        for n in (0, 1):
            (self.stage / f"graph.{n:03d}.pb").write_text("model\n")

    def tearDown(self):
        os.chdir(self.old_cwd)
        shutil.rmtree(self.root, ignore_errors=True)

    def build(self, stage_form, engine):
        command, jdata, cur_job = self.ENGINES[engine]
        (self.stage / "cur_job.json").write_text(json.dumps(cur_job))
        stage = dict(LAB_STAGE, command=command)
        mdata = convert_mdata(
            {"model_devi": stage_form(stage)}, pool_stages=POOL_STAGES
        )
        built = []
        with mock.patch.object(
            Submission, "run_submission", lambda self: built.append(self)
        ):
            run_md_model_devi(0, jdata, mdata)
        self.assertEqual(len(built), 1)
        return mdata, built[0]

    def test_object_and_one_entry_list_give_one_hash(self):
        for engine in self.ENGINES:
            with self.subTest(engine):
                _, sub_object = self.build(lambda stage: stage, engine)
                _, sub_list = self.build(lambda stage: [stage], engine)
                self.assertEqual(sub_object.submission_hash, sub_list.submission_hash)

    def test_submission_matches_lab(self):
        for engine in self.ENGINES:
            with self.subTest(engine):
                _, submission = self.build(lambda stage: stage, engine)
                spec = submission.serialize(if_static=True)
                # these two fields hold abspath(cwd), the fixture cannot know
                spec["machine"]["local_root"] = "<CWD>"
                spec["_abs_work_base"] = "<ABS_WORK_BASE>"
                self.assertEqual(spec, LAB_FIXTURE[engine])

    def test_one_machine_mdata_has_no_pool(self):
        for engine in self.ENGINES:
            with self.subTest(engine):
                for form in (lambda stage: stage, lambda stage: [stage]):
                    mdata, _ = self.build(form, engine)
                    self.assertNotIn("dispatch_pools", mdata)


class ExportUnchangedTest(unittest.TestCase):
    """The model export of run_train_dp runs on the model_devi machine and
    must build the same submission with a model_devi pool as with the
    pool's first entry alone: the export reads the legacy flattened keys
    (P2), which hold the first entry's values (P7b rule 7).
    """

    ENTRY_A = {
        "name": "aa",
        "command": "dp",
        "machine": dict(LAB_STAGE["machine"], remote_root="/tmp/dpgen_p7b_export"),
        "resources": {"number_node": 1, "cpu_per_node": 1, "group_size": 1},
    }
    ENTRY_B = {
        "name": "bb",
        "command": "dp",
        "machine": dict(LAB_STAGE["machine"], remote_root="/tmp/dpgen_p7b_export_b"),
        "resources": {"number_node": 1, "cpu_per_node": 1, "group_size": 1},
    }
    TRAIN_STAGE = {
        "command": "dp",
        "machine": dict(LAB_STAGE["machine"], remote_root="/tmp/dpgen_p7b_train"),
        "resources": {"number_node": 1, "cpu_per_node": 1, "group_size": 1},
    }
    JDATA = {
        "numb_models": 1,
        "train_backend": "pytorch-exportable",
        "one_h5": True,
        "model_devi_engine": "lammps",
        "model_devi_jobs": [{}],
    }

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="dpgen_md_p7b_export_"))
        self.old_cwd = os.getcwd()
        os.chdir(self.root)
        task = self.root / "iter.000000" / "00.train" / "000"
        task.mkdir(parents=True)
        # complete checkpoints make run_train_dp skip training and go
        # straight to the export, which is what this test is about
        (task / "model.ckpt.pt").write_text("ckpt\n")
        (task / ".dpgen_train_complete").write_text("done\n")

    def tearDown(self):
        os.chdir(self.old_cwd)
        shutil.rmtree(self.root, ignore_errors=True)

    def build_export(self, mdata_dict):
        mdata = convert_mdata(mdata_dict, pool_stages=POOL_STAGES)
        built = []
        with mock.patch.object(
            Submission, "run_submission", lambda self: built.append(self)
        ):
            run_train_dp(0, self.JDATA, mdata)
        self.assertEqual(len(built), 1)
        return built[0]

    def test_export_with_pool_matches_first_entry_alone(self):
        pool_mdata = {
            "deepmd_version": "3.2.1",
            "train": self.TRAIN_STAGE,
            "model_devi": [dict(self.ENTRY_A), dict(self.ENTRY_B)],
            "dispatch": {"model_devi": {"check_interval": INTERVAL}},
        }
        self.assertIn(
            "dispatch_pools", convert_mdata(dict(pool_mdata), pool_stages=POOL_STAGES)
        )
        first_entry = {
            key: value
            for key, value in self.ENTRY_A.items()
            if key in ("command", "machine", "resources")
        }
        single_mdata = {
            "deepmd_version": "3.2.1",
            "train": self.TRAIN_STAGE,
            "model_devi": first_entry,
        }
        sub_pool = self.build_export(pool_mdata)
        sub_first = self.build_export(single_mdata)
        self.assertEqual(sub_pool.submission_hash, sub_first.submission_hash)
        self.assertEqual(
            sub_pool.serialize(if_static=True), sub_first.serialize(if_static=True)
        )


if __name__ == "__main__":
    unittest.main()
