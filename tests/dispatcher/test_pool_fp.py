"""Tests for P7a: the fp step running on a pool of machines.

Every pool test builds mdata with convert_mdata(..., pool_stages=POOL_STAGES)
from a machine dict whose `fp` stage is a pool, so the test goes through the
real configuration path.  The fake machines are dpdispatcher `Shell` batch
types with a local context; their commands count their runs per task under
runs_<entry>/ and stand in for vasp by copying the stored OUTCAR (and a
vasprun.xml placeholder, since the local-context download wants every
backward file to exist) into the task.  The task folders hold VASP tasks
built from the repository's tests/generator/out_data_post_fp_vasp data.
"""

import json
import logging
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import warnings
from pathlib import Path
from unittest import mock

import dpdata
from dpdispatcher import Submission

from dpgen.dispatcher import pool as pool_module
from dpgen.generator.run import _vasp_check_fin, post_fp, run_fp
from dpgen.remote.decide_machine import POOL_STAGES, convert_mdata
from dpgen.util import expand_sys_str

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DATA = REPO_ROOT / "tests" / "generator" / "out_data_post_fp_vasp" / "02.fp"
TYPE_MAP = ["Mg", "Al"]
INTERVAL = 1  # the smallest check_interval machine.json allows
JDATA_VASP = {"fp_style": "vasp", "type_map": TYPE_MAP, "model_devi_jobs": [{}]}

# the repository's OUTCAR files whose parse dpdata takes as one converged
# frame; with an unconverged one in the stage, post_fp's ratio_failed
# check complains as it does on any real run of unconverged tasks.
_converged = None


def converged_outcars():
    global _converged
    if _converged is None:
        _converged = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for outcar in sorted(OUT_DATA.glob("task.*/OUTCAR")):
                try:
                    if len(dpdata.LabeledSystem(str(outcar), type_map=TYPE_MAP)) == 1:
                        _converged.append(outcar)
                except Exception:
                    continue
    return _converged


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


class FPOnPoolTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="dpgen_fp_p7a_"))
        self.old_cwd = os.getcwd()
        os.chdir(self.root)
        self.stage = self.root / "iter.000000" / "02.fp"
        self.stage.mkdir(parents=True)
        self.store = self.root / "outcar_store"
        self.store.mkdir()

    def tearDown(self):
        os.chdir(self.old_cwd)
        shutil.rmtree(self.root, ignore_errors=True)

    # ------------------------------------------------------------ fixtures

    def make_tasks(self, n, systems=(0, 1), extra_files=()):
        """Task folders named as DP-GEN names them; every task's store
        folder gets the OUTCAR (one converged frame, Elapse once) and
        the vasprun.xml placeholder the machine commands copy in.
        """
        srcs = converged_outcars()
        self.assertTrue(srcs, "the repository holds no converged OUTCAR")
        names = []
        for i in range(n):
            sys_idx = systems[i % len(systems)]
            name = f"task.{sys_idx:03d}.{i:06d}"
            task = self.stage / name
            task.mkdir()
            (task / "POSCAR").write_text(self.poscar())
            for f in ("INCAR", "POTCAR", "KPOINTS", *extra_files):
                (task / f).write_text("dummy\n")
            (self.store / name).mkdir()
            shutil.copy(srcs[i % len(srcs)], self.store / name / "OUTCAR")
            (self.store / name / "vasprun.xml").write_text("<vasprun/>\n")
            names.append(name)
        return names

    @staticmethod
    def poscar():
        lines = [
            "fp task",
            "1.0",
            "10.0 0.0 0.0",
            "0.0 10.0 0.0",
            "0.0 0.0 10.0",
            "Si",
            "4",
            "Direct",
        ]
        lines += [f"{0.1 * i:.6f} 0.0 0.0" for i in range(4)]
        return "\n".join(lines) + "\n"

    def counter(self, name):
        """The command part counting runs per task under runs_<name>/."""
        runs = self.root / f"runs_{name}"
        runs.mkdir(exist_ok=True)
        return (
            f'n=$(cat "{runs}/$(basename "$PWD")" 2>/dev/null || echo 0); '
            f'echo $((n+1)) > "{runs}/$(basename "$PWD")"; '
        )

    def entry(self, name, broken=False, tail=None, accept=None):
        """One pool entry: a Shell/local fake machine with the run
        counter. `broken` writes an OUTCAR that _vasp_check_fin rejects;
        `tail` replaces the copying tail; `accept` carries the P5 rule.
        """
        remote = self.root / f"remote_{name}"
        remote.mkdir()
        if tail is None:
            if broken:
                tail = (
                    "printf 'incomplete run, job timed out\\n' > OUTCAR;"
                    " touch vasprun.xml"
                )
            else:
                tail = (
                    f'cp "{self.store}/$(basename "$PWD")/OUTCAR" ./OUTCAR; '
                    f'cp "{self.store}/$(basename "$PWD")/vasprun.xml"'
                    " ./vasprun.xml"
                )
        entry = {
            "name": name,
            "command": self.counter(name) + tail,
            "machine": {
                "batch_type": "Shell",
                "context_type": "local",
                "local_root": "./",
                "remote_root": str(remote),
            },
            "resources": {"number_node": 1, "cpu_per_node": 1, "group_size": 1},
        }
        if accept:
            entry["accept"] = dict(accept)
        return entry

    def machine(self, entries, sleep=0.0, **dispatch):
        """convert_mdata of a machine dict whose fp stage is this pool.
        `sleep` extends every entry's command (the kill-the-child test
        needs the jobs to live longer than the polling).
        """
        if sleep:
            for entry in entries:
                entry["command"] += f"; sleep {sleep}"
        mdata = {
            "fp": entries,
            "dispatch": {"fp": {"check_interval": INTERVAL, **dispatch}},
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

    def assert_labeled(self, task):
        self.assertTrue(
            _vasp_check_fin(str(self.stage / task)),
            f"{task} holds no OUTCAR a converged vasp run would leave",
        )

    def fp_frames(self):
        """Frames post_fp collected, read the way post_fp_check_fail
        reads the data.<sys> folders of a MultiSystems merge.
        """
        total = 0
        for folder in sorted(self.stage.glob("data.*")):
            for sys_path in expand_sys_str(str(folder)):
                total += dpdata.LabeledSystem(sys_path, fmt="deepmd/npy").get_nframes()
        return total

    # --------------------------------------------------------- fp end to end

    def test_fp_end_to_end_on_two_machines(self):
        """A vasp fp stage on a pool of two fake machines: every task
        runs once, both machines ran tasks, and afterwards post_fp finds
        exactly one labeled frame per task.
        """
        tasks = self.make_tasks(3)
        mdata = self.machine([self.entry("aa"), self.entry("bb")])
        run_fp(0, JDATA_VASP, mdata)
        for task in tasks:
            self.assertEqual(self.runs(task), 1, task)
            self.assert_labeled(task)
        self.assertGreater(sum(self.counters("aa").values()), 0, "aa ran nothing")
        self.assertGreater(sum(self.counters("bb").values()), 0, "bb ran nothing")
        post_fp(0, JDATA_VASP)
        self.assertEqual(self.fp_frames(), len(tasks))

    def test_every_task_command_sees_its_system_and_atom_count(self):
        """Each task's command gets DPGEN_SYS_IDX (its system index) and
        DPGEN_NATOMS (the atoms of its POSCAR), so a machine's command can
        choose per-system settings; the variables stay with their task.
        """
        tasks = self.make_tasks(4, systems=(0, 3))
        seen = self.root / "seen"
        seen.mkdir()
        record = (
            f'echo "${{DPGEN_SYS_IDX:-unset}} ${{DPGEN_NATOMS:-unset}}"'
            f' > "{seen}/$(basename "$PWD")"; '
        )
        entries = []
        for name in ("aa", "bb"):
            entry = self.entry(name)
            entry["command"] = record + entry["command"]
            entries.append(entry)
        run_fp(0, JDATA_VASP, self.machine(entries))
        for task in tasks:
            sys_idx = int(task.split(".")[1])
            self.assertEqual((seen / task).read_text().split(), [str(sys_idx), "4"])
            self.assert_labeled(task)

    def test_jdata_cvasp_runs_on_the_whole_pool(self):
        """P7a-fix1: `"cvasp": true` in param.json with entries that say
        nothing about cvasp.  run_fp marks only the first entry's
        resources (P2's flatten shares that dict), yet the setting holds
        for the stage: it runs end to end, and every task's submission
        forwards cvasp.py - which the local context really sends, as the
        task folders hold the file make_fp would have copied in.
        """
        tasks = self.make_tasks(3, extra_files=("cvasp.py",))
        mdata = self.machine([self.entry("aa"), self.entry("bb")])
        jdata = dict(JDATA_VASP, cvasp=True)

        built = []
        real_submission = pool_module.Submission

        class RecordingSubmission(real_submission):
            def generate_jobs(self, *args, **kwargs):
                out = super().generate_jobs(*args, **kwargs)
                built.extend(self.belonging_tasks)
                return out

        pool_module.Submission = RecordingSubmission
        try:
            run_fp(0, jdata, mdata)
        finally:
            pool_module.Submission = real_submission

        self.assertEqual({t.task_work_path for t in built}, set(tasks))
        for task in built:
            self.assertIn("cvasp.py", task.forward_files, task.task_work_path)
        for task in tasks:
            self.assertEqual(self.runs(task), 1, task)
            self.assert_labeled(task)
        post_fp(0, JDATA_VASP)
        self.assertEqual(self.fp_frames(), len(tasks))

    def test_check_fin_rejection_is_left_to_post_fp(self):
        """check_fin is the pool's task_check.  A task whose job ran to the
        end but left an OUTCAR that _vasp_check_fin rejects is done: it is
        not run again and does not count against its machine, and post_fp
        counts it against ratio_failed, as on the single-machine path
        (review #3).
        """
        tasks = self.make_tasks(3)
        mdata = self.machine([self.entry("bad", broken=True), self.entry("good")])
        run_fp(0, JDATA_VASP, mdata)
        bad, good = self.counters("bad"), self.counters("good")
        self.assertTrue(bad, "the bad machine ran no task")
        for task in tasks:
            self.assertEqual(self.runs(task), 1, task)
        with open(self.stage / pool_module.RECORD_NAME) as fp:
            record = json.load(fp)
        self.assertEqual(record["rejected"], sorted(bad))
        self.assertEqual(record["finished"], sorted(good))
        self.assertEqual(record["attempts"], {})
        with self.assertRaises(RuntimeError) as ctx:
            post_fp(0, JDATA_VASP)
        self.assertIn("too many", str(ctx.exception))
        post_fp(0, dict(JDATA_VASP, ratio_failed=1.0))
        self.assertEqual(self.fp_frames(), len(good))

    def test_routing_end_to_end(self):
        """P5 accept rules route the tasks of a real fp stage: the sys-0
        tasks ran only on machine s0, the sys-1 tasks only on s1.
        """
        tasks = self.make_tasks(4)  # systems alternate 0, 1
        mdata = self.machine(
            [
                self.entry("s0", accept={"sys_idx": [0]}),
                self.entry("s1", accept={"sys_idx": [1]}),
            ]
        )
        run_fp(0, JDATA_VASP, mdata)
        for task in tasks:
            on, off = ("s0", "s1") if task.split(".")[1] == "000" else ("s1", "s0")
            self.assertEqual(self.counters(on).get(task, 0), 1, f"{task} on {on}")
            self.assertEqual(self.counters(off).get(task, 0), 0, f"{task} on {off}")
            self.assert_labeled(task)
        post_fp(0, JDATA_VASP)
        self.assertEqual(self.fp_frames(), len(tasks))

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
        """run_fp on a pool, SIGKILLed when about half the tasks have
        finished, and called again: the restart record lets the second
        run take up what is left without running any task twice, and
        post_fp gets every frame.
        """
        tasks = self.make_tasks(8)
        mdata = self.machine([self.entry("aa"), self.entry("bb")], sleep=0.4)
        payload = self.root / "payload.pkl"
        with open(payload, "wb") as fp:
            pickle.dump(
                {"root": str(self.root), "jdata": JDATA_VASP, "mdata": mdata}, fp
            )
        child_py = self.root / "child.py"
        child_py.write_text(
            "import logging, os, pickle, sys\n"
            "logging.disable(logging.CRITICAL)\n"
            "p = pickle.load(open(sys.argv[1], 'rb'))\n"
            "os.chdir(p['root'])\n"
            "from dpgen.generator.run import run_fp\n"
            "run_fp(0, p['jdata'], p['mdata'])\n"
        )
        child = subprocess.Popen(
            [sys.executable, str(child_py), str(payload)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        done = 0
        deadline = time.time() + 120
        while time.time() < deadline:
            done = sum(1 for t in tasks if (self.stage / t / "OUTCAR").is_file())
            if done >= len(tasks) // 2 and not self._batch_being_submitted():
                break
            time.sleep(0.05)
        child.kill()  # SIGKILL, as on a node failure
        child.wait()
        self.assertLess(done, len(tasks), "the stage finished before it could be cut")
        self.assertGreaterEqual(done, len(tasks) // 2)

        run_fp(0, JDATA_VASP, mdata)
        for task in tasks:
            self.assertEqual(self.runs(task), 1, task)
            self.assert_labeled(task)
        post_fp(0, JDATA_VASP)
        self.assertEqual(self.fp_frames(), len(tasks))

    # ----------------------------------------------------- command wrapping

    def test_amber_diff_wraps_every_entry_command(self):
        """fp_style amber/diff on a pool: every entry's command, as it
        reaches the submissions, is the AMBER-wrapped one - and the
        stored pool still holds the commands as configured.  AMBER is
        never run: the entry command stands in for the AMBER run, and
        the task's dpamber is a stub that only writes the result files.
        """
        tasks = self.make_tasks(2, systems=(0,), extra_files=("rc.nc",))
        (self.stage / "qm_region").write_text("5\n")
        for f in ("low_level0.mdin", "high_level0.mdin", "qmmm0.parm7", "init0.rst7"):
            (self.stage / f).write_text("dummy\n")
        # the dpamber stub the entry command makes in its task folder:
        stub = (
            "printf '#!/bin/sh\\ntouch low_level.mdfrc low_level.mdout"
            " high_level.mdfrc high_level.mdout\\nmkdir -p dataset\\n'"
            " > dpamber; chmod +x dpamber; export PATH=.:$PATH; true"
        )
        commands = {}
        entries = []
        for name, mark in (("aa", "a"), ("bb", "b")):
            tail = f"echo {mark} > /dev/null; {stub}"
            commands[name] = self.counter(name) + tail
            entries.append(self.entry(name, tail=tail))
        mdata = self.machine(entries)
        jdata = {"fp_style": "amber/diff", "cutoff": 1.5}

        recorded = []
        real_submission = pool_module.Submission

        class RecordingSubmission(real_submission):
            def generate_jobs(self, *args, **kwargs):
                out = super().generate_jobs(*args, **kwargs)
                recorded.extend(task.command for task in self.belonging_tasks)
                return out

        pool_module.Submission = RecordingSubmission
        try:
            run_fp(0, jdata, mdata)
        finally:
            pool_module.Submission = real_submission

        def wrapped(command):
            return (
                "TASK=$(basename $(pwd)) && "
                "SYS1=${TASK:5:3} && "
                "SYS=$((10#$SYS1)) && "
                'QM_REGION=$(awk "NR==$SYS+1" ../qm_region) &&'
                + command
                + " -O -p ../qmmm$SYS.parm7 -c ../init$SYS.rst7"
                " -i ../low_level$SYS.mdin -o low_level.mdout"
                " -r low_level.rst7 -x low_level.nc -y rc.nc"
                " -frc low_level.mdfrc -inf low_level.mdinfo && "
                + command
                + " -O -p ../qmmm$SYS.parm7 -c ../init$SYS.rst7"
                " -i ../high_level$SYS.mdin -o high_level.mdout"
                " -r high_level.rst7 -x high_level.nc -y rc.nc"
                " -frc high_level.mdfrc -inf high_level.mdinfo && "
                "dpamber corr --cutoff 1.500000 --parm7_file ../qmmm$SYS.parm7"
                " --nc rc.nc --hl high_level --ll low_level"
                ' --qm_region "$QM_REGION"'
            )

        # every task's command starts with its exported system index (and
        # atom count, where the task has a structure dpdata reads)
        exported = re.compile(r"^export DPGEN_SYS_IDX=0( DPGEN_NATOMS=\d+)?; ")
        for command in recorded:
            self.assertRegex(command, exported)
        self.assertEqual(
            {exported.sub("", command) for command in recorded},
            {wrapped(c) for c in commands.values()},
        )
        self.assertGreaterEqual(len(recorded), 2, "an entry ran no task")
        for entry in mdata["dispatch_pools"]["fp"]["entries"]:
            self.assertEqual(entry["command"], commands[entry["name"]])
        for task in tasks:
            for f in ("low_level.mdfrc", "high_level.mdfrc", "output"):
                self.assertTrue((self.stage / task / f).is_file(), f"{task} lacks {f}")
            self.assertTrue((self.stage / task / "dataset").is_dir())

    # -------------------------------------------------- disagreeing entries

    def test_entries_disagreeing_on_user_files_stop_the_stage(self):
        """Two entries with different user_forward_files: run_fp stops
        before any submission, with an error naming the setting and the
        entries that differ.
        """
        tasks = self.make_tasks(2)
        a = self.entry("alpha")
        b = self.entry("beta")
        a["user_forward_files"] = ["a.dat"]
        b["user_forward_files"] = ["b.dat"]
        mdata = self.machine([a, b])
        with self.assertRaises(ValueError) as ctx:
            run_fp(0, JDATA_VASP, mdata)
        message = str(ctx.exception)
        self.assertIn("user_forward_files", message)
        self.assertIn("alpha", message)
        self.assertIn("beta", message)
        self.assertIn("['a.dat']", message)
        self.assertIn("['b.dat']", message)
        self.assert_nothing_ran(tasks)

    def test_entries_disagreeing_on_cvasp_stop_the_stage(self):
        """Two entries whose resources disagree on cvasp, with no cvasp
        in jdata: run_fp stops before any submission.  The entries are
        changed after convert_mdata, which rejects a cvasp key in a pool
        entry's resources; a pool built in memory can still hold one.
        """
        tasks = self.make_tasks(2)
        mdata = self.machine([self.entry("alpha"), self.entry("beta")])
        entries = mdata["dispatch_pools"]["fp"]["entries"]
        entries[0]["resources"]["cvasp"] = True
        entries[1]["resources"]["cvasp"] = False
        with self.assertRaises(ValueError) as ctx:
            run_fp(0, JDATA_VASP, mdata)
        message = str(ctx.exception)
        self.assertIn("cvasp", message)
        self.assertIn("alpha", message)
        self.assertIn("beta", message)
        self.assertIn("True", message)
        self.assertIn("False", message)
        self.assert_nothing_ran(tasks)

    def assert_nothing_ran(self, tasks):
        for name in ("alpha", "beta"):
            self.assertEqual(self.counters(name), {}, f"{name} ran tasks")
            self.assertEqual(
                list((self.root / f"remote_{name}").iterdir()),
                [],
                f"{name} has a batch folder",
            )
        for task in tasks:
            self.assertFalse((self.stage / task / "OUTCAR").exists())

    def test_single_machine_mdata_has_no_pool(self):
        """An object fp stage converts with no dispatch_pools key, so
        run_fp_inner takes the single-machine path by construction.
        """
        stage = {
            "command": "vasp_std",
            "machine": {
                "batch_type": "Shell",
                "context_type": "local",
                "remote_root": str(self.root / "remote_one"),
            },
            "resources": {"number_node": 1, "cpu_per_node": 1},
        }
        mdata = convert_mdata({"fp": stage}, pool_stages=POOL_STAGES)
        self.assertNotIn("dispatch_pools", mdata)


# the one-machine fp stage whose submission P7a must not change
FP_STAGE = {
    "command": "mpirun -n 4 vasp_std",
    "machine": {
        "batch_type": "Shell",
        "context_type": "local",
        "local_root": "./",
        "remote_root": "/tmp/dpgen_p7a_fixture",
    },
    "resources": {
        "number_node": 1,
        "cpu_per_node": 4,
        "gpu_per_node": 0,
        "queue_name": "cpu-queue",
        "group_size": 2,
    },
}
LAB_FIXTURE = json.loads((Path(__file__).parent / "lab_fp_submission.json").read_text())


class SingleMachineUnchangedTest(unittest.TestCase):
    """For an object fp stage and a one-entry-list fp stage, run_fp must
    build exactly the submission the lab branch builds (P0 rule 6).  The
    static serialization is the one recorded from lab's own run_fp; the
    two cwd-dependent fields are normalized as in P2's tests.
    """

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="dpgen_fp_p7a_one_"))
        self.old_cwd = os.getcwd()
        os.chdir(self.root)
        stage = self.root / "iter.000000" / "02.fp"
        for name in ("task.000.000000", "task.000.000001", "task.001.000000"):
            (stage / name).mkdir(parents=True)

    def tearDown(self):
        os.chdir(self.old_cwd)
        shutil.rmtree(self.root, ignore_errors=True)

    def build(self, stage_form):
        mdata = convert_mdata({"fp": stage_form}, pool_stages=POOL_STAGES)
        built = []
        with mock.patch.object(
            Submission, "run_submission", lambda self: built.append(self)
        ):
            run_fp(0, {"fp_style": "vasp"}, mdata)
        self.assertEqual(len(built), 1)
        return built[0]

    def test_object_and_one_entry_list_give_one_hash(self):
        sub_object = self.build(FP_STAGE)
        sub_list = self.build([FP_STAGE])
        self.assertEqual(sub_object.submission_hash, sub_list.submission_hash)

    def test_submission_matches_lab(self):
        for form, name in ((FP_STAGE, "object"), ([FP_STAGE], "one-entry list")):
            with self.subTest(name):
                spec = self.build(form).serialize(if_static=True)
                # these two fields hold abspath(cwd), the fixture cannot know
                spec["machine"]["local_root"] = "<CWD>"
                spec["_abs_work_base"] = "<ABS_WORK_BASE>"
                self.assertEqual(spec, LAB_FIXTURE["submission_spec"])

    def test_the_stage_holds_a_pool_the_list_entry_keeps_lab_behavior(self):
        """A one-entry list never becomes a pool: convert_mdata gives it
        no dispatch_pools, and the submission is the lab one.
        """
        mdata = convert_mdata({"fp": [FP_STAGE]}, pool_stages=POOL_STAGES)
        self.assertNotIn("dispatch_pools", mdata)


if __name__ == "__main__":
    unittest.main()
