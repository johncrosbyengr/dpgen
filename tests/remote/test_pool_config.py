import contextlib
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

test_dir = os.path.abspath(os.path.join(os.path.dirname(__file__)))
sys.path.insert(0, os.path.join(test_dir, "..", ".."))
from dpgen.dispatcher.Dispatcher import make_submission  # noqa: E402
from dpgen.remote.decide_machine import POOL_STAGES, convert_mdata  # noqa: E402
from dpgen.util import load_file  # noqa: E402

from .context import setUpModule  # noqa: F401

REPO_ROOT = Path(test_dir).parent.parent
FIXTURE = json.load(open(os.path.join(test_dir, "lab_fixture.json")))

_ABSENT = object()  # a key that is not there at all


def shell_entry(**overrides):
    """One minimal valid pool entry; overrides are merged on top."""
    entry = {
        "command": "mpirun -n 4 vasp_std",
        "machine": {
            "batch_type": "Shell",
            "context_type": "local",
            "local_root": "./",
            "remote_root": "/tmp/dpgen_p2_test",
        },
        "resources": {"number_node": 1, "cpu_per_node": 4, "group_size": 1},
    }
    entry.update(overrides)
    return entry


class TestExamplesUnchanged(unittest.TestCase):
    """machine.json files that exist upstream must convert exactly as on lab."""

    def test_flattened_mdata_matches_lab(self):
        expected = FIXTURE["flattened"]
        current = {
            str(p.relative_to(REPO_ROOT))
            for p in REPO_ROOT.glob("examples/**/*machine*.json")
        }
        self.assertEqual(set(expected), current)
        for rel_path, lab_mdata in expected.items():
            with self.subTest(rel_path):
                mdata = convert_mdata(load_file(str(REPO_ROOT / rel_path)))
                self.assertEqual(mdata, lab_mdata)


# the stage and task list the P2 submission-hash test builds a submission for
STAGE = {
    "command": ["mpirun -n 4 vasp_std"],
    "machine": {
        "batch_type": "Shell",
        "context_type": "local",
        "local_root": "./",
        "remote_root": "/tmp/dpgen_p2_fixture",
    },
    "resources": {
        "number_node": 1,
        "cpu_per_node": 4,
        "gpu_per_node": 0,
        "queue_name": "cpu-queue",
        "group_size": 2,
    },
}


def build_submission(stage_form):
    mdata = convert_mdata({"fp": stage_form})
    submission = make_submission(
        mdata_machine=mdata["fp_machine"],
        mdata_resources=mdata["fp_resources"],
        commands=mdata["fp_command"],
        group_size=mdata["fp_group_size"],
        work_path="/data/dpgen_stage/02.fp",
        run_tasks=["task.000", "task.001", "task.002"],
        forward_common_files=["freeze_model.pb"],
        forward_files=["INPUT", "conf.poscar"],
        backward_files=["OUTCAR", "log.lammps"],
        outlog="fp.log",
        errlog="error.log",
    )
    spec = submission.serialize(if_static=True)
    # these two fields hold abspath(cwd), which the fixture cannot know
    spec["machine"]["local_root"] = "<CWD>"
    spec["_abs_work_base"] = "<ABS_WORK_BASE>"
    return submission, spec


class TestSubmissionUnchanged(unittest.TestCase):
    """An object stage and a one-entry list stage must give the submission
    lab would build: same hash, same static serialization.
    """

    def test_object_and_one_entry_list_give_one_hash(self):
        sub_object, _ = build_submission(STAGE)
        sub_list, _ = build_submission([STAGE])
        self.assertEqual(sub_object.submission_hash, sub_list.submission_hash)

    def test_serialization_matches_lab(self):
        for form, name in ((STAGE, "object"), ([STAGE], "one-entry list")):
            with self.subTest(name):
                _, spec = build_submission(form)
                self.assertEqual(spec, FIXTURE["submission_spec"])


class TestPoolLoads(unittest.TestCase):
    def test_two_entry_fp_pool(self):
        entry1 = shell_entry(
            name="gpu",
            command="vasp_std_gpu",
            max_jobs=2,
            accept={"sys_idx": [0, 1], "natoms_max": 200},
            resources={"number_node": 1, "cpu_per_node": 8, "group_size": 4},
        )
        mdata = convert_mdata({"fp": [shell_entry(), entry1]}, pool_stages=POOL_STAGES)
        pool = mdata["dispatch_pools"]["fp"]
        self.assertEqual([e["name"] for e in pool["entries"]], ["entry0", "gpu"])
        self.assertEqual([e["max_jobs"] for e in pool["entries"]], [1, 2])
        self.assertEqual(pool["entries"][0]["accept"], {})
        self.assertEqual(
            pool["entries"][1]["accept"], {"sys_idx": [0, 1], "natoms_max": 200}
        )
        self.assertEqual([e["group_size"] for e in pool["entries"]], [1, 4])
        # dispatch options take their defaults
        self.assertEqual(pool["max_attempts"], 3)
        self.assertEqual(pool["disable_after"], 2)
        self.assertEqual(pool["check_interval"], 30)
        # legacy keys hold the first entry
        self.assertEqual(mdata["fp_command"], shell_entry()["command"])
        self.assertEqual(mdata["fp_machine"], shell_entry()["machine"])
        self.assertEqual(mdata["fp_resources"], shell_entry()["resources"])
        self.assertEqual(mdata["fp_group_size"], 1)
        # pool-only fields do not leak into the legacy keys
        for key in ("fp_name", "fp_max_jobs", "fp_accept"):
            self.assertNotIn(key, mdata)

    def test_dispatch_options_reach_the_pool(self):
        mdata = convert_mdata(
            {
                "fp": [shell_entry(), shell_entry()],
                "dispatch": {"fp": {"max_attempts": 5, "check_interval": 10}},
            },
            pool_stages=POOL_STAGES,
        )
        pool = mdata["dispatch_pools"]["fp"]
        self.assertEqual(pool["max_attempts"], 5)
        self.assertEqual(pool["disable_after"], 2)
        self.assertEqual(pool["check_interval"], 10)

    def test_dispatch_options_for_a_single_machine_are_checked_only(self):
        mdata = convert_mdata(
            {"fp": shell_entry(), "dispatch": {"fp": {"max_attempts": 4}}}
        )
        self.assertNotIn("dispatch_pools", mdata)
        self.assertEqual(mdata["fp_command"], shell_entry()["command"])

    def test_unreachable_timeout_reaches_the_pool(self):
        # P4b: the option is accepted and lands in the stored pool
        mdata = convert_mdata(
            {
                "fp": [shell_entry(), shell_entry()],
                "dispatch": {"fp": {"unreachable_timeout": 60}},
            },
            pool_stages=POOL_STAGES,
        )
        pool = mdata["dispatch_pools"]["fp"]
        self.assertEqual(pool["unreachable_timeout"], 60)
        self.assertEqual(pool["max_attempts"], 3)  # the other defaults hold

    def test_unreachable_timeout_default(self):
        mdata = convert_mdata(
            {"fp": [shell_entry(), shell_entry()]}, pool_stages=POOL_STAGES
        )
        self.assertEqual(mdata["dispatch_pools"]["fp"]["unreachable_timeout"], 7200)


class TestPoolErrors(unittest.TestCase):
    """Requirement 3: every bad pool stops at startup, naming stage, entry
    and problem.
    """

    def assertBad(self, fp_value, *needles, dispatch=None):
        mdata = {"fp": fp_value}
        if dispatch is not None:
            mdata["dispatch"] = dispatch
        with self.assertRaises(ValueError) as ctx:
            convert_mdata(mdata, pool_stages=POOL_STAGES)
        message = str(ctx.exception)
        for needle in needles:
            self.assertIn(needle, message)

    def test_unknown_field(self):
        self.assertBad(
            [shell_entry(), shell_entry(max_job=2)],
            "stage 'fp'",
            "entry 'entry1'",
            "unknown field 'max_job'",
        )

    def test_wrong_type(self):
        self.assertBad(
            [shell_entry(), shell_entry(command=42)],
            "stage 'fp'",
            "entry 'entry1'",
            "command",
        )

    def test_duplicate_name(self):
        self.assertBad(
            [shell_entry(name="same"), shell_entry(name="same")],
            "stage 'fp'",
            "entry 'same'",
            "duplicate",
        )

    def test_invalid_name(self):
        self.assertBad(
            [shell_entry(), shell_entry(name="bad name!")],
            "stage 'fp'",
            "'name'",
            "letters, digits",
        )

    def test_max_jobs_below_one(self):
        self.assertBad(
            [shell_entry(), shell_entry(max_jobs=0)],
            "stage 'fp'",
            "entry 'entry1'",
            "max_jobs",
        )

    def test_max_jobs_wrong_type(self):
        self.assertBad(
            [shell_entry(), shell_entry(max_jobs="2")],
            "stage 'fp'",
            "entry 'entry1'",
            "max_jobs",
        )

    def test_natoms_range_reversed(self):
        self.assertBad(
            [shell_entry(), shell_entry(accept={"natoms_min": 100, "natoms_max": 10})],
            "stage 'fp'",
            "entry 'entry1'",
            "natoms_min",
        )

    def test_missing_command(self):
        entry = shell_entry()
        del entry["command"]
        self.assertBad(
            [shell_entry(), entry], "stage 'fp'", "entry 'entry1'", "missing", "command"
        )

    def test_missing_machine(self):
        entry = shell_entry()
        del entry["machine"]
        self.assertBad(
            [shell_entry(), entry], "stage 'fp'", "entry 'entry1'", "missing", "machine"
        )

    def test_missing_resources(self):
        entry = shell_entry()
        del entry["resources"]
        self.assertBad(
            [shell_entry(), entry],
            "stage 'fp'",
            "entry 'entry1'",
            "missing",
            "resources",
        )

    def test_typo_inside_resources(self):
        # dpdispatcher's own argument checking rejects the wrong type
        self.assertBad(
            [
                shell_entry(),
                shell_entry(resources={"number_node": "x", "group_size": 1}),
            ],
            "stage 'fp'",
            "entry 'entry1'",
            "number_node",
        )

    def test_unknown_accept_key(self):
        self.assertBad(
            [shell_entry(), shell_entry(accept={"natoms": [1, 2]})],
            "stage 'fp'",
            "entry 'entry1'",
            "accept",
        )

    def test_dispatch_option_zero(self):
        self.assertBad(
            [shell_entry(), shell_entry()],
            "stage 'fp'",
            "max_attempts",
            "positive",
            dispatch={"fp": {"max_attempts": 0}},
        )

    def test_dispatch_option_negative(self):
        self.assertBad(
            [shell_entry(), shell_entry()],
            "stage 'fp'",
            "check_interval",
            "positive",
            dispatch={"fp": {"check_interval": -1}},
        )

    def test_dispatch_option_wrong_type(self):
        self.assertBad(
            [shell_entry(), shell_entry()],
            "stage 'fp'",
            "disable_after",
            "integer",
            dispatch={"fp": {"disable_after": 1.5}},
        )

    def test_dispatch_unknown_option(self):
        self.assertBad(
            [shell_entry(), shell_entry()],
            "dispatch",
            "stage 'fp'",
            "unknown option",
            dispatch={"fp": {"no_such_option": 1}},
        )

    def test_dispatch_unknown_stage(self):
        self.assertBad(
            [shell_entry(), shell_entry()],
            "dispatch",
            "unknown stage",
            dispatch={"fp2": {"max_attempts": 1}},
        )

    def test_unreachable_timeout_zero(self):
        self.assertBad(
            [shell_entry(), shell_entry()],
            "stage 'fp'",
            "unreachable_timeout",
            "positive",
            dispatch={"fp": {"unreachable_timeout": 0}},
        )

    def test_unreachable_timeout_negative(self):
        self.assertBad(
            [shell_entry(), shell_entry()],
            "stage 'fp'",
            "unreachable_timeout",
            "positive",
            dispatch={"fp": {"unreachable_timeout": -1}},
        )

    def test_unreachable_timeout_wrong_type(self):
        self.assertBad(
            [shell_entry(), shell_entry()],
            "stage 'fp'",
            "unreachable_timeout",
            "integer",
            dispatch={"fp": {"unreachable_timeout": "10"}},
        )


class TestPoolStrictChecks(unittest.TestCase):
    """P2-fix1 requirement 2: the entry's machine and resources are checked
    against dpdispatcher's dargs schema in strict mode; unknown keys, also
    backend-specific ones of a different batch_type, are startup errors.
    """

    def assertBad(self, entry, *needles):
        with self.assertRaises(ValueError) as ctx:
            convert_mdata({"fp": [shell_entry(), entry]}, pool_stages=POOL_STAGES)
        message = str(ctx.exception)
        for needle in needles:
            self.assertIn(needle, message)

    def test_typo_key_in_resources(self):
        self.assertBad(
            shell_entry(resources={"cpu_per_nod": 8, "group_size": 1}),
            "stage 'fp'",
            "entry 'entry1'",
            "cpu_per_nod",
            "cpu_per_node",  # dargs's "Did you mean" suggestion
        )

    def test_cvasp_in_resources_is_allowed(self):
        """Review #8: cvasp is dpgen's own resources key, as on a single
        machine; the strict check of dpdispatcher's keys must let it by.
        """
        resources = {"number_node": 1, "cpu_per_node": 4, "group_size": 1}
        converted = convert_mdata(
            {
                "fp": [
                    shell_entry(resources={**resources, "cvasp": True}),
                    shell_entry(resources={**resources, "cvasp": True}),
                ]
            },
            pool_stages=POOL_STAGES,
        )
        entries = converted["dispatch_pools"]["fp"]["entries"]
        self.assertTrue(all(e["resources"]["cvasp"] is True for e in entries))

    def test_cvasp_must_be_a_boolean(self):
        self.assertBad(
            shell_entry(
                resources={
                    "number_node": 1,
                    "cpu_per_node": 4,
                    "group_size": 1,
                    "cvasp": "yes",
                }
            ),
            "entry 'entry1'",
            "cvasp",
        )

    def test_walltime_for_torque_tolerant_is_allowed(self):
        entry = shell_entry(
            machine={**shell_entry()["machine"], "batch_type": "TorqueTolerant"},
            resources={
                "number_node": 1,
                "cpu_per_node": 4,
                "group_size": 1,
                "kwargs": {"walltime": "72:00:00"},
            },
        )
        converted = convert_mdata({"fp": [entry, entry]}, pool_stages=POOL_STAGES)
        entries = converted["dispatch_pools"]["fp"]["entries"]
        self.assertEqual(entries[0]["resources"]["kwargs"]["walltime"], "72:00:00")

    def test_walltime_needs_torque_tolerant(self):
        self.assertBad(
            shell_entry(
                resources={
                    "number_node": 1,
                    "cpu_per_node": 4,
                    "group_size": 1,
                    "kwargs": {"walltime": "72:00:00"},
                }
            ),
            "entry 'entry1'",
            "walltime",
            "TorqueTolerant",
        )

    def test_walltime_format_is_checked(self):
        self.assertBad(
            shell_entry(
                machine={**shell_entry()["machine"], "batch_type": "TorqueTolerant"},
                resources={
                    "number_node": 1,
                    "cpu_per_node": 4,
                    "group_size": 1,
                    "kwargs": {"walltime": "3 days"},
                },
            ),
            "entry 'entry1'",
            "72:00:00",
        )

    def test_unknown_key_in_machine(self):
        self.assertBad(
            shell_entry(machine={**shell_entry()["machine"], "hostnme": "cluster-a"}),
            "stage 'fp'",
            "entry 'entry1'",
            "hostnme",
        )

    def test_backend_specific_key_of_another_batch_type(self):
        # remote_latest exists for Lebesgue, not for Slurm
        entry = shell_entry(
            machine={**shell_entry()["machine"], "batch_type": "Slurm"},
            resources={"group_size": 1, "kwargs": {"remote_latest": True}},
        )
        self.assertBad(entry, "stage 'fp'", "entry 'entry1'", "remote_latest")

    def test_backend_specific_key_of_the_own_batch_type_passes(self):
        entry = shell_entry(
            machine={**shell_entry()["machine"], "batch_type": "Slurm"},
            resources={"group_size": 1, "kwargs": {"custom_gpu_line": "gpu:2"}},
        )
        mdata = convert_mdata({"fp": [shell_entry(), entry]}, pool_stages=POOL_STAGES)
        self.assertEqual(len(mdata["dispatch_pools"]["fp"]["entries"]), 2)

    def test_pool_from_an_example_file_passes(self):
        """A pool built from the machine/resources of an examples/ file
        passes the strict check.
        """
        stage = load_file(
            str(REPO_ROOT / "examples/run/dp2.x-lammps-gaussian/machine.json")
        )["fp"]
        entry = {
            "command": stage["command"],
            "machine": stage["machine"],
            "resources": stage["resources"],
        }
        mdata = convert_mdata(
            {"fp": [entry, dict(entry, name="second")]}, pool_stages=POOL_STAGES
        )
        self.assertEqual(len(mdata["dispatch_pools"]["fp"]["entries"]), 2)


class TestNoConnections(unittest.TestCase):
    """P2-fix1 requirement 1: checking a pool opens no connection and
    creates no file or directory.
    """

    def test_ssh_pool_check_opens_nothing(self):
        ssh_machine = {
            "batch_type": "Shell",
            "context_type": "SSH",
            "local_root": "./",
            "remote_root": "/tmp/dpgen_pool_test",
            "remote_profile": {
                "hostname": "cluster-a.invalid",
                "username": "user",
                "port": 22,
            },
        }
        cwd_files = set(os.listdir("."))
        with (
            mock.patch(
                "paramiko.SSHClient.connect",
                side_effect=AssertionError("SSH connection attempted"),
            ),
            mock.patch(
                "socket.socket.connect",
                side_effect=AssertionError("socket connection attempted"),
            ),
        ):
            mdata = convert_mdata(
                {"fp": [shell_entry(), shell_entry(machine=ssh_machine)]},
                pool_stages=POOL_STAGES,
            )
        self.assertEqual(len(mdata["dispatch_pools"]["fp"]["entries"]), 2)
        self.assertEqual(set(os.listdir(".")), cwd_files)


class TestPoolUnsupportedStages(unittest.TestCase):
    """A pool given for train, or for the stages of the other commands,
    keeps today's behaviour (first entry only) and logs a warning.
    """

    @staticmethod
    @contextlib.contextmanager
    def _capture_warnings():
        """dlog.warning calls made by decide_machine, whatever the global
        logging is doing (tests/generator disables logging for the run).
        """
        captured = []
        with mock.patch(
            "dpgen.remote.decide_machine.dlog",
            mock.Mock(warning=captured.append),
        ):
            yield captured

    def test_train_pool_warns_and_uses_first_entry(self):
        mdata = {"train": [shell_entry(), shell_entry(command="dp")]}
        with self._capture_warnings() as warnings:
            converted = convert_mdata(mdata, pool_stages=POOL_STAGES)
        self.assertTrue(
            any("not supported" in line for line in warnings),
            f"no warning in {warnings}",
        )
        self.assertEqual(converted["train_command"], shell_entry()["command"])
        self.assertNotIn("dispatch_pools", converted)

    def test_model_devi_pool_warns_and_uses_first_entry(self):
        """Only fp is dispatched over a pool: exploration runs on one
        machine, upstream's path, even in dpgen run.
        """
        entries = [shell_entry(), shell_entry(command="lmp_gpu")]
        mdata = {"fp": [shell_entry(), shell_entry()], "model_devi": entries}
        with self._capture_warnings() as warnings:
            converted = convert_mdata(mdata, pool_stages=POOL_STAGES)
        self.assertTrue(
            any("model_devi" in line and "not supported" in line for line in warnings),
            f"no model_devi warning in {warnings}",
        )
        self.assertEqual(converted["model_devi_command"], entries[0]["command"])
        self.assertEqual(converted["model_devi_machine"], entries[0]["machine"])
        self.assertEqual(list(converted["dispatch_pools"]), ["fp"])

    def test_default_call_warns_and_uses_first_entry(self):
        """convert_mdata without extra arguments behaves for pools as the
        other commands need: warn, first entry (only run_iter opts in).
        """
        mdata = {"fp": [shell_entry(), shell_entry(command="vasp_gam")]}
        with self._capture_warnings() as warnings:
            converted = convert_mdata(mdata)
        self.assertTrue(
            any("not supported" in line for line in warnings),
            f"no warning in {warnings}",
        )
        self.assertEqual(converted["fp_command"], shell_entry()["command"])
        self.assertNotIn("dispatch_pools", converted)

    def test_default_call_ignores_pool_entry_contents(self):
        """Without pool_stages the later entries are not checked at all:
        a bad local_root and a comment there are no error, only the
        warning.
        """
        entry = shell_entry(
            machine={
                "batch_type": "Shell",
                "context_type": "local",
                "local_root": "/tmp/y",
                "remote_root": "/tmp/dpgen_p2_test",
            }
        )
        entry["_comment"] = "note"
        mdata = {"fp": [shell_entry(), entry]}
        with self._capture_warnings() as warnings:
            converted = convert_mdata(mdata)
        self.assertTrue(any("not supported" in line for line in warnings))
        self.assertEqual(converted["fp_command"], shell_entry()["command"])
        self.assertNotIn("dispatch_pools", converted)


class TestPoolComments(unittest.TestCase):
    """P2-fix2 requirement 1: in the objects the pool format adds, a key
    starting with "_" or containing "comments" annotates; it is not checked
    and does not reach mdata["dispatch_pools"].
    """

    def convert(self, fp=None, dispatch=None):
        mdata = {}
        if fp is not None:
            mdata["fp"] = fp
        if dispatch is not None:
            mdata["dispatch"] = dispatch
        return convert_mdata(mdata, pool_stages=POOL_STAGES)

    def test_comment_key_in_entry(self):
        entry = shell_entry()
        entry["_comment"] = "that's all"
        mdata = self.convert(fp=[shell_entry(), entry])
        pool_entry = mdata["dispatch_pools"]["fp"]["entries"][1]
        self.assertNotIn("_comment", pool_entry)
        self.assertEqual(pool_entry["command"], entry["command"])
        # legacy keys come from the first entry, which has no comment here
        self.assertNotIn("fp__comment", mdata)

    def test_comments_key_in_entry(self):
        entry = shell_entry()
        entry["my_comments"] = "annotated"
        mdata = self.convert(fp=[shell_entry(), entry])
        self.assertNotIn("my_comments", mdata["dispatch_pools"]["fp"]["entries"][1])

    def test_comment_key_in_accept(self):
        entry = shell_entry(accept={"sys_idx": [1], "_comment": "which systems"})
        mdata = self.convert(fp=[shell_entry(), entry])
        self.assertEqual(
            mdata["dispatch_pools"]["fp"]["entries"][1]["accept"], {"sys_idx": [1]}
        )

    def test_comment_key_in_dispatch(self):
        mdata = self.convert(
            fp=[shell_entry(), shell_entry()],
            dispatch={"_comment": "dispatch notes", "fp": {"max_attempts": 2}},
        )
        pool = mdata["dispatch_pools"]["fp"]
        self.assertEqual(pool["max_attempts"], 2)
        self.assertNotIn("_comment", pool)

    def test_comment_key_in_dispatch_stage(self):
        mdata = self.convert(
            fp=[shell_entry(), shell_entry()],
            dispatch={"fp": {"check_interval": 10, "_comment": "check often"}},
        )
        pool = mdata["dispatch_pools"]["fp"]
        self.assertEqual(pool["check_interval"], 10)
        self.assertNotIn("_comment", pool)
        self.assertEqual(pool["max_attempts"], 3)  # defaults kept

    def test_legacy_keys_match_one_entry_list(self):
        """With a _comment on the first entry, the legacy keys of a pool
        equal those of the same entry as a one-entry list.
        """
        entry0 = shell_entry()
        entry0["_comment"] = "the fast one"
        pooled = convert_mdata({"fp": [entry0, shell_entry()]}, pool_stages=POOL_STAGES)
        single = convert_mdata({"fp": [dict(entry0)]})
        legacy = {k: v for k, v in pooled.items() if k.startswith("fp_")}
        legacy_single = {k: v for k, v in single.items() if k.startswith("fp_")}
        self.assertEqual(legacy, legacy_single)
        self.assertIn("fp__comment", legacy)  # today's copy rule kept


class TestLocalRoot(unittest.TestCase):
    """P2-fix2 requirement 2: entry machine local_root follows today's
    make_submission rule: absent or "./", anything else is a startup error.
    """

    def entry_with_local_root(self, value):
        machine = {"batch_type": "Shell", "context_type": "local"}
        if value is not _ABSENT:
            machine["local_root"] = value
        return shell_entry(machine={**machine, "remote_root": "/tmp/dpgen_p2_test"})

    def test_absent_local_root_passes(self):
        entry = self.entry_with_local_root(_ABSENT)
        mdata = convert_mdata({"fp": [shell_entry(), entry]}, pool_stages=POOL_STAGES)
        self.assertEqual(
            mdata["dispatch_pools"]["fp"]["entries"][1]["machine"], entry["machine"]
        )

    def test_dot_slash_local_root_passes_and_machine_is_kept(self):
        entry = shell_entry()
        mdata = convert_mdata({"fp": [shell_entry(), entry]}, pool_stages=POOL_STAGES)
        self.assertEqual(
            mdata["dispatch_pools"]["fp"]["entries"][1]["machine"], entry["machine"]
        )

    def test_other_local_root_values_fail(self):
        for value in ("/tmp/y", None, "."):
            with self.subTest(value):
                with self.assertRaises(ValueError) as ctx:
                    convert_mdata(
                        {"fp": [shell_entry(), self.entry_with_local_root(value)]},
                        pool_stages=POOL_STAGES,
                    )
                message = str(ctx.exception)
                self.assertIn("stage 'fp'", message)
                self.assertIn("entry 'entry1'", message)
                self.assertIn("local_root", message)
                self.assertIn("./", message)


class TestRunIterEnablesPools(unittest.TestCase):
    def test_run_iter_passes_pool_stages(self):
        """Dpgen run is the one command that turns pools on for fp."""
        from dpgen.generator import run as rund

        mdata = {"fp": [shell_entry(), shell_entry()]}
        recorded = {}

        def fake_convert(*args, **kwargs):
            recorded.update(kwargs)
            raise RuntimeError("stop after convert_mdata")

        with (
            mock.patch.object(rund, "load_file", side_effect=[{}, mdata]),
            mock.patch.object(rund, "run_jdata_arginfo"),
            mock.patch.object(rund, "normalize", side_effect=lambda ai, j: j),
            mock.patch.object(rund, "update_mass_map", lambda j: None),
            mock.patch.object(rund, "convert_mdata", side_effect=fake_convert),
        ):
            with self.assertRaises(RuntimeError):
                rund.run_iter("param.json", "machine.json")
        self.assertEqual(recorded["pool_stages"], POOL_STAGES)


if __name__ == "__main__":
    unittest.main()
