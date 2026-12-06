"""Tests for the P6 TorqueTolerant scheduler class.

Everything runs on this workstation: dpdispatcher's local context with
fake ``qsub``, ``qstat`` and ``qselect`` scripts placed first on PATH,
printing what Torque 6 prints (the packet's formats).  The fakes
remember their calls in files under a per-test state folder, so the
tests can count submissions and status calls.
"""

import io
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from dpdispatcher import Machine, Resources, Submission, Task
from dpdispatcher.utils.job_status import JobStatus

from dpgen.dispatcher.torque import (
    UNLIMITED_WALLTIME,
    SubmitUncertain,
    TorqueTolerant,
)
from dpgen.remote.decide_machine import POOL_STAGES, convert_mdata

JOB_ID = "101.cluster-a"

_saved_levels = {}


def setUpModule():
    # the machines log through dpdispatcher, which would write INFO
    # lines (to stdout and ./dpdispatcher.log) for every job
    for name in ("dpgen", "dpdispatcher"):
        logger = logging.getLogger(name)
        _saved_levels[name] = logger.level
        logger.setLevel(logging.CRITICAL)


def tearDownModule():
    for name, level in _saved_levels.items():
        logging.getLogger(name).setLevel(level)


class FakeTorque:
    """The fake qsub/qstat/qselect scripts and their state folder."""

    QSUB = textwrap.dedent(
        """\
        #!/bin/sh
        # fake qsub: behaviour comes from files in $DPTORQUE_FAKE_DIR
        d="$DPTORQUE_FAKE_DIR"
        n=$(cat "$d/qsub_calls" 2>/dev/null || echo 0); n=$((n+1))
        echo "$n" > "$d/qsub_calls"
        mode=$(cat "$d/qsub_mode" 2>/dev/null || echo ok)
        script="$1"
        accept() {
            id=$(cat "$d/qnext" 2>/dev/null || echo 100); id=$((id+1))
            echo "$id" > "$d/qnext"
            printf '%s\\t%s\\t%s\\t%s\\n' "${id}.cluster-a" "${1:-$PWD}" "$script" \\
                "$(cat "$d/job_name" 2>/dev/null || echo myjob)" >> "$d/jobs.tsv"
            echo "${id}.cluster-a"
        }
        case "$mode" in
            ok)
                accept ;;
            accept_then_fail)
                accept >/dev/null
                echo "qsub: cannot connect to server cluster-a:15004" >&2
                exit 1 ;;
            accept_then_fail_physical)
                # as accept_then_fail, but the job carries the physical
                # path of the folder, the way a server records a remote
                # root that goes through a symlink (P6-fix1)
                accept "$(pwd -P)" >/dev/null
                echo "qsub: cannot connect to server cluster-a:15004" >&2
                exit 1 ;;
            accept_then_silent)
                accept >/dev/null ;;
            silent_unlisted)
                # exit 0 without a job id, and the job is not (yet) listed
                : ;;
            fail_then_ok)
                fails=$(cat "$d/qsub_fail_times" 2>/dev/null || echo 1)
                if [ "$n" -le "$fails" ]; then
                    echo "qsub: cannot connect to server cluster-a:15004" >&2
                    exit 1
                fi
                accept ;;
            always_fail)
                echo "qsub: cannot connect to server cluster-a:15004" >&2
                exit 1 ;;
            *)
                echo "fake qsub: unknown mode $mode" >&2; exit 2 ;;
        esac
        """
    )

    QSTAT = textwrap.dedent(
        """\
        #!/bin/sh
        # fake qstat: -l prints the Torque 6 two-header-plus-row answer,
        # -f the key = value one with init_work_dir wrapped at 60 columns
        d="$DPTORQUE_FAKE_DIR"
        if [ "$1" = "-f" ]; then
            row=$(awk -F '\\t' -v id="$2" '$1 == id' "$d/jobs.tsv" 2>/dev/null | head -1)
            if [ -z "$row" ]; then
                echo "qstat: Unknown Job Id Error $2" >&2
                exit 153
            fi
            name=$(printf '%s' "$row" | cut -f4)
            workdir=$(printf '%s' "$row" | cut -f2)
            script=$(printf '%s' "$row" | cut -f3)
            state=$(cat "$d/state" 2>/dev/null || echo R)
            {
                echo "Job Id: $2"
                echo "    Job_Name = $name"
                echo "    job_state = $state"
                printf '    init_work_dir = %s\\n' "$(printf '%s' "$workdir" | cut -c1-60)"
                tail=$(printf '%s' "$workdir" | cut -c61-)
                if [ -n "$tail" ]; then printf '\\t%s\\n' "$tail"; fi
                echo "    submit_args = -q gpu-queue $script"
            } | tee "$d/qstat_f_last"
            exit 0
        fi
        if [ "$1" = "-B" ]; then
            # server attributes: default queue and, if set, the walltime cap
            n=$(cat "$d/qstat_B_calls" 2>/dev/null || echo 0)
            echo $((n+1)) > "$d/qstat_B_calls"
            if [ -e "$d/qstat_B_fail" ]; then
                echo "qstat: cannot connect to server cluster-a:15004" >&2
                exit 1
            fi
            echo "Server: cluster-a"
            echo "    default_queue = $(cat "$d/default_queue" 2>/dev/null || echo batch)"
            if [ -f "$d/server_max_walltime" ]; then
                echo "    resources_max.walltime = $(cat "$d/server_max_walltime")"
            fi
            exit 0
        fi
        if [ "$1" = "-Q" ]; then
            # one queue's attributes: a 1 h default and, if set, a cap
            n=$(cat "$d/qstat_Q_calls" 2>/dev/null || echo 0)
            echo $((n+1)) > "$d/qstat_Q_calls"
            echo "$3" > "$d/qstat_Q_queue"
            echo "Queue: $3"
            echo "    resources_default.walltime = 01:00:00"
            if [ -f "$d/queue_max_walltime" ]; then
                echo "    resources_max.walltime = $(cat "$d/queue_max_walltime")"
            fi
            exit 0
        fi
        if [ "$1" = "-l" ]; then
            n=$(cat "$d/qstat_calls" 2>/dev/null || echo 0)
            echo $((n+1)) > "$d/qstat_calls"
            mode=$(cat "$d/qstat_mode" 2>/dev/null || echo ok)
            case "$mode" in
                unknown)
                    echo "qstat: Unknown Job Id Error $2" >&2
                    exit 153 ;;
                transient_then_ok)
                    fails=$(cat "$d/qstat_fail_times" 2>/dev/null || echo 2)
                    if [ "$n" -lt "$fails" ]; then
                        echo "qstat: cannot connect to server cluster-a:15004, error: Connection refused" >&2
                        exit 1
                    fi ;;
                always_transient)
                    echo "qstat: cannot connect to server cluster-a:15004, error: Connection refused" >&2
                    exit 1 ;;
                ok) : ;;
                *)
                    echo "fake qstat: unknown mode $mode" >&2; exit 2 ;;
            esac
            state=$(cat "$d/state" 2>/dev/null || echo R)
            echo "Job ID               Name           User         Time Use S Queue"
            echo "---------------- ---------------- ------------ -------- - -----"
            printf '%s  user  00:00:00  %s  gpu-queue\\n' "$2" "$state"
            exit 0
        fi
        echo "fake qstat: unexpected arguments: $*" >&2
        exit 2
        """
    )

    QSELECT = textwrap.dedent(
        """\
        #!/bin/sh
        # fake qselect: the ids of the accepted jobs, one per line
        d="$DPTORQUE_FAKE_DIR"
        if [ -e "$d/qselect_fail" ]; then
            echo "qselect: operation timed out" >&2
            exit 1
        fi
        if [ -f "$d/jobs.tsv" ]; then cut -f1 "$d/jobs.tsv"; fi
        exit 0
        """
    )

    def __init__(self, root):
        self.bindir = root / "bin"
        self.bindir.mkdir()
        self.state = root / "state"
        self.state.mkdir()
        for name, body in (
            ("qsub", self.QSUB),
            ("qstat", self.QSTAT),
            ("qselect", self.QSELECT),
        ):
            script = self.bindir / name
            script.write_text(body)
            script.chmod(0o755)

    def start(self):
        return mock.patch.dict(
            os.environ,
            {
                "PATH": os.pathsep.join([str(self.bindir), os.environ["PATH"]]),
                "DPTORQUE_FAKE_DIR": str(self.state),
            },
        )

    def set(self, name, value):
        (self.state / name).write_text(str(value))

    def counter(self, name):
        path = self.state / name
        return int(path.read_text()) if path.exists() else 0

    def submissions(self):
        path = self.state / "jobs.tsv"
        return path.read_text().splitlines() if path.exists() else []


class TorqueTestBase(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="dpgen_torque_p6_"))
        self.fake = FakeTorque(self.root)
        self.env_patch = self.fake.start()
        self.env_patch.start()

    def tearDown(self):
        self.env_patch.stop()
        shutil.rmtree(self.root, ignore_errors=True)

    def make_machine(self, batch_type="TorqueTolerant", remote_root=None):
        # a remote root of a realistic length: init_work_dir is then long
        # enough that the fake qstat -f wraps it, as Torque does
        if remote_root is None:
            remote_root = self.root / "remote_projects_scratch"
        remote_root = Path(remote_root)
        remote_root.mkdir(exist_ok=True)
        machine = Machine.load_from_dict(
            {
                "batch_type": batch_type,
                "context_type": "Local",
                "local_root": str(self.root),
                "remote_root": str(remote_root),
            }
        )
        machine.retry_pause = 0.01  # tests never wait the real 30 s
        return machine

    def make_submission(self, machine, tag, **resources_extra):
        stage = self.root / f"stage_{tag}"
        (stage / "task.000").mkdir(parents=True)
        (stage / "task.000" / "in.txt").write_text("in\n")
        resources = Resources.load_from_dict(
            {
                "number_node": 1,
                "cpu_per_node": 4,
                "gpu_per_node": 0,
                "queue_name": "gpu-queue",
                "group_size": 1,
                **resources_extra,
            }
        )
        task = Task(
            command="true",
            task_work_path="task.000",
            forward_files=["in.txt"],
            backward_files=["out"],
            outlog="output.txt",
            errlog="error.txt",
        )
        submission = Submission(
            work_base=f"stage_{tag}",
            machine=machine,
            resources=resources,
            task_list=[task],
        )
        submission.generate_jobs()
        Path(machine.context.remote_root).mkdir(parents=True, exist_ok=True)
        return submission

    def make_job(self, machine, tag, **resources_extra):
        return self.make_submission(machine, tag, **resources_extra).belonging_jobs[0]

    def set_state(self, letter):
        self.fake.set("state", letter)

    def finish_tag(self, machine, job):
        # the tag dpdispatcher's check_finish_tag looks for
        (Path(machine.context.remote_root) / f"{job.job_hash}_job_tag_finished").touch()

    def read(self, machine, name):
        return (Path(machine.context.remote_root) / name).read_text()


class TestRegistration(TorqueTestBase):
    def test_loads_after_import_dpgen_only(self):
        # acceptance: batch_type "TorqueTolerant" works after `import
        # dpgen` alone, in a fresh interpreter
        code = textwrap.dedent(
            """
            import sys
            import dpgen  # registers the batch type, nothing else imported
            from dpdispatcher import Machine
            machine = Machine.load_from_dict({
                "batch_type": "TorqueTolerant",
                "context_type": "Local",
                "local_root": sys.argv[1],
                "remote_root": sys.argv[1] + "/remote",
            })
            assert type(machine).__name__ == "TorqueTolerant", machine
            assert "TorqueTolerant" in Machine.subclasses_dict
            print("loaded", type(machine).__name__)
            """
        )
        tmp = tempfile.mkdtemp(prefix="dpgen_torque_p6_sub_")
        try:
            done = subprocess.run(
                [sys.executable, "-c", code, tmp],
                cwd=tmp,
                capture_output=True,
                text=True,
            )
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("loaded TorqueTolerant", done.stdout)

    def test_pool_entries_pass_convert_mdata(self):
        # acceptance: a two-entry fp pool of TorqueTolerant entries
        # passes P2's convert_mdata check
        def entry(name, remote):
            return {
                "name": name,
                "command": "vasp_std",
                "machine": {
                    "batch_type": "TorqueTolerant",
                    "context_type": "Local",
                    "remote_root": remote,
                },
                "resources": {
                    "number_node": 1,
                    "cpu_per_node": 16,
                    "gpu_per_node": 0,
                    "queue_name": "cpu-queue",
                    "group_size": 1,
                },
            }

        mdata = convert_mdata(
            {
                "fp": [
                    entry("head", "/tmp/dpgen_p6_torque_a"),
                    entry("tail", "/tmp/dpgen_p6_torque_b"),
                ]
            },
            pool_stages=POOL_STAGES,
        )
        self.assertEqual(
            [entry_["name"] for entry_ in mdata["dispatch_pools"]["fp"]["entries"]],
            ["head", "tail"],
        )

    def test_retry_defaults(self):
        # rule 6: tries and pause are class attributes with the
        # packet's defaults, which tests override per machine
        self.assertEqual(Machine.subclasses_dict["TorqueTolerant"].retry_attempts, 3)
        self.assertEqual(Machine.subclasses_dict["TorqueTolerant"].retry_pause, 30.0)


class TestStates(TorqueTestBase):
    """One test per state letter; Q H R C E compared with dpdispatcher's
    Torque on the same fake output, W T S required to be waiting.
    """

    def statuses_of_both(self, letter):
        self.set_state(letter)
        got = {}
        for batch_type, tag in (("Torque", "plain"), ("TorqueTolerant", "tolerant")):
            machine = self.make_machine(batch_type)
            job = self.make_job(machine, tag)
            job.job_id = JOB_ID
            if letter in ("C", "E"):
                self.finish_tag(machine, job)
            got[batch_type] = machine.check_status(job)
        return got

    def assertSameAsTorque(self, letter):
        got = self.statuses_of_both(letter)
        self.assertEqual(got["TorqueTolerant"], got["Torque"], f"{letter}: {got}")
        return got

    def test_state_Q_matches_dpdispatcher(self):
        got = self.assertSameAsTorque("Q")
        self.assertEqual(got["Torque"], JobStatus.waiting)

    def test_state_H_matches_dpdispatcher(self):
        got = self.assertSameAsTorque("H")
        self.assertEqual(got["Torque"], JobStatus.waiting)

    def test_state_R_matches_dpdispatcher(self):
        got = self.assertSameAsTorque("R")
        self.assertEqual(got["Torque"], JobStatus.running)

    def test_state_C_matches_dpdispatcher(self):
        got = self.assertSameAsTorque("C")
        self.assertEqual(got["Torque"], JobStatus.finished)

    def test_state_E_matches_dpdispatcher(self):
        got = self.assertSameAsTorque("E")
        self.assertEqual(got["Torque"], JobStatus.finished)

    def test_state_W_is_waiting(self):
        self.assertEqual(
            self.statuses_of_both("W")["TorqueTolerant"], JobStatus.waiting
        )

    def test_state_T_is_waiting(self):
        self.assertEqual(
            self.statuses_of_both("T")["TorqueTolerant"], JobStatus.waiting
        )

    def test_state_S_is_waiting(self):
        self.assertEqual(
            self.statuses_of_both("S")["TorqueTolerant"], JobStatus.waiting
        )

    def test_other_letters_stay_unknown(self):
        # "any other letter stays unknown, as now": the inherited
        # parser answers, unchanged
        self.assertEqual(
            self.statuses_of_both("Z")["TorqueTolerant"], JobStatus.unknown
        )


class TestStatusRetry(TorqueTestBase):
    def test_transient_error_then_works(self):
        # acceptance: fails twice transiently, then works
        self.fake.set("qstat_mode", "transient_then_ok")
        self.fake.set("qstat_fail_times", 2)
        machine = self.make_machine()
        job = self.make_job(machine, "poll")
        job.job_id = JOB_ID
        self.assertEqual(machine.check_status(job), JobStatus.running)
        self.assertEqual(self.fake.counter("qstat_calls"), 3)

    def test_always_transient_raises_after_the_tries(self):
        self.fake.set("qstat_mode", "always_transient")
        machine = self.make_machine()
        job = self.make_job(machine, "dark")
        job.job_id = JOB_ID
        with self.assertRaises(RuntimeError) as ctx:
            machine.check_status(job)
        message = str(ctx.exception)
        self.assertIn("cannot connect to server", message)
        self.assertIn("qstat -l " + JOB_ID, message)
        self.assertEqual(self.fake.counter("qstat_calls"), machine.retry_attempts)

    def test_unknown_job_id_is_not_retried(self):
        self.fake.set("qstat_mode", "unknown")
        machine = self.make_machine()
        job = self.make_job(machine, "gone")
        job.job_id = JOB_ID
        self.assertEqual(machine.check_status(job), JobStatus.terminated)
        self.assertEqual(self.fake.counter("qstat_calls"), 1)


class TestSubmitIdempotent(TorqueTestBase):
    def submit(self, machine, job):
        return machine.do_submit(job)

    def test_plain_success(self):
        machine = self.make_machine()
        job = self.make_job(machine, "ok")
        job_id = self.submit(machine, job)
        self.assertEqual(job_id, JOB_ID)
        self.assertEqual(self.fake.counter("qsub_calls"), 1)
        self.assertEqual(len(self.fake.submissions()), 1)
        self.assertEqual(self.read(machine, f"{job.job_hash}_job_id"), job_id)

    def test_accepted_job_is_not_submitted_twice(self):
        # acceptance: qsub records the job, then fails; the job is found
        # through qselect/qstat -f and its id used, qsub never runs again
        self.fake.set("qsub_mode", "accept_then_fail")
        machine = self.make_machine()
        job = self.make_job(machine, "accepted")
        job_id = self.submit(machine, job)
        self.assertEqual(job_id, JOB_ID)
        self.assertEqual(self.fake.counter("qsub_calls"), 1)
        self.assertEqual(len(self.fake.submissions()), 1)
        self.assertEqual(self.read(machine, f"{job.job_hash}_job_id"), job_id)
        # the fake wrapped init_work_dir across two lines, as Torque
        # does, and the join still matched
        wrapped = (self.fake.state / "qstat_f_last").read_text()
        self.assertIn("\n\t", wrapped)

    def test_unreadable_output_reuses_the_accepted_job(self):
        # "when qsub fails, or its output cannot be read"
        self.fake.set("qsub_mode", "accept_then_silent")
        machine = self.make_machine()
        job = self.make_job(machine, "silent")
        job_id = self.submit(machine, job)
        self.assertEqual(job_id, JOB_ID)
        self.assertEqual(self.fake.counter("qsub_calls"), 1)

    def test_failed_then_working_submits_once(self):
        # acceptance: qsub fails without accepting, then works
        self.fake.set("qsub_mode", "fail_then_ok")
        self.fake.set("qsub_fail_times", 1)
        machine = self.make_machine()
        job = self.make_job(machine, "retry")
        job_id = self.submit(machine, job)
        self.assertEqual(job_id, JOB_ID)
        self.assertEqual(self.fake.counter("qsub_calls"), 2)
        self.assertEqual(len(self.fake.submissions()), 1)
        self.assertEqual(self.read(machine, f"{job.job_hash}_job_id"), job_id)

    def test_same_job_name_elsewhere_is_not_mistaken(self):
        # acceptance: another submission's job in the same queue with
        # the same Job_Name (and even the same script name, but run
        # from another folder) must not be taken for this one
        self.fake.set("qsub_mode", "accept_then_fail")
        machine = self.make_machine()
        job = self.make_job(machine, "name")
        decoy_dir = self.root / "elsewhere_in_the_queue"
        with (self.fake.state / "jobs.tsv").open("a") as fp:
            fp.write(f"999.cluster-a\t{decoy_dir}\t{job.script_file_name}\tmyjob\n")
        job_id = self.submit(machine, job)
        self.assertEqual(job_id, JOB_ID)
        self.assertEqual(self.fake.counter("qsub_calls"), 1)

    def test_queue_check_failure_raises_both_errors(self):
        # rule 4: when the accepted-job check itself fails, nothing is
        # submitted again and both errors are raised
        self.fake.set("qsub_mode", "accept_then_fail")
        (self.fake.state / "qselect_fail").touch()
        machine = self.make_machine()
        job = self.make_job(machine, "both")
        with self.assertRaises(RuntimeError) as ctx:
            self.submit(machine, job)
        message = str(ctx.exception)
        self.assertIn("qsub: cannot connect to server", message)
        self.assertIn("qselect: operation timed out", message)
        self.assertIn("not submitting again", message)
        self.assertEqual(self.fake.counter("qsub_calls"), 1)
        self.assertIsInstance(ctx.exception, SubmitUncertain)

    def test_silent_qsub_is_never_repeated(self):
        """Review #5: qsub exits 0 but prints no job id, and the queue does
        not list the job (yet).  It may well be queued, so qsub is not run
        again; SubmitUncertain tells the pool to keep the batch.
        """
        self.fake.set("qsub_mode", "silent_unlisted")
        machine = self.make_machine()
        job = self.make_job(machine, "silent_unlisted")
        with self.assertRaises(SubmitUncertain) as ctx:
            self.submit(machine, job)
        self.assertIn("gave no job id", str(ctx.exception))
        self.assertEqual(self.fake.counter("qsub_calls"), 1)


class TestAcceptedJobFolder(TorqueTestBase):
    """P6-fix1: the queue check matches the accepted job's folder as a
    path, because Torque records the folder qsub ran in as the server
    saw it: through a symlink, and without the slashes a configured
    remote root may have.  A mismatch there must not spend a second
    qsub.
    """

    def test_physical_path_of_a_symlinked_remote_root_is_matched(self):
        # acceptance: the job's init_work_dir is the physical path of a
        # remote root that is a symlink -> the job is found and qsub is
        # not run a second time
        target = self.root / "remote_physical"
        target.mkdir()
        link = self.root / "scratch_symlink"
        link.symlink_to(target, target_is_directory=True)
        self.fake.set("qsub_mode", "accept_then_fail_physical")
        machine = self.make_machine(remote_root=link)
        job = self.make_job(machine, "symlink")
        # the setup is what it should be: two spellings of one folder
        self.assertNotEqual(
            machine.context.remote_root, machine._physical_remote_root()
        )
        job_id = machine.do_submit(job)
        self.assertEqual(job_id, JOB_ID)
        self.assertEqual(self.fake.counter("qsub_calls"), 1)
        self.assertEqual(len(self.fake.submissions()), 1)
        self.assertEqual(self.read(machine, f"{job.job_hash}_job_id"), job_id)

    def test_trailing_slash_in_the_remote_root_still_matches(self):
        # acceptance: a remote root written with a trailing "/" names
        # the same folder.  qsub's $PWD has no trailing slash, and the
        # string is kept as given by an ssh context; the local context
        # normalizes it away at load time, so it is set here directly
        self.fake.set("qsub_mode", "accept_then_fail")
        machine = self.make_machine()
        job = self.make_job(machine, "slash")
        machine.context.remote_root = machine.context.remote_root + "/"
        job_id = machine.do_submit(job)
        self.assertEqual(job_id, JOB_ID)
        self.assertEqual(self.fake.counter("qsub_calls"), 1)
        self.assertEqual(len(self.fake.submissions()), 1)

    def test_a_doubled_slash_elsewhere_is_still_not_matched(self):
        # a path comparison does not make another folder match: the
        # queue holds only the same script run from another batch
        # folder, however it is spelled
        self.fake.set("qsub_mode", "always_fail")
        machine = self.make_machine()
        job = self.make_job(machine, "other")
        other = str(Path(machine.context.remote_root).parent / "other_batch") + "//"
        with (self.fake.state / "jobs.tsv").open("a") as fp:
            fp.write(f"999.cluster-a\t{other}\t{job.script_file_name}\tmyjob\n")
        with self.assertRaises(RuntimeError) as ctx:
            machine.do_submit(job)
        self.assertIn("qsub: cannot connect to server", str(ctx.exception))
        self.assertEqual(self.fake.counter("qsub_calls"), machine.retry_attempts)
        # the decoy is still the only queue entry and no id was taken
        self.assertEqual(len(self.fake.submissions()), 1)
        bound = Path(machine.context.remote_root)
        self.assertFalse((bound / f"{job.job_hash}_job_id").exists())

    def test_failing_physical_path_keeps_the_plain_comparison(self):
        # rule 2: `cd <remote_root> && pwd -P` failing is passed over,
        # not raised, the normalized comparison still finds the job, and
        # the path is asked for once per check, not once per candidate
        self.fake.set("qsub_mode", "accept_then_fail")
        machine = self.make_machine()
        job = self.make_job(machine, "nopwd")
        machine.context.remote_root = machine.context.remote_root + "/"
        bound = str(Path(machine.context.remote_root).parent)
        with (self.fake.state / "jobs.tsv").open("a") as fp:
            for n, folder in enumerate(("first_other_batch", "second_other_batch")):
                fp.write(
                    f"9{n}.cluster-a\t{bound}/{folder}\t{job.script_file_name}\tmyjob\n"
                )
        original = machine.context.block_call
        calls = []

        def block_call(command):
            if command.endswith("&& pwd -P"):
                calls.append(command)
                return 1, None, io.BytesIO(b""), io.BytesIO(b"pwd: no can do")
            return original(command)

        with mock.patch.object(machine.context, "block_call", block_call):
            self.assertIsNone(machine._physical_remote_root())
            calls.clear()
            job_id = machine.do_submit(job)
        self.assertEqual(job_id, JOB_ID)
        self.assertEqual(self.fake.counter("qsub_calls"), 1)
        # three candidate jobs, one lookup of the physical path
        self.assertEqual(len(calls), 1)

    def test_same_folder_compares_paths(self):
        # the rule on its own: spellings of one folder match, the
        # physical path counts, another folder does not, and a job
        # whose init_work_dir qstat -f did not report matches nothing
        cases = (
            ("/scratch/user/run", "/scratch/user/run", None, True),
            ("/scratch/user/run/", "/scratch/user/run", None, True),
            ("/scratch/user/run", "/scratch/user//run", None, True),
            ("/scratch/user/run/./", "/scratch/user/../user/run", None, True),
            ("/scratch/user/run/task", "/scratch/user/run", None, False),
            ("/elsewhere/run", "/scratch/user/run", None, False),
            ("", "/scratch/user/run", None, False),
            ("/physical/run", "/symlinked/run", "/physical/run", True),
            ("/physical/run", "/symlinked/run", None, False),
            ("/other/run", "/symlinked/run", "/physical/run", False),
        )
        for reported, configured, physical, expected in cases:
            with self.subTest(reported=reported, configured=configured):
                self.assertIs(
                    TorqueTolerant._same_folder(reported, configured, physical),
                    expected,
                )


class TestScriptIdentical(TorqueTestBase):
    def test_script_matches_dpdispatcher_torque(self):
        # acceptance: same job, same resources -> the very script
        # dpdispatcher's Torque generates (hash strings normalized:
        # the two machines serialize differently, so their hashes do)
        scripts, headers = {}, {}
        for batch_type, tag in (("Torque", "plain"), ("TorqueTolerant", "tolerant")):
            machine = self.make_machine(batch_type)
            job = self.make_job(machine, tag)
            scripts[batch_type] = machine.gen_script(job)
            headers[batch_type] = machine.gen_script_header(job)
        # the one difference: TorqueTolerant asks for a walltime
        line = f"#PBS -l walltime={UNLIMITED_WALLTIME}\n"
        self.assertIn(line, headers["TorqueTolerant"])
        self.assertEqual(headers["Torque"], headers["TorqueTolerant"].replace(line, ""))

        def normalize(text):
            return re.sub(r"[0-9a-f]{32,}", "HASH", text).replace(line, "")

        self.assertEqual(
            normalize(scripts["Torque"]), normalize(scripts["TorqueTolerant"])
        )


class TestWalltime(TorqueTestBase):
    """Every job asks for a walltime: Torque queues with a short
    resources_default.walltime (one hour on some lab clusters) would
    otherwise kill long VASP jobs.
    """

    def header(self, tag="w", template=None, **kwargs):
        machine = self.make_machine()
        extra = {}
        if kwargs:
            extra["kwargs"] = kwargs
        if template is not None:
            path = self.root / f"hdr_{tag}.sub"
            path.write_text(template)
            extra["strategy"] = {"customized_script_header_template_file": str(path)}
        job = self.make_job(machine, tag, **extra)
        return machine, job, machine.gen_script_header(job)

    def walltime_lines(self, header):
        return [line for line in header.splitlines() if "walltime" in line]

    def test_explicit_walltime_is_used_without_asking_the_queue(self):
        machine, job, header = self.header(walltime="72:00:00")
        self.assertEqual(self.walltime_lines(header), ["#PBS -l walltime=72:00:00"])
        self.assertEqual(self.fake.counter("qstat_Q_calls"), 0)
        self.assertEqual(self.fake.counter("qstat_B_calls"), 0)

    def test_default_is_the_queue_maximum(self):
        self.fake.set("queue_max_walltime", "168:00:00")
        self.fake.set("server_max_walltime", "999:00:00")
        machine, job, header = self.header()
        self.assertEqual(self.walltime_lines(header), ["#PBS -l walltime=168:00:00"])
        # the job's own queue was asked
        self.assertEqual(
            (self.fake.state / "qstat_Q_queue").read_text().strip(), "gpu-queue"
        )

    def test_server_maximum_when_the_queue_has_none(self):
        self.fake.set("server_max_walltime", "240:00:00")
        machine, job, header = self.header()
        self.assertEqual(self.walltime_lines(header), ["#PBS -l walltime=240:00:00"])

    def test_no_limit_anywhere_asks_for_the_unlimited_walltime(self):
        # the lab clusters: a 1 h default, no maximum
        machine, job, header = self.header()
        self.assertEqual(
            self.walltime_lines(header), [f"#PBS -l walltime={UNLIMITED_WALLTIME}"]
        )

    def test_default_queue_is_asked_when_no_queue_is_named(self):
        self.fake.set("default_queue", "batch")
        self.fake.set("queue_max_walltime", "48:00:00")
        machine = self.make_machine()
        job = self.make_job(machine, "noq", queue_name="")
        header = machine.gen_script_header(job)
        self.assertIn("#PBS -l walltime=48:00:00", header)
        self.assertEqual(
            (self.fake.state / "qstat_Q_queue").read_text().strip(), "batch"
        )

    def test_queue_limit_is_asked_once_per_machine(self):
        self.fake.set("queue_max_walltime", "168:00:00")
        machine = self.make_machine()
        for tag in ("one", "two", "three"):
            machine.gen_script_header(self.make_job(machine, tag))
        self.assertEqual(self.fake.counter("qstat_Q_calls"), 1)
        self.assertEqual(self.fake.counter("qstat_B_calls"), 1)

    def test_template_walltime_is_left_alone(self):
        template = (
            "#!/bin/bash -l\n#PBS -l nodes=1:ppn={cpu_per_node},walltime=12:00:00\n"
            "#PBS -j oe\n"
        )
        machine, job, header = self.header(template=template)
        self.assertEqual(
            self.walltime_lines(header),
            ["#PBS -l nodes=1:ppn=4,walltime=12:00:00"],
        )
        self.assertEqual(self.fake.counter("qstat_Q_calls"), 0)

    def test_template_without_walltime_gets_one_after_its_pbs_lines(self):
        template = "#!/bin/bash -l\n#PBS -l nodes=1:ppn={cpu_per_node}\n#PBS -j oe\n"
        machine, job, header = self.header(template=template, walltime="10:00:00")
        lines = header.splitlines()
        self.assertEqual(
            lines[:4],
            [
                "#!/bin/bash -l",
                "#PBS -l nodes=1:ppn=4",
                "#PBS -j oe",
                "#PBS -l walltime=10:00:00",
            ],
        )

    def test_walltime_in_both_places_is_an_error(self):
        template = "#!/bin/bash -l\n#PBS -l walltime=12:00:00\n"
        with self.assertRaises(ValueError) as ctx:
            self.header(template=template, walltime="72:00:00")
        self.assertIn("keep one of them", str(ctx.exception))

    def test_bad_walltime_is_an_error(self):
        with self.assertRaises(ValueError):
            self.header(walltime="three days")

    def test_failed_queue_query_raises_and_nothing_is_submitted(self):
        (self.fake.state / "qstat_B_fail").touch()
        machine = self.make_machine()
        job = self.make_job(machine, "fail")
        with self.assertRaises(RuntimeError) as ctx:
            machine.do_submit(job)
        self.assertIn("walltime limit", str(ctx.exception))
        self.assertEqual(self.fake.counter("qsub_calls"), 0)
        self.assertEqual(self.fake.counter("qstat_B_calls"), machine.retry_attempts)

    def test_submitted_script_carries_the_walltime(self):
        machine = self.make_machine()
        job = self.make_job(machine, "sub", kwargs={"walltime": "72:00:00"})
        machine.do_submit(job)
        script = Path(machine.context.remote_root) / job.script_file_name
        self.assertIn("#PBS -l walltime=72:00:00", script.read_text())


if __name__ == "__main__":
    unittest.main()
