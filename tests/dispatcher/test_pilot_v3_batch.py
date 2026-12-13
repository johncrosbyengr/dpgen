"""Tests for the Pilot batch type and the pool (packet P10b).

Everything runs locally, as in test_pilot.py.  The helper methods of
TestPilotBatchType and TestPoolOnPilots are copied into the classes below,
not subclassed, so these tests own their fixtures.
"""

import io
import json
import os
import threading
import time
from collections import deque
from unittest import mock

import dpdispatcher
from dpdispatcher import Machine, Resources, Submission, Task
from dpdispatcher.utils.job_status import JobStatus

import dpgen  # noqa: F401 - registers the Pilot batch type
from dpgen.dispatcher import pool as pool_module
from dpgen.dispatcher.pool import _Batch, _PoolDispatcher, run_stage_on_pool

from .test_pilot import ManagerTestBase, PilotTestBase, wait_for


class TestPilotStateMachine(PilotTestBase):
    """The Pilot batch type's reads and writes on the shared folder."""

    def machine(self, d, dead_after=300):
        remote = self.root / "remote"
        remote.mkdir(exist_ok=True)
        machine = Machine.load_from_dict(
            {
                "batch_type": "Pilot",
                "context_type": "LocalContext",
                "local_root": str(self.root / "stage"),
                "remote_root": str(remote),
                "retry_count": 0,
            }
        )
        machine.pilot_dir = str(d)
        machine.dead_after = dead_after
        return machine

    def submission(self, machine, commands):
        stage = self.root / "stage"
        tasks = []
        for i, command in enumerate(commands):
            folder = stage / f"task.{i:03d}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "in.txt").write_text("in\n")
            tasks.append(
                Task(
                    command=command,
                    task_work_path=f"task.{i:03d}",
                    forward_files=["in.txt"],
                    backward_files=["out.txt"],
                )
            )
        submission = Submission(
            work_base=str(stage),
            machine=machine,
            resources=Resources.load_from_dict(
                {"number_node": 1, "cpu_per_node": 1, "group_size": 1}
            ),
            task_list=tasks,
        )
        submission.generate_jobs()
        return submission

    def submitted(self, d, commands, dead_after=300):
        machine = self.machine(d, dead_after=dead_after)
        sub = self.submission(machine, commands)
        sub.update_submission_state()
        sub.upload_jobs()
        sub.handle_unexpected_submission_state(continue_on_failure=True)
        return machine, sub

    def test_a_given_back_marker_outlives_a_stalled_running_marker(self):
        """Review: a worker frozen (not killed) keeps its running marker; if
        that marker is looked at before given_back/, the job reads as running
        behind a worker that never comes back, and then as a failure.  A job
        that was given back stays given back.
        """
        d = self.shared()
        machine, sub = self.submitted(d, ["exit 0"])
        job = sub.belonging_jobs[0]
        (d / "inbox" / job.job_id).unlink()
        (d / "running" / f"{job.job_id}.w9.0").write_text("whatever\nrun.sh\n")
        (d / "given_back").mkdir()
        (d / "given_back" / job.job_id).write_text("released\n")
        self.assertEqual(machine.check_status(job).name, "terminated")
        self.assertEqual(machine.given_back, {job.job_id: "released"})

    def test_the_whole_give_back_reason_is_kept(self):
        """A stopped pilot's worker writes "pilot stopped: <why>"; only the
        first word of it reached the log.
        """
        d = self.shared()
        machine, sub = self.submitted(d, ["exit 0"])
        job = sub.belonging_jobs[0]
        (d / "inbox" / job.job_id).unlink()
        (d / "given_back").mkdir()
        (d / "given_back" / job.job_id).write_text("pilot stopped: terminated\n")
        self.assertEqual(machine.check_status(job).name, "terminated")
        self.assertEqual(machine.given_back, {job.job_id: "pilot stopped: terminated"})

    def test_a_job_that_stays_missing_is_given_back(self):
        """Review: "found nowhere" became terminated after three quick
        checks whatever the time between them.  Gone now needs both the
        checks and missing_after seconds, and it is a give back (the tasks'
        running is not their fault), not a failure.
        """
        d = self.shared()
        machine, sub = self.submitted(d, ["exit 0"])
        job = sub.belonging_jobs[0]
        machine.missing_after = 0.4
        (d / "inbox" / job.job_id).unlink()  # found nowhere from now on
        self.assertEqual(machine.check_status(job).name, "waiting")
        time.sleep(0.5)  # long enough now, but only the second check
        self.assertEqual(machine.check_status(job).name, "waiting")
        self.assertEqual(machine.check_status(job).name, "terminated")
        self.assertEqual((d / "given_back" / job.job_id).read_text().strip(), "missing")
        self.assertEqual(machine.given_back, {job.job_id: "missing"})
        self.assertTrue((d / "cancel" / job.job_id).exists())

    def test_the_give_back_of_a_vanished_job_rereads_as_given_back(self):
        """A job given back because it vanished reads given_back (not
        missing) from then on, so the pool counts nothing against it.
        """
        d = self.shared()
        machine, sub = self.submitted(d, ["exit 0"])
        job = sub.belonging_jobs[0]
        machine.missing_after = 0.0
        (d / "inbox" / job.job_id).unlink()
        for _ in range(3):
            machine.check_status(job)
        self.assertEqual(machine.check_status(job).name, "terminated")
        machine.given_back.clear()
        self.assertEqual(machine.given_back_ids([job.job_id]), {job.job_id: "missing"})

    def test_job_check_timings_survive_a_rebuilt_machine(self):
        """Review: _beats and _missing start empty on every new machine, so
        with reconnects every few seconds a dead worker's jobs are never
        declared lost.  The timings belong to the shared folder.
        """
        d = self.shared()
        machine_a, sub = self.submitted(d, ["exit 0"], dead_after=2)
        job = sub.belonging_jobs[0]
        os.rename(d / "inbox" / job.job_id, d / "running" / f"{job.job_id}.wz.0")
        beat = d / "workers" / "wz"
        beat.mkdir()
        (beat / "heartbeat").write_text("1 1\n")
        machine_b = self.machine(d, dead_after=2)  # what a reconnect builds
        # a context's commands need a working folder; this one was never
        # bound to a submission, as the manager's control machine
        machine_b.context.remote_root = machine_b.context.temp_remote_root
        self.assertEqual(machine_a.check_status(job).name, "running")
        time.sleep(1.2)
        self.assertEqual(machine_b.check_status(job).name, "running")
        time.sleep(1.0)  # 2.2 s of silence, counted across both machines
        self.assertEqual(machine_b.check_status(job).name, "terminated")
        self.assertEqual(machine_b.given_back, {job.job_id: "lost"})

    def test_giving_a_job_back_names_a_failed_command(self):
        """Review: _give_back threw its return code away; a failed one left
        the job looking given back in memory while the cluster said
        otherwise.
        """
        d = self.shared()
        machine = self.machine(d)

        class Deaf:
            remote_root = str(self.root / "remote")

            def block_call(self, command):
                return 1, None, io.BytesIO(b""), io.BytesIO(b"read-only file system")

        machine.context = Deaf()
        with self.assertRaises(RuntimeError) as ctx:
            machine._give_back("j0b.0123", "lost")
        self.assertIn("j0b.0123", str(ctx.exception))
        self.assertNotIn("j0b.0123", machine.given_back)

    def test_given_back_ids_reads_the_markers_with_one_command(self):
        """The pool learns give-backs from the cluster; this reads the
        markers of the listed ids with one block_call.
        """
        d = self.shared()
        (d / "given_back").mkdir()
        (d / "given_back" / "aaa.111").write_text("released\n")
        machine = self.machine(d)
        machine.context.remote_root = machine.context.temp_remote_root
        calls = []
        real_call = machine.context.block_call

        def counting_call(command):
            calls.append(command)
            return real_call(command)

        machine.context.block_call = counting_call
        found = machine.given_back_ids(["aaa.111", "bbb.222"])
        self.assertEqual(found, {"aaa.111": "released"})
        self.assertEqual(len(calls), 1)
        self.assertEqual(machine.given_back_ids([]), {})
        self.assertEqual(calls and len(calls), 1)  # nothing to read, no command

    def test_every_remote_command_of_the_batch_type_runs_under_sh(self):
        """Review: none of the commands was wrapped in posix_sh, so an
        account with a non-sh login shell (csh) broke every pilot.
        """
        d = self.shared()
        machine = self.machine(d)
        recorded = []

        class Recorder:
            remote_root = str(self.root / "remote")

            def block_call(self, command):
                recorded.append(command)
                return 0, None, io.BytesIO(b"queued"), io.BytesIO(b"")

            def write_file(self, fname, write_str):
                pass

        sub = self.submission(machine, ["exit 0"])
        sub.update_submission_state()
        sub.upload_jobs()
        sub.handle_unexpected_submission_state(continue_on_failure=True)
        job = sub.belonging_jobs[0]
        machine.context = Recorder()
        machine.do_submit(job)
        machine.check_status(job)
        machine._give_back(job.job_id, "lost")
        machine.kill(job)
        self.assertTrue(recorded)
        self.assertTrue(
            all(command.startswith("sh -c ") for command in recorded),
            recorded,
        )
        self.assertTrue(machine._state_command(job.job_id).startswith("sh -c "))
        recorded.clear()
        machine.given_back_ids([job.job_id])
        self.assertTrue(all(command.startswith("sh -c ") for command in recorded))


class TestPoolOnPilotsV3(ManagerTestBase):
    """The pool's side: give-backs across reconnects, and the P10b pool fixes."""

    # ------------------------------------------------------------ helpers
    # (copied from TestPoolOnPilots, see the module docstring)

    def make_tasks(self, count):
        stage = self.root / "stage"
        stage.mkdir(exist_ok=True)
        tasks = []
        for i in range(count):
            name = f"task.{i:03d}"
            (stage / name).mkdir()
            (stage / name / "in.txt").write_text(name + "\n")
            tasks.append(name)
        return stage, tasks

    def counted(self, entry, tag):
        runs = self.root / f"runs_{tag}"
        runs.mkdir(exist_ok=True)
        entry["command"] = (
            f'n=$(cat "{runs}/$(basename "$PWD")" 2>/dev/null || echo 0); '
            f'echo $((n+1)) > "{runs}/$(basename "$PWD")"; '
            'echo "$SLOT_TAG" > slot.txt; echo done > result.out'
        )
        return entry

    def runs(self, tag):
        folder = self.root / f"runs_{tag}"
        return (
            {p.name: int(p.read_text()) for p in folder.iterdir()}
            if folder.exists()
            else {}
        )

    def dispatch(self, stage, tasks, entries, manager, **pool_opts):
        pool = self.pool(entries)
        pool.update(pool_opts)
        return run_stage_on_pool(
            "fp",
            tasks,
            pool,
            stage,
            forward_common_files=[],
            forward_files=["in.txt"],
            backward_files=["result.out", "slot.txt"],
            pilots=manager,
        )

    def released_entry(self, name):
        """A stage with one counted task and an entry whose pilots are
        released: the shared folder drains, and the stub manager says slots
        until a job is taken back (the release lands just after a batch
        started), none while it is released.
        """
        stage, tasks = self.make_tasks(1)
        entry = self.counted(self.entry(name), name)
        d = self.shared(f"{name}_shared")
        (d / "given_back").mkdir()
        (d / "control" / "drain").touch()
        test = self

        class StubManager:
            dead_after = 5

            def __init__(self):
                self.state = {"resumed": False}

            def __contains__(self, other):
                return other == name

            def shared_dir(self, other):
                return str(d)

            def is_released(self, other):
                return not self.state["resumed"]

            def describe(self, other):
                return "released (`dpgen pilots resume` takes it back)"

            def ready_slots(self, other):
                if self.state["resumed"]:
                    return 1
                return 0 if any((d / "given_back").glob("*")) else 1

            def drop(self, other, reason):
                pass

            def restore(self, other):
                pass

        stub = StubManager()

        def resume_later():
            wait_for(lambda: any((d / "given_back").glob("*")))
            time.sleep(0.5)
            (d / "control" / "drain").unlink()
            test.start_worker(d)
            stub.state["resumed"] = True

        return stage, tasks, entry, d, stub, resume_later

    def attempts(self, stage):
        with open(stage / "dispatch_record.json") as fp:
            return json.load(fp)["attempts"]

    # --------------------------------------------------------------- items

    def test_a_released_job_stays_given_back_across_a_reconnect(self):
        """Review: the give-back lived in the memory of one machine object;
        one failed download between the give-back and the judgement builds a
        new machine, and the release is counted against the task and the
        entry.
        """
        stage, tasks, entry, d, stub, resume_later = self.released_entry("rel")
        threading.Thread(target=resume_later, daemon=True).start()
        real = dpdispatcher.Submission.download_jobs
        calls = []

        def flaky(self_, *a, **k):
            calls.append(1)
            if len(calls) == 1:
                raise ConnectionResetError("ssh hiccup")
            return real(self_, *a, **k)

        with mock.patch.object(dpdispatcher.Submission, "download_jobs", flaky):
            stats = self.dispatch(
                stage, tasks, [entry], stub, max_attempts=2, disable_after=5
            )
        self.assertGreaterEqual(len(calls), 1)
        self.assertEqual(stats["rel"]["tasks"], 1)
        self.assertEqual(stats["rel"]["failures"], 0, "release counted")
        self.assertEqual(self.attempts(stage), {})
        self.assertEqual(self.runs("rel"), dict.fromkeys(tasks, 1))

    def test_a_released_job_stays_given_back_across_a_restart(self):
        """Review: the same, with dpgen killed after the poll that saw the
        give-back: the record still has the batch in flight, the restart
        reattaches it, and the release must still count against nobody.
        """
        stage, tasks, entry, d, stub, _ = self.released_entry("rel")

        def killed(self_, *a, **k):
            raise KeyboardInterrupt("dpgen killed")

        with mock.patch.object(_PoolDispatcher, "_finish_batch", killed):
            with self.assertRaises(KeyboardInterrupt):
                self.dispatch(stage, tasks, [entry], stub, max_attempts=2)
        self.assertTrue(any((d / "given_back").glob("*")))
        # resume, then restart dpgen
        (d / "control" / "drain").unlink()
        self.start_worker(d)
        stub.state["resumed"] = True
        stats = self.dispatch(stage, tasks, [entry], stub, max_attempts=2)
        self.assertEqual(stats["rel"]["tasks"], 1)
        self.assertEqual(stats["rel"]["failures"], 0, "release counted")
        self.assertEqual(self.attempts(stage), {})

    def test_an_uncertain_inbox_write_holds_the_batch(self):
        """Review: do_submit counted a failing inbox command as "not
        submitted" although the job may well be in the inbox - the task ran
        twice or was counted.  The batch is held and continued, like any
        submission the queue may have taken.
        """
        stage, tasks = self.make_tasks(1)
        entry = self.counted(self.entry("unc"), "unc")
        d = self.shared("unc_shared")
        (d / "given_back").mkdir()

        class Slots:
            dead_after = 5

            def __contains__(self, other):
                return other == "unc"

            def shared_dir(self, other):
                return str(d)

            def is_released(self, other):
                return False

            def describe(self, other):
                return "1 slot running"

            def ready_slots(self, other):
                return 1

            def drop(self, name, reason):
                pass

            def restore(self, name):
                pass

        self.start_worker(d)  # the task must run exactly once, whenever it lands
        real_load = pool_module.Machine.load_from_dict
        told = {"failed_once": False}

        def load_flaky(machine_dict):
            machine = real_load(machine_dict)
            real_call = machine.context.block_call

            def block_call(command):
                ret, stdin, stdout, stderr = real_call(command)
                if "/inbox/." in command and ret == 0 and not told["failed_once"]:
                    told["failed_once"] = True
                    return 1, stdin, io.BytesIO(b""), stderr
                return ret, stdin, stdout, stderr

            machine.context.block_call = block_call
            return machine

        with mock.patch.object(
            pool_module.Machine, "load_from_dict", staticmethod(load_flaky)
        ):
            stats = self.dispatch(
                stage, tasks, [entry], Slots(), max_attempts=1, disable_after=1
            )
        self.assertTrue(told["failed_once"])
        self.assertEqual(stats["unc"]["tasks"], 1)
        self.assertEqual(self.runs("unc"), dict.fromkeys(tasks, 1))
        self.assertEqual(self.attempts(stage), {})

    def test_a_dropped_pilot_batch_takes_its_jobs_back(self):
        """A pilot entry's lost batch must not leave its jobs queued in the
        inbox: the job ids it recorded are taken back there and then, and
        the warning says so (they are no scheduler ids to cancel).  Driven
        through _give_up_entry, as the run drives it, with the machine None
        as after a failed reconnect: the take back builds its own
        connection (review3 B2; it used to be skipped without a machine).
        """
        stage, tasks = self.make_tasks(1)
        entry = self.counted(self.entry("pk"), "pk")
        d = self.shared("pk_shared")

        class Slots:
            dead_after = 5

            def __init__(self):
                self.dropped = []

            def __contains__(self, other):
                return other == "pk"

            def shared_dir(self, other):
                return str(d)

            def describe(self, other):
                return "1 slot running"

            def ready_slots(self, other):
                return 1

            def drop(self, name, reason):
                self.dropped.append((name, reason))

            def restore(self, name):
                pass

        stub = Slots()
        disp = _PoolDispatcher(
            "fp",
            self.pool([entry]),
            str(stage),
            forward_files=["in.txt"],
            backward_files=["result.out"],
            pilots=stub,
        )
        disp._record = disp._load_record(tasks)
        disp._queue = deque()
        state = disp.entries[0]  # machine None, as after a failed reconnect
        job_id = "c0ffee00cafe0000feedfeed"
        (d / "inbox" / job_id).write_text(f"{stage / tasks[0]}\nrun.sh\n")
        rec = {
            "batch": 0,
            "entry": "pk",
            "tasks": list(tasks),
            "hash": "deadbeef" * 4,
            "job_ids": [job_id],
            "pilot": True,
        }
        disp._record["in_flight"].append(rec)
        # where a restart with this entry in trouble from the start leaves it
        disp._reopen_pending["pk"].append(rec)
        with mock.patch.object(pool_module.dlog, "warning") as warn:
            disp._give_up_entry(state, [], set(), 10.0)
        self.assertFalse((d / "inbox" / job_id).exists())
        self.assertEqual((d / "given_back" / job_id).read_text().strip(), "killed")
        self.assertTrue((d / "cancel" / job_id).exists())
        self.assertEqual(disp._record["in_flight"], [])
        warnings = "\n".join(c[0][0] for c in warn.call_args_list)
        self.assertIn("pilot jobs", warnings)
        self.assertNotIn("cancel them if they are still queued", warnings)
        self.assertEqual(self.attempts(stage), dict.fromkeys(tasks, 1))
        self.assertEqual([name for name, _ in stub.dropped], ["pk"])

    def test_an_unreachable_entry_is_not_retried_for_each_dropped_batch(self):
        """An unreachable entry drops all its batches at once; each take
        back would wait through the connect retries again.  After a failed
        connection the entry is left alone for TAKE_BACK_RETRY_AFTER s.
        Driven through _give_up_entry, as the run drives it (review3 B9):
        the connection is tried once for all the batches, not once per
        batch - the entry is unreachable, its machine is None.
        """
        stage, tasks = self.make_tasks(2)
        entry = self.counted(self.entry("pk"), "pk")
        d = self.shared("pk_shared")

        class Slots:
            dead_after = 5

            def __init__(self):
                self.dropped = []

            def __contains__(self, other):
                return other == "pk"

            def shared_dir(self, other):
                return str(d)

            def drop(self, name, reason):
                self.dropped.append((name, reason))

            def restore(self, name):
                pass

        stub = Slots()
        disp = _PoolDispatcher(
            "fp",
            self.pool([entry]),
            str(stage),
            forward_files=["in.txt"],
            backward_files=["result.out"],
            pilots=stub,
        )
        disp._record = disp._load_record(tasks)
        disp._queue = deque()
        for batch_id, task in enumerate(tasks):
            rec = {
                "batch": batch_id,
                "entry": "pk",
                "tasks": [task],
                "hash": "aa" * 16,
                "job_ids": [f"j{batch_id}.1"],
                "pilot": True,
            }
            # a restart whose entry is in trouble from the start waits
            # with its recorded batches in _reopen_pending
            disp._record["in_flight"].append(rec)
            disp._reopen_pending["pk"].append(rec)
        state = disp.entries[0]
        with (
            mock.patch.object(
                disp, "_load_machine", side_effect=OSError("no route to host")
            ) as load,
            mock.patch.object(pool_module.dlog, "warning"),
        ):
            disp._give_up_entry(state, [], set(), 999.0)
        self.assertEqual(load.call_count, 1)  # not once per batch
        self.assertEqual(disp._record["in_flight"], [])
        self.assertEqual(self.attempts(stage), dict.fromkeys(tasks, 1))
        self.assertEqual([name for name, _ in stub.dropped], ["pk"])

    def test_a_batch_error_never_blames_a_given_back_job(self):
        """The entry's last error comes from a job that really failed: a
        given-back job of the same batch, though terminated too, is not it.
        """
        stage, tasks = self.make_tasks(2)
        entry = self.entry("err")
        del entry["pilot"]
        disp = _PoolDispatcher("fp", self.pool([entry]), str(stage), pilots=None)
        state = disp.entries[0]
        state.machine = disp._load_machine(state)
        batch = _Batch(stage="fp", batch_id=0, entry_index=0, tasks=tuple(tasks))
        submission = disp._build_submission(batch)
        by_task = {
            os.path.normpath(task_obj.task_work_path): job
            for job in submission.belonging_jobs
            for task_obj in job.job_task_list
        }
        texts = {
            os.path.normpath(tasks[0]): "the real failure of task.000",
            os.path.normpath(tasks[1]): "the given-back job's stderr",
        }
        for task, job in by_task.items():
            job.job_state = JobStatus.terminated
            path = stage / (job.job_hash + "_last_err_file")
            path.write_text(texts[task])
        # task.000 failed for real; task.001's job was given back.  The
        # given-back job last in line, as any job order can put it: it is
        # the one a reversed() walk reports.
        given_last = by_task[os.path.normpath(tasks[1])]
        submission.belonging_jobs = [
            job for job in submission.belonging_jobs if job is not given_last
        ] + [given_last]
        message = disp._batch_error(submission, [tasks[0]])
        self.assertIn("the real failure of task.000", message)
        self.assertNotIn("given-back", message)

    def test_an_empty_queue_says_nothing_about_tasks_waiting(self):
        """A restart whose only batch waits for a paused entry has no
        queued tasks: "0 tasks have waited with nothing running" is wrong
        there, and it hides what really waits (the reconnect).
        """
        stage, tasks = self.make_tasks(1)
        entry = self.entry("a")
        del entry["pilot"]
        disp = _PoolDispatcher("fp", self.pool([entry]), str(stage), pilots=None)
        disp._waiting_since = time.time() - 100
        with mock.patch.object(pool_module.dlog, "warning") as warn:
            disp._note_waiting(deque())
        warn.assert_not_called()
        with mock.patch.object(pool_module.dlog, "warning") as warn:
            disp._note_waiting(deque(tasks))
        self.assertIn("waited", warn.call_args[0][0])
