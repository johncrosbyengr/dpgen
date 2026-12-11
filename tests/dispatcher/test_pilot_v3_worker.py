"""Tests for the pilot worker script (WORKER_SCRIPT in pilot.py).

What the bash worker itself does: how it ends the jobs it runs when it is
stopped, what it makes of a running marker of its own name that no slot runs,
when a job's result is filed, and what it says about process groups.  The
workers here are started directly with bash, as in `TestWorker`; every one of
them is stopped again in tearDown through the control files.
"""

import subprocess
import time

from dpgen.dispatcher.pilot import WORKER_SCRIPT

from .test_pilot import POLL, PilotTestBase, _alive, wait_for


class TestWorkerGivesJobsBack(PilotTestBase):
    def test_stopping_files_a_cancelled_job_as_143(self):
        """A job dpgen had already asked to stop still has to be filed as
        stopped (143) when its worker is killed while the stop is in flight;
        only a job nobody asked about is given back.
        """
        d = self.shared(poll=3)  # a long round: the worker does not see the cancel
        folder = self.job(d, "long", "sleep 300 & echo $! > child.pid; wait")
        proc = self.start_worker(d)
        self.assertTrue(wait_for(lambda: (folder / "child.pid").exists()))
        (d / "cancel" / "long").touch()
        proc.terminate()
        proc.wait(timeout=10)
        self.assertEqual(self.done(d, "long"), "143")
        self.assertFalse((d / "given_back" / "long").exists())
        self.assertEqual(list((d / "running").iterdir()), [])


class TestWorkerStrayMarkers(PilotTestBase):
    """A `running/<job>.<this worker>.<slot>` marker this worker does not run
    reads "running" for ever: its job's batch never ends.  It shows up after a
    lost reply to the claiming `mv`, or when a predecessor of the same worker
    name died.  Every round the worker settles the markers of its own name
    that no slot runs.
    """

    def run_one_long_job(self, d):
        folder = self.job(d, "busy", "sleep 300 & echo $! > child.pid; wait")
        self.start_worker(d)
        self.assertTrue(wait_for(lambda: (folder / "child.pid").exists()))
        return folder

    def end_long_job(self, d, folder):
        (d / "cancel" / "busy").touch()
        self.assertTrue(wait_for(lambda: self.done(d, "busy") is not None))
        child = int((folder / "child.pid").read_text())
        self.assertTrue(wait_for(lambda: not _alive(child), timeout=5))

    def test_a_stray_marker_is_given_back_every_round(self):
        d = self.shared()
        folder = self.run_one_long_job(d)
        (d / "running" / "ghost-0001.w1.0").write_text("/nowhere\nrun.sh\n")
        t0 = time.time()
        self.assertTrue(wait_for(lambda: (d / "given_back" / "ghost-0001").exists()))
        self.assertLess(time.time() - t0, 3 * POLL + 1.5, "not settled each round")
        self.assertEqual((d / "given_back" / "ghost-0001").read_text().strip(), "lost")
        self.assertIsNone(self.done(d, "ghost-0001"))
        self.assertFalse((d / "running" / "ghost-0001.w1.0").exists())
        # the marker of the job it does run is left alone
        self.assertTrue((d / "running" / "busy.w1.0").exists())
        self.end_long_job(d, folder)

    def test_a_stray_marker_that_left_a_code_is_filed_with_it(self):
        d = self.shared()
        folder = self.run_one_long_job(d)
        (d / "running" / ".code.ghost-0002").write_text("7\n")
        (d / "running" / "ghost-0002.w1.0").write_text("/nowhere\nrun.sh\n")
        self.assertTrue(wait_for(lambda: self.done(d, "ghost-0002") is not None))
        self.assertEqual(self.done(d, "ghost-0002"), "7")
        self.assertFalse((d / "given_back" / "ghost-0002").exists())
        self.assertFalse((d / "running" / "ghost-0002.w1.0").exists())
        self.assertFalse((d / "running" / ".code.ghost-0002").exists())
        self.end_long_job(d, folder)


class TestWorkerFilesResultsAtOnce(PilotTestBase):
    """Review2: a result was filed only once every process of the job's group
    was gone, so one process stuck in the kernel (a GPU or NFS fault, or one
    that ignores TERM) held up a result dpgen could have used.  Filing it is
    now its own step; only the slot waits for the processes.
    """

    stubborn = "bash -c 'trap \"\" TERM; sleep 60' & echo $! > child.pid; exit 0"

    def test_a_finished_result_is_filed_while_a_child_lingers(self):
        d = self.shared(kill_grace=2)
        first = self.job(d, "a_stays", self.stubborn)
        second = self.job(d, "b_next", "date +%s.%N > start")
        started = time.time()
        self.start_worker(d)
        self.assertTrue(wait_for(lambda: self.done(d, "a_stays") is not None))
        child = int((first / "child.pid").read_text())
        self.assertEqual(self.done(d, "a_stays"), "0")
        self.assertTrue(_alive(child), "the result waited for the child")
        self.assertLess(time.time() - started, 2 * POLL + 2, "result not filed at once")
        self.assertFalse((d / "running" / "a_stays.w1.0").exists())
        self.assertFalse((d / "running" / ".code.a_stays").exists())
        # the slot itself keeps waiting: TERM, then KILL after KILL_GRACE
        self.assertTrue(wait_for(lambda: self.done(d, "b_next") is not None))
        self.assertGreaterEqual(
            float((second / "start").read_text()), started + 1.5, "slot freed too early"
        )
        self.assertFalse(_alive(child), "the leftover child was never killed")
        self.assertEqual(list((d / "running").iterdir()), [])

    def test_stopping_after_a_filed_result_keeps_the_result(self):
        d = self.shared(kill_grace=2)
        folder = self.job(d, "a_stays", self.stubborn)
        proc = self.start_worker(d)
        self.assertTrue(wait_for(lambda: self.done(d, "a_stays") is not None))
        child = int((folder / "child.pid").read_text())
        proc.terminate()
        proc.wait(timeout=10)
        self.assertEqual(self.done(d, "a_stays"), "0")
        self.assertFalse((d / "given_back" / "a_stays").exists())
        self.assertEqual(list((d / "running").iterdir()), [])
        self.assertTrue(wait_for(lambda: not _alive(child), timeout=10))


class TestWorkerLog(PilotTestBase):
    def start_worker_logged(self, d, log, worker_id="w1"):
        """`start_worker` with the worker's log in a file, which is what a
        user of a real pilot gets to read in its pilot.log.
        """
        script = self.root / "pilot_worker.sh"
        script.write_text(WORKER_SCRIPT)
        with open(log, "w") as fp:
            proc = subprocess.Popen(
                ["bash", str(script), str(d), worker_id],
                stdout=fp,
                stderr=subprocess.DEVNULL,
            )
        self.workers.append(proc)
        return proc

    def test_the_log_says_which_process_mode_it_runs_in(self):
        """Review2: a stopped job's children can outlive it when the worker
        could not put its jobs in process groups, and nothing said so.
        """
        d = self.shared()
        log = self.root / "worker.log"
        self.start_worker_logged(d, log)
        self.assertTrue(wait_for(lambda: "process groups:" in log.read_text()))
        self.assertIn("process groups: on", log.read_text())
