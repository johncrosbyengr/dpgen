"""Tests for the pilot worker script, from the third review (packet P11a).

The workers here are started directly with bash, as in `TestWorker`, and
stopped again in tearDown through the control files.  What is covered is
what the third review found in the worker: a second worker of the same id
running next to the first, the give-backs of a shutdown that is KILLed
before it gets to them, a result that was dropped when the write of
`done/<job>` failed, the job's exit code landing in running/ in two steps,
a running marker whose slot name is not a number, and a worker whose
shared folder was removed under it.
"""

import re
import shutil
import signal
import subprocess
import time

from dpgen.dispatcher.pilot import WORKER_SCRIPT

from .test_pilot import POLL, PilotTestBase, _alive, wait_for


def chmod_back(folder, mode=0o755):
    """Undo an `unwritable`: a test that failed mid-way must not leave a
    folder its tearDown cannot remove in the scratch tree.
    """
    try:
        folder.chmod(mode)
    except OSError:
        pass


class WorkerLogBase(PilotTestBase):
    """`start_worker` with the worker's log in a file: stdout and stderr
    together, which is what a user reads in the pilot's own log.
    """

    def start_worker_logged(self, d, log, worker_id="w1"):
        script = self.root / "pilot_worker.sh"
        script.write_text(WORKER_SCRIPT)
        with open(log, "w") as fp:
            proc = subprocess.Popen(
                ["bash", str(script), str(d), worker_id],
                stdout=fp,
                stderr=subprocess.STDOUT,
            )
        self.workers.append(proc)
        return proc


class TestOneWorkerPerId(WorkerLogBase):
    """Review3: the scheduler runs a pilot job again (a Torque rerun, a node
    partition) while its first copy is still alive.  Two live workers of one
    id give back every job the other runs, so a worker whose heartbeat is
    still moving has to stand down before it writes a thing.
    """

    def test_a_second_worker_of_the_same_id_stands_down(self):
        d = self.shared()
        first = self.start_worker(d)
        self.assertTrue(wait_for(lambda: (d / "workers" / "w1" / "heartbeat").exists()))
        log = self.root / "second.log"
        second = self.start_worker_logged(d, log)
        self.assertEqual(second.wait(timeout=5), 0)
        self.assertIn(
            "another worker w1 is alive (its heartbeat changes); this one exits",
            log.read_text(),
        )
        self.assertIsNone(first.poll(), "the worker that was already running died")
        self.assertFalse(
            (d / "workers" / "w1" / "exited").exists(),
            "the second worker wrote its mark over the first one's",
        )
        # the first worker runs what comes next, once: it is the only one
        folder = self.job(
            d, "later", "n=$(cat count 2>/dev/null || echo 0); echo $((n+1)) > count"
        )
        self.assertTrue(wait_for(lambda: self.done(d, "later") is not None))
        time.sleep(3 * POLL)
        self.assertEqual((folder / "count").read_text().strip(), "1")
        self.assertEqual(list((d / "given_back").glob("*")), [])

    def test_a_stale_heartbeat_does_not_keep_a_worker_down(self):
        """The predecessor that left that heartbeat is dead: its file has
        stopped changing, and this worker is the one that runs.
        """
        d = self.shared()
        w = d / "workers" / "w1"
        w.mkdir(parents=True)
        (w / "heartbeat").write_text(f"{int(time.time()) - 3600} 1\n")
        self.job(d, "job", "exit 0")
        self.start_worker(d)
        self.assertTrue(wait_for(lambda: self.done(d, "job") == "0"))


class TestGiveBackBeforeWaiting(WorkerLogBase):
    """Review3: a scheduler that stops a pilot (its walltime, a `qdel`) sends
    SIGKILL a few seconds after the SIGTERM.  The worker used to spend its
    whole KILL_GRACE waiting for the jobs to die before it wrote any
    give-back, so it died with no marker and dpgen only found out much later
    as "lost".
    """

    def test_a_job_that_ignores_TERM_is_given_back_before_the_wait(self):
        d = self.shared(kill_grace=5)
        self.job(d, "stubborn", "trap '' TERM; sleep 60")
        proc = self.start_worker(d)
        self.assertTrue(wait_for(lambda: list((d / "running").glob("stubborn.*"))))
        started = time.time()
        proc.terminate()
        self.assertTrue(
            wait_for(lambda: (d / "given_back" / "stubborn").exists(), timeout=1.5)
        )
        self.assertLess(time.time() - started, 3.5, "the give-back waited for the job")
        self.assertEqual(
            (d / "given_back" / "stubborn").read_text().strip(),
            "pilot stopped: terminated",
        )
        proc.wait(timeout=20)
        self.assertIsNone(
            self.done(d, "stubborn"), "the job was filed as if it had run"
        )
        self.assertEqual(list((d / "running").iterdir()), [])


class TestResultsStayUntilFiled(PilotTestBase):
    """Review3: `file_result`, `finish` and `clean_stray` removed the running
    marker and `running/.code.<job>` even when the write of `done/<job>`
    failed (a full disk, an NFS error).  The job was left in no folder at
    all: dpgen called it "missing" and the result was lost.
    """

    def unwritable(self, folder):
        folder.chmod(0o555)
        self.addCleanup(chmod_back, folder)

    def test_a_result_survives_an_unwritable_done_folder(self):
        d = self.shared()
        self.job(d, "job", "exit 3")
        self.unwritable(d / "done")
        self.start_worker(d)
        self.assertTrue(wait_for(lambda: (d / "running" / ".code.job").exists()))
        for _ in range(3):  # the worker keeps trying, and keeps what it has
            time.sleep(POLL)
            self.assertIsNone(self.done(d, "job"))
            self.assertTrue((d / "running" / ".code.job").exists())
            self.assertTrue((d / "running" / "job.w1.0").exists())
        (d / "done").chmod(0o755)
        self.assertTrue(wait_for(lambda: self.done(d, "job") == "3", timeout=10))
        self.assertEqual(list((d / "running").iterdir()), [])


class TestCodeFileLandsAtOnce(PilotTestBase):
    """Review3: `start` wrote the job's code with `echo > running/.code.<job>`,
    two steps (a truncating open, then the write), and a `result` that read
    the file in between filed a finished job's code as 255.

    On a local file system that window is a microsecond wide and cannot be
    hit on purpose, so the race itself is not reproduced here (the packet
    says so).  What is checked is what the fix has to be -- the code lands in
    running/ by a move, in one step -- and that a finished job leaves no
    temporary file behind, nor does a leftover one look like a job.
    """

    def test_the_code_file_is_moved_into_place(self):
        writes = [
            line.strip()
            for line in WORKER_SCRIPT.splitlines()
            if re.search(r'>\s*"\$D/running/\.code\.', line)
        ]
        self.assertTrue(writes, "the worker writes no exit code anywhere")
        for line in writes:
            self.assertIn(".tmp", line, "the code is written in place: " + line)
            self.assertIn("mv -f", line, "the temporary file is never moved: " + line)

    def test_a_finished_job_leaves_no_temporary_file(self):
        d = self.shared()
        self.job(d, "job", "exit 5")
        self.start_worker(d)
        self.assertTrue(wait_for(lambda: self.done(d, "job") is not None))
        self.assertEqual(self.done(d, "job"), "5")
        self.assertEqual(list((d / "running").glob("*.tmp")), [])
        self.assertEqual(list((d / "running").iterdir()), [])

    def test_a_leftover_code_temporary_file_is_no_job(self):
        d = self.shared()
        (d / "running" / ".code.ghost-0009.tmp").write_text("0\n")
        proc = self.start_worker(d)
        self.job(d, "job", "exit 0")
        self.assertTrue(wait_for(lambda: self.done(d, "job") is not None))
        time.sleep(3 * POLL)
        self.assertIsNone(proc.poll(), "the worker took the temporary file for a job")
        self.assertIsNone(self.done(d, "ghost-0009"))
        self.assertFalse((d / "given_back" / "ghost-0009").exists())


class TestOddMarkerNames(PilotTestBase):
    """Review3: the slot part of a marker name was used as an array subscript
    unchecked.  A name like `x.w1.08` is an arithmetic error, and that ends
    the worker in the middle of a round with no word about it.
    """

    def test_a_marker_with_an_odd_slot_name_is_settled(self):
        d = self.shared(slots=2)
        folder = self.job(d, "busy", "sleep 300 & echo $! > child.pid; wait")
        proc = self.start_worker(d)
        self.assertTrue(wait_for(lambda: (folder / "child.pid").exists()))
        for name in ("ghost-0001.w1.08", "ghost-0002.w1.a.b", "ghost-0003.w1.7"):
            (d / "running" / name).write_text("/nowhere\nrun.sh\n")
        started = time.time()
        for job in ("ghost-0001", "ghost-0002", "ghost-0003"):
            self.assertTrue(
                wait_for(lambda: (d / "given_back" / job).exists()), job + ": not given"
            )
            self.assertEqual((d / "given_back" / job).read_text().strip(), "lost")
        self.assertLess(time.time() - started, 3 * POLL + 5, "not settled each round")
        for name in ("ghost-0001.w1.08", "ghost-0002.w1.a.b", "ghost-0003.w1.7"):
            self.assertFalse((d / "running" / name).exists())
        self.assertIsNone(proc.poll(), "the worker died on an odd marker name")
        self.assertFalse((d / "workers" / "w1" / "exited").exists())
        # and it still works: the second slot takes the next job
        self.job(d, "next", "exit 0")
        self.assertTrue(wait_for(lambda: self.done(d, "next") == "0"))
        (d / "cancel" / "busy").touch()
        self.assertTrue(wait_for(lambda: self.done(d, "busy") is not None))
        child = int((folder / "child.pid").read_text())
        self.assertTrue(wait_for(lambda: not _alive(child), timeout=5))


class TestFolderGoneWritesNothing(WorkerLogBase):
    """Review3: dpgen ends the run and removes the shared folder while a
    worker still runs a job.  The worker's shutdown gave its jobs back --
    and `mkdir -p` of the give-back folder re-created the folder the run had
    just removed, with nothing in it but that marker.  Nobody reads a
    marker of a finished run, so such a worker writes nothing there.
    """

    def test_a_gone_shared_folder_stays_gone(self):
        d = self.shared(kill_grace=1)
        folder = self.job(d, "long", "sleep 300 & echo $! > child.pid; wait")
        log = self.root / "worker.log"
        proc = self.start_worker_logged(d, log)
        self.assertTrue(wait_for(lambda: (folder / "child.pid").exists()))

        def take_away():
            # the worker writes its heartbeat there every round: keep taking
            # the folder until one pass wins
            shutil.rmtree(d, ignore_errors=True)
            return not d.exists()

        self.assertTrue(wait_for(take_away, timeout=5))
        proc.wait(timeout=15)
        self.assertIn("exits: shared folder gone", log.read_text())
        self.assertFalse(d.exists(), "the worker re-created the shared folder")
        child = int((folder / "child.pid").read_text())
        self.assertTrue(wait_for(lambda: not _alive(child), timeout=10))
        self.assertNotIn("No such file or directory", log.read_text())

    def test_a_stop_signal_after_the_folder_went_away_does_not_bring_it_back(self):
        """The pool drops an entry: dpgen cancels its pilots, then removes
        the shared folder at once.  The scheduler's SIGTERM can reach the
        worker after that removal, and the give-back of its running job
        (`mkdir -p` of given_back/) re-created the folder with that one
        marker in it, left on the cluster for good.
        """
        d = self.shared(kill_grace=1)
        folder = self.job(d, "long", "sleep 300 & echo $! > child.pid; wait")
        log = self.root / "worker.log"
        proc = self.start_worker_logged(d, log)
        self.assertTrue(wait_for(lambda: (folder / "child.pid").exists()))

        def take_away():
            shutil.rmtree(d, ignore_errors=True)
            return not d.exists()

        # the signal right after the removal: the worker's trap runs as its
        # current short sleep ends, before its next round looks at the folder
        self.assertTrue(wait_for(take_away, timeout=5, step=0.001))
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=15)
        self.assertFalse(d.exists(), "the worker re-created the shared folder")
        child = int((folder / "child.pid").read_text())
        self.assertTrue(wait_for(lambda: not _alive(child), timeout=10))
