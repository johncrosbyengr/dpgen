"""The pool's restart adopts a job the queue accepted before dpgen stopped.

A kill between the scheduler accepting a job and dpdispatcher writing
<job_hash>_job_id leaves a live job no local or remote file names.  On
reopen, a batch type that can look a job up in its queue
(`find_accepted_job`, as TorqueTolerant does) is asked before the job is
submitted again.  Fakes only: no scheduler, no connection.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

from dpgen.dispatcher.pool import _PoolDispatcher
from dpgen.dispatcher.torque import TorqueTolerant


class _Context:
    def __init__(self, files=None):
        self.files = dict(files or {})

    def check_file_exists(self, name):
        return name in self.files

    def read_file(self, name):
        return self.files[name]


def _pool(machine):
    pool = _PoolDispatcher.__new__(_PoolDispatcher)
    pool.stage = "fp"
    pool.entries = [SimpleNamespace(name="alpha", index=0, machine=machine)]
    return pool


def _batch(*jobs):
    return SimpleNamespace(
        entry_index=0,
        label="b0001",
        submission=SimpleNamespace(belonging_jobs=list(jobs)),
    )


def _job(job_hash, job_id=""):
    return SimpleNamespace(
        job_hash=job_hash, job_id=job_id, script_file_name=f"{job_hash}.sub"
    )


class AdoptFromQueueTest(unittest.TestCase):
    def test_job_in_queue_without_id_file_is_adopted(self):
        finder = mock.Mock(return_value="42.server")
        machine = SimpleNamespace(context=_Context(), find_accepted_job=finder)
        job = _job("h1")
        _pool(machine)._adopt_job_ids(_batch(job))
        finder.assert_called_once_with("h1.sub")
        self.assertEqual(job.job_id, "42.server")

    def test_job_not_in_queue_stays_unsubmitted(self):
        finder = mock.Mock(return_value=None)
        machine = SimpleNamespace(context=_Context(), find_accepted_job=finder)
        job = _job("h1")
        _pool(machine)._adopt_job_ids(_batch(job))
        finder.assert_called_once_with("h1.sub")
        self.assertEqual(job.job_id, "")

    def test_unreadable_queue_raises(self):
        """Not knowing whether the job exists must not lead to a second
        submission: the error reaches _reopen_one, which defers the batch.
        """
        finder = mock.Mock(side_effect=RuntimeError("qselect failed"))
        machine = SimpleNamespace(context=_Context(), find_accepted_job=finder)
        job = _job("h1")
        with self.assertRaises(RuntimeError):
            _pool(machine)._adopt_job_ids(_batch(job))
        self.assertEqual(job.job_id, "")

    def test_id_file_wins_and_queue_is_not_asked(self):
        finder = mock.Mock(return_value="99.server")
        context = _Context({"h1_job_id": "7.server\n"})
        machine = SimpleNamespace(context=context, find_accepted_job=finder)
        job = _job("h1")
        _pool(machine)._adopt_job_ids(_batch(job))
        finder.assert_not_called()
        self.assertEqual(job.job_id, "7.server")

    def test_job_with_id_is_left_alone(self):
        finder = mock.Mock(return_value="99.server")
        machine = SimpleNamespace(context=_Context(), find_accepted_job=finder)
        job = _job("h1", job_id="5.server")
        _pool(machine)._adopt_job_ids(_batch(job))
        finder.assert_not_called()
        self.assertEqual(job.job_id, "5.server")

    def test_each_job_of_a_batch_is_looked_up(self):
        finder = mock.Mock(side_effect=lambda name: {"h1.sub": "1.s"}.get(name))
        machine = SimpleNamespace(context=_Context(), find_accepted_job=finder)
        first, second = _job("h1"), _job("h2")
        _pool(machine)._adopt_job_ids(_batch(first, second))
        self.assertEqual(first.job_id, "1.s")
        self.assertEqual(second.job_id, "")

    def test_batch_type_without_lookup_behaves_as_before(self):
        machine = SimpleNamespace(context=_Context())
        job = _job("h1")
        _pool(machine)._adopt_job_ids(_batch(job))
        self.assertEqual(job.job_id, "")


class TorqueHookTest(unittest.TestCase):
    def test_find_accepted_job_uses_the_queue_lookup(self):
        machine = SimpleNamespace(_find_accepted_job=mock.Mock(return_value="3.s"))
        self.assertEqual(TorqueTolerant.find_accepted_job(machine, "h1.sub"), "3.s")
        machine._find_accepted_job.assert_called_once_with("h1.sub")


if __name__ == "__main__":
    unittest.main()
