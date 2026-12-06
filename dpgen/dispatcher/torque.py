"""A more tolerant Torque scheduler class (P6).

dpdispatcher's ``Torque`` class (dpdispatcher/machines/pbs.py) raises on
the first failed ``qstat`` or ``qsub``, so a scheduler that is busy for a
few seconds stops a whole DP-GEN run.  :class:`TorqueTolerant` behaves
exactly like that class - same scripts, same headers, same settings -
except for three points:

* Torque's ``W`` (waiting for its start time), ``T`` (being moved) and
  ``S`` (suspended) job states count as waiting instead of "unknown";
* a failed ``qstat`` that does not say the job is gone is a transient
  scheduler error and is retried;
* a failed ``qsub`` first checks whether the job was accepted after all,
  so a retry never runs the same job twice;
* every job asks for a walltime: ``resources.kwargs.walltime`` when given,
  else the queue's ``resources_max.walltime``, else the server's, else
  ``UNLIMITED_WALLTIME``.  A Torque queue with ``resources_default.walltime``
  set (one hour on some clusters) would otherwise kill longer jobs.  A
  header template that already requests a walltime is left as it is.

Importing this module registers the class with dpdispatcher, which makes
``"batch_type": "TorqueTolerant"`` available in machine.json; dpgen does
that import, so ``import dpgen`` is enough.
"""

import posixpath
import re
import shlex
import time

from dargs import Argument
from dpdispatcher.machines.pbs import Torque
from dpdispatcher.utils.job_status import JobStatus

from dpgen import dlog

# Torque states that mean "the job is queued, just not runnable yet";
# dpdispatcher's parser maps Q and H to waiting but leaves these three
# to "unknown".
_EXTRA_WAITING_STATES = ("W", "T", "S")

# what a job asks for when neither its resources nor its queue or server
# name a walltime limit: in effect no limit, as the lab's own scripts ask
UNLIMITED_WALLTIME = "5000000:00:00"

# Torque's [[HH:]MM:]SS form (seconds alone included), days allowed too
WALLTIME_FORMAT = re.compile(r"^\d+(:\d+){0,3}$")

# a header line that already requests a walltime, alone or among other
# resources (#PBS -l walltime=..., #PBS -l nodes=1:ppn=8,walltime=...)
_WALLTIME_DIRECTIVE = re.compile(r"^#PBS\s+-l\s+.*\bwalltime=", re.MULTILINE)


class SubmitUncertain(RuntimeError):
    """qsub may have queued the job, but no job id is known for it.

    Raised instead of submitting again.  The pool dispatcher (which
    looks for the ``submit_uncertain`` attribute) keeps such a batch and
    its remote folder, and looks for the job again when it continues.
    """

    submit_uncertain = True


class TorqueTolerant(Torque):
    """Behave like dpdispatcher's Torque, but survive scheduler hiccups."""

    # Scheduler calls made for one operation - status checks and
    # submissions alike - including the first, and the pause between two
    # of them in seconds.  Tests set both small; real runs keep the
    # defaults (3 tries, 30 s apart).
    retry_attempts = 3
    retry_pause = 30.0

    @classmethod
    def resources_subfields(cls) -> list:
        """``resources.kwargs.walltime``: the walltime every job asks for."""
        doc_walltime = (
            "Walltime every job of this machine asks for, as Torque writes "
            "it ([[HH:]MM:]SS, e.g. 72:00:00). When it is not given, the "
            "queue's resources_max.walltime is used, else the server's, else "
            f"{UNLIMITED_WALLTIME}; a header template that already requests "
            "a walltime is left as it is."
        )
        return [
            Argument(
                "kwargs",
                dict,
                [Argument("walltime", str, optional=True, doc=doc_walltime)],
                optional=True,
                doc="TorqueTolerant-specific extra arguments.",
            )
        ]

    def gen_script_header(self, job) -> str:
        """Torque's header with a walltime request (see the module doc).

        The line goes right after the header's last ``#PBS`` line, so a
        header template keeps its own order.  A walltime both in the
        resources and in the header template is an error: which one the
        scheduler would honour is not obvious.
        """
        header = super().gen_script_header(job)
        walltime = (job.resources.kwargs or {}).get("walltime")
        if _WALLTIME_DIRECTIVE.search(header):
            if walltime is not None:
                raise ValueError(
                    f"walltime {walltime!r} is set in the resources, but the "
                    "header template requests a walltime too; keep one of them"
                )
            return header
        if walltime is None:
            walltime = self._default_walltime(job.resources.queue_name)
        elif not WALLTIME_FORMAT.match(str(walltime)):
            raise ValueError(
                f"walltime {walltime!r} is not a Torque walltime ([[HH:]MM:]SS)"
            )
        return self._add_directive(header, f"#PBS -l walltime={walltime}")

    @staticmethod
    def _add_directive(header, line):
        """Insert ``line`` after the header's last #PBS line, or after
        its shebang when it has none.
        """
        lines = header.split("\n")
        where = None
        for index, text in enumerate(lines):
            if text.startswith("#PBS"):
                where = index + 1
        if where is None:
            where = next(
                (i + 1 for i, text in enumerate(lines) if text.startswith("#!")), 0
            )
        lines.insert(where, line)
        return "\n".join(lines)

    def _default_walltime(self, queue_name):
        """The longest walltime the job's queue allows, asked once per queue.

        The queue is the resources' queue_name, else the server's
        default_queue.  The queue's resources_max.walltime wins, then the
        server's; with neither, the queue has no limit and the job asks
        for UNLIMITED_WALLTIME.  A failed query raises: without it the
        job would run under the queue's default walltime, which can be
        much shorter than the run.
        """
        cache = self.__dict__.setdefault("_walltime_by_queue", {})
        if queue_name in cache:
            return cache[queue_name]
        server = self._query_fields("qstat -B -f")
        queue = queue_name or server.get("default_queue", "")
        limits = (
            self._query_fields("qstat -Q -f " + shlex.quote(queue)) if queue else {}
        )
        walltime = (
            limits.get("resources_max.walltime")
            or server.get("resources_max.walltime")
            or UNLIMITED_WALLTIME
        )
        dlog.info(
            f"TorqueTolerant: jobs in queue {queue or '(default)'} ask for "
            f"walltime {walltime} (the longest the queue allows; set "
            "resources kwargs walltime to choose another)"
        )
        cache[queue_name] = walltime
        return walltime

    def _query_fields(self, command):
        """``qstat -B/-Q -f`` as {key: value}, retried like a status check."""
        ret, err_str = None, ""
        for attempt in range(self.retry_attempts):
            if attempt:
                time.sleep(self.retry_pause)
            ret, stdin, stdout, stderr = self.context.block_call(command)
            err_str = stderr.read().decode("utf-8")
            if ret == 0:
                return self._parse_qstat_f(stdout.read().decode("utf-8"))
        raise RuntimeError(
            f"could not read the queue's walltime limit with {command}: "
            f"{err_str} return code {ret}; set resources kwargs walltime to "
            "skip this query"
        )

    def check_status(self, job) -> JobStatus:
        """``qstat -l``, retrying transient errors (rule 3).

        A non-zero exit whose error says the job is simply gone
        ("Unknown Job Id", "Job has finished") is answered with the
        finish tag, as in dpdispatcher's class; any other error (cannot
        connect to the server, a timeout) is retried
        ``retry_attempts`` times in all, ``retry_pause`` seconds apart,
        and then raised with the scheduler's error text.
        """
        job_id = str(job.job_id)
        if job_id == "":
            return JobStatus.unsubmitted
        command = "qstat -l " + job_id
        ret = None
        err_str = ""
        for attempt in range(self.retry_attempts):
            if attempt:
                time.sleep(self.retry_pause)
            ret, stdin, stdout, stderr = self.context.block_call(command)
            err_str = stderr.read().decode("utf-8")
            if ret == 0:
                return self._parse_status_output(stdout.read().decode("utf-8"), job)
            if "qstat: Unknown Job Id" in err_str or "Job has finished" in err_str:
                if self.check_finish_tag(job=job):
                    return JobStatus.finished
                return JobStatus.terminated
            dlog.warning(
                f"status command {command} failed, return code {ret}: {err_str}"
                f"{self.retry_attempts - attempt - 1} tries left, "
                f"retrying in {self.retry_pause} s"
            )
        raise RuntimeError(
            f"status command {command} fails to execute. erro info: {err_str} return code {ret}"
        )

    def _parse_status_output(self, output, job) -> JobStatus:
        """Torque's parsing with W, T and S counted as waiting (rule 2).

        Everything else - the states dpdispatcher already maps, the
        unknown letters, the header-only and short-row answers - goes
        to the inherited parser unchanged.
        """
        if self._state_letter(output) in _EXTRA_WAITING_STATES:
            return JobStatus.waiting
        return super()._parse_status_output(output, job)

    @staticmethod
    def _state_letter(output):
        """The state letter of the job row of ``qstat -l`` output, or None.

        The row is the last non-blank line that is not a header, and
        Torque prints the state second to last, before the command.
        """
        status_lines = [line.strip() for line in output.splitlines() if line.strip()]
        if not status_lines or TorqueTolerant._is_status_header(status_lines[-1]):
            return None
        status_fields = status_lines[-1].split()
        if len(status_fields) < 2:
            return None
        return status_fields[-2]

    def do_submit(self, job) -> str:
        """``qsub``, never submitting the same job twice (rule 4).

        dpdispatcher's PBS.do_submit runs `cd <remote_root> && qsub
        <script>` and trusts its exit code and its output.  When either
        says the submission went wrong the job may still have been
        accepted (the server answers after the connection drops); a
        blind retry would then run the job twice.  So every failed try
        first looks for the job in the queue; only when it is not there
        is qsub tried again, ``retry_attempts`` times in all, and then
        the scheduler's error is raised.  The lookup waits
        ``retry_pause`` first, since a job the server just took may not
        be listed yet.  Nothing is submitted again, and
        :class:`SubmitUncertain` is raised, when the lookup itself fails
        or when qsub exited 0 without printing a job id: the job may
        well be queued, so only a later lookup can tell.
        """
        script_file_name = job.script_file_name
        script_str = self.gen_script(job)
        job_id_name = job.job_hash + "_job_id"
        self.context.write_file(fname=script_file_name, write_str=script_str)
        script_run_str = self.gen_script_command(job)
        script_run_file_name = f"{job.script_file_name}.run"
        self.context.write_file(fname=script_run_file_name, write_str=script_run_str)
        script_file_dir = self.context.remote_root
        command = "cd {} && {} {}".format(
            shlex.quote(script_file_dir), "qsub", shlex.quote(script_file_name)
        )
        error = ""
        for attempt in range(self.retry_attempts):
            ret, stdin, stdout, stderr = self.context.block_call(command)
            out_str = stdout.read().decode("utf-8")
            err_str = stderr.read().decode("utf-8")
            job_id = self._job_id_from_output(out_str)
            if ret == 0 and job_id is not None:
                self.context.write_file(job_id_name, job_id)
                return job_id
            if ret == 0:
                error = (
                    f"submit command {command} gave no job id. "
                    f"output: {out_str} return code {ret}"
                )
            else:
                error = (
                    f"submit command {command} fails to execute. "
                    f"erro info: {err_str} return code {ret}"
                )
            # a job the server just accepted can take a moment to be listed
            time.sleep(self.retry_pause)
            try:
                accepted = self._find_accepted_job(script_file_name)
            except Exception as e:
                raise SubmitUncertain(
                    f"{error} checking the queue for the accepted job failed "
                    f"too, not submitting again: {e}"
                ) from e
            if accepted is not None:
                dlog.warning(
                    f"{error} the job was accepted by the queue all along; "
                    f"using its job id {accepted} instead of submitting again"
                )
                self.context.write_file(job_id_name, accepted)
                return accepted
            if ret == 0:
                # qsub said it worked; a job id that got lost in its output
                # does not mean the job is not queued
                raise SubmitUncertain(
                    f"{error} the job is not in the queue yet; not submitting again"
                )
            dlog.warning(
                f"{error} the job is not in the queue, "
                f"{self.retry_attempts - attempt - 1} tries left"
            )
        raise RuntimeError(error)

    def find_accepted_job(self, script_file_name):
        """The id of this job in the queue, or None if it is not there.

        The pool's restart asks this for a job that has no recorded id,
        so a job accepted just before dpgen stopped is adopted instead of
        submitted again.  Raises when the queue cannot be read; see
        :meth:`_find_accepted_job`.
        """
        return self._find_accepted_job(script_file_name)

    def _find_accepted_job(self, script_file_name):
        """The id of this job in the queue, or None if it is not there.

        The commands are the lab's Torque ones: `qselect -u <user>`
        lists the user's job ids and `qstat -f <id>` prints each job's
        attributes.  A job belongs to this submission when its
        init_work_dir - the folder its qsub ran in, which is the
        batch's remote folder - is this machine's remote root, and its
        submit_args - the qsub arguments, ending with the script file
        name - end with this job's script file name.  Torque records
        the folder as the server saw it, so the two are compared as
        paths (see :meth:`_same_folder`) rather than as strings.
        Job_Name is not part of the rule: names are not unique.  An id
        that leaves the queue between the two commands is passed over;
        a failing qselect is raised, because not knowing whether the
        job exists must never lead to a second qsub.
        """
        command = "qselect -u $(whoami)"
        ret, stdin, stdout, stderr = self.context.block_call(command)
        if ret != 0:
            raise RuntimeError(
                f"queue listing command {command} fails to execute. "
                f"erro info: {stderr.read().decode('utf-8')} return code {ret}"
            )
        remote_root = self.context.remote_root
        job_ids = stdout.read().decode("utf-8").split()
        physical_root = self._physical_remote_root()
        for job_id in job_ids:
            ret, stdin, stdout, stderr = self.context.block_call(
                "qstat -f " + str(job_id)
            )
            if ret != 0:
                stderr.read()
                continue
            fields = self._parse_qstat_f(stdout.read().decode("utf-8"))
            if self._same_folder(
                fields.get("init_work_dir", ""), remote_root, physical_root
            ) and fields.get("submit_args", "").endswith(script_file_name):
                return str(job_id)
        return None

    def _physical_remote_root(self):
        """The remote root with its symlinks resolved, or None.

        Asked once per check of the queue, on the remote side: `cd
        <remote_root> && pwd -P`.  When that command fails there is
        nothing to compare against, and the check goes on with the plain
        path comparison; it is not an error and nothing is raised.
        """
        command = f"cd {shlex.quote(self.context.remote_root)} && pwd -P"
        ret, stdin, stdout, stderr = self.context.block_call(command)
        if ret != 0:
            stderr.read()
            return None
        return stdout.read().decode("utf-8").rstrip("\n") or None

    @staticmethod
    def _same_folder(init_work_dir, remote_root, physical_root):
        """Whether a reported init_work_dir is the batch's remote folder.

        Torque stores the folder qsub ran in as the server saw it, so a
        remote root that goes through a symlink (a home or scratch
        folder linking elsewhere) or differs only by a trailing or
        doubled `/` is the same folder.  So both sides are normalized,
        and the physical path of the remote root, when known, counts as
        a match too.
        """
        if not init_work_dir:
            return False
        reported = posixpath.normpath(init_work_dir)
        if reported == posixpath.normpath(remote_root):
            return True
        if physical_root is None:
            return False
        return reported == posixpath.normpath(physical_root)

    @staticmethod
    def _parse_qstat_f(output):
        """Turn ``qstat -f`` output into {key: value} with wrapped values joined.

        Torque wraps a value that exceeds its ~80-column line; the
        continuation line starts with a tab and holds the rest of the
        value, so it is joined to the value of the line before it.
        """
        fields = {}
        key = None
        for line in output.splitlines():
            if line.startswith("\t") and key is not None:
                fields[key] += line[1:]
                continue
            key, sep, value = line.partition("=")
            key = key.strip()
            if not sep:
                key = None
                continue
            fields[key] = value.strip()
        return fields

    @staticmethod
    def _job_id_from_output(output):
        """The job id qsub prints: the first word of its first line, or None."""
        lines = output.splitlines()
        if not lines or not lines[0].split():
            return None
        return lines[0].split()[0]
