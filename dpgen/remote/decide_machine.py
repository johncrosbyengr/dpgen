#!/usr/bin/env python

import re

from dpdispatcher import Machine, Resources

from dpgen import dlog
from dpgen.dispatcher.pilot import check_pilot_block
from dpgen.dispatcher.torque import WALLTIME_FORMAT

# Stages for which a stage of machine.json may be given as a pool, i.e. a
# list of two or more machine entries; only `dpgen run` enables them.  In
# every other command, and by default, a pool is a warning and the first
# entry (today's behaviour).
POOL_STAGES = ("fp",)

# Keys of one pool entry: today's stage format plus the pool options.
_ENTRY_BASE_FIELDS = (
    "command",
    "machine",
    "resources",
    "user_forward_files",
    "user_backward_files",
    "group_size",
)
_ENTRY_POOL_FIELDS = ("name", "max_jobs", "accept", "pilot")
_ENTRY_FIELDS = _ENTRY_BASE_FIELDS + _ENTRY_POOL_FIELDS

# Stage-wide dispatch options, from the top-level "dispatch" object of
# machine.json; these are their defaults.  unreachable_timeout (P4b) is
# how long an entry may stay unreachable before the stage gives up on it.
_DISPATCH_DEFAULTS = {
    "max_attempts": 3,
    "disable_after": 2,
    "check_interval": 30,
    "unreachable_timeout": 7200,
    # pilots (entries with a "pilot" block): seconds between two rounds of
    # the pilot manager, and how long pilots wait for a silent dpgen
    # before they free their nodes
    "pilot_heartbeat": 60,
    "pilot_head_timeout": 21600,
}

_ENTRY_NAME_PATTERN = re.compile(r"[A-Za-z0-9_-]+")


def convert_mdata(mdata, task_types=["train", "model_devi", "fp"], pool_stages=()):
    """Convert mdata for DP-GEN main process.
    New convension is like mdata["fp"]["machine"],
    DP-GEN needs mdata["fp_machine"].

    A stage may be given as an object (today's format), as a list with one
    entry (today's format too) or, for the stages in pool_stages, as a list
    of two or more entries: a pool.  A pool is checked at once and stored,
    with its dispatch options, in mdata["dispatch_pools"][task_type]; the
    legacy keys still hold the first entry's values, so code that knows
    nothing about pools keeps working.  A pool given for a stage not in
    pool_stages is a warning and today's behaviour: the first entry only.

    Notice that we deprecate the function which can automatically select one most avalaible machine,
    since this function was only used by Angus, and only supports for Slurm.
    In the future this can be implemented.

    Parameters
    ----------
    mdata : dict
        Machine parameters to be converted.
    task_types : list of string
        Type of tasks, default is ["train", "model_devi", "fp"]
    pool_stages : tuple of string
        Stages that may be given as a pool; `dpgen run` passes POOL_STAGES,
        the other commands leave the default empty tuple.

    Returns
    -------
    dict
        mdata converted
    """
    dispatch_options = _check_dispatch_options(mdata.get("dispatch"), task_types)
    for task_type in task_types:
        if task_type in mdata:
            pool_fields = ()
            if isinstance(mdata[task_type], dict):
                task_data = mdata[task_type]
            elif isinstance(mdata[task_type], (list, tuple)):
                task_data = mdata[task_type][0]
                if len(mdata[task_type]) > 1:
                    if task_type in pool_stages:
                        mdata.setdefault("dispatch_pools", {})[task_type] = _check_pool(
                            task_type,
                            mdata[task_type],
                            dispatch_options.get(task_type, dict(_DISPATCH_DEFAULTS)),
                        )
                        pool_fields = _ENTRY_POOL_FIELDS
                    else:
                        dlog.warning(
                            f"mdata/{task_type}: a pool of {len(mdata[task_type])} "
                            "machines is not supported for this stage yet; "
                            "using the first entry only"
                        )
            else:
                raise TypeError(f"mdata/{task_type} should be dict or list!")
            if pool_stages:
                _check_pilot_placement(task_type, mdata[task_type], pool_stages)
            for key, item in task_data.items():
                if "comments" not in key and key not in pool_fields:
                    mdata[task_type + "_" + key] = item
            group_size = task_data["resources"].get("group_size", 1)
            if group_size == 1:
                group_size = task_data.get("group_size", 1)
            mdata[task_type + "_" + "group_size"] = group_size
    return mdata


def _check_pilot_placement(task_type, stage, pool_stages):
    """Pilots exist only for the entries of a pool of a pooled stage; a
    "pilot" block anywhere else would be silently ignored, so it stops
    `dpgen run` here instead.
    """
    entries = [stage] if isinstance(stage, dict) else list(stage)
    if not any(isinstance(entry, dict) and "pilot" in entry for entry in entries):
        return
    if task_type not in pool_stages:
        raise ValueError(
            f"machine.json stage '{task_type}': a 'pilot' block works only in "
            f"the entries of a pool of stage {', '.join(pool_stages)}"
        )
    if len(entries) < 2:
        raise ValueError(
            f"machine.json stage '{task_type}': a 'pilot' block works only in "
            "a pool, a list of two or more machine entries"
        )


def _check_dispatch_options(dispatch, task_types):
    """Check the top-level "dispatch" object of machine.json.

    Returns {stage: options with defaults filled in}.  Anything bad raises
    ValueError naming the stage and the option.
    """
    if dispatch is None:
        return {}
    if not isinstance(dispatch, dict):
        raise ValueError("machine.json 'dispatch' should be an object!")
    known_stages = set(task_types) | set(POOL_STAGES) | {"train"}
    options = {}
    for stage, stage_options in dispatch.items():
        if _is_comment_key(stage):
            continue
        if stage not in known_stages:
            raise ValueError(
                f"machine.json 'dispatch': unknown stage '{stage}' "
                f"(known stages: {', '.join(sorted(known_stages))})"
            )
        if not isinstance(stage_options, dict):
            raise ValueError(
                f"machine.json 'dispatch' stage '{stage}' should be an object!"
            )
        checked = dict(_DISPATCH_DEFAULTS)
        for name, value in stage_options.items():
            if _is_comment_key(name):
                continue
            if name not in _DISPATCH_DEFAULTS:
                raise ValueError(
                    f"machine.json 'dispatch' stage '{stage}': unknown option "
                    f"'{name}' (known options: {', '.join(_DISPATCH_DEFAULTS)})"
                )
            if not _is_int(value):
                raise ValueError(
                    f"machine.json 'dispatch' stage '{stage}' option '{name}' "
                    f"should be an integer, got {value!r}"
                )
            if value <= 0:
                raise ValueError(
                    f"machine.json 'dispatch' stage '{stage}' option '{name}' "
                    f"should be positive, got {value}"
                )
            checked[name] = value
        # workers give dpgen up after pilot_head_timeout without a change of
        # its heartbeat, which changes once per pilot_heartbeat (plus the
        # time a round takes): leave room for a few slow rounds
        if checked["pilot_head_timeout"] < 5 * checked["pilot_heartbeat"]:
            raise ValueError(
                f"machine.json 'dispatch' stage '{stage}': pilot_head_timeout "
                f"({checked['pilot_head_timeout']}) should be at least 5 times "
                f"pilot_heartbeat ({checked['pilot_heartbeat']})"
            )
        options[stage] = checked
    return options


def _check_pool(stage, entries, stage_options):
    """Check one machine pool and return it with defaults filled in.

    Checking uses only dpdispatcher's dargs schemas: nothing is
    instantiated, so no connection is opened and no file or directory is
    made, local or remote.

    Parameters
    ----------
    stage : str
        Stage name, for error messages.
    entries : list
        The pool entries, as given in machine.json.
    stage_options : dict
        The stage's dispatch options, defaults filled in.

    Returns
    -------
    dict
        {"entries": [...], "max_attempts": ..., "disable_after": ...,
         "check_interval": ..., "unreachable_timeout": ...}; every entry has
         "name", "max_jobs", "accept" and the resolved "group_size" filled in.
    """
    machine_schema = Machine.arginfo()
    resources_schema = Resources.arginfo(detail_kwargs=True)
    names = set()
    checked_entries = []
    for pos, entry in enumerate(entries):
        label = f"entry{pos}"
        if not isinstance(entry, dict):
            raise ValueError(
                f"machine.json stage '{stage}' {label} should be an object!"
            )
        if isinstance(entry.get("name"), str) and entry["name"]:
            label = entry["name"]

        def bad(message):
            return _entry_error(stage, label, message)

        for key in entry:
            if key not in _ENTRY_FIELDS and not _is_comment_key(key):
                raise bad(
                    f"unknown field '{key}' (known fields: {', '.join(_ENTRY_FIELDS)})"
                )
        name = entry.get("name", f"entry{pos}")
        if not isinstance(name, str) or not _ENTRY_NAME_PATTERN.fullmatch(name):
            raise bad(
                "'name' should be a string of letters, digits, '-' or '_', "
                f"got {name!r}"
            )
        if name in names:
            raise bad(f"duplicate entry name '{name}'")
        names.add(name)
        for required in ("command", "machine", "resources"):
            if required not in entry:
                raise bad(f"missing required field '{required}'")
        if not isinstance(entry["command"], str):
            raise bad(f"field 'command' should be a string, got {entry['command']!r}")
        for key in ("machine", "resources"):
            if not isinstance(entry[key], dict):
                raise bad(f"field '{key}' should be an object, got {entry[key]!r}")
        max_jobs = entry.get("max_jobs", 1)
        if not _is_int(max_jobs) or max_jobs < 1:
            raise bad(f"field 'max_jobs' should be an integer >= 1, got {max_jobs!r}")
        accept = entry.get("accept", {})
        if not isinstance(accept, dict):
            raise bad(f"field 'accept' should be an object, got {accept!r}")
        checked_accept = {}
        for key, value in accept.items():
            if _is_comment_key(key):
                continue
            if key == "sys_idx":
                if not isinstance(value, list) or any(
                    not _is_int(item) for item in value
                ):
                    raise bad(
                        "'accept' key 'sys_idx' should be a list of integers, "
                        f"got {value!r}"
                    )
            elif key in ("natoms_min", "natoms_max"):
                if not _is_int(value):
                    raise bad(
                        f"'accept' key '{key}' should be an integer, got {value!r}"
                    )
            else:
                raise bad(
                    f"'accept' key '{key}' is unknown (known keys: sys_idx, "
                    "natoms_min, natoms_max)"
                )
            checked_accept[key] = value
        if (
            _is_int(checked_accept.get("natoms_min"))
            and _is_int(checked_accept.get("natoms_max"))
            and checked_accept["natoms_min"] > checked_accept["natoms_max"]
        ):
            raise bad(
                "'accept' natoms_min "
                f"({checked_accept['natoms_min']}) is larger than natoms_max "
                f"({checked_accept['natoms_max']})"
            )
        if "pilot" in entry:
            try:
                check_pilot_block(entry["pilot"])
            except ValueError as e:
                raise bad(str(e)) from e
        if "group_size" in entry and not _is_int(entry["group_size"]):
            raise bad(
                f"field 'group_size' should be an integer, got {entry['group_size']!r}"
            )
        # machine and resources against dpdispatcher's argument schema, in
        # strict mode: a typo is reported at startup, not hours later.  The
        # resources are checked with the backend keys of this entry's own
        # machine batch_type.  local_root follows make_submission's rule
        # (Dispatcher.py): absent or "./", with the absolute path filled in
        # when the stage runs; the schemas are checked on copies, so the
        # entry keeps its machine exactly as given.
        machine_to_check = entry["machine"]
        if "local_root" in machine_to_check and machine_to_check["local_root"] != "./":
            raise bad(
                "field 'machine' key 'local_root' must be \"./\", got "
                f"{machine_to_check['local_root']!r}"
            )
        machine_to_check = dict(machine_to_check)
        machine_to_check.setdefault("local_root", "./")
        try:
            machine_dict = machine_schema.normalize_value(
                machine_to_check, trim_pattern="_*"
            )
            machine_schema.check_value(machine_dict, strict=True)
        except Exception as e:
            raise bad(f"invalid 'machine' for dpdispatcher: {e}") from e
        resources_dict = dict(entry["resources"])
        # cvasp is dpgen's own resources key (run_fp reads it), not
        # dpdispatcher's: allowed as on a single machine, as a boolean
        if "cvasp" in resources_dict:
            cvasp = resources_dict.pop("cvasp")
            if not isinstance(cvasp, bool):
                raise bad(
                    f"'resources' key 'cvasp' should be true or false, got {cvasp!r}"
                )
        # the walltime every job asks for is a TorqueTolerant setting
        walltime = (resources_dict.get("kwargs") or {}).get("walltime")
        if walltime is not None:
            if machine_dict["batch_type"] != "TorqueTolerant":
                raise bad(
                    "'resources' kwargs 'walltime' is read only by batch_type "
                    f"TorqueTolerant, not {machine_dict['batch_type']!r}"
                )
            if not isinstance(walltime, str) or not WALLTIME_FORMAT.match(walltime):
                raise bad(
                    f"'resources' kwargs 'walltime' should look like 72:00:00 "
                    f"([[HH:]MM:]SS), got {walltime!r}"
                )
        resources_dict["batch_type"] = machine_dict["batch_type"]
        try:
            resources_dict = resources_schema.normalize_value(
                resources_dict, trim_pattern="_*"
            )
            resources_schema.check_value(resources_dict, strict=True)
        except Exception as e:
            raise bad(f"invalid 'resources' for dpdispatcher: {e}") from e
        # the same group_size rule as the legacy keys above
        group_size = entry["resources"].get("group_size", 1)
        if group_size == 1:
            group_size = entry.get("group_size", 1)
        checked_entry = {
            key: value for key, value in entry.items() if not _is_comment_key(key)
        }
        checked_entry.update(
            {
                "name": name,
                "max_jobs": max_jobs,
                "accept": checked_accept,
                "group_size": group_size,
            }
        )
        checked_entries.append(checked_entry)
    return {"entries": checked_entries, **stage_options}


def _entry_error(stage, label, message):
    return ValueError(f"machine.json stage '{stage}' entry '{label}': {message}")


def _is_comment_key(key):
    """A key of the pool format that only annotates: upstream DP-GEN skips
    stage keys containing "comments", dpdispatcher skips keys starting with
    "_" (for example "_comment").
    """
    return isinstance(key, str) and (key.startswith("_") or "comments" in key)


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)
