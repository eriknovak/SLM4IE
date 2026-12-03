"""Report where the corpus on disk stands.

`status` judges every unit — current, stale with the reason, or missing — from
sentinels, the extracted files' recorded hashes and the lock file, without
running a stage or reading shards. It also lists orphaned units: built units
of datasets the selection does not keep (see `orphaned_units`).
"""

from dataclasses import dataclass, replace
from typing import Any

from slm4ie.data.curate.config import CurateConfig
from slm4ie.data.curate.lineage import (
    NOT_BUILT,
    SELECTION,
    Sentinel,
    corpus_has_input,
    corpus_inputs,
    corpus_reason,
    has_input,
    lock_entry,
    pass_through_label,
    read_sentinel,
    scoped_reason,
    selection_entry,
)
from slm4ie.data.curate.stages import SCOPED_STAGES, STAGE_NAMES, is_scoped
from slm4ie.data.download.config import SELECTED
from slm4ie.utils.versioning import read_lock

# ===============================
# Defaults
# ===============================

#: Status reason for a unit whose sentinel disagrees with the committed lock file.
LOCK_DIFFERS = "differs from lock"

#: Status reason for a built unit whose input is gone; a run leaves it as it is.
NO_INPUT = "no input; output kept"

#: State of a built unit whose dataset the selection does not keep.
ORPHANED = "orphaned"

#: Reason for an orphaned unit whose dataset `extract.yaml` does not declare.
NOT_DECLARED = "not declared in extract.yaml"

# ===============================
# Unit status
# ===============================


@dataclass(frozen=True)
class UnitStatus:
    """Whether one unit is current, as `status` reports it.

    Attributes:
        stage: Stage name.
        dataset: Dataset key, or `None` for a corpus stage.
        state: `current`, `stale` (a run would rebuild it), `missing`
            (nothing to build it from) or `orphaned` (its dataset is not
            selected).
        reason: Why the unit is stale, else `None`; a pass-through unit
            carries `pass-through` here, alone when current; an orphaned
            unit carries its dataset's selection status.
    """

    stage: str
    dataset: str | None
    state: str
    reason: str | None = None


def _unit_status(
    stage: str,
    dataset: str | None,
    sentinel: Sentinel | None,
    reason: str | None,
    buildable: bool,
    locked: dict[str, Any] | None,
    lock_exists: bool,
) -> UnitStatus:
    """Classify one unit from its sentinel, stale reason and lock entry.

    Args:
        stage: Stage name.
        dataset: Dataset key, or `None` for a corpus stage.
        sentinel: The unit's sentinel, or `None`.
        reason: The unit's stale reason, or `None` when current.
        buildable: Whether there is input to build the unit from.
        locked: The unit's lock-file entry, or `None`.
        lock_exists: Whether a lock file exists at all.

    Returns:
        The unit's `UnitStatus`.
    """
    # classify the unit
    if not buildable:
        return UnitStatus(stage, dataset, "missing", NO_INPUT if sentinel is not None else None)
    if sentinel is None:
        return UnitStatus(stage, dataset, "stale", NOT_BUILT)
    if reason is None and lock_exists and locked != lock_entry(sentinel):
        reason = LOCK_DIFFERS
    return UnitStatus(stage, dataset, "stale" if reason else "current", reason)


def orphaned_units(setup: CurateConfig) -> list[UnitStatus]:
    """Find every built unit of a scoped stage whose dataset the selection does not keep.

    A unit counts when its folder holds a sentinel and its dataset is outside
    the roster. Its reason is the dataset's selection status as `status`
    prints it (`skipped: contained in siparl`, `skipped: disabled`, ...).

    Args:
        setup: The loaded setup.

    Returns:
        One `orphaned` `UnitStatus` per such unit, in pipeline order, then by dataset.
    """
    # find built units outside the roster
    selected = set(setup.roster)
    orphans: list[UnitStatus] = []
    for stage in SCOPED_STAGES:
        folder = setup.paths.stage_dir(stage)
        if not folder.is_dir():
            continue
        for unit in sorted(folder.iterdir()):
            key = unit.name
            if not unit.is_dir() or key in selected or key.startswith((".", "_")) or read_sentinel(unit) is None:
                continue
            state = setup.selection.status.get(key)
            reason = state if state is not None and state != SELECTED else NOT_DECLARED
            orphans.append(UnitStatus(stage, key, ORPHANED, reason))
    return orphans


def selection_report(setup: CurateConfig) -> list[str]:
    """Render the resolved pretraining selection as `status` and `run` print it.

    Args:
        setup: The loaded setup.

    Returns:
        One line per catalog entry (`selected` or `skipped: <reason>`), one
        warning per selected overlapping pair, and, when the selection the
        lock file recorded differs, a line naming every key whose status moved.
    """
    # compare the selection to the lock file
    lines = setup.selection.report()
    locked = read_lock(setup.lock_path).get(SELECTION)
    if locked is None:
        return lines
    current = selection_entry(setup.selection)
    was = set(locked.get("selected") or [])
    now = set(current["selected"])
    # name every key whose status moved
    moved = [f"{key} now selected" for key in current["selected"] if key not in was]
    moved += [
        f"{key} now skipped ({current['skipped'][key]})" for key in sorted(was - now) if key in current["skipped"]
    ]
    moved += [f"{key} no longer declared" for key in sorted(was - now) if key not in current["skipped"]]
    if moved:
        lines.append(f"selection differs from lock: {'; '.join(moved)}")
    return lines


def status(setup: CurateConfig) -> list[UnitStatus]:
    """Report every unit as current, stale (with the reason) or missing, then the orphaned ones.

    Read-only: no stage runs and no data is written. Only `convert` may read
    data, to rehash an extracted file whose size or mtime moved since its
    sentinel was written.

    Args:
        setup: The loaded curation config.

    Returns:
        One `UnitStatus` per roster unit, in pipeline order, followed by
        the orphaned units (see `orphaned_units`).
    """
    # read the lock file
    lock = read_lock(setup.lock_path)
    lock_exists = setup.lock_path.is_file()
    paths = setup.paths

    # judge every roster unit in pipeline order
    results: list[UnitStatus] = []
    for stage in STAGE_NAMES:
        if is_scoped(stage):
            for key in setup.roster:
                sentinel = read_sentinel(paths.stage_dir(stage) / key)
                buildable = has_input(paths, stage, key)
                reason = scoped_reason(setup, stage, key)[0] if sentinel is not None else None
                locked = (lock.get(stage) or {}).get(key)
                unit = _unit_status(stage, key, sentinel, reason, buildable, locked, lock_exists)
                if setup.passes_through(stage, key) and unit.state != "missing":
                    unit = replace(unit, reason=pass_through_label(unit.reason))
                results.append(unit)
        else:
            sentinel = read_sentinel(paths.stage_dir(stage))
            reason = corpus_reason(setup, stage, corpus_inputs(setup, stage))[0] if sentinel is not None else None
            buildable = corpus_has_input(setup, stage)
            results.append(_unit_status(stage, None, sentinel, reason, buildable, lock.get(stage), lock_exists))
    return results + orphaned_units(setup)
