"""Move matching videos into a folder the user picks, and move them back."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MoveResult:
    source: Path
    destination: Path | None
    moved: bool
    detail: str


@dataclass(frozen=True)
class UndoResult:
    moved_from: Path | None
    restored_to: Path | None
    restored: bool
    detail: str


def unique_destination(directory: Path, filename: str) -> Path:
    """Return a path in ``directory`` that will not overwrite an existing file."""
    candidate = directory / filename
    if not candidate.exists():
        return candidate
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    number = 1
    while number <= 10000:
        candidate = directory / f"{stem} ({number}){suffix}"
        if not candidate.exists():
            return candidate
        number += 1
    raise OSError(f"Too many files already named {filename}.")


def move_videos(paths: list[Path], destination: Path) -> list[MoveResult]:
    destination.mkdir(parents=True, exist_ok=True)
    destination_resolved = destination.resolve()
    return [_move_one(path, destination, destination_resolved) for path in paths]


def undo_moves(results: list[MoveResult]) -> list[UndoResult]:
    """Move successful moves back, in reverse order. Output matches the input order."""
    undone: list[UndoResult | None] = [None] * len(results)
    for index in range(len(results) - 1, -1, -1):
        undone[index] = _undo_one(results[index])
    return [item for item in undone if item is not None]


def _move_one(source: Path, destination: Path, destination_resolved: Path) -> MoveResult:
    try:
        if not source.is_file():
            return MoveResult(source, None, False, "The file is no longer there.")
        if source.parent.resolve() == destination_resolved:
            return MoveResult(source, source, False, "Already in that folder.")
        target = unique_destination(destination, source.name)
        if target.resolve() == source.resolve():
            return MoveResult(source, source, False, "Already in that folder.")
        shutil.move(str(source), str(target))
    except OSError as error:
        return MoveResult(source, None, False, str(error))
    if target.name != source.name:
        return MoveResult(source, target, True, f"Moved and renamed to {target.name}.")
    return MoveResult(source, target, True, "Moved.")


def _undo_one(result: MoveResult) -> UndoResult:
    if not result.moved or result.destination is None:
        return UndoResult(result.destination, None, False, "This file was not moved.")
    current = result.destination
    original = result.source
    try:
        if not current.is_file():
            return UndoResult(current, None, False, "The moved file is no longer there.")
        original.parent.mkdir(parents=True, exist_ok=True)
        target = original if not original.exists() else unique_destination(original.parent, original.name)
        shutil.move(str(current), str(target))
    except OSError as error:
        return UndoResult(current, None, False, str(error))
    return UndoResult(current, target, True, "Moved back.")
