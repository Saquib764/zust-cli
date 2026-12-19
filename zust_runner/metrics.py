"""Read TensorBoard event files for runner sync batches."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from zust_runner.config_paths import _path_within_any_anchor, find_config_file
from zust_runner.event_tail import read_records, scalars_from_record

_MAX_TAG_LEN = 200


def _resolve_against(base: Path, raw: str) -> Path:
    path = Path(raw)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _is_within(path: Path, parent: Path) -> bool:
    resolved = path.resolve()
    parent_resolved = parent.resolve()
    return resolved == parent_resolved or parent_resolved in resolved.parents


def candidate_training_log_dirs(
    project_root: Path,
    config_rel: str,
    *,
    repo_root: Path | None = None,
) -> list[Path]:
    """Possible TensorBoard dirs: config-relative, then session_dir-relative."""
    config_file = find_config_file(project_root, config_rel, repo_root=repo_root)
    if config_file is None:
        return []
    raw = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        return []
    train = raw.get("train") or {}
    if not isinstance(train, dict):
        return []
    log_dir_raw = train.get("log_dir")
    if log_dir_raw is None or not str(log_dir_raw).strip():
        return []
    log_dir_text = str(log_dir_raw).strip()
    anchors = [project_root.resolve()]
    if repo_root is not None:
        anchors.append(repo_root.resolve())

    candidates: list[Path] = []
    config_log_dir = _resolve_against(config_file.parent, log_dir_text)
    if _path_within_any_anchor(config_log_dir, anchors):
        candidates.append(config_log_dir)

    session_raw = train.get("session_dir")
    if session_raw is not None and str(session_raw).strip() and not Path(log_dir_text).is_absolute():
        session_dir = _resolve_against(config_file.parent, str(session_raw).strip())
        session_log_dir = (session_dir / Path(log_dir_text)).resolve()
        if (
            session_log_dir not in candidates
            and not _is_within(config_log_dir, session_dir)
            and _path_within_any_anchor(session_log_dir, anchors)
        ):
            candidates.append(session_log_dir)
    return candidates


def resolve_training_log_dir(
    project_root: Path,
    config_rel: str,
    *,
    repo_root: Path | None = None,
) -> Path | None:
    candidates = candidate_training_log_dirs(
        project_root,
        config_rel,
        repo_root=repo_root,
    )
    if not candidates:
        return None
    for candidate in candidates:
        if iter_event_files(candidate):
            return candidate
    # Training often writes TensorBoard under session_dir even when log_dir is "tb".
    if len(candidates) == 2:
        return candidates[1]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return candidates[0]


def event_relpath(log_dir: Path, path: Path) -> str | None:
    try:
        return path.resolve().relative_to(log_dir.resolve()).as_posix()
    except ValueError:
        return None


def iter_event_files(log_dir: Path) -> list[Path]:
    if not log_dir.is_dir():
        return []
    files = [
        path
        for path in log_dir.rglob("events.out.tfevents.*")
        if path.is_file() and event_relpath(log_dir, path) is not None
    ]
    return sorted(files, key=lambda path: event_relpath(log_dir, path) or "")


def read_new_scalars(
    log_dir: Path,
    read_state: dict[str, dict[str, int]],
    attempt: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse records past read_state. Returns queue items and files whose inode changed.

    read_state is the in-memory tail, ahead of the acked cursor until a POST succeeds.
    A torn record leaves the offset unchanged. Missing files stay in read_state.
    """
    if not log_dir.is_dir():
        return [], []
    items: list[dict[str, Any]] = []
    reset: list[str] = []
    for event_file in iter_event_files(log_dir):
        rel = event_relpath(log_dir, event_file)
        if rel is None:
            continue
        try:
            stat = event_file.stat()
        except OSError:
            continue
        entry = read_state.setdefault(rel, {"offset": 0, "dev": stat.st_dev, "ino": stat.st_ino})
        if int(entry.get("dev") or 0) != stat.st_dev or int(entry.get("ino") or 0) != stat.st_ino:
            entry["offset"] = 0
            entry["dev"] = stat.st_dev
            entry["ino"] = stat.st_ino
            reset.append(rel)
        offset = int(entry.get("offset") or 0)
        if stat.st_size < offset:
            entry["offset"] = 0
            offset = 0
            reset.append(rel)
        if stat.st_size <= offset:
            continue
        try:
            records, new_offset = read_records(event_file, offset)
        except OSError:
            continue
        for payload, end in records:
            scalars = scalars_from_record(payload)
            scalars = [point for point in scalars if len(str(point["tag"])) <= _MAX_TAG_LEN]
            if not scalars:
                items.append(_marker(rel, end, stat.st_dev, stat.st_ino))
                continue
            for point in scalars:
                items.append(
                    {
                        **point,
                        "attempt": attempt,
                        "_file": rel,
                        "_offset": end,
                        "_dev": stat.st_dev,
                        "_ino": stat.st_ino,
                    }
                )
        entry["offset"] = new_offset
    return items, reset


def _marker(rel: str, end: int, dev: int, ino: int) -> dict[str, Any]:
    return {"_advance": True, "_file": rel, "_offset": end, "_dev": dev, "_ino": ino}
