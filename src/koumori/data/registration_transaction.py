"""Project-contained, recoverable publication of a registered source pair and its manifest."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .media import sha256_file


def contained_path(project: Path, path: Path) -> Path:
    """Reject paths outside the project and any existing symlink along an output path."""
    path = path.absolute()
    if not path.is_relative_to(project) or ".." in path.relative_to(project).parts:
        raise ValueError(f"Registration output must stay inside the project: {path}")
    current = project
    for part in path.relative_to(project).parts:
        current /= part
        if current.is_symlink():
            raise ValueError(f"Registration output must not traverse a symlink: {current}")
    return path


def _signature(path: Path) -> str | None:
    if not path.exists():
        return None
    if not path.is_file():
        raise ValueError(f"Registration output is not a regular file: {path}")
    return sha256_file(path)


def _sync_file(path: Path) -> None:
    with path.open("rb") as stream:
        os.fsync(stream.fileno())


def _read_journal(project: Path, directory: Path) -> dict:
    journal = json.loads((directory / "journal.json").read_text(encoding="utf-8"))
    if journal.get("schema_version") != 1 or not journal.get("operations"):
        raise ValueError(f"Invalid registration recovery journal: {directory}")
    for operation in journal["operations"]:
        contained_path(project, project / operation["destination"])
        for field in ("new", "before"):
            if operation[field] is not None:
                contained_path(directory, directory / operation[field])
        for field in ("new_sha256", "before_sha256"):
            digest = operation[field]
            if digest is not None and (len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)):
                raise ValueError(f"Invalid registration journal hash: {directory}")
    if journal["manifest"] != journal["operations"][-1]["destination"]:
        raise ValueError(f"Registration manifest must be published last: {directory}")
    for value in journal["created_directories"]:
        contained_path(project, project / value)
    return journal


def _rollback(project: Path, directory: Path, journal: dict) -> None:
    for operation in reversed(journal["operations"]):
        destination = contained_path(project, project / operation["destination"])
        actual = _signature(destination)
        if actual == operation["before_sha256"]:
            continue
        if actual not in (None, operation["new_sha256"]):
            raise ValueError(f"Registration recovery found unrelated changes; evidence retained: {destination}")
        if operation["before"] is None:
            destination.unlink(missing_ok=True)
        else:
            backup = directory / operation["before"]
            if _signature(backup) != operation["before_sha256"]:
                raise ValueError(f"Registration recovery backup is corrupt: {backup}")
            temporary = directory / "restore.partial"
            shutil.copyfile(backup, temporary)
            os.replace(temporary, destination)
            os.utime(destination, ns=(operation["before_atime_ns"], operation["before_mtime_ns"]))
    for value in sorted(journal["created_directories"], key=lambda value: len(Path(value).parts), reverse=True):
        path = contained_path(project, project / value)
        if path.exists() and not any(path.iterdir()):
            path.rmdir()


def recover_transactions(project: Path, root: Path) -> None:
    """Finish committed publications or roll back interrupted ones while holding the registration lock."""
    for directory in sorted(root.glob("transaction-*")):
        contained_path(project, directory)
        if not directory.is_dir():
            raise ValueError(f"Invalid registration transaction: {directory}")
        if not (directory / "journal.json").exists():
            shutil.rmtree(directory)
            continue
        journal = _read_journal(project, directory)
        manifest = journal["operations"][-1]
        actual = _signature(project / journal["manifest"])
        if actual == manifest["new_sha256"]:
            for operation in journal["operations"]:
                if _signature(project / operation["destination"]) != operation["new_sha256"]:
                    raise ValueError(f"Committed registration files changed; recovery evidence retained: {directory}")
        elif actual == manifest["before_sha256"]:
            _rollback(project, directory, journal)
        else:
            raise ValueError(f"Registration manifest changed during recovery; evidence retained: {directory}")
        shutil.rmtree(directory)


@contextmanager
def registration_lock(project: Path):
    """Serialize registrations across Windows and Unix, and recover any interrupted publication."""
    root = contained_path(project, project / "data/.sample-register")
    root.mkdir(parents=True, exist_ok=True)
    path = contained_path(project, root / "registration.lock")
    with path.open("a+b") as stream:
        if path.stat().st_size == 0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError("Another sample registration is running for this project") from error
        try:
            recover_transactions(project, root)
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def publish_files(project: Path, files: list[tuple[Path, bytes | Path, str]], *,
                  manifest_path: Path, expected_old: dict[Path, str | None]) -> None:
    """Publish staged files with the manifest as commit point, retaining crash-recovery evidence on failure."""
    if not files or files[-1][0] != manifest_path or len({path for path, _, _ in files}) != len(files):
        raise ValueError("Registration needs unique outputs and the manifest as the final output")
    root = contained_path(project, project / "data/.sample-register")
    directory = Path(tempfile.mkdtemp(prefix="transaction-", dir=root))
    prepared = False
    try:
        operations, created = [], set()
        for index, (destination, content, digest) in enumerate(files):
            contained_path(project, destination)
            if _signature(destination) != expected_old[destination]:
                raise ValueError(f"Registration output changed before publication: {destination}")
            new = directory / f"new/{index}"
            new.parent.mkdir(exist_ok=True)
            if isinstance(content, Path):
                shutil.copyfile(content, new)
            else:
                new.write_bytes(content)
            if sha256_file(new) != digest:
                raise ValueError(f"Registration input changed while being copied: {destination}")
            _sync_file(new)
            before = None
            stat = destination.stat() if destination.exists() else None
            if stat is not None:
                before = directory / f"before/{index}"
                before.parent.mkdir(exist_ok=True)
                shutil.copyfile(destination, before)
                if sha256_file(before) != expected_old[destination]:
                    raise ValueError(f"Registration output changed while being archived: {destination}")
                _sync_file(before)
            parent = destination.parent
            while not parent.exists():
                created.add(parent.relative_to(project).as_posix())
                parent = parent.parent
            operations.append({
                "destination": destination.relative_to(project).as_posix(), "new": new.relative_to(directory).as_posix(),
                "new_sha256": digest, "before": before.relative_to(directory).as_posix() if before else None,
                "before_sha256": expected_old[destination], "before_mtime_ns": stat.st_mtime_ns if stat else None,
                "before_atime_ns": stat.st_atime_ns if stat else None,
            })
        journal = {"schema_version": 1, "manifest": manifest_path.relative_to(project).as_posix(),
                   "operations": operations, "created_directories": sorted(created)}
        journal_path = directory / "journal.json"
        journal_path.write_text(json.dumps(journal, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _sync_file(journal_path)
        prepared = True
        for operation in operations:
            destination = contained_path(project, project / operation["destination"])
            if _signature(destination) != operation["before_sha256"]:
                raise ValueError(f"Registration output changed during publication: {destination}")
            if operation["new_sha256"] == operation["before_sha256"]:
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(directory / operation["new"], destination)
    except BaseException:
        if prepared:
            journal = _read_journal(project, directory)
            # A successfully replaced manifest is the durable commit point, even if cleanup was interrupted.
            if _signature(manifest_path) != journal["operations"][-1]["new_sha256"]:
                _rollback(project, directory, journal)
                shutil.rmtree(directory)
        else:
            shutil.rmtree(directory)
        raise
    else:
        shutil.rmtree(directory)
