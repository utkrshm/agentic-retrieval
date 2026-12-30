"""Read the code of any commit straight from git, parsing each version of a file only once.

Git already stores, per commit, the list of its files and the content id (blob) of each. ``units_at`` turns that
list into units, taking the units of every (path, blob) it has met before from a ``UnitStore``. Together with the
vector cache, opening a new commit costs only what that commit changed. Nothing here is keyed by commit, so
nothing goes stale after a rebase, a force-push or a branch switch. No working tree is needed or modified.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path, PurePosixPath

from coderet.chunking import MAX_CHARS, MIN_CHARS, Unit, chunk_source, treesitter, wanted_content, wanted_path

FileVersion = tuple[str, str]  # (repo-relative path, git blob id)


def git(repo: Path, *args: str, stdin: bytes | None = None) -> bytes:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, input=stdin)
    if r.returncode != 0:
        raise RuntimeError(f"git {args[0]} failed: {r.stderr.decode('utf-8', 'replace').strip()}")
    return r.stdout


def resolve(repo: Path, ref: str) -> str:
    """Full commit id of a commit, tag or branch that is present locally, or ValueError."""
    try:
        return git(repo, "rev-parse", "--verify", "--quiet", "--end-of-options", f"{ref}^{{commit}}").decode().strip()
    except RuntimeError:
        raise ValueError(f"no commit, tag or branch named {ref!r}") from None


def is_source(mode: str, path: str) -> bool:
    return mode in ("100644", "100755") and wanted_path(PurePosixPath(path))  # not a symlink or a submodule


def files_at(repo: Path, commit: str) -> list[FileVersion]:
    """The source files of a commit, sorted by path."""
    out = []
    for entry in git(repo, "ls-tree", "-r", "-z", "--full-tree", commit).decode("utf-8", "replace").split("\0")[:-1]:
        meta, path = entry.split("\t", 1)
        mode, _, blob = meta.split()
        if is_source(mode, path):
            out.append((path, blob))
    return sorted(out)


def read_blobs(repo: Path, blobs: Iterable[str]) -> Iterator[bytes]:
    with subprocess.Popen(["git", "-C", str(repo), "cat-file", "--batch"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as p:
        for blob in blobs:
            p.stdin.write(blob.encode() + b"\n")
            p.stdin.flush()
            header = p.stdout.readline().split()  # <id> blob <size>
            if len(header) != 3:
                raise RuntimeError(f"git has no content for blob {blob}")
            data = p.stdout.read(int(header[2]))
            p.stdout.read(1)
            yield data


def chunker_fingerprint() -> str:
    """Changes whenever the chunker could cut the same file differently, so stored units are never stale."""
    h = hashlib.sha256(Path(treesitter.__file__).read_bytes().replace(b"\r\n", b"\n"))
    for package in ("tree-sitter", "tree-sitter-python", "tree-sitter-javascript", "tree-sitter-typescript"):
        h.update(f"|{package}={version(package)}".encode())
    return h.hexdigest()[:12]


class UnitStore:
    """(path, blob) -> units, persisted as JSON lines. A unit repeated across versions of a file is stored once.

    Like VectorCache, every writer appends to a file of its own. One line is one file version:
    ``[path, blob, [[unit key, start line, end line], ...], {unit key: fields of units not stored before}]``.
    """

    def __init__(self, root: Path) -> None:
        self.directory = Path(root) / chunker_fingerprint()
        self._units: dict[str, Unit] = {}
        self._files: dict[FileVersion, list[tuple[str, int, int]]] = {}
        self._unsaved: list[str] = []
        self._writer = uuid.uuid4().hex
        rows = []
        for path in sorted(self.directory.glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").split("\n"):
                try:
                    row = json.loads(line)
                except ValueError:  # the empty end of the file, or a line cut short by a crash
                    continue
                rows.append(row)
                self._units.update((k, Unit(**fields, start_line=0, end_line=0)) for k, fields in row[3].items())
        for path, blob, spans, _ in rows:
            if all(k in self._units for k, _, _ in spans):
                self._files[path, blob] = spans

    def __contains__(self, file: FileVersion) -> bool:
        return file in self._files

    def get(self, file: FileVersion) -> list[Unit]:
        return [replace(self._units[k], start_line=s, end_line=e) for k, s, e in self._files[file]]

    def put(self, file: FileVersion, units: list[Unit]) -> None:
        spans, new = [], {}
        for u in units:
            fields = asdict(u)
            start, end = fields.pop("start_line"), fields.pop("end_line")
            key = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:32]
            if key not in self._units:
                self._units[key] = u
                new[key] = fields
            spans.append((key, start, end))
        self._files[file] = spans
        self._unsaved.append(json.dumps([*file, spans, new]))

    def save(self) -> None:
        """Append the file versions added since the last call."""
        if not self._unsaved:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / f"{self._writer}.jsonl").open("a", encoding="utf-8", newline="\n") as f:
            f.write("".join(line + "\n" for line in self._unsaved))
        self._unsaved.clear()


def parse_files(repo: Path, files: Iterable[FileVersion], store: UnitStore,
                progress: Callable[[int, int], None] | None = None) -> int:
    """Parse the file versions the store does not hold yet; returns how many. ``progress`` may raise to stop."""
    todo = [f for f in dict.fromkeys(files) if f not in store]
    try:
        for i, (file, data) in enumerate(zip(todo, read_blobs(repo, (blob for _, blob in todo)), strict=True)):
            if progress is not None:
                progress(i, len(todo))
            wanted = wanted_content(len(data), data[:4096])
            store.put(file, chunk_source(file[0], data, max_chars=MAX_CHARS, min_chars=MIN_CHARS) if wanted else [])
    finally:
        store.save()
    return len(todo)


def units_at(repo: Path, commit: str, store: UnitStore,
             progress: Callable[[int, int], None] | None = None) -> list[Unit]:
    """The units of a commit, equal to chunking a fresh checkout of it."""
    files = files_at(repo, commit)
    parse_files(repo, files, store, progress)
    return [u for f in files for u in store.get(f)]
