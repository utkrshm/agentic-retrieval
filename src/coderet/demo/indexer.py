"""Open a GitHub repository, at one commit or across many, and index it on the CPU with both models.

Commits are fetched without a working tree and read straight from git. File versions already parsed and texts already
embedded are taken from disk, so opening another version costs only what is new in it; a new unit takes roughly
0.2 s (Gemma) plus 0.45 s (jina-code) on a laptop CPU. ``progress`` exposes the current step for a status line.
"""

from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from urllib.parse import quote

from coderet.index import FusionSearcher, HistorySearcher, open_version
from coderet.index.commits import resolve

BATCH = 8
FULL = 2147483647  # git's own "infinite depth"
_GITHUB = re.compile(r"^(?:https?://)?(?:www\.)?github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?/?(?:[#?].*)?$")


class IndexingCancelled(Exception):
    pass


@dataclass(frozen=True)
class Progress:
    stage: str = "idle"  # idle | fetching | indexing | done | error | cancelled
    message: str = ""
    error: str = ""


@dataclass(frozen=True)
class IndexedRepo:
    key: str
    label: str  # owner/name
    commit: str
    units: int
    files: int
    commits: int  # how many commits the search covers
    seconds: float
    searcher: FusionSearcher | HistorySearcher = field(repr=False, compare=False)

    @property
    def github(self) -> str:
        return f"https://github.com/{self.label}"

    def file_url(self, path: str, start: int, end: int, commit: str = "") -> str:
        return f"{self.github}/blob/{commit or self.commit}/{quote(path)}#L{start}-L{end}"


def parse_github_url(text: str) -> tuple[str, str]:
    """(owner, name) of a GitHub repository link, or ValueError."""
    m = _GITHUB.match(text.strip())
    if not m:
        raise ValueError("Paste a GitHub repository link, for example https://github.com/owner/name")
    return m.group(1), m.group(2)


class RepositoryIndexer:
    """One job at a time; ``progress`` can be polled from another thread."""

    remote = "https://github.com/{owner}/{name}.git"

    def __init__(self, gemma_backend, jina_backend, cache_root: Path = Path(".cache/vectors"),
                 repos_dir: Path = Path(".cache/repos"), units_root: Path = Path(".cache/units")) -> None:
        self.gemma_backend, self.jina_backend = gemma_backend, jina_backend
        self.cache_root, self.repos_dir, self.units_root = cache_root, repos_dir, units_root
        self._progress = Progress()
        self._lock = threading.Lock()
        self._cancel = threading.Event()

    @property
    def progress(self) -> Progress:
        with self._lock:
            return self._progress

    def _set(self, **kw) -> None:
        with self._lock:
            self._progress = replace(self._progress, **kw)

    def cancel(self) -> None:
        self._cancel.set()

    def _step(self, step: str, done: int, total: int) -> None:
        if self._cancel.is_set():
            raise IndexingCancelled()
        self._set(stage="indexing", message=f"{step}: {done:,} of {total:,}")

    # ---- fetch -------------------------------------------------------------------------------------
    def _git(self, repo: Path, *args: str, timeout: int = 60) -> str:
        """Run git without ever prompting. The full environment is kept: git has no network on Windows without it."""
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"}
        r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, encoding="utf-8", errors="replace",
                           env=env, timeout=timeout)
        if r.returncode != 0:
            raise RuntimeError((r.stderr.strip().splitlines() or ["git failed"])[-1])
        return r.stdout.strip()

    def _find(self, repo: Path, url: str, ref: str) -> str:
        """Commit id of a branch, tag or commit; branches and tags are looked up on the remote, never locally."""
        names = [f"refs/tags/{ref}^{{}}", f"refs/tags/{ref}", f"refs/heads/{ref}"] if ref else ["HEAD"]
        if not re.fullmatch(r"[0-9a-fA-F]{40}", ref):
            listed = dict(reversed(line.split("\t", 1)) for line in self._git(repo, "ls-remote", url, *names).splitlines())
            for name in names:
                if name in listed:
                    return listed[name]
            if not re.fullmatch(r"[0-9a-fA-F]{7,39}", ref):
                raise ValueError(f"No branch or tag named {ref!r} in this repository." if ref else "This repository is empty.")
        try:
            return resolve(repo, ref)
        except ValueError:
            if len(ref) == 40:
                return ref.lower()
            raise ValueError(f"Commit {ref} is not downloaded yet: paste its full 40-character id.") from None

    def _have(self, repo: Path, commit: str, commits: int) -> bool:
        """Whether the newest ``commits`` commits up to ``commit`` (0: all) are here with none of them cut off."""
        try:
            resolve(repo, commit)
        except ValueError:
            return False
        shallow = repo / ".git" / "shallow"
        if commits == 1 or not shallow.exists():
            return True
        limit = [f"--max-count={commits}"] if commits else []
        return not set(shallow.read_text().split()) & set(self._git(repo, "rev-list", "--date-order", *limit, commit).split())

    def fetch(self, owner: str, name: str, ref: str = "", commits: int = 1) -> tuple[Path, str]:
        """Make sure a version (default: the newest) and the commits before it are on disk; returns (repo, commit id)."""
        repo = self.repos_dir / f"{owner}__{name}"
        url = self.remote.format(owner=owner, name=name)
        if not (repo / ".git").exists():
            repo.mkdir(parents=True, exist_ok=True)
            self._git(repo, "init", "--quiet")
        try:
            commit = self._find(repo, url, ref)
            if not self._have(repo, commit, commits):
                shallow = (repo / ".git" / "shallow").exists()
                if not shallow and self._git(repo, "for-each-ref", "--count=1"):
                    depth = []  # the full history is here already: only what is new will be sent
                else:
                    depth = [f"--depth={FULL if commits == 0 else 1 if commits == 1 else commits + 1}"]
                # the ref keeps the commits from being garbage-collected
                self._git(repo, "fetch", "--quiet", "--no-tags", *depth, url, f"+{commit}:refs/coderet/{commit}", timeout=3600)
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"Could not download the repository (is it public?): {exc}") from None
        return repo, commit

    # ---- index -------------------------------------------------------------------------------------
    def index_commit(self, repo: Path, label: str, commit: str, commits: int, t_start: float) -> IndexedRepo:
        """Index one commit, or every version in the newest ``commits`` up to it (0: all), of a local repository."""
        key = label.lower().replace("/", "__")
        searcher = open_version(repo, commit, self.gemma_backend, self.jina_backend, self.cache_root, self.units_root / key,
                                commits, BATCH, self._step)
        meta = searcher.gemma_index.meta
        covered = len(searcher.history.commits) if isinstance(searcher, HistorySearcher) else 1
        return IndexedRepo(key=f"{key}@{commit}" + ("" if commits == 1 else f"~{commits}"), label=label, commit=commit,
                           units=meta["n_units"], files=meta["n_files"], commits=covered,
                           seconds=time.perf_counter() - t_start, searcher=searcher)

    def index(self, link: str, ref: str = "", commits: int = 1) -> IndexedRepo:
        """Open a GitHub repository; raises IndexingCancelled, ValueError or RuntimeError."""
        self._cancel.clear()
        t_start = time.perf_counter()
        self._set(stage="fetching", message="Downloading the repository", error="")
        try:
            owner, name = parse_github_url(link)
            repo, commit = self.fetch(owner, name, ref.strip(), commits)
            result = self.index_commit(repo, f"{owner}/{name}", commit, commits, t_start)
        except IndexingCancelled:
            self._set(stage="cancelled", message="Cancelled")
            raise
        except Exception as exc:
            self._set(stage="error", message="Could not open the repository", error=str(exc))
            raise
        self._set(stage="done", message="Ready")
        return result
