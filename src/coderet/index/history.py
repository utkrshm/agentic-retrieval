"""Search every version of the code in a range of commits at once.

``read_history`` walks the commits and keeps each distinct unit once, with the first and the last commit that hold it.
Units that are versions of the same function are linked into one lineage: a unit that disappears between a commit and its
parent is matched to a unit that appears there, by path and name first, then as moved code. ``HistorySearcher``
ranks lineages instead of units, so near-identical versions of one function take one place in the results instead of ten.
"""

from __future__ import annotations

import re
import time
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache
from itertools import count
from pathlib import Path

import numpy as np

from coderet.chunking import Unit, embed_text
from coderet.config import EMBEDDINGGEMMA, JINA_CODE, fingerprint
from coderet.index.cache import VectorCache
from coderet.index.commits import FileVersion, UnitStore, files_at, git, is_source, parse_files, units_at
from coderet.index.fusion import BETA, GAMMA, POOL, FusionHit, FusionResult, FusionSearcher, blend
from coderet.index.lexical import rrf
from coderet.index.repo_index import RepoIndex
from coderet.index.search import Searcher

SIMILAR = 0.5  # share of words in common from which two units that a name cannot identify are the same code
NEWEST_MARGIN = 0.05  # show the newest version that scores within this of the best one: smaller gaps are noise


@dataclass(frozen=True)
class Commit:
    sha: str
    date: str  # YYYY-MM-DD
    subject: str


@dataclass(frozen=True)
class Version:
    """One version of a unit. Its line numbers are valid at ``commit``."""

    unit: Unit
    commit: str
    first: Commit  # the oldest commit of the history that holds exactly this code
    last: Commit  # the newest one
    current: bool  # still in the newest commit
    score: float


@dataclass
class History:
    commits: list[Commit]  # oldest first, parents before children, parallel branches by date
    units: list[Unit]  # distinct by embedded text
    first: list[int]  # per unit, a position in ``commits``
    last: list[int]
    lineage: list[int]  # versions of the same function share a number
    current: list[bool]


def _changes(repo: Path, edges: list[tuple[str, str]]) -> list[list[tuple[str, str | None, str | None]]]:
    """Per (commit, parent) edge, the source files that differ: (path, blob in parent or None, blob in commit or None)."""
    out: list[list[tuple[str, str | None, str | None]]] = []
    stdin = "".join(f"{c} {p}\n" for c, p in edges).encode()
    raw = git(repo, "diff-tree", "--stdin", "-r", "--raw", "-z", "--no-renames", "--always", stdin=stdin)
    tokens = iter(raw.decode("utf-8", "replace").split("\0")[:-1])
    for token in tokens:
        if not token.startswith(":"):  # the commit id that opens the next edge
            out.append([])
            continue
        path = next(tokens)
        old_mode, new_mode, old, new, _ = token[1:].split()
        old, new = old if is_source(old_mode, path) else None, new if is_source(new_mode, path) else None
        if old != new:
            out[-1].append((path, old, new))
    return out


@lru_cache(maxsize=4096)
def _words(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"\w+", text))


def _similarity(a: Unit, b: Unit) -> float:
    x, y = _words(a.text), _words(b.text)
    return len(x & y) / len(x | y) if x or y else 0.0


def _match(gone: list[int], came: list[int], units: list[Unit]) -> dict[int, int]:
    """Pair units that appeared with the disappeared unit they replace: {came: gone}, each used at most once."""
    pairs: dict[int, int] = {}

    def pair(key: Callable[[Unit], tuple | None], threshold: Callable[[Unit, Unit], float]) -> None:
        used, old = set(pairs.values()), defaultdict(list)
        for g in gone:
            if g not in used:
                old[key(units[g])].append(g)
        options = [(-s, c, g) for c in came if c not in pairs and key(units[c]) is not None
                   for g in old.get(key(units[c]), ())
                   if (s := _similarity(units[g], units[c])) >= threshold(units[g], units[c])]
        for _, c, g in sorted(options):
            if c not in pairs and g not in used:
                pairs[c] = g
                used.add(g)

    # same file and name: the same function however much it changed. Module-level code has no name, and the pieces of a
    # function too large for one unit share theirs, so those must look alike
    pair(lambda u: (u.path, u.kind, u.qualname), lambda g, c: SIMILAR if not c.qualname or (g.group and c.group) else 0.0)
    pair(lambda u: (u.kind, u.ast_hash), lambda g, c: 0.0)  # moved to another file unchanged
    pair(lambda u: (u.kind, u.qualname) if u.qualname else None, lambda g, c: SIMILAR)  # moved and edited
    return pairs


def read_history(repo: Path, head: str, store: UnitStore, max_commits: int | None = None,
                 progress: Callable[[int, int], None] | None = None) -> History:
    """Every distinct unit in ``head`` and the commits before it (the newest ``max_commits``, or all)."""
    limit = [f"--max-count={max_commits}"] if max_commits else []
    log = git(repo, "log", "--date-order", "--reverse", "--no-show-signature", *limit,
              "--format=%H%x00%P%x00%cs%x00%s", head, "--").decode("utf-8", "replace")
    rows = [line.split("\0", 3) for line in log.split("\n") if line]
    commits = [Commit(sha, date, subject) for sha, _, date, subject in rows]
    position = {c.sha: i for i, c in enumerate(commits)}
    # a commit whose parents all lie outside the range is compared with the oldest commit instead: any commit already
    # seen reveals its new units, and the units missing from it really are in the commit it is compared with
    edges = [(i, p) for i, (_, parents, _, _) in enumerate(rows) if i
             for p in [position[s] for s in parents.split() if s in position] or [0]]
    changes = _changes(repo, [(commits[i].sha, commits[p].sha) for i, p in edges])
    oldest, newest = files_at(repo, commits[0].sha), files_at(repo, commits[-1].sha)
    parse_files(repo, [*oldest, *((path, new) for edge in changes for path, _, new in edge if new)], store, progress)

    h = History(commits, [], [], [], [], [])
    by_text: dict[str, int] = {}
    ids: dict[FileVersion, list[int]] = {}
    unnamed: list[int] = []
    lineages = count()

    def load(files: Iterable[FileVersion], commit: int) -> None:
        for file in files:
            if file in ids:
                continue
            ids[file] = []
            for u in store.get(file):
                i = by_text.setdefault(embed_text(u), len(h.units))
                if i == len(h.units):
                    h.units.append(u)
                    h.first.append(commit)
                    h.last.append(commit)
                    h.lineage.append(-1)
                    unnamed.append(i)
                ids[file].append(i)

    def name_new() -> None:
        """Units matched to no earlier version start a lineage of their own."""
        for i in unnamed:
            if h.lineage[i] < 0:
                h.lineage[i] = next(lineages)
        unnamed.clear()

    load(oldest, 0)
    name_new()
    for n, ((commit, parent), changed) in enumerate(zip(edges, changes, strict=True)):
        load(((path, new) for path, _, new in changed if new), commit)
        gone, came = [], []
        for path, old, new in changed:
            after = ids[path, new] if new else []
            gone += dict.fromkeys(ids[path, old] if old else []).keys() - after
            came += dict.fromkeys(i for i in after if h.lineage[i] < 0)
        gone.sort()
        for i in gone:
            h.last[i] = max(h.last[i], parent)
        for c, g in _match(gone, came, h.units).items():
            h.lineage[c] = h.lineage[g]
        if n + 1 == len(edges) or edges[n + 1][0] != commit:  # all parents of this commit are done
            name_new()

    h.current = [False] * len(h.units)
    for file in newest:
        for i, u in zip(ids[file], store.get(file), strict=True):
            if not h.current[i]:
                h.current[i], h.units[i], h.last[i] = True, u, len(commits) - 1
    # branches can turn one unit into two that a merge then keeps: current code must never hide other current code
    taken: set[int] = set()
    for i in np.flatnonzero(h.current).tolist():
        if h.lineage[i] in taken:
            h.lineage[i] = next(lineages)
        taken.add(h.lineage[i])
    return h


class HistorySearcher:
    """The settled search (see ``fusion``) over all versions in a ``History``; ranks functions, not versions.

    With a history of one commit it returns what ``FusionSearcher`` returns for that commit.
    """

    def __init__(self, history: History, gemma_index: RepoIndex, jina_index: RepoIndex, gemma_encoder, jina_encoder,
                 beta: float = BETA, gamma: float = GAMMA, pool: int = POOL, tests: str = "auto") -> None:
        if not len(history.units) == len(gemma_index.units) == len(jina_index.units):
            raise ValueError("the history and both indexes must hold the same units in the same order")
        self.history, self.lineage = history, np.asarray(history.lineage)
        self.gemma_index, self.jina_index = gemma_index, jina_index
        self.gemma_encoder, self.jina_encoder = gemma_encoder, jina_encoder
        self.beta, self.gamma, self.pool = beta, gamma, pool
        self._searcher = Searcher(gemma_index, lexical=True, tests=tests)

    def _lineages(self, unit_ids: np.ndarray, n: int) -> list[int]:
        """The first n distinct lineages of a unit ranking, in rank order."""
        ranked = self.lineage[unit_ids]
        _, first = np.unique(ranked, return_index=True)
        return ranked[np.sort(first)[:n]].tolist()

    def search(self, query: str, k: int = 10, tests: str | None = None) -> FusionResult:
        t0 = time.perf_counter()
        gv = np.asarray(self.gemma_encoder.embed([query], "query"))[0]
        t1 = time.perf_counter()
        lane, n_units, pool = self._searcher, len(self.lineage), max(self.pool, k)
        allowed = lane.allowed(query, tests)
        mask = np.ones(n_units, dtype=bool)
        if allowed is not None:
            mask[:] = False
            mask[allowed] = True
        gate = lane.bm25.has_anchor(query)
        lex = np.where(mask, lane.bm25.scores(query), 0.0) if gate else np.zeros(n_units)
        _, dense = lane.dense(gv, n_units, allowed)
        if gate:
            lexical = np.argsort(-lex)
            top = [i for i, _ in rrf([self._lineages(dense, lane.pool),
                                      self._lineages(lexical[lex[lexical] > 0], lane.pool)], lane.rrf_k)][:pool]
        else:
            top = self._lineages(dense, pool)
        t2 = time.perf_counter()
        jv = np.asarray(self.jina_encoder.embed([query], "query"))[0]
        t3 = time.perf_counter()
        included = lane.includes_tests(query, tests)
        ids = np.flatnonzero(np.isin(self.lineage, top) & mask)
        if not len(ids):
            return FusionResult(query, [], gate, included, 0, {"total": (time.perf_counter() - t0) * 1000})
        gc, jc = self.gemma_index.vectors[ids] @ gv, self.jina_index.vectors[ids] @ jv
        s = blend(jc, gc, lex[ids], self.beta, self.gamma if gate else 0.0)
        members: dict[int, list[int]] = {t: [] for t in top}  # positions in ids, per lineage in pool order
        for pos, i in enumerate(ids):
            members[int(self.lineage[i])].append(pos)
        ranked = sorted(members.values(), key=lambda m: -s[m].max())[:k]
        hits = []
        for r, m in enumerate(ranked, 1):
            m.sort(key=lambda pos: (self.history.last[ids[pos]], self.history.first[ids[pos]]), reverse=True)
            best = float(s[m].max())
            lead = next(pos for pos in m if s[pos] >= best - NEWEST_MARGIN)
            hits.append(FusionHit(r, best, float(jc[lead]), float(gc[lead]), float(lex[ids[lead]]) if gate else None,
                                  self.history.units[ids[lead]], tuple(self._version(ids[pos], s[pos]) for pos in m)))
        t4 = time.perf_counter()
        timings = {"gemma_encode": (t1 - t0) * 1000, "gemma_search": (t2 - t1) * 1000,
                   "jina_encode": (t3 - t2) * 1000, "fuse": (t4 - t3) * 1000, "total": (t4 - t0) * 1000}
        return FusionResult(query, hits, gate, included, len(top), timings)

    def _version(self, i: int, score: float) -> Version:
        h = self.history
        first, last = h.commits[h.first[i]], h.commits[h.last[i]]
        return Version(h.units[i], (last if h.current[i] else first).sha, first, last, h.current[i], float(score))


def open_version(repo: Path, commit: str, gemma_encoder, jina_encoder, vectors_root: Path, units_dir: Path,
                 commits: int = 1, batch: int = 8,
                 progress: Callable[[str, int, int], None] | None = None) -> FusionSearcher | HistorySearcher:
    """Search over one commit (``commits=1``), or over every version in the newest ``commits`` up to it (0: all).

    Only file versions and unit texts never seen before are parsed and embedded. ``progress(step, done, total)`` is
    called along the way and may raise to stop; everything embedded so far is kept.
    """
    def report(step: str) -> Callable[[int, int], None]:
        return lambda done, total: progress(step, done, total) if progress else None

    store = UnitStore(units_dir)
    if commits == 1:
        history, units = None, units_at(repo, commit, store, report("Reading the code"))
    else:
        history = read_history(repo, commit, store, commits or None, report("Reading the history"))
        units = history.units
    if not units:
        raise RuntimeError("No Python, JavaScript or TypeScript code found in this repository.")
    gemma_index, jina_index = (
        RepoIndex.build(repo, encoder, spec, cache=VectorCache(Path(vectors_root) / fingerprint(spec, kind="document", precision="fp32")),
                        batch=batch, log=lambda *_: None, units=units, commit=commit, progress=report(f"Embedding with {name}"))
        for spec, encoder, name in ((EMBEDDINGGEMMA, gemma_encoder, "Gemma"), (JINA_CODE, jina_encoder, "jina-code")))
    if history is None:
        return FusionSearcher(gemma_index, jina_index, gemma_encoder, jina_encoder)
    return HistorySearcher(history, gemma_index, jina_index, gemma_encoder, jina_encoder)
