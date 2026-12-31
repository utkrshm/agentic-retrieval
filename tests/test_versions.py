"""Version search: reading commits, history, lineages, caches and fetching (real git repositories, fake encoders)."""

from __future__ import annotations

import os
import shutil
import subprocess
import zlib
from copy import copy
from pathlib import Path

import numpy as np
import pytest

from coderet.chunking import MIN_CHARS, Unit, chunk_file, embed_text, iter_source_files
from coderet.config import JINA_CODE
from coderet.demo import IndexingCancelled, RepositoryIndexer
from coderet.demo.engine import MAX_OPEN, Engine, to_card
from coderet.index import FusionSearcher, HistorySearcher, RepoIndex, VectorCache, open_version, read_history
from coderet.index.commits import UnitStore, resolve, units_at
from test_fusion import SaltedHashing


class Git:
    """A repository built commit by commit; identity and dates are fixed so nothing depends on the machine."""

    def __init__(self, path: Path) -> None:
        self.path, self.n = path, 0
        path.mkdir()
        self("init", "-q", "-b", "main")
        self("config", "core.autocrlf", "false")

    def __call__(self, *args: str) -> str:
        self.n += 1
        stamp = f"2026-01-01T{self.n // 3600:02}:{self.n // 60 % 60:02}:{self.n % 60:02}Z"
        env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t",
               "GIT_COMMITTER_EMAIL": "t@example.com", "GIT_AUTHOR_DATE": stamp, "GIT_COMMITTER_DATE": stamp}
        return subprocess.run(["git", "-C", str(self.path), *args], check=True, capture_output=True, encoding="utf-8",
                              env=env).stdout.strip()

    def commit(self, message: str, files: dict[str, str | None]) -> str:
        """Write (or, for None, delete) files and commit them."""
        for name, text in files.items():
            f = self.path / name
            if text is None:
                f.unlink()
            else:
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(text.encode())
        self("add", "-A")
        self("commit", "-q", "-m", message)
        return self("rev-parse", "HEAD")


UPLOAD = "function uploadFile(file, attempts) {{\n  for (let i = 0; i < {n}; i++) {{ if (sendChunk(file)) return true; }}\n  return false;\n}}\n"
MAIL = "function sendMail(to, subject) {\n  return smtpClient.deliver(to, subject);\n}\n"
CACHE = "def evict_oldest_entry(cache, limit):\n    while len(cache) > limit:\n        cache.popitem(last=False)\n"


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> Git:
    """Edits, line shifts, a move, a deletion, a revert, two merges (one with a hand-made result) and files to ignore."""
    g = Git(tmp_path_factory.mktemp("template") / "project")
    g.commit("first", {"src/upload.js": UPLOAD.format(n=3), "src/mail.js": MAIL, "types.d.ts": "declare function f(): void;\n",
                       "dist/out.js": "function built() {}\n", "README.md": "hello", "src/w\u00edde.js": "function wide() { return 'caf\u00e9'; }\n"})
    g.commit("more attempts", {"src/upload.js": UPLOAD.format(n=5)})
    g.commit("shift lines", {"src/upload.js": "// a licence header\n// on two lines\n\n" + UPLOAD.format(n=5)})
    g("checkout", "-q", "-b", "feature")
    g.commit("feature: cache", {"lib/cache.py": CACHE})
    g.commit("feature: mail", {"src/mail.js": MAIL.replace("deliver", "queue")})
    g("checkout", "-q", "main")
    g.commit("main: seven", {"src/upload.js": UPLOAD.format(n=7)})
    g("merge", "-q", "--no-ff", "-m", "merge feature", "feature")
    g.commit("move mail", {"src/mail.js": None, "src/net/mailer.js": MAIL.replace("deliver", "queue")})
    g("checkout", "-q", "-b", "fix")
    g.commit("fix: nine", {"src/upload.js": UPLOAD.format(n=9)})
    g("checkout", "-q", "main")
    g.commit("main: eight", {"src/upload.js": UPLOAD.format(n=8)})
    g("merge", "-q", "-s", "ours", "--no-ff", "--no-commit", "fix")
    g.commit("merge fix by hand", {"src/upload.js": UPLOAD.format(n=89)})
    g.commit("delete cache", {"lib/cache.py": None})
    g.commit("back to five", {"src/upload.js": UPLOAD.format(n=5)})
    return g


@pytest.fixture()
def repo(template: Git, tmp_path: Path) -> Git:
    g = copy(template)
    g.path = tmp_path / "project"
    shutil.copytree(template.path, g.path)
    return g


@pytest.fixture(scope="module")
def by_commit(template: Git, tmp_path_factory: pytest.TempPathFactory) -> dict[str, list[Unit]]:
    """Every commit read on its own, oldest first: the reference the history walk is checked against."""
    store = UnitStore(tmp_path_factory.mktemp("reference"))
    return {sha: units_at(template.path, sha, store) for sha in commits_of(template)}


def commits_of(g: Git) -> list[str]:
    return g("rev-list", "--date-order", "--reverse", "HEAD").split()


def quiet(*_: object) -> None:
    pass


class Distinct(SaltedHashing):
    """No two texts tie: every vector is moved a little by a hash of its exact text."""

    def embed(self, texts: list[str], role: str) -> np.ndarray:
        noise = np.stack([np.random.default_rng(zlib.crc32((self.salt + t).encode())).normal(size=self.dim) for t in texts])
        out = super().embed(texts, role) + 0.02 * noise
        return (out / np.linalg.norm(out, axis=1, keepdims=True)).astype("float32")


class Counting(SaltedHashing):
    def __init__(self, dim: int, salt: str) -> None:
        super().__init__(dim, salt)
        self.documents: list[str] = []

    def embed(self, texts: list[str], role: str) -> np.ndarray:
        if role == "document":
            self.documents += texts
        return super().embed(texts, role)


# ---- reading commits ----------------------------------------------------------------------------
def test_every_commit_reads_the_same_as_a_fresh_checkout(repo: Git, tmp_path: Path):
    store = UnitStore(tmp_path / "units")
    for sha in commits_of(repo):
        fresh = tmp_path / "fresh" / sha
        repo("worktree", "add", "-q", "--detach", str(fresh), sha)
        expected = [u for p in iter_source_files(fresh) for u in chunk_file(p, fresh, min_chars=MIN_CHARS)[0]]
        assert sorted(units_at(repo.path, sha, store), key=repr) == sorted(expected, key=repr)
        assert expected and not any(u.path.startswith(("dist/", "types")) for u in expected)
    # and the same again from what was saved on disk
    again = UnitStore(tmp_path / "units")
    assert units_at(repo.path, "HEAD", again) == units_at(repo.path, "HEAD", store)


def test_the_working_tree_is_not_used(repo: Git, tmp_path: Path):
    before = units_at(repo.path, "HEAD", UnitStore(tmp_path / "a"))
    (repo.path / "src" / "upload.js").write_text("function uncommitted() {}\n")
    assert units_at(repo.path, "HEAD", UnitStore(tmp_path / "b")) == before


def test_resolve_takes_names_and_rejects_everything_else(repo: Git):
    head = repo("rev-parse", "HEAD")
    repo("tag", "-a", "v1", "-m", "v1")
    assert resolve(repo.path, "main") == resolve(repo.path, "v1") == resolve(repo.path, head[:10]) == head
    for bad in ["nope", "", "--output=x", "HEAD:src", "-h"]:
        with pytest.raises(ValueError):
            resolve(repo.path, bad)


# ---- history ------------------------------------------------------------------------------------
@pytest.mark.parametrize("limit", [None, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 99])
def test_history_equals_a_brute_force_walk_of_every_commit(template: Git, by_commit, tmp_path: Path, limit: int | None):
    h = read_history(template.path, "HEAD", UnitStore(tmp_path / "units"), limit)
    shas = list(by_commit)[-(limit or 99):]
    assert [c.sha for c in h.commits] == shas
    holders: dict[str, list[int]] = {}
    for i, sha in enumerate(shas):
        for u in by_commit[sha]:
            holders.setdefault(embed_text(u), [])
            holders[embed_text(u)].append(i)
    texts = [embed_text(u) for u in h.units]
    assert len(texts) == len(set(texts)) and set(texts) == set(holders)
    for i, t in enumerate(texts):
        assert (h.first[i], h.last[i], h.current[i]) == (min(holders[t]), max(holders[t]), len(shas) - 1 in holders[t])
        valid_at = shas[-1] if h.current[i] else shas[h.first[i]]
        assert h.units[i] in by_commit[valid_at], "line numbers must be right at the linked commit"
    assert all(n >= 0 for n in h.lineage)
    live = [n for n, current in zip(h.lineage, h.current, strict=True) if current]
    assert len(live) == len(set(live))


def test_parallel_branches_are_ordered_by_date(tmp_path: Path):
    """Both branches stay in use, so listing one after the other would call an old version the newest."""
    g = Git(tmp_path / "project")
    g.commit("0", {"up.js": UPLOAD.format(n=100)})
    g("branch", "side")
    for n in range(1, 7):
        g("checkout", "-q", "side" if n % 2 else "main")
        g.commit(str(n), {"up.js": UPLOAD.format(n=100 + n)})
    g("merge", "-q", "-s", "ours", "--no-ff", "--no-commit", "side")
    g.commit("7", {"up.js": None, "mail.js": MAIL})
    h = read_history(g.path, "HEAD", UnitStore(tmp_path / "units"))
    assert [c.subject for c in h.commits] == list("01234567")
    assert [c.subject for c in read_history(g.path, "HEAD", UnitStore(tmp_path / "units"), 4).commits] == list("4567")


def lineage_names(h, path_part: str) -> set[int]:
    return {h.lineage[i] for i, u in enumerate(h.units) if path_part in u.path and u.qualname}


def test_versions_of_a_function_share_a_lineage(repo: Git, tmp_path: Path):
    h = read_history(repo.path, "HEAD", UnitStore(tmp_path / "units"))
    versions = [u.text for u in h.units if u.qualname == "uploadFile"]
    assert len(versions) == 6, "3, 5, 7, 8, 9 and 89 attempts; going back to 5 is not a new version"
    assert len(lineage_names(h, "upload.js")) == 1
    assert len(lineage_names(h, "mail")) == 1, "an edited, then moved function"
    assert lineage_names(h, "upload.js").isdisjoint(lineage_names(h, "mail") | lineage_names(h, "cache"))


def test_different_code_in_one_commit_never_shares_a_lineage(tmp_path: Path):
    g = Git(tmp_path / "p")
    body = "".join(f"if (mode{i}) {{\n  function run() {{ return step{i}(alpha{i}, beta{i}); }}\n}}\n" for i in range(4))
    g.commit("a", {"a.js": body, "b.js": "function run() { return other(1, 2, 3); }\n"})
    g.commit("b", {"a.js": body.replace("step2", "stage2").replace("alpha0", "omega0"), "b.js": None,
                   "c.js": "function run() { return other(1, 2, 4); }\n"})
    h = read_history(g.path, "HEAD", UnitStore(tmp_path / "units"))
    live = [h.lineage[i] for i in range(len(h.units)) if h.current[i]]
    assert len(live) == len(set(live))
    moved = {h.lineage[i] for i, u in enumerate(h.units) if u.path in ("b.js", "c.js")}
    assert len(moved) == 1, "moved and edited"


def test_a_function_that_outgrows_one_unit_keeps_its_history_but_its_pieces_are_not_mixed_up(tmp_path: Path):
    def big(*topics: str) -> str:
        return "function boot(app) {\n" + "".join(f"  app.{t}({t}_{i}, {t}Options, {t}Limit);\n" for t in topics for i in range(45)) + "}\n"

    g = Git(tmp_path / "p")
    g.commit("small", {"a.js": big("login")})
    g.commit("grown", {"a.js": big("login", "billing")})
    h = read_history(g.path, "HEAD", UnitStore(tmp_path / "units"))
    assert len(h.units) >= 3 and not h.current[0]
    assert h.lineage[0] in {n for n, current in zip(h.lineage, h.current, strict=True) if current}, "boot is still there"
    g.commit("replaced", {"a.js": big("login", "weather")})
    h = read_history(g.path, "HEAD", UnitStore(tmp_path / "units"))
    about = lambda t: {h.lineage[i] for i, u in enumerate(h.units) if f"{t}_30" in u.text and "login" not in u.text}  # noqa: E731
    assert about("billing") and about("weather") and about("billing").isdisjoint(about("weather"))


def test_two_edits_of_one_function_kept_by_a_merge_stay_two_results(tmp_path: Path):
    g = Git(tmp_path / "p")
    run = "function run() {{ return {}(input, options); }}\n".format
    g.commit("a", {"a.js": run("start")})
    g("checkout", "-q", "-b", "side")
    g.commit("b", {"a.js": run("launch")})
    g("checkout", "-q", "main")
    g.commit("c", {"a.js": run("begin")})
    g("merge", "-q", "-s", "ours", "--no-ff", "--no-commit", "side")
    g.commit("keep both", {"a.js": run("begin") + run("launch")})
    h = read_history(g.path, "HEAD", UnitStore(tmp_path / "units"))
    assert len(h.units) == 3 and sum(h.current) == 2 and len(set(h.lineage)) == 2


def test_deleted_then_rewritten_code_with_a_shared_common_name_is_not_linked(tmp_path: Path):
    g = Git(tmp_path / "p")
    g.commit("a", {"a.js": "function render() { return drawChart(axis, legend); }\n"})
    g.commit("b", {"a.js": None, "b.js": "function render() { sendInvoice(customer); logout(); }\n"})
    h = read_history(g.path, "HEAD", UnitStore(tmp_path / "units"))
    assert len(set(h.lineage)) == 2


# ---- only new code costs anything ---------------------------------------------------------------
def test_each_text_is_embedded_once_whatever_is_opened(repo: Git, tmp_path: Path):
    gemma, jina = Counting(64, "g"), Counting(96, "j")

    def opened(commit: str, commits: int = 1) -> tuple[int, int]:
        before = len(gemma.documents), len(jina.documents)
        open_version(repo.path, commit, gemma, jina, tmp_path / "vectors", tmp_path / "units", commits)
        return len(gemma.documents) - before[0], len(jina.documents) - before[1]

    everything = len(read_history(repo.path, "HEAD", UnitStore(tmp_path / "units")).units)
    opened("HEAD")
    assert opened("HEAD") == (0, 0)
    repo.commit("one function", {"src/upload.js": UPLOAD.format(n=77)})
    assert opened("HEAD") == (1, 1), "a commit that edits one function embeds one text per model"
    opened("HEAD", 0)
    assert len(gemma.documents) == len(set(gemma.documents)) == len(jina.documents) == everything + 1
    for sha in commits_of(repo):
        assert opened(sha) == (0, 0), "every old commit is already covered by the history"


def test_an_incremental_index_equals_a_fresh_one(repo: Git, tmp_path: Path):
    gemma, jina = SaltedHashing(64, "g"), SaltedHashing(96, "j")
    for sha in commits_of(repo):
        a = open_version(repo.path, sha, gemma, jina, tmp_path / "vectors", tmp_path / "units")
        b = open_version(repo.path, sha, gemma, jina, tmp_path / f"v{sha}", tmp_path / f"u{sha}")
        assert a.gemma_index.units == b.gemma_index.units and a.gemma_index.meta["commit"] == sha
        assert np.array_equal(a.gemma_index.vectors, b.gemma_index.vectors)
        assert np.array_equal(a.jina_index.vectors, b.jina_index.vectors)


# ---- search -------------------------------------------------------------------------------------
QUERIES = ["send an email", "where is sendMail called", "retry the upload in chunks", "uploadFile attempts", "smtpClient.deliver",
           "which test covers uploads", "evict_oldest_entry", "nothing like this at all"]


def test_a_history_of_one_commit_searches_like_that_commit(repo: Git, tmp_path: Path):
    repo.commit("tests", {"test/upload_spec.js": "it('uploads', () => {\n  expect(uploadFile('x', 2)).toBe(true);\n  expect(sendMail('a')).toBe(1);\n});\n",
                          **{f"src/m{i}.js": f"function handler{i}(a) {{\n  return step{i % 7}(a, chunk{i}, retry{i % 3});\n}}\n" for i in range(90)}})
    gemma, jina = Distinct(64, "g"), Distinct(96, "j")
    history = read_history(repo.path, "HEAD", UnitStore(tmp_path / "units"), 1)
    gi, ji = (RepoIndex.build(repo.path, e, units=history.units, log=quiet) for e in (gemma, jina))
    one, many = FusionSearcher(gi, ji, gemma, jina), HistorySearcher(history, gi, ji, gemma, jina)
    for q in [*QUERIES, "retry the chunk", "where is step5 or handler_12", "msg.payload stepSize chunk5"]:
        for tests in ("auto", "include", "exclude"):
            a, b = one.search(q, 10, tests), many.search(q, 10, tests)
            assert [(h.unit, h.bm25) for h in a.hits] == [(h.unit, h.bm25) for h in b.hits], (q, tests)
            assert np.allclose([h.score for h in a.hits], [h.score for h in b.hits], atol=1e-5)
            assert (a.gate_fired, a.tests_included, a.n_candidates) == (b.gate_fired, b.tests_included, b.n_candidates)
            assert all(len(h.versions) == 1 and h.versions[0].current for h in b.hits)
    with pytest.raises(ValueError):
        many.search("x", tests="nope")


def test_many_versions_of_one_function_take_one_result(tmp_path: Path):
    g = Git(tmp_path / "p")
    others = {f"o{i}.js": f"function other{i}() {{ return upload(file{i}); }}\n" for i in range(5)}
    g.commit("v0", {"up.js": UPLOAD.format(n=100), **others})
    for i in range(1, 55):  # more versions than the candidate pool of 50
        g.commit(f"v{i}", {"up.js": UPLOAD.format(n=100 + i)})
    gemma, jina = SaltedHashing(64, "g"), SaltedHashing(96, "j")
    s = open_version(g.path, "HEAD", gemma, jina, tmp_path / "v", tmp_path / "u", 0)
    for q in ["uploadfile sendchunk attempts", "uploadFile"]:
        hits = s.search(q, 10).hits
        assert len(hits) == 6 and hits[0].unit.qualname == "uploadFile"
        assert len(hits[0].versions) == 55 and "< 154;" in hits[0].unit.text, "the newest of equally good versions is shown"
        assert [v.first.subject for v in hits[0].versions] == [f"v{i}" for i in range(54, -1, -1)]


def test_removed_code_is_found_with_a_link_that_works(repo: Git, tmp_path: Path):
    gemma, jina = SaltedHashing(64, "g"), SaltedHashing(96, "j")
    ix = RepositoryIndexer(gemma, jina, tmp_path / "v", tmp_path / "r", tmp_path / "u")
    head = repo("rev-parse", "HEAD")
    assert all(h.unit.path != "lib/cache.py" for h in ix.index_commit(repo.path, "o/n", head, 1, 0.0).searcher.search("evict_oldest_entry").hits)
    got = ix.index_commit(repo.path, "o/n", head, 0, 0.0)
    assert got.commits == len(commits_of(repo))
    hit = got.searcher.search("evict_oldest_entry", 1).hits[0]
    card = to_card(hit, got)
    v = hit.versions[0]
    assert hit.unit.path == "lib/cache.py" and card["removed"] and not v.current and v.last.subject != "delete cache"
    assert card["url"] == f"https://github.com/o/n/blob/{v.commit}/lib/cache.py#L1-L3"
    assert repo("show", f"{v.commit}:lib/cache.py").split("\n")[0] == hit.unit.text.split("\n")[0]
    current = to_card(got.searcher.search("uploadFile", 1).hits[0], got)
    assert not current["removed"] and len(current["versions"]) == 6 and current["versions"][0]["label"] == "Current"


# ---- caches -------------------------------------------------------------------------------------
def test_vector_cache_survives_a_torn_write_two_writers_and_the_old_format(tmp_path: Path):
    key = lambda n: f"{n:032x}"  # noqa: E731
    d = tmp_path / "c"
    d.mkdir()
    np.save(d / "vectors.npy", np.eye(4, dtype="float32")[:2])
    (d / "keys.json").write_text(f'["{key(1)}", "{key(2)}"]')
    a, b = VectorCache(d), VectorCache(d)
    assert len(a) == 2 and np.array_equal(a.get(key(2)), np.eye(4)[1])
    for i in range(3, 9):  # interleaved saves of two open caches
        (a if i % 2 else b).put(key(i), np.full(4, i, dtype="float32"))
        (a if i % 2 else b).save()
    c = VectorCache(d)
    assert len(c) == 8 and all(np.array_equal(c.get(key(i)), np.full(4, i)) for i in range(3, 9))
    files = sorted(d.glob("*.vec"))
    assert len(files) == 2
    files[0].write_bytes(files[0].read_bytes()[:-5])
    assert len(VectorCache(d)) == 7
    size = files[1].stat().st_size
    c.save()
    assert files[1].stat().st_size == size, "saving with nothing new writes nothing"


def test_unit_store_skips_a_torn_line(repo: Git, tmp_path: Path):
    expected = units_at(repo.path, "HEAD", UnitStore(tmp_path / "units"))
    f = next((tmp_path / "units").rglob("*.jsonl"))
    f.write_bytes(f.read_bytes()[:-40])
    assert units_at(repo.path, "HEAD", UnitStore(tmp_path / "units")) == expected


def test_cancelling_keeps_what_was_embedded_and_bad_vectors_are_never_cached(repo: Git, tmp_path: Path):
    enc = Counting(64, "g")

    def stop(done: int, total: int) -> None:
        if done >= 2:
            raise IndexingCancelled

    units = units_at(repo.path, "HEAD", UnitStore(tmp_path / "u"))
    with pytest.raises(IndexingCancelled):
        RepoIndex.build(repo.path, enc, JINA_CODE, cache=VectorCache(tmp_path / "v"), batch=1, units=units, log=quiet, progress=stop)
    assert len(VectorCache(tmp_path / "v")) == 2

    class Broken(SaltedHashing):
        def embed(self, texts, role):
            return super().embed(texts, role) * np.nan

    with pytest.raises(ValueError, match="invalid vectors"):
        RepoIndex.build(repo.path, Broken(64, "g"), JINA_CODE, cache=VectorCache(tmp_path / "v"), units=units, log=quiet)
    assert len(VectorCache(tmp_path / "v")) == 2


# ---- fetching -----------------------------------------------------------------------------------
@pytest.fixture()
def indexer(repo: Git, tmp_path: Path) -> RepositoryIndexer:
    ix = RepositoryIndexer(SaltedHashing(64, "g"), SaltedHashing(96, "j"), tmp_path / "v", tmp_path / "r", tmp_path / "u")
    ix.remote = repo.path.as_uri()
    return ix


def test_fetch_gets_any_version_and_no_more_history_than_needed(repo: Git, indexer: RepositoryIndexer):
    shas = commits_of(repo)
    repo("tag", "-a", "v1", "-m", "v1", shas[2])
    local, head = indexer.fetch("o", "n")
    n = lambda c: int(subprocess.run(["git", "-C", str(local), "rev-list", "--count", c], capture_output=True).stdout)  # noqa: E731
    assert head == shas[-1] and n(head) == 1 and not list(local.glob("*.md")), "one commit and no working tree"
    assert indexer.fetch("o", "n", "v1")[1] == shas[2] and indexer.fetch("o", "n", "feature")[1] == repo("rev-parse", "feature")
    assert indexer.fetch("o", "n", shas[4])[1] == shas[4]
    for commits in (3, 5, 2, 0, 3, 1):
        assert indexer.fetch("o", "n", "", commits)[1] == head
        got = read_history(local, head, UnitStore(indexer.units_root), commits or None)
        assert [c.sha for c in got.commits] == shas[-(commits or 99):], "never cut short by an earlier, shallower fetch"
    new = repo.commit("newer", {"src/new.js": "function brandNew() { return 1; }\n"})
    assert indexer.fetch("o", "n", "main", 0)[1] == new and n(new) == len(shas) + 1
    indexer.remote = "file:///does/not/exist"
    assert indexer.fetch("o", "n", new, 0)[1] == new, "a commit that is here already needs no network"
    with pytest.raises(RuntimeError, match="Could not download"):
        indexer.fetch("o", "n")
    assert n(new) == len(shas) + 1, "a failed update leaves the local copy alone"


def test_unknown_refs_are_reported(indexer: RepositoryIndexer):
    indexer.fetch("o", "n")
    for ref, message in (("no-such-branch", "No branch or tag"), ("*", "No branch or tag"), ("--upload-pack=x", "No branch or tag"),
                         ("abcdef1", "full 40-character id")):
        with pytest.raises(ValueError, match=message):
            indexer.fetch("o", "n", ref)
    with pytest.raises(RuntimeError, match="Could not download"):
        indexer.fetch("o", "n", "0" * 40)


def test_engine_opens_versions_side_by_side_and_drops_the_oldest(repo: Git, indexer: RepositoryIndexer):
    e = Engine()
    e.indexer, e.ready = indexer, True
    link, shas = "https://github.com/o/n", commits_of(repo)
    head, old, every = e.index(link), e.index(link, shas[0]), e.index(link, "", 0)
    assert len({head.key, old.key, every.key}) == 3 and e.progress.stage == "done"
    text = lambda r: e.search(r.key, "uploadFile", k=1)["cards"][0]["code"]  # noqa: E731
    assert "< 5" in text(head) and "< 3" in text(old)
    assert len(e.search(every.key, "uploadFile", k=1)["cards"][0]["versions"]) == 6
    for sha in shas[1:MAX_OPEN + 1]:
        e.index(link, sha)
    assert len(e.repos) == MAX_OPEN
    with pytest.raises(RuntimeError, match="open it again"):
        e.search(head.key, "x")
    with pytest.raises(ValueError):
        e.index(link, "nope")
    assert e.progress.stage == "error" and "nope" in e.progress.error
