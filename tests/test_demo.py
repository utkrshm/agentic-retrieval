"""Demo backend: link parsing and CPU indexing of a checkout (fake hashing encoders, no model)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from coderet.demo import IndexingCancelled, RepositoryIndexer, parse_github_url
from coderet.index.commits import resolve
from test_fusion import SaltedHashing, _repo


def _commit(repo: Path) -> Path:
    for args in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "x"]):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
    return repo


def _src(tmp: Path) -> Path:
    (tmp / "src").mkdir()
    return _commit(_repo(tmp / "src"))


def _indexer(tmp: Path) -> RepositoryIndexer:
    return RepositoryIndexer(SaltedHashing(64, "g"), SaltedHashing(96, "j"), tmp / "vectors", tmp / "repos", tmp / "units")


def test_parse_github_url_accepts_common_forms_and_rejects_others():
    for text in ["https://github.com/browseros-ai/BrowserOS", "https://github.com/browseros-ai/BrowserOS/",
                 "github.com/browseros-ai/BrowserOS.git", "  https://www.github.com/browseros-ai/BrowserOS#readme "]:
        assert parse_github_url(text) == ("browseros-ai", "BrowserOS")
    for text in ["", "BrowserOS", "https://gitlab.com/a/b", "https://github.com/onlyowner", "git@github.com:a/b.git"]:
        with pytest.raises(ValueError):
            parse_github_url(text)


def test_a_checkout_is_chunked_and_embedded_by_both_models(tmp_path):
    repo = _src(tmp_path)
    ix = _indexer(tmp_path)
    got = ix.index_commit(repo, "owner/name", "HEAD", 1, 0.0)
    assert got.units >= 3 and got.files == 2
    res = got.searcher.search("where is install_not_allowed raised", k=2, tests="include")
    assert res.hits[0].unit.qualname == "installModule"
    assert ix.progress.stage == "indexing"
    # a second run is served from the vector cache: nothing new to embed
    again = ix.index_commit(repo, "owner/name", "HEAD", 1, 0.0)
    assert again.units == got.units and again.searcher.gemma_index.meta["embedded_now"] == 0


def test_empty_checkout_and_cancel_are_reported(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "README.md").write_text("no code here")
    _commit(empty)
    ix = _indexer(tmp_path)
    with pytest.raises(RuntimeError, match="No Python, JavaScript or TypeScript"):
        ix.index_commit(empty, "o/e", "HEAD", 1, 0.0)
    repo = _src(tmp_path)
    ix.cancel()
    with pytest.raises(IndexingCancelled):
        ix.index_commit(repo, "o/n", "HEAD", 1, 0.0)


def test_result_cards_are_plain_values_and_link_to_the_indexed_commit(tmp_path):
    from coderet.demo import to_card

    repo = _src(tmp_path)
    commit = resolve(repo, "HEAD")
    got = _indexer(tmp_path).index_commit(repo, "node-red/node-red", commit, 1, 0.0)
    res = got.searcher.search("where is install_not_allowed raised", k=2, tests="include")
    card = to_card(res.hits[0], got)
    assert card["rank"] == 1 and card["path"].endswith("app.js") and card["lang"] == "javascript"
    assert card["url"].startswith(f"https://github.com/node-red/node-red/blob/{commit}/") and "#L" in card["url"]
    assert isinstance(card["code"], str) and card["hidden"] >= 0
    assert all(isinstance(v, (str, int)) for name, v in card.items() if name != "versions") and card["versions"] == []
