"""Search a local git repository as of any commit, or across every version in its history.

    uv run python scripts/search_versions.py ../some-repo "where are failed uploads retried"
    uv run python scripts/search_versions.py ../some-repo "..." --at v1.2.0
    uv run python scripts/search_versions.py ../some-repo "..." --history 200      # all versions in the last 200 commits
    uv run python scripts/search_versions.py ../some-repo --history 0 --device cuda  # embed the full history, no question

Commits are read from git, so the working tree is neither used nor changed (uncommitted edits are not searched).
Parsed files and vectors are kept under .cache/, so each distinct piece of code is embedded once, however many commits
hold it. ``--device cuda`` embeds new code on the GPU; the question is always answered on the CPU.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

from coderet.config import EMBEDDINGGEMMA, JINA_CODE, fingerprint
from coderet.embed.backends import TorchBackend
from coderet.index import HistorySearcher, RepoIndex, VectorCache, open_version, read_history
from coderet.index.commits import UnitStore, resolve, units_at

VECTORS = Path(".cache/vectors")


def embed_on_gpu(repo: Path, commit: str, commits: int, units_dir: Path) -> None:
    """Fill the vector cache with one model in GPU memory at a time."""
    import torch

    store = UnitStore(units_dir)
    units = units_at(repo, commit, store) if commits == 1 else read_history(repo, commit, store, commits or None).units
    for spec in (EMBEDDINGGEMMA, JINA_CODE):
        backend = TorchBackend(spec, "cuda", batch_size=8)
        cache = VectorCache(VECTORS / fingerprint(spec, kind="document", precision="fp32"))
        RepoIndex.build(repo, backend, spec, cache=cache, units=units, commit=commit)
        del backend
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo", type=Path)
    ap.add_argument("question", nargs="?")
    ap.add_argument("--at", default="HEAD", metavar="REF", help="commit, tag or branch (default: HEAD)")
    ap.add_argument("--history", type=int, metavar="N", help="search all versions in the last N commits (0: full history)")
    ap.add_argument("--tests", default="auto", choices=["auto", "include", "exclude"])
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="where new code is embedded")
    args = ap.parse_args()
    if args.history is not None and args.history < 0:
        ap.error("--history must be 0 or more")

    repo = args.repo.resolve()
    try:
        commit = resolve(repo, args.at)
    except ValueError as exc:
        ap.error(str(exc))
    commits = 1 if args.history is None else args.history
    units_dir = Path(".cache/units") / repo.name
    if args.device == "cuda":
        embed_on_gpu(repo, commit, commits, units_dir)
        if not args.question:
            return
    gemma, jina = TorchBackend(EMBEDDINGGEMMA, "cpu", batch_size=8), TorchBackend(JINA_CODE, "cpu", batch_size=8)
    searcher = open_version(repo, commit, gemma, jina, VECTORS, units_dir, commits,
                            progress=lambda step, done, total: print(f"\r{step}: {done:,} of {total:,}   ", end="", flush=True))
    covered = f"all versions in {len(searcher.history.commits):,} commits" if isinstance(searcher, HistorySearcher) else "one commit"
    m = searcher.gemma_index.meta
    print(f"\r{repo.name} @ {commit[:10]}, {covered}: {m['n_units']:,} units, {m['embedded_now']:,} embedded now")
    if not args.question:
        return
    res = searcher.search(args.question, k=args.k, tests=args.tests)
    print(f"{res.timings_ms['total']:.0f} ms\n")
    for h in res.hits:
        u = h.unit
        print(f"{h.rank:2d}. {h.score:.3f}  {u.path}:{u.start_line}-{u.end_line}  {u.kind} {u.qualname}")
        for v in h.versions:
            state = "current" if v.current else f"until {v.last.date} {v.last.sha[:8]}"
            shown = "*" if v.unit is u else " "
            print(f"     {shown} {v.score:.3f}  since {v.first.date} {v.first.sha[:8]}, {state}  {v.first.subject[:60]}")


if __name__ == "__main__":
    main()
