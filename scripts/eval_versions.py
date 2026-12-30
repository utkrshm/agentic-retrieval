"""Labelled questions against one commit, against all versions grouped by function, and against all versions ungrouped (E13).

    uv run python scripts/eval_versions.py ../prism-test-repos/node-red eval/node-red/queries.json --history 0

The same with eval/node-red/removed-queries.json asks about functions that no longer exist (E14).

Embed the history first, on the GPU if there is one (scripts/search_versions.py REPO --at COMMIT --history N --device cuda).
Questions are encoded on the CPU, once per model.
"""

from __future__ import annotations

import argparse
import statistics
from dataclasses import replace
from pathlib import Path

import numpy as np

from coderet.config import EMBEDDINGGEMMA, JINA_CODE
from coderet.embed.backends import TorchBackend
from coderet.eval.repo_queries import load_queries, overlaps, summarise
from coderet.index import FusionHit, HistorySearcher, open_version
from coderet.index.commits import resolve
from search_versions import VECTORS


class EncodeOnce:
    """Query vectors are the same for every system compared here."""

    def __init__(self, backend: TorchBackend) -> None:
        self.backend, self.seen = backend, {}

    def embed(self, texts: list[str], role: str) -> np.ndarray:
        if role != "query":
            return self.backend.embed(texts, role)
        for t in texts:
            if t not in self.seen:
                self.seen[t] = self.backend.embed([t], role)[0]
        return np.stack([self.seen[t] for t in texts])


def covers(hit: FusionHit, gold: dict) -> bool:
    if "start" not in gold:  # code that was removed: any version of it counts
        return any((u.path, u.qualname) == (gold["path"], gold["qualname"]) for u in [hit.unit, *(v.unit for v in hit.versions)])
    units = [v.unit for v in hit.versions if v.current] if hit.versions else [hit.unit]
    return any(overlaps(u.path, u.start_line, u.end_line, gold) for u in units)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo", type=Path)
    ap.add_argument("queries", type=Path)
    ap.add_argument("--history", type=int, default=0, metavar="N", help="commits up to the labelled one (0: all)")
    args = ap.parse_args()

    doc, repo = load_queries(args.queries), args.repo.resolve()
    commit = resolve(repo, doc["commit"])
    gemma, jina = (EncodeOnce(TorchBackend(spec, "cpu", batch_size=8)) for spec in (EMBEDDINGGEMMA, JINA_CODE))
    one, grouped = (open_version(repo, commit, gemma, jina, VECTORS, Path(".cache/units") / repo.name, n)
                    for n in (1, args.history))
    alone = replace(grouped.history, lineage=list(range(len(grouped.history.units))))
    ungrouped = HistorySearcher(alone, grouped.gemma_index, grouped.jina_index, gemma, jina)
    print(f"{repo.name} @ {commit[:10]}: {len(one.gemma_index.units):,} units at the commit, {len(alone.units):,} distinct in "
          f"{len(alone.commits):,} commits, {len(set(grouped.history.lineage)):,} lineages")
    base = None
    for name, searcher in (("one commit", one), ("grouped", grouped), ("ungrouped", ungrouped)):
        rows, search_ms = [], []
        for q in doc["queries"]:
            res = searcher.search(q["query"], 10)
            found = [any(covers(h, g) for h in res.hits) for g in q["gold"]]
            rank = next((h.rank for h in res.hits if any(covers(h, g) for g in q["gold"])), None)
            rows.append({"rank": rank, "gold_at_10": sum(found) / len(found), "category": q["category"]})
            search_ms.append(res.timings_ms["gemma_search"] + res.timings_ms["fuse"])
        m, ranks = summarise(rows)["all"], [r["rank"] or 99 for r in rows]
        base = base or ranks
        better, worse = sum(r < b for r, b in zip(ranks, base)), sum(r > b for r, b in zip(ranks, base))
        print(f"{name:10s} R@1 {m['recall@1']:.2f}  R@5 {m['recall@5']:.2f}  R@10 {m['recall@10']:.2f}  MRR@10 {m['mrr@10']:.3f}  "
              f"goldR@10 {m['gold_recall@10']:.3f} | {better} better, {worse} worse than one commit | "
              f"search and blend {statistics.median(search_ms):.0f} ms median")


if __name__ == "__main__":
    main()
