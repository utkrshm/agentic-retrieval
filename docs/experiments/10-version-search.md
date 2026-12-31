# Searching across versions

Search as of any commit, and across every version in a range of commits, without indexing each commit again. What is
stored is keyed by content (units per file version, vectors per embedded text), so a commit costs only what it changed.

### E13. Does searching across versions keep the search quality? (pre-registered before running)

- **Setup:** `scripts/eval_versions.py`, the settled search (E12c) and the 50 labelled questions per repository, both at
  the labelled commit. Three systems: that commit alone (`one commit`); all versions in its history with the versions of a
  function grouped into one result (`grouped`); the same without grouping, every version a result of its own
  (`ungrouped`). History: Node-RED all 4,225 commits available since July 2021, BrowserOS the 60 commits before the
  labelled one. A result counts as a hit when one of its versions is current and overlaps a gold range.
- **Fixed in advance:** the weights and pool of E12c, the 0.05 margin within which the newest version is shown, and the
  similarity threshold (0.5) for linking unnamed code and the pieces of split functions. Nothing is tuned on these runs.
- **Expected:** `one commit` reproduces 0.777 MRR@10 on BrowserOS (same 11,483 units) and lands within 0.02 of 0.908 on
  Node-RED (that figure came from an index without the 60-character merge). `ungrouped` loses quality on Node-RED, where a
  function has more versions; BrowserOS barely changes because only 2% of its units have an older version.
- **Accept** grouping if on both repositories its MRR@10 is at most 0.05 below `one commit` and not below `ungrouped`.
- **Known weakness of the test:** the questions ask about current code only, so older versions can only get in the way. It
  measures the cost of searching all versions, not how well old code is found.

| | R@1 | R@5 | R@10 | MRR@10 | better / worse than one commit |
| --- | --- | --- | --- | --- | --- |
| BrowserOS, one commit (11,483 units) | 0.66 | 0.96 | 1.00 | 0.777 | |
| BrowserOS, grouped (11,702 units, 60 commits) | 0.66 | 0.96 | 1.00 | 0.777 | 0 / 0 |
| BrowserOS, ungrouped | 0.66 | 0.96 | 1.00 | 0.777 | 0 / 0 |
| Node-RED, one commit (5,618 units) | 0.88 | 0.96 | 0.96 | 0.908 | |
| Node-RED, grouped (13,382 units, 4,225 commits) | 0.78 | 0.96 | 0.96 | 0.859 | 2 / 6 |
| Node-RED, ungrouped | 0.60 | 0.88 | 0.96 | 0.723 | 0 / 17 |

- **Verdict: accepted, narrowly.** The drop on Node-RED is 0.0493 against a limit of 0.05, and fifty questions cannot tell it from
  0.09 (95% interval of the paired difference: 0.004 to 0.095). Grouping is clearly worth it: without it the drop is 0.185.
- **What the drop is:** the right function stays in the top 5 but slips from first to second in five questions. Mostly near-ties
  between two current functions, tipped by an older version of the neighbour or by the larger pool the scores are normalised over;
  once a removed predecessor and once a function renamed in place, which counts as other code. Searching one commit is unaffected and stays the default.
- BrowserOS says nothing about grouping: its 60 commits hold only 2% more units than the newest one.
- **Changed after the first run:** commits were listed branch by branch (`git log --topo-order`), so a version from
  December 2025 was shown as newer than one from April 2026. They are now ordered by date. Seen in the output of a search, not in the
  scores; all three runs were repeated on the fixed code and every figure in these tables stayed the same.

### E14. Is code that no longer exists found? (pre-registered before running)

- **Setup:** 20 functions drawn at random from those deleted from Node-RED since July 2021, one question each, written from the
  code alone (`eval/node-red/removed-queries.json`, which says how). Same systems and settings as E13, all 4,225 commits.
- **Expected:** `one commit` finds none of them, by construction. `grouped` has Recall@10 of at least 0.80 and does not rank
  below `ungrouped`. Code that replaced a removed function can rightly outrank it, so Recall@1 will be lower than in E13.
- **Known weakness of the test:** 20 questions by the same kind of AI agent that built the feature; it shows whether this works at
  all, not small differences.

| Node-RED, 20 removed functions | R@1 | R@5 | R@10 | MRR@10 |
| --- | --- | --- | --- | --- |
| one commit | 0.00 | 0.00 | 0.00 | 0.000 |
| grouped | 0.70 | 0.95 | 0.95 | 0.800 |
| ungrouped | 0.70 | 0.90 | 0.95 | 0.799 |

- **Verdict: as expected.** 19 of 20 removed functions are found. The missed one (`generateDiff` of the editor) loses to the many versions
  and pieces of the runtime's `diffConfigs`, which does the same job. Grouping makes no real difference here.

### Cost and checks

- **Embedding:** the whole Node-RED history needs 13,382 units embedded, 2.4 times one commit, instead of up to 5,600 for each of 4,225
  commits. Opening it again embeds nothing.
- **Reading:** the first walk over 4,225 commits takes 98 s and later ones 4 s; the parsed units take 48 MB. BrowserOS, 60 commits: 6 s, then 0.6 s.
- **Query:** search and blend take 7 ms over all 13,382 units against 2 ms for one commit; encoding the question dominates, as before.
- **Correctness:** 25 random commits per repository read on their own hold no unit that the history misses or dates wrongly. In
  the older Node-RED commits about 4 units in 5,000 share a result with another function of the same commit; both stay listed in it.
- **In the web app** (pallets/itsdangerous, CPU, both models): latest commit, a tag, a mistyped branch, all versions, cancel and resume. The full
  history (677 commits, 1,293 units of which 991 were new) took 13 minutes the first time and 2 seconds the second; code removed in 2022 is
  the first result, with links that open the lines shown.
