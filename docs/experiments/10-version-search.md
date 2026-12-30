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

### E14. Is code that no longer exists found? (pre-registered before running)

- **Setup:** 20 functions drawn at random from those deleted from Node-RED since July 2021, one question each, written from the
  code alone (`eval/node-red/removed-queries.json`, which says how). Same systems and settings as E13, all 4,225 commits.
- **Expected:** `one commit` finds none of them, by construction. `grouped` has Recall@10 of at least 0.80 and does not rank
  below `ungrouped`. Code that replaced a removed function can rightly outrank it, so Recall@1 will be lower than in E13.
- **Known weakness of the test:** 20 questions by the same kind of AI agent that built the feature; it shows whether this works at
  all, not small differences.
