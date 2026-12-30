# Issue 154: bounded paired-session evidence matrix

Base: 84b36cd5564e8893569e50e37f02a81d10b55e27.
Synthetic fixtures, not user data or human preference labels.

| Category | Evidence required | Proposed persistence policy (not implemented) |
|---|---|---|
| Durable | explicit future scope and confirmation | eligible for review, not automatic update |
| One-off | explicit local scope and exclusion of future applicability | withhold generalized rule |
| Reversal | earlier scope and later withdrawal, both with provenance/order | withhold stale rule; replacement needs review |
| Ambiguous | uncertainty and absence of durable consent | withhold pending clarification |

The tests call the real prompt constructor, heuristic miner, and public mine/dedup path. They make no model calls and do not mock a successful semantic inference.
Four prompt checks and four individual-record checks cover the evidence before deduplication. Four task-file round-trip checks verify that same-intent deduplication keeps both session IDs and their excerpts in `context_by_session`. Replay still uses the first record's `context_excerpt`.

The matrix checks evidence retention through mining and serialization. The persistence-policy labels above describe proposed uses of that evidence.
