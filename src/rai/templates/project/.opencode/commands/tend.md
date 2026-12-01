---
description: "Inspect and review sleep-time memory tending proposals, or run fresh consolidation analysis with explicit writer approval"
agent: peer
---
Review the active working memory (`K*` nodes) and any staged sleep-time tending plan.

1. First call `tend_memory(action="inspect")` (or `read_notes("pending_tend")`) to see
   whether `.rai/pending_tend.json` already holds staged proposals from `/wrap` or
   `rai refresh`.
   - If no pending plan exists (or if I asked for a fresh sweep), call
     `tend_memory(action="analyze")` to inspect overlapping active nodes and stage a
     fresh `TendPlan`.
   - You may also call `read_notes("notes")` / `search_notes` if additional context
     helps clarify a proposed cluster.
2. `tend_memory` returns a short `summary` and a full `detail` (bodies, sources,
   evidence, and for a revision a diff of exactly what would change). Show me the
   `detail` of each operation before you ask, not just the summary. Present each
   pending operation clearly in chat with its `op_id`, `action`
   (`create_node | revise_node | consolidate_nodes | ask_writer`), `rationale`,
   target/source IDs, and proposed title/abstract/text. An `ask_writer` operation
   is a question for me, not a change: ask it, and if I confirm a decision, record
   it yourself with `record_decision` using my own words.
3. Wait for my explicit approval before mutating memory. Never approve in bulk:
   `approve` needs the specific `op_ids` I confirmed.
4. Once I approve, skip, or modify specific `op_id` items, execute
   `tend_memory(action="approve", op_ids=[...], edits=...)`,
   `tend_memory(action="skip", op_ids=[...])`, or `tend_memory(action="dismiss")`.
   Approving or skipping an `ask_writer` op just clears the question.
   Confirm cleanly what was applied or skipped (`K*` IDs returned).

$ARGUMENTS
